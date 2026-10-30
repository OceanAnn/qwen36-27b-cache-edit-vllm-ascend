# -*- coding: utf-8 -*-
"""cache-edit 插件本地单元测试（契约 v2：plugin-port-v2；无 vllm 依赖）。

覆盖（与侵入式 deploy/test_local_units.py 同口径，模块取自插件包）：
  materialize.scan_marks     三种挂法 / 对象形态校验（裸常量、ephemeral、
                             非 dict → ValueError；额外键忽略）/ 非法挂法
                             / text_id 携带被忽略
  materialize.materialize    标记剥离 + 空壳保留 / 渲染不变式 / 段定位
  ledger（memory 后端）       只增/幂等并集 / 按需读 / TTL 清扫
  state.SessionRegistry      record/get 原子性 / LRU 上限

运行：python test_local_units_v2.py（任意机器）
新旧渲染对拍见 test_materialize_v2_parity.py（含 git 基线 v1 臂）。
"""
import asyncio
import copy
import importlib.util
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "cache_edit_plugin")

PASS = FAIL = 0


def load(name):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(PKG, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check(name, cond, detail=""):
    global PASS, FAIL
    PASS, FAIL = PASS + bool(cond), FAIL + (not cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}"
          f"{('  ' + str(detail)[:200]) if (detail and not cond) else ''}",
          flush=True)


mat = load("materialize")
st = load("session_state")

MARK = {"type": "delete"}

# ---------------- scan_marks ----------------
print("== scan_marks（三种挂法 + 对象形态校验）==")

msgs_basic = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "q1"},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_001", "type": "function",
         "function": {"name": "query", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "call_001", "content": "BIG",
     "cache_control": MARK},                        # 消息级（tool）
    {"role": "user", "content": [
        {"type": "text", "text": "NOTE", "cache_control": MARK},  # 块级
        {"type": "text", "text": "plain"}]},
    {"role": "user", "content": "memo body",
     "cache_control": MARK},                        # 消息级（字符串）
]
marks = mat.scan_marks(msgs_basic)
check("tool 消息级标记 → '3'", marks.get("3") is True, marks)
check("text part 块级标记 → '4.0'", marks.get("4.0") is True, marks)
check("字符串消息级标记 → '5'", marks.get("5") is True, marks)
check("无标记消息不计", set(marks) == {"3", "4.0", "5"}, marks)

check("额外键忽略：{'type':'delete',...} 合法",
      mat.scan_marks([{"role": "user", "content": "x",
                       "cache_control": {"type": "delete", "ttl": "1h"}}])
      == {"0": True})
check("text_id 携带 → 忽略不报错、不产生标记",
      mat.scan_marks([{"role": "user", "content": "x",
                       "text_id": "note_01"}]) == {})

for name, bad in [
    ("契约 v1 裸常量 'delete' → ValueError",
     [{"role": "user", "content": "x", "cache_control": "delete"}]),
    ("非法值 'deleted' → ValueError",
     [{"role": "user", "content": "x", "cache_control": "deleted"}]),
    ("对象 type 非 delete（ephemeral）→ ValueError",
     [{"role": "user", "content": "x",
       "cache_control": {"type": "ephemeral"}}]),
    ("非 dict 非 str 取值 → ValueError",
     [{"role": "user", "content": "x", "cache_control": ["delete"]}]),
    ("assistant 挂标记 → ValueError",
     [{"role": "assistant", "content": "x", "cache_control": MARK}]),
    ("消息级挂 list content → ValueError",
     [{"role": "user", "content": [{"type": "text", "text": "x"}],
       "cache_control": MARK}]),
    ("块级挂非 text part → ValueError",
     [{"role": "user", "content": [
         {"type": "image_url", "image_url": {"url": "u"},
          "cache_control": MARK}]}]),
]:
    try:
        mat.scan_marks(bad)
        check(name, False, "未抛 ValueError")
    except ValueError:
        check(name, True)

# ---------------- materialize：剥离 + 渲染不变式 ----------------
print("== materialize（剥离 / 空壳 / 渲染字节不变式）==")

out_full, segs = mat.materialize(msgs_basic)
full_text = "\x00".join(m["content"] for m in out_full)
check("未剥离时 3 个标记段全渲染", len(segs) == 3, len(segs))
check("段 pos 集合正确", {s["pos"] for s in segs} == {"3", "4.0", "5"},
      [s["pos"] for s in segs])
check("tool 段 ref = tool_call_id",
      any(s["ref"] == "call_001" for s in segs),
      [s["ref"] for s in segs])
check("文档序", [s["pos"] for s in segs] == ["3", "4.0", "5"],
      [s["pos"] for s in segs])
check("occurrence 已计算", all(s.get("occurrence") == 1 for s in segs),
      segs)

out_s3, _ = mat.materialize(msgs_basic, strip_positions={"3"})
t_s3 = "\x00".join(m["content"] for m in out_s3)
seg3 = next(s for s in segs if s["pos"] == "3")
check("剥离 '3'：段文本从渲染中精确移除",
      seg3["text"] in full_text and full_text.replace(seg3["text"], "", 1)
      == t_s3,
      f"len {len(full_text)} vs {len(t_s3)}")

out_all, _ = mat.materialize(msgs_basic,
                             strip_positions={"3", "4.0", "5"})
check("全剥离：无标记段残留",
      not any(seg_txt in "\x00".join(m["content"] for m in out_all)
              for seg_txt in ["BIG", "NOTE", "memo body"]),
      [m["content"] for m in out_all])
check("全剥离：消息壳保留（空消息占位）",
      sum(1 for m in out_all
          if m["content"] == "" and m["role"] == "user") == 1,
      [m for m in out_all if m["role"] == "user"])

msgs_unmarked = copy.deepcopy(msgs_basic)
for m in msgs_unmarked:
    m.pop("cache_control", None)
    for b in (m.get("content") or []):
        if isinstance(b, dict):
            b.pop("cache_control", None)
out_un, segs_un = mat.materialize(msgs_unmarked)
strip_cmp = lambda ms: [(m["role"], (m["content"] or "").strip())
                         for m in ms]
check("渲染不变式：标记不改变模板渲染（消息级 strip 归一后一致）",
      strip_cmp(out_un) == strip_cmp(out_full),
      "标记前后渲染不一致")
check("无标记 → 零段", len(segs_un) == 0, len(segs_un))

dup = [
    {"role": "user", "content": [
        {"type": "text", "text": "SAME", "cache_control": MARK},
        {"type": "text", "text": "mid"}]},
    {"role": "user", "content": [
        {"type": "text", "text": "SAME", "cache_control": MARK}]},
]
_, segs_dup = mat.materialize(dup)
check("同内容重复：occurrence 1/2 消歧",
      sorted(s["occurrence"] for s in segs_dup) == [1, 2],
      [(s["pos"], s["occurrence"]) for s in segs_dup])

# ---------------- ledger（memory 后端）----------------
print("== ledger memory 后端（只增/幂等/读/TTL）==")
led = load("ledger")
ml = led._MemoryLedger()


async def ledger_tests():
    r = await ml.read("s1")
    check("空会话读 → 空集", r == set(), r)
    await ml.append("s1", {"3", "4.0"})
    await ml.append("s1", {"3", "5"})          # 幂等并集
    r = await ml.read("s1")
    check("只增/幂等并集", r == {"3", "4.0", "5"}, r)
    r2 = await ml.read("s2")
    check("会话隔离", r2 == set(), r2)
    ml._s["s_dead"]["ts"] = time.time() - 1e9
    ml.sweep()
    check("TTL 清扫死会话", "s_dead" not in ml._s, sorted(ml._s))


ml._s["s_dead"] = {"pos": set(), "ts": time.time()}
asyncio.run(ledger_tests())

# ---------------- state registry ----------------
print("== state registry（原子 record / LRU）==")
reg = st.SessionRegistry()
reg.record("a", [1, 2, 3], {"1", "2"})
chain, deleted = reg.get("a")
check("record/get 原子", chain == [1, 2, 3] and deleted == {"1", "2"},
      (chain, deleted))
old_cap = st._MAX_SESSIONS
st._MAX_SESSIONS = 3
reg2 = st.SessionRegistry()
for i in range(5):
    reg2.record(f"s{i}", [i], set())
check("LRU 上限", len(reg2._s) == 3, sorted(reg2._s))
st._MAX_SESSIONS = old_cap
c, d = reg.get("missing")
check("未知会话 → (None, 空集)", c is None and d == set(), (c, d))

print(f"\nRESULT: {PASS} PASS / {FAIL} FAIL", flush=True)
sys.exit(1 if FAIL else 0)
