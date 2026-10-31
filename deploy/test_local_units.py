# -*- coding: utf-8 -*-
"""cache-edit 本地单元测试（契约 v2：purge-legacy-contract；无 vllm 依赖）。

覆盖：
  materialize.scan_marks     三种挂法 / 对象形态校验（裸常量、ephemeral、
                             非 dict → ValueError；额外键忽略）/ 非法挂法
                             / text_id 携带被忽略（不再报错）
  materialize.materialize    标记剥离 + 空壳保留 / 渲染字节不变式
                              （标记不改变渲染；剥离 = 段文本精确移除）
                              / 段定位产出（pos/ref/occurrence 文档序）
                              / qwen3_xml 方言（tool 消息独立 role:"tool"、
                              内容 strip、工具调用 XML 序列化）
  渲染逐字节对拍             （qwen3_xml 验收）→ deploy/
                              test_render_parity_local.py（对着
                              qwen36_chat_template.jinja 快照；旧版
                              legacy hermes 对拍已随方言迁移退役）
  ledger（memory 后端）     只增/幂等并集 / 按需读 / TTL 清扫
  state.SessionRegistry      record/get 原子性 / LRU 上限

运行：python deploy/test_local_units.py
"""
import asyncio
import copy
import importlib.util
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..", "overlay", "vllm", "vllm", "entrypoints",
                   "openai", "cache_edit")

PASS = FAIL = 0


def load(name):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(PKG, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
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
st = load("state")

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

# 正向容忍：额外键忽略（对象可携带元数据）；text_id 携带被忽略（契约 v2）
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
    ("非法值 'pending' → ValueError",
     [{"role": "user", "content": "x", "cache_control": "pending"}]),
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
check("全剥离：消息壳保留（空消息占位；合并消息 plain 存活非空）",
      sum(1 for m in out_all
          if m["content"] == "" and m["role"] == "user") == 1,
      [m for m in out_all if m["role"] == "user"])

# 渲染字节不变式：标记不改变【模板渲染】——中间装配层消息级尾随空白
# 差异（字符串路径 +\n vs 块路径 rstrip）由 chat template 的消息级 strip
# 归一（旧版同口径，materialize 注释"使 content 与渲染文本逐字一致"）
msgs_unmarked = copy.deepcopy(msgs_basic)
for m in msgs_unmarked:
    m.pop("cache_control", None)
    for b in (m.get("content") or []):
        if isinstance(b, dict):
            b.pop("cache_control", None)
out_un, segs_un = mat.materialize(msgs_unmarked)
strip_cmp = lambda ms: [(m["role"], (m["content"] or "").strip())
                        for m in ms]
check("渲染不变式：标记不改变模板渲染（消息级 strip 归一后逐字节一致）",
      strip_cmp(out_un) == strip_cmp(out_full),
      "标记前后渲染不一致")
check("无标记 → 零段", len(segs_un) == 0, len(segs_un))

# 块级剥离只影响该 part（deepcopy 防跨用例变异）
msgs_p = copy.deepcopy(msgs_basic)
out_p, _ = mat.materialize(msgs_p, strip_positions={"4.0"})
t_p = "\x00".join(m["content"] for m in out_p)
check("块级剥离：NOTE 移除、同消息 plain 保留",
      "NOTE" not in t_p and "plain" in t_p, t_p[-200:])

# occurrence 消歧：同内容两次出现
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

# ---------------- materialize：qwen3_xml 方言（结构钉死） ----------------
print("== materialize（qwen3_xml 方言：tool 独立消息 + XML 工具调用）==")

xml_msgs = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "Q"},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function",
         "function": {"name": "query",
                      "arguments": '{"k": "v", "n": 4}'}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "B"},
    {"role": "user", "content": "总结"},
]
XML_TOOLS = [{"type": "function", "function": {
    "name": "query", "description": "查询",
    "parameters": {"type": "object",
                   "properties": {"k": {"type": "string"}}}}}]
out_x, segs_x = mat.materialize(xml_msgs, tools=XML_TOOLS)
sys_x = out_x[0]
check("system 组装：tools preamble 在前、文本在后",
      sys_x["content"].startswith("# Tools")
      and sys_x["content"].endswith("\n\nsys")
      and '{"type": "function"' in sys_x["content"]
      and '"查询"' in sys_x["content"], sys_x["content"][:60])
asst_x = next(m for m in out_x if m["role"] == "assistant")
check("assistant tool_calls → XML（参数字符串原样、非字符串 tojson）",
      asst_x["content"].startswith("<")
      and "<function=query>" in asst_x["content"]
      and "<parameter=k>\nv\n</parameter>" in asst_x["content"]
      and "<parameter=n>\n4\n</parameter>" in asst_x["content"],
      asst_x["content"])
tool_x = [m for m in out_x if m["role"] == "tool"]
check("tool 消息独立 role:tool + tool_call_id 透传",
      len(tool_x) == 1 and tool_x[0]["tool_call_id"] == "c1",
      [m.get("role") for m in out_x])
no_sys, _ = mat.materialize(xml_msgs[1:], tools=XML_TOOLS)
check("无 system 文本：preamble 独立成块",
      no_sys[0]["role"] == "system" and no_sys[0]["content"].startswith(
          "# Tools") and no_sys[0]["content"].endswith("</IMPORTANT>"),
      no_sys[0]["content"][:40])
sp_x, _ = mat.materialize([
    {"role": "user", "content": "Q"},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function",
         "function": {"name": "query", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "  R  ",
     "cache_control": MARK}],
    strip_positions={"2"})
ts_x = [m for m in sp_x if m["role"] == "tool"]
check("tool 内容 strip（段可定位）+ 剥离保壳",
      ts_x and ts_x[0]["content"] == ""
      and any(isinstance(m.get("content"), str) and "R" not in m["content"]
              for m in sp_x if m["role"] == "tool"), "")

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
for i, t in enumerate([(i,) for i in range(5)]):
    reg2.record(f"s{i}", [i], set())
check("LRU 上限", len(reg2._s) == 3, sorted(reg2._s))
st._MAX_SESSIONS = old_cap
c, d = reg.get("missing")
check("未知会话 → (None, 空集)", c is None and d == set(), (c, d))

print(f"\nRESULT: {PASS} PASS / {FAIL} FAIL", flush=True)
sys.exit(1 if FAIL else 0)
