# -*- coding: utf-8 -*-
"""multi-instance 双实例冒烟（四轮推演复刻 + 多实例负向）。

环境（deploy/run_dual_instance.sh 已起）：
    实例 A = http://localhost:8915（卡 0-1）   实例 B = http://localhost:8916（卡 2-3）
    共享账本 = http://localhost:8930（http 后端）

场景（用户四轮推演的忠实复刻）：
  M1  T1→A 注册（无标记）；T2→A 删除 B 段（fresh，先答后删）；
      T3→B 漂移冷实例：删除 A 段（fresh）+ B 段 carried-missing →
      物化剥离 B、冷 prefill、术后手术 A、写透账本——全程无 404/409、零复活；
      T4→A 回主场：追平手术（旧链剔除别处执行的 A 段）→ prefill 命中压缩
      前缀、仅算新增后缀；T5→A 稳定命中（carried_local）。
  M2  删除轮直接漂冷实例（零注册历史）：fresh 正常执行，无 404。
  M3  删除后漂冷实例零复活（prompt 压缩断言）。
  M4  历史改写 → 追平守卫放弃 → 全量 prefill 但正确（200 + 剥离照常）。
  M5  账本停机降级：候选当 fresh（渲染一轮 + 重删，回执可见）→ 自愈。

运行（容器内）:
  python /workspace/invasive-cache-edit/deploy/test_multi_instance.py
"""
import json
import random
import string
import subprocess
import sys
import time
import urllib.error
import urllib.request

A = "http://localhost:8915"
B = "http://localhost:8916"
MODEL = "qwen36-27b"
NONCE = "".join(random.choices(string.ascii_lowercase, k=10))

_PASSED = 0
_FAILED = 0


def check(name, ok, detail=""):
    global _PASSED, _FAILED
    if ok:
        _PASSED += 1
        print(f"  PASS  {name}")
    else:
        _FAILED += 1
        print(f"  FAIL  {name}  {detail}")


def chat(base, body, timeout=300):
    body = dict(body)
    # 生产口径：thinking 关闭（与回放/契约冒烟同约定——开着 thinking
    # 时生成提示带 <think> 前缀，历史 assistant 轮无法前缀对齐）
    body.setdefault("chat_template_kwargs", {"enable_thinking": False})
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except Exception:
            return e.code, {}


def ops(method, path, body=None):
    req = urllib.request.Request(
        A + path, method=method,
        data=json.dumps(body).encode() if body else None,
        headers={"Content-Type": "application/json"})
    for base in (A, B):
        req = urllib.request.Request(
            base + path, method=method,
            data=json.dumps(body).encode() if body else None,
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=60).read()
        except Exception:
            pass


def reset_engines():
    """双实例清引擎 prefix cache + 本实例注册表（账本不动）。"""
    for base in (A, B):
        req = urllib.request.Request(base + "/v1/cache/reset",
                                     method="POST", data=b"{}",
                                     headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=60).read()
        except Exception as e:
            print(f"  (reset {base}: {e})")


# ---- 数据（块 ≥1536 token 须 ≥2 完整块：链 ~9K token）----
A_STR = ("site manifest baseline record with indexed fields and "
          "per-site aggregates for the operations team. " * 130)   # ~2.2K tok
B_STR = "".join(
    f"terminal row {i:03d}: online status ok, load {'x' * 40}, "
    f"latency fine, uptime {'y' * 30}, session stable\n"
    for i in range(120))                                            # ~3.4K tok
C_STR = ("analysis context follows below for the operations team. "
         + "historical baseline metric and configuration record entry with "
         "indexed fields and per-site aggregates. " * 240)          # ~5K tok
# 数据规模注记：删除段须使追平紧凑块的源行落在旧链完整块深度内——
# A_STR 位于链头（token ~19），紧凑块 0 源行最深 ≈ 19+A_STR+C_STR[:...]
# 旧链（T2compact）需 ≥3 完整块（>4608 tok）行级注入才可覆盖（AMORTIZE）。

# 消息下标：0 sys / 1 user=A_STR（消息级标记→"1"）/ 2 user query /
# 3 assistant tool_calls / 4 tool=B_STR（标记→"4"）/ 5 user=C_STR
base_msgs = [
    {"role": "system", "content": "You are a terse test assistant."},
    {"role": "user", "content": A_STR},
    {"role": "user", "content": "query terminals"},
    {"role": "assistant", "content": "running query", "tool_calls": [
        {"id": "call_001", "type": "function",
         "function": {"name": "query", "arguments": json.dumps({"k": "vip"})}}]},
    {"role": "tool", "tool_call_id": "call_001", "content": B_STR},
    {"role": "user", "content": C_STR},
]


def marked(msgs, positions):
    """给指定结构位置的块加 cache_control 标记（消息级/块级）。"""
    out = json.loads(json.dumps(msgs))
    for p in positions:
        if "." in p:
            mi, pi = p.split(".")
            out[int(mi)]["content"][int(pi)]["cache_control"] = "delete"
        else:
            out[int(p)]["cache_control"] = "delete"
    return out


def u_of(r):
    return (r.get("usage") or {})


def ptok(r):
    return (u_of(r).get("prompt_tokens") or 0)


def cached(r):
    return (u_of(r).get("cached_tokens") or 0)


def deltok(r):
    return ((u_of(r).get("prompt_tokens_details") or {})
            .get("cache_deleted_input_tokens") or 0)


def answer(r):
    return ((r.get("choices") or [{}])[0].get("message") or {}).get("content") or ""


print("== M1 四轮推演（主场删除 → 漂移执行 → 回主场追平 → 稳定命中）==")
reset_engines()
sid = f"mi-m1-{NONCE}"

# T1 → A：注册轮（无标记）
st, t1 = chat(A, {"model": MODEL, "cache_edit_id": sid,
                  "messages": base_msgs, "max_tokens": 16, "temperature": 0})
check("T1→A 注册轮 200", st == 200, f"status={st}")
pt1 = ptok(t1)

# T2 → A：删除 B 段（fresh，先答后删）
m2 = marked(base_msgs, ["4"]) + [{"role": "user", "content": "summarize"}]
st, t2 = chat(A, {"model": MODEL, "cache_edit_id": sid,
                  "messages": m2, "max_tokens": 16, "temperature": 0})
check("T2→A 删除 B：200", st == 200, f"status={st}")
check("T2→A 先答后删（回执 > 0）", deltok(t2) > 0, str(u_of(t2))[:200])
check("T2→A 本轮含被删内容（先答）", ptok(t2) > pt1, f"{pt1} -> {ptok(t2)}")
ans2 = answer(t2)
pt2 = ptok(t2)

# T3 → B（漂移冷实例）：A 段 fresh + B 段 carried-missing（历史 append-only）
m3 = marked(base_msgs, ["1", "4"]) + [
    {"role": "user", "content": "summarize"},
    {"role": "assistant", "content": ans2},
    {"role": "user", "content": "what else"}]
st, t3 = chat(B, {"model": MODEL, "cache_edit_id": sid,
                  "messages": m3, "max_tokens": 16, "temperature": 0})
mk3 = (t3.get("cache_marks") or {})
check("T3→B 漂移删除轮 200（无 404/409）", st == 200,
      f"status={st} {str(t3)[:200]}")
check("T3→B fresh = ['1']（A 段新指令）", mk3.get("fresh") == ["1"], str(mk3))
check("T3→B B 段零复活（carried-missing，物化剥离）",
      ptok(t3) < pt2 - deltok(t2) // 2,
      f"pt3={ptok(t3)} pt2={pt2} (B 段应被剥离)")
check("T3→B 回执仅计 fresh（A 段）", deltok(t3) > 0, str(u_of(t3))[:200])
ans3 = answer(t3)
pt3 = ptok(t3)

# T4 → A（回主场追平）：旧链缺 A 段删除 → 追平剔除 → prefill 命中压缩前缀
m4 = marked(base_msgs, ["1", "4"]) + [
    {"role": "user", "content": "summarize"},
    {"role": "assistant", "content": ans2},
    {"role": "user", "content": "what else"},
    {"role": "assistant", "content": ans3},
    {"role": "user", "content": "final question"}]
st, t4 = chat(A, {"model": MODEL, "cache_edit_id": sid,
                  "messages": m4, "max_tokens": 16, "temperature": 0})
mk4 = (t4.get("cache_marks") or {})
check("T4→A 回主场 200", st == 200, f"status={st}")
check("T4→A 追平生效（catchup 注入命中：cached ≥ 1 完整块；无追平时"
      "链头分叉 → cached≈0）",
      cached(t4) >= 1536,
      f"pt={ptok(t4)} cached={cached(t4)}（注入深度受旧链完整块数限制，"
      "AMORTIZE：尾部源行落在旧链部分块区域的部分下轮重算）")
check("T4→A 分类：'4' 本地自证 carried，'1' 账本追平 caught_up",
      mk4.get("carried_local") == ["4"] and mk4.get("caught_up") == ["1"]
      and mk4.get("fresh") == [], str(mk4))
check("T4→A 零复活（prompt 较 T3 再降——A 段已剥）",
      ptok(t4) < pt3 - 1500, f"pt4={ptok(t4)} pt3={pt3}")

# T5 → A：稳定命中（追平吸收后两段均 carried_local）
st, t5 = chat(A, {"model": MODEL, "cache_edit_id": sid,
                  "messages": m4, "max_tokens": 16, "temperature": 0})
mk5 = (t5.get("cache_marks") or {})
check("T5→A 稳定命中（cached 高）",
      cached(t5) >= ptok(t5) - 1900,
      f"pt={ptok(t5)} cached={cached(t5)}")
check("T5→A 两段均转 carried_local（追平吸收）",
      mk5.get("carried_local") == ["1", "4"] and mk5.get("fresh") == [],
      str(mk5))

print("== M2 删除轮直接漂冷实例（零注册历史）==")
reset_engines()
sid2 = f"mi-m2-{NONCE}"
m_a = marked(base_msgs, ["4"]) + [{"role": "user", "content": "go"}]
st, r = chat(B, {"model": MODEL, "cache_edit_id": sid2,
                 "messages": m_a, "max_tokens": 16, "temperature": 0})
check("M2 冷实例删除轮 200（无 404）", st == 200, f"status={st}")
check("M2 fresh 正常执行（回执 > 0）", deltok(r) > 0, str(u_of(r))[:200])
ans_m2 = answer(r)

print("== M3 删除后漂移零复活（账本驱动剥离）==")
m_b = marked(base_msgs, ["4"]) + [
    {"role": "user", "content": "go"},
    {"role": "assistant", "content": ans_m2},
    {"role": "user", "content": "next"}]
st, r3 = chat(A, {"model": MODEL, "cache_edit_id": sid2,
                  "messages": m_b, "max_tokens": 16, "temperature": 0})
mk = (r3.get("cache_marks") or {})
check("M3 冷主场（A 无本地记录）200", st == 200, f"status={st}")
check("M3 carried-missing 剥离零复活",
      mk.get("fresh") == [] and ptok(r3) < ptok(r) - 1500,
      f"pt={ptok(r3)} prev={ptok(r)} marks={mk}")

print("== M4 历史改写 → 追平守卫放弃 → 全量正确 ==")
reset_engines()
sid4 = f"mi-m4-{NONCE}"
st, r4a = chat(A, {"model": MODEL, "cache_edit_id": sid4,
                   "messages": base_msgs, "max_tokens": 16, "temperature": 0})
m4b = marked(base_msgs, ["4"]) + [{"role": "user", "content": "summarize"}]
st, r4b = chat(A, {"model": MODEL, "cache_edit_id": sid4,
                   "messages": m4b, "max_tokens": 16, "temperature": 0})
check("M4a 主场删除 200", st == 200 and deltok(r4b) > 0, f"status={st}")
ans4 = answer(r4b)
# 改写历史（A_STR 首句替换——破坏 append-only，追平守卫应放弃）
tampered = json.loads(json.dumps(m4b))
tampered[1]["content"] = tampered[1]["content"].replace(
    "site manifest", "TAMPERED site manifest", 1)
tampered += [{"role": "assistant", "content": ans4},
             {"role": "user", "content": "again"}]
st, r4c = chat(A, {"model": MODEL, "cache_edit_id": sid4,
                   "messages": tampered, "max_tokens": 16, "temperature": 0})
check("M4b 改写后 200（守卫放弃追平，退全量）", st == 200, f"status={st}")
check("M4b 剥离照常（B 段仍不复活，carried）",
      (r4c.get("cache_marks") or {}).get("carried_local") == ["4"],
      str(r4c.get("cache_marks")))

print("== M5 账本停机降级（候选当 fresh → 渲染一轮 + 重删 → 自愈）==")
sid5 = f"mi-m5-{NONCE}"
reset_engines()
st, r5a = chat(A, {"model": MODEL, "cache_edit_id": sid5,
                   "messages": base_msgs, "max_tokens": 16, "temperature": 0})
m5 = marked(base_msgs, ["4"]) + [{"role": "user", "content": "summarize"}]
st, r5b = chat(A, {"model": MODEL, "cache_edit_id": sid5,
                   "messages": m5, "max_tokens": 16, "temperature": 0})
check("M5a 停机前删除 200", st == 200 and deltok(r5b) > 0, f"status={st}")
ans5 = answer(r5b)
m5c = marked(base_msgs, ["4"]) + [
    {"role": "user", "content": "summarize"},
    {"role": "assistant", "content": ans5},
    {"role": "user", "content": "next"}]
subprocess.run(["pkill", "-9", "-f", "ledger_server"], check=False)
time.sleep(1)
st, r5c = chat(B, {"model": MODEL, "cache_edit_id": sid5,
                   "messages": m5c, "max_tokens": 16, "temperature": 0})
mk5 = (r5c.get("cache_marks") or {})
check("M5b 停机中 200（不硬失败）", st == 200, f"status={st}")
check("M5b 降级：候选当 fresh（B 段标记重渲染 + 重删，回执可见）",
      mk5.get("fresh") == ["4"] and deltok(r5c) > 0,
      f"marks={mk5} del={deltok(r5c)}")
# 恢复账本（内存后端重启清零——自愈路径：标记重执行后重建）
subprocess.Popen(
    ["python", "/workspace/invasive-cache-edit/deploy/ledger_server.py",
     "--port", "8930"],
    stdout=open("/tmp/ledger_server.log", "a"),
    stderr=subprocess.STDOUT, start_new_session=True)
time.sleep(3)
st, r5d = chat(A, {"model": MODEL, "cache_edit_id": sid5,
                   "messages": m5c, "max_tokens": 16, "temperature": 0})
check("M5c 账本恢复后收敛（fresh 重记账 → carried）",
      st == 200 and (r5d.get("cache_marks") or {}).get("fresh") == [],
      f"status={st} marks={(r5d.get('cache_marks'))}")

print(f"\nRESULT: {_PASSED} PASS / {_FAILED} FAIL")
sys.exit(1 if _FAILED else 0)
