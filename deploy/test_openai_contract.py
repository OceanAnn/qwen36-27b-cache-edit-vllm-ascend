# -*- coding: utf-8 -*-
"""OpenAI 最小改动契约冒烟（cache-edit-openai-native）。

⚠ 数据规模：块=1536 token（混合 Mamba align 模式）——链须 ≥2 完整块
  才有手术对象（不足一块时引擎无可操作缓存，test_serve_mode 同口径）。
  本冒烟总 prompt ~7.3K token（4.8 块），删除量 ~4.2K token。

验证 docs/cache-delete-api.md 契约在侵入式栈上的端到端行为：
  S0  纯 OpenAI 请求（无扩展字段）→ 原生路径不受影响
  S1  OpenAI 形态自动注册（tool_call_id + 块级 text_id）
  S2  先答后删：删除随问内联，本轮回答仍基于全量上下文（含被删内容），
      回执在 usage.prompt_tokens_details.cache_deleted_input_tokens
  S3  下一轮生效：prompt 压缩、前缀命中压缩链、回执为 0
  S4  404：未注册 ref 快速失败（生成前，无 choices）
  S5  409：重复删除
  S6  消息级 text_id 简写：注册 → 删除 → 下一轮压缩
  S7  流式：先答后删，usage 尾帧携带嵌套回执
  S8  幂等：删除后继续重发原 messages 不复活

运行（容器内）: python /workspace/invasive-cache-edit/deploy/test_openai_contract.py
"""
import json
import random
import string
import sys
import urllib.error
import urllib.request

BASE = "http://localhost:8915/v1/chat/completions"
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


def chat(body, timeout=300):
    req = urllib.request.Request(
        BASE, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except Exception:
            return e.code, {}


def chat_stream(body, timeout=300):
    """SSE → (拼接文本, usage 尾帧)。"""
    req = urllib.request.Request(
        BASE, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    text, usage = "", None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                d = (ch.get("delta") or {}).get("content")
                if d:
                    text += d
    return text, usage


# ---- 数据规模对齐块=1536：总链 ~7.3K token，删除量 ~4.2K token ----
BIG = "".join(
    f"terminal row {i:03d}: online status ok, load {'x' * 40}, "
    f"latency fine, uptime {'y' * 30}, session stable\n"
    for i in range(120))                                   # ~3.4K tok
NOTE = ("NOTE: the dataset refreshes daily at 02:00; VIP terminals are "
        "counted by role membership and the retention window is 90 days. "
        + "policy detail line with retention escalation vendor window and "
        "quarterly review checklist item. " * 60)            # ~0.8K tok
EXTRA = ("analysis context follows below for the operations team. "
         + "historical baseline metric and configuration record entry with "
         "indexed fields and per-site aggregates. " * 145)   # ~3K tok

msgs = [
    {"role": "system", "content": "You are a terse test assistant."},
    {"role": "user", "content": "query terminals"},
    {"role": "assistant", "content": "running query", "tool_calls": [
        {"id": "call_001", "type": "function",
         "function": {"name": "query",
                      "arguments": json.dumps({"k": "vip"})}}]},
    {"role": "tool", "tool_call_id": "call_001", "content": BIG},
    {"role": "user", "content": [
        {"type": "text", "text_id": "note_01", "text": NOTE},
        {"type": "text", "text": EXTRA}]},
]

print("== S0 纯 OpenAI 请求（无扩展字段，原生路径）==")
st, r = chat({"model": MODEL,
              "messages": [{"role": "user", "content": "say hi"}],
              "max_tokens": 8, "temperature": 0})
check("S0 200 + choices", st == 200 and r.get("choices"),
      f"status={st} body={str(r)[:200]}")

print("== S1 OpenAI 形态自动注册（tool_call_id + 块级 text_id）==")
sid = "smoke-oai-01-" + NONCE
st, r1 = chat({"model": MODEL, "cache_edit_id": sid, "messages": msgs,
               "max_tokens": 16, "temperature": 0})
u1 = (r1.get("usage") or {})
ptd1 = (u1.get("prompt_tokens_details") or {})
reg1 = r1.get("cache_labels_registered") or []
check("S1 200", st == 200, f"status={st} {str(r1)[:200]}")
check("S1 嵌套回执字段存在且为 0",
      ptd1.get("cache_deleted_input_tokens") == 0, str(u1)[:300])
check("S1 注册 call_001 + note_01",
      "call_001" in reg1 and "note_01" in reg1, str(reg1))
pt_s1 = u1.get("prompt_tokens") or 0
check("S1 prompt ≥ 3 块（>4608）", pt_s1 > 4608, f"pt={pt_s1}")

print("== S2 先答后删（随问内联，本轮不生效）==")
msgs2 = msgs + [{"role": "user", "content": "summarize the status"}]
st, r2 = chat({"model": MODEL, "cache_edit_id": sid, "messages": msgs2,
               "cache_edits": [
                   {"type": "delete", "cache_reference": "call_001"},
                   {"type": "delete", "cache_reference": "note_01"}],
               "max_tokens": 16, "temperature": 0})
u2 = (r2.get("usage") or {})
ptd2 = (u2.get("prompt_tokens_details") or {})
d2 = ptd2.get("cache_deleted_input_tokens")
check("S2 200 + 有回答（先答）", st == 200
      and (r2.get("choices") or [{}])[0].get("message", {}).get("content"),
      f"status={st} {str(r2)[:200]}")
check("S2 删除回执 > 0（嵌套字段）", (d2 or 0) > 0, str(u2)[:300])
check("S2 兼容顶层字段 == 嵌套字段",
      u2.get("cache_deleted_input_tokens") == d2, str(u2)[:300])
check("S2 本轮 prompt 仍含被删内容（先答后删）",
      (u2.get("prompt_tokens") or 0) > pt_s1,
      f"s1={pt_s1} s2={u2.get('prompt_tokens')}")
check("S2 本轮前缀高命中（≥ 前链 - 1 块边界）",
      (u2.get("cached_tokens") or 0) >= pt_s1 - 1600,
      f"cached={u2.get('cached_tokens')} vs s1={pt_s1}")
check("S2 无 edit_errors", not u2.get("edit_errors"),
      str(u2.get("edit_errors"))[:300])
ans2 = (r2.get("choices") or [{}])[0].get("message", {}).get("content") or ""
del_tok = d2 or 0

print("== S3 下一轮生效（压缩 + 一次性重算 + 恢复命中）==")
msgs3 = msgs2 + [{"role": "assistant", "content": ans2},
                 {"role": "user", "content": "what else"}]
st, r3 = chat({"model": MODEL, "cache_edit_id": sid, "messages": msgs3,
               "max_tokens": 16, "temperature": 0})
u3 = (r3.get("usage") or {})
ptd3 = (u3.get("prompt_tokens_details") or {})
check("S3 200", st == 200, f"status={st}")
check("S3 prompt 压缩（较 S2 下降 ≥ 删除量的 2/3）",
      (u3.get("prompt_tokens") or 0)
      < (u2.get("prompt_tokens") or 0) - del_tok * 2 // 3,
      f"s2={u2.get('prompt_tokens')} s3={u3.get('prompt_tokens')} del={del_tok}")
# 摊销边界：删除后重新分块的尾部行无源可拷（部分块不入哈希表），由本
# 轮正常 prefill 一次性重算（等价老流程 delete-turn 的 repair 语义）；
# 本轮允许 cached 低，由 S3b 验证重算后恢复命中。
check("S3 嵌套回执为 0", ptd3.get("cache_deleted_input_tokens") == 0,
      str(u3)[:300])
check("S3 已删段不再注册",
      "call_001" not in (r3.get("cache_labels_registered") or [])
      and "note_01" not in (r3.get("cache_labels_registered") or []),
      str(r3.get("cache_labels_registered")))

print("== S3b 重发恢复命中（重算后的稳定态）==")
st, r3b = chat({"model": MODEL, "cache_edit_id": sid, "messages": msgs3,
                "max_tokens": 16, "temperature": 0})
u3b = (r3b.get("usage") or {})
check("S3b 恢复前缀命中（cached > 0）",
      (u3b.get("cached_tokens") or 0) > 0,
      f"pt={u3b.get('prompt_tokens')} cached={u3b.get('cached_tokens')}")

print("== S4 404 未注册 ref（生成前快速失败）==")
st, r4 = chat({"model": MODEL, "cache_edit_id": sid,
               "messages": msgs3 + [{"role": "user", "content": "x"}],
               "cache_edits": [{"type": "delete",
                                "cache_reference": "no_such_ref"}],
               "max_tokens": 16})
check("S4 404 且无 choices", st == 404 and not r4.get("choices"),
      f"status={st} {str(r4)[:200]}")

print("== S5 409 重复删除 ==")
st, r5 = chat({"model": MODEL, "cache_edit_id": sid,
               "messages": msgs3 + [{"role": "user", "content": "x"}],
               "cache_edits": [{"type": "delete",
                                "cache_reference": "call_001"}],
               "max_tokens": 16})
check("S5 409", st == 409, f"status={st} {str(r5)[:200]}")

print("== S6 消息级 text_id 简写 ==")
sid6 = "smoke-oai-06-" + NONCE
memo = ("MEMO: customer A requires escalation for all outages above "
        "severity two; the on-call rota covers weekends only; vendor "
        "maintenance windows are announced two weeks ahead. "
        + "escalation chain contact and approval requirement detail line "
        "with duty manager and shift handover notes. " * 95)
m6 = [
    {"role": "system", "content": "You are a terse test assistant."},
    {"role": "user", "content": memo, "text_id": "memo_01"},
    {"role": "user", "content": EXTRA},
]
st, r6a = chat({"model": MODEL, "cache_edit_id": sid6, "messages": m6,
                "max_tokens": 16, "temperature": 0})
check("S6a 注册 memo_01（消息级简写）",
      st == 200 and "memo_01" in (r6a.get("cache_labels_registered") or []),
      str(r6a.get("cache_labels_registered")))
m6b = m6 + [{"role": "user", "content": "confirm you kept it"}]
st, r6b = chat({"model": MODEL, "cache_edit_id": sid6, "messages": m6b,
                "cache_edits": [{"type": "delete",
                                 "cache_reference": "memo_01"}],
                "max_tokens": 16, "temperature": 0})
u6b = (r6b.get("usage") or {})
ptd6b = (u6b.get("prompt_tokens_details") or {})
check("S6b 删除回执 > 0",
      (ptd6b.get("cache_deleted_input_tokens") or 0) > 0, str(u6b)[:300])
check("S6b 无 edit_errors", not u6b.get("edit_errors"),
      str(u6b.get("edit_errors"))[:300])
ans6 = (r6b.get("choices") or [{}])[0].get("message", {}).get("content") or ""
st, r6c = chat({"model": MODEL, "cache_edit_id": sid6,
                "messages": m6b + [{"role": "assistant", "content": ans6},
                                   {"role": "user", "content": "again"}],
                "max_tokens": 16, "temperature": 0})
u6c = (r6c.get("usage") or {})
check("S6c 下一轮压缩（prompt 下降 ≥ 1000）",
      (u6c.get("prompt_tokens") or 0)
      < (u6b.get("prompt_tokens") or 0) - 1000,
      f"s6b={u6b.get('prompt_tokens')} s6c={u6c.get('prompt_tokens')}")

print("== S7 流式（先答后删，尾帧嵌套回执）==")
sid7 = "smoke-oai-07-" + NONCE
st7, r7a = chat({"model": MODEL, "cache_edit_id": sid7, "messages": msgs,
                 "max_tokens": 16, "temperature": 0})
m7b = msgs + [{"role": "user", "content": "summarize now"}]
text7, usage7 = chat_stream({
    "model": MODEL, "cache_edit_id": sid7, "messages": m7b, "stream": True,
    "cache_edits": [{"type": "delete", "cache_reference": "call_001"}],
    "max_tokens": 16, "temperature": 0})
ptd7 = ((usage7 or {}).get("prompt_tokens_details") or {})
check("S7 流式有内容", bool(text7), f"text={text7!r}")
check("S7 尾帧嵌套回执 > 0",
      (ptd7.get("cache_deleted_input_tokens") or 0) > 0, str(usage7)[:300])
check("S7 尾帧无 edit_errors", not (usage7 or {}).get("edit_errors"),
      str((usage7 or {}).get("edit_errors"))[:300])

print("== S8 幂等（删除后原样重发不复活）==")
st, r8 = chat({"model": MODEL, "cache_edit_id": sid,
               "messages": msgs3 + [{"role": "user", "content": "again"}],
               "max_tokens": 16, "temperature": 0})
u8 = (r8.get("usage") or {})
check("S8 prompt 稳定（较 S3 变化 ≤ 8）",
      abs((u8.get("prompt_tokens") or 0) - (u3.get("prompt_tokens") or 0)) <= 8,
      f"s3={u3.get('prompt_tokens')} s8={u8.get('prompt_tokens')}")
check("S8 回执为 0",
      ((u8.get("prompt_tokens_details") or {})
       .get("cache_deleted_input_tokens") == 0), str(u8)[:300])

print(f"\nRESULT: {_PASSED} PASS / {_FAILED} FAIL")
sys.exit(1 if _FAILED else 0)
