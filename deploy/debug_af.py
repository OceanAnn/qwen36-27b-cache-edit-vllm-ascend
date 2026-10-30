# -*- coding: utf-8 -*-
"""复现 + 深挖：先答后删的下一轮压缩链命中失败（S3 cached=0）。
⚠ 每次运行注入随机 nonce（内容寻址去污染——相同文本=相同块哈希，
  会互相命中）；打印完整回执（blocks_injected 等）定位注入深度。"""
import json
import random
import string
import urllib.error
import urllib.request

BASE = "http://localhost:8915/v1/chat/completions"
MODEL = "qwen36-27b"

NONCE = "".join(random.choices(string.ascii_lowercase, k=12))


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


BIG = "".join(
    f"terminal row {i:03d}: online status ok, load {'x' * 40}, "
    f"latency fine, uptime {'y' * 30}, session stable {NONCE}\n"
    for i in range(120))
NOTE = ("NOTE: the dataset refreshes daily at 02:00; retention 90 days; "
        f"ref {NONCE}. "
        + "policy detail line with retention escalation vendor window "
        "quarterly review checklist item. " * 60)
EXTRA = ("analysis context follows below for the operations team; "
         f"series {NONCE}. "
         + "historical baseline metric and configuration record entry with "
         "indexed fields and per-site aggregates. " * 145)

msgs = [
    {"role": "system", "content": f"You are a terse test assistant. {NONCE}"},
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
sid = "dbg-af-" + NONCE

st, r1 = chat({"model": MODEL, "cache_edit_id": sid, "messages": msgs,
               "max_tokens": 16, "temperature": 0})
u1 = r1["usage"]
print("S1 pt=%s cached=%s labels=%s" % (
    u1["prompt_tokens"], u1["cached_tokens"],
    r1.get("cache_labels_registered")))

msgs2 = msgs + [{"role": "user", "content": "summarize the status"}]
st, r2 = chat({"model": MODEL, "cache_edit_id": sid, "messages": msgs2,
               "cache_edits": [{"type": "delete",
                                "cache_reference": "call_001"},
                               {"type": "delete",
                                "cache_reference": "note_01"}],
               "max_tokens": 16, "temperature": 0})
u2 = r2["usage"]
print("S2 status=%s pt=%s cached=%s del=%s" % (
    st, u2["prompt_tokens"], u2["cached_tokens"],
    (u2.get("prompt_tokens_details") or {}).get("cache_deleted_input_tokens")))
print("S2 receipt:", json.dumps(u2.get("deleted"), ensure_ascii=False))
print("S2 errors:", json.dumps(u2.get("edit_errors"), ensure_ascii=False))
ans2 = r2["choices"][0]["message"]["content"]

msgs3 = msgs2 + [{"role": "assistant", "content": ans2},
                 {"role": "user", "content": "what else"}]
st, r3 = chat({"model": MODEL, "cache_edit_id": sid, "messages": msgs3,
               "max_tokens": 16, "temperature": 0})
u3 = r3["usage"]
print("S3 status=%s pt=%s cached=%s recomputed=%s" % (
    st, u3["prompt_tokens"], u3["cached_tokens"], u3["recomputed_tokens"]))

# S3b：原样重发 S3（排除"S3 是首个后续请求"的边界因素）
st, r3b = chat({"model": MODEL, "cache_edit_id": sid, "messages": msgs3,
                "max_tokens": 16, "temperature": 0})
print("S3b pt=%s cached=%s" % (
    r3b["usage"]["prompt_tokens"], r3b["usage"]["cached_tokens"]))

# S4：继续追加一轮（压缩链持续命中验证）
ans3 = r3["choices"][0]["message"]["content"]
msgs4 = msgs3 + [{"role": "assistant", "content": ans3},
                 {"role": "user", "content": "and then"}]
st, r4 = chat({"model": MODEL, "cache_edit_id": sid, "messages": msgs4,
               "max_tokens": 16, "temperature": 0})
print("S4 pt=%s cached=%s" % (
    r4["usage"]["prompt_tokens"], r4["usage"]["cached_tokens"]))
print("NONCE=%s" % NONCE)
