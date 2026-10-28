# -*- coding: utf-8 -*-
"""术后命中诊断探针（多块版）：fresh 删除 → inspect → 下一轮命中。

布局：system + user:BIG(标记, ~5K tok) + user:TAIL(未标记, ~4K tok)
→ 紧凑链 ≈ 4K token（2.6 块）：块 0/1 可行级注入，块 2 尾部不可注入。
P2（carried 剥离轮）应命中 ~2 块（cached≈3072）；若 cached=0 → 字节错位。
"""
import json
import random
import string
import urllib.request

BASE = "http://localhost:8915"
MODEL = "qwen36-27b"
NONCE = "".join(random.choices(string.ascii_lowercase, k=8))
sid = f"probe-hit2-{NONCE}"

BIG = " ".join(f"big row{i}:" + "x" * 50 for i in range(900))   # ~5K tok
TAIL = " ".join(f"tail row{i}:" + "y" * 50 for i in range(700))  # ~4K tok


def chat(body):
    rq = urllib.request.Request(
        BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(rq, timeout=600) as r:
        return json.loads(r.read())


def ops(path):
    with urllib.request.urlopen(BASE + path, timeout=60) as r:
        return json.loads(r.read())


msgs = [
    {"role": "system", "content": "You are a terse test assistant."},
    {"role": "user", "content": BIG, "cache_control": "delete"},
    {"role": "user", "content": TAIL},
    {"role": "user", "content": "query the data"},
]

print("== P1 fresh 删除轮 ==")
r1 = chat({"model": MODEL, "cache_edit_id": sid, "messages": msgs,
           "max_tokens": 8, "temperature": 0,
           "chat_template_kwargs": {"enable_thinking": False}})
u1 = r1["usage"]
print(f"pt={u1['prompt_tokens']} cached={u1['cached_tokens']}")
print("deleted:", json.dumps(u1.get("deleted"), ensure_ascii=False))
print("marks:", json.dumps(r1.get("cache_marks"), ensure_ascii=False))

insp = ops("/v1/cache/inspect")
s = insp["sessions"][sid]
print(f"inspect: chain_tokens={s['chain_tokens']} "
      f"deleted_local={s['deleted_local']} "
      f"engine_cached_blocks={s['engine_cached_blocks']}")

print("== P2 carried 轮（strip 渲染，验证命中紧凑链）==")
r2 = chat({"model": MODEL, "cache_edit_id": sid,
           "messages": msgs + [{"role": "user", "content": "next"}],
           "max_tokens": 8, "temperature": 0,
           "chat_template_kwargs": {"enable_thinking": False}})
u2 = r2["usage"]
print(f"pt={u2['prompt_tokens']} cached={u2['cached_tokens']} "
      f"re={u2['recomputed_tokens']}")
print("marks:", json.dumps(r2.get("cache_marks"), ensure_ascii=False))

print("== P3 再发一轮（稳定态）==")
r3 = chat({"model": MODEL, "cache_edit_id": sid,
           "messages": msgs + [{"role": "user", "content": "next"},
                               {"role": "user", "content": "more"}],
           "max_tokens": 8, "temperature": 0,
           "chat_template_kwargs": {"enable_thinking": False}})
u3 = r3["usage"]
print(f"pt={u3['prompt_tokens']} cached={u3['cached_tokens']} "
      f"re={u3['recomputed_tokens']}")
