# -*- coding: utf-8 -*-
"""S3 首轮命中聚焦压测（诊断 run1 偶发 cached=0）。

同一模式循环 N 次（每轮独立 sid）：seed → fresh 删除 → 重发（carried）。
断言每轮删除后首轮 cached > 0（AMORTIZE 语义）。若仅首轮异常而后续
全过，则定位为引擎启动后的首轮瞬态而非逻辑回归。
用法（容器内）：python /workspace/invasive-cache-edit/deploy/test_s3_stress.py [N]
"""
import json
import random
import string
import sys
import urllib.request

BASE = "http://localhost:8915"
MODEL = "qwen36-27b"
MARK = {"type": "delete"}


def chat(body):
    req = urllib.request.Request(
        BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def rnd(n=12):
    return "".join(random.choices(string.ascii_lowercase + string.digits, k=n))


def one_round(i):
    sid = f"s3stress-{i}-{rnd()}"
    base_txt = ("alpha beta gamma delta epsilon zeta eta theta iota kappa "
                "lambda mu nu " * 300)         # ~8k tokens 种子（>5 块）
    tool_long = "T" + "ool result payload " * 900   # 长 tool 结果（>2 块）
    msgs = [
        {"role": "user", "content": base_txt},
        {"role": "assistant", "content": "",
         "tool_calls": [{"id": "call_001", "type": "function",
                         "function": {"name": "get_status",
                                      "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_001",
         "content": tool_long, "cache_control": MARK},
        {"role": "user", "content": "summarize the status"},
    ]
    # seed 轮（无标记，建立链）
    seed = [dict(m) for m in msgs]
    for m in seed:
        m.pop("cache_control", None)
    r1 = chat({"model": MODEL, "session_id": sid, "messages": seed,
               "max_tokens": 8, "temperature": 0})
    u1 = r1.get("usage") or {}
    pt1 = u1.get("prompt_tokens") or 0
    cached1 = (u1.get("cached_tokens") or 0)

    # 删除轮（tool 消息标记生效，fresh 手术）
    r2 = chat({"model": MODEL, "session_id": sid, "messages": msgs,
               "max_tokens": 8, "temperature": 0})
    u2 = r2.get("usage") or {}
    d2 = (u2.get("prompt_tokens_details") or {}) \
        .get("cache_deleted_input_tokens") or 0
    err2 = u2.get("edit_errors") or []

    # 重发轮（carried → 剥离渲染；AMORTIZE 首轮命中）
    r3 = chat({"model": MODEL, "session_id": sid, "messages": msgs,
               "max_tokens": 8, "temperature": 0})
    u3 = r3.get("usage") or {}
    pt3 = u3.get("prompt_tokens") or 0
    cached3 = u3.get("cached_tokens") or 0
    ok = (d2 > 0 and not err2 and cached3 > 0 and pt3 < pt1)
    print(f"[{'OK ' if ok else 'BAD'}] round{i} sid={sid[:14]} "
          f"seed={pt1}/{cached1}c del={d2} err={len(err2)} "
          f"resend={pt3}/{cached3}c", flush=True)
    return ok, {"round": i, "seed_pt": pt1, "seed_cached": cached1,
                "deleted": d2, "edit_errors": err2, "resend_pt": pt3,
                "resend_cached": cached3}


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    bad = []
    for i in range(n):
        ok, info = one_round(i)
        if not ok:
            bad.append(info)
    print(f"\nRESULT: {n - len(bad)}/{n} rounds OK, {len(bad)} BAD")
    for b in bad:
        print("  BAD detail:", json.dumps(b, ensure_ascii=False)[:400])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
