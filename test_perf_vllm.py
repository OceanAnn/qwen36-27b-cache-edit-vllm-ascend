#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""vLLM AMORTIZE 性能压测：手术 vs 重算（需 vllm_service.py 在 8000 端口）。

公平 A/B：同一删除目标、两策略、各自完整重放同一会话：
  - AMORTIZE（window=0）：手术注入后缀块 → 下轮命中前缀+注入块
  - EXACT   （window=99）：接缝后全部块 mini-prefill 重算 → 下轮同样命中
  对比：删除耗时 / 下轮提问墙钟 / 命中与重算 token 数。
"""
import json
import time
import urllib.request

BASE = "http://localhost:8000"


def call(path, payload=None, timeout=900):
    url = BASE + path
    if payload is None:
        req = urllib.request.Request(url)
    else:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def filler(n, tag):
    return (f"{tag} | structured scan row with index and payload words | ") * n


Q = "根据全部数据，2026-Q3 全国总销售额约多少？简短回答。"
SEGS = {"toolu_a": filler(220, "A") + "seg A end, value=1111.",
        "toolu_b": filler(300, "B") + "seg B end, value=2222.",
        "toolu_c": filler(220, "C") + "seg C end, value=3333.",
        "toolu_d": filler(220, "D") + "seg D end, value=4444."}


def replay_session():
    """重放同一会话（4 段注入 + 预热提问），返回 None。"""
    call("/v1/session/reset", {"system": "你是数据分析助手。简短作答并引用数字。"})
    for ref, text in SEGS.items():
        r = call("/v1/chat", {
            "content": [
                {"type": "cache_reference", "cache_reference": ref,
                 "content": text},
                {"type": "text", "content": f"{ref} 已入库。简短确认。"}],
            "max_tokens": 24})
        print(f"  inject {ref}: prompt={r['prompt_tokens']} "
              f"cached={r['cached_tokens']}", flush=True)
    r0 = call("/v1/chat", {"content": Q, "max_tokens": 32})
    print(f"  warm Q: cached={r0['cached_tokens']}/{r0['prompt_tokens']}",
          flush=True)


def run_phase(tag, window):
    print(f"\n===== [{tag}] window_blocks={window} =====", flush=True)
    replay_session()
    t0 = time.time()
    rd = call("/v1/cache_edits",
              {"edits": [{"type": "delete", "cache_reference": "toolu_b"}],
               "window_blocks": window})
    t_del = (time.time() - t0) * 1000
    d = rd["deleted"][0]
    print(f"  delete toolu_b: {d['tokens']}tok surgery={d['surgery_ms']}ms "
          f"injected={d['blocks_injected']} skipped={d['blocks_skipped']} "
          f"wall={t_del:.0f}ms (incl. mini-prefill)", flush=True)
    t0 = time.time()
    r = call("/v1/chat", {"content": Q, "max_tokens": 32})
    t_q = time.time() - t0
    print(f"  next Q: wall={t_q:.2f}s cached={r['cached_tokens']}"
          f"/{r['prompt_tokens']} recomputed={r['recomputed_tokens']} "
          f"gen={r['timing']['gen_s']}s", flush=True)
    print(f"  reply: {r['reply'][:60]!r}", flush=True)
    return {"t_del_ms": t_del, "t_q_s": t_q,
            "cached": r["cached_tokens"], "recomputed": r["recomputed_tokens"]}


A = run_phase("AMORTIZE", 0)
E = run_phase("EXACT", 99)

print("\n" + "=" * 66)
print("PERF 对照（同一删除 toolu_b，同一下轮提问）：")
print(f"  删除耗时      : AMORTIZE {A['t_del_ms']:.0f}ms"
      f"   vs EXACT {E['t_del_ms']:.0f}ms")
print(f"  下轮提问墙钟  : AMORTIZE {A['t_q_s']:.2f}s"
      f"   vs EXACT {E['t_q_s']:.2f}s")
print(f"  下轮命中      : AMORTIZE {A['cached']}"
      f"    vs EXACT {E['cached']}")
print(f"  下轮重算      : AMORTIZE {A['recomputed']}"
      f"   vs EXACT {E['recomputed']}")
print("PERF_DONE")
