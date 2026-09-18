#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""图模式 EXACT 对照：surgery(skip=W) + mini-prefill 重算接缝块 → A 应 ≡ D0。

图模式确定性（D0 vs D1 = 96/96）下做干净归因：
  - 若 EXACT 路径 A ≡ D0（高分）→ 手术机制在图模式下完全正确，
    之前 A-vs-D0 的分叉 = AMORTIZE 残影（语义，非 bug）
  - 若 EXACT 路径仍大幅分叉 → 图模式下手术/重算有真实问题
"""
import json
import os
import sys
import time

os.environ["ASCEND_RT_VISIBLE_DEVICES"] = os.environ.get("QWEN36_DEVICES", "0,1,2,3")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["CACHE_EDIT_PLUGIN"] = "1"

from transformers import AutoTokenizer  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

MODEL = "/models/Qwen3.6-27B"


def cached_of(out):
    return int(getattr(out, "num_cached_tokens", 0) or 0)


def timed_gen(llm, ids, sampling):
    t0 = time.time()
    out = llm.generate({"prompt_token_ids": ids}, sampling_params=sampling,
                       use_tqdm=False)
    o = out[0]
    return cached_of(o), time.time() - t0, list(o.outputs[0].token_ids)


def match_len(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    header = tok.encode(
        "You are a helpful assistant. The variable x equals 2.\n",
        add_special_tokens=True)
    filler = enc("structured scan row with index and payload words ")
    segs = [enc(f"Tool result {n}: ") + filler * 250 for n in (1, 2, 3)]
    q = enc("\nQuestion: what is x plus 5? Answer with a number only.")
    ids = header + segs[0] + segs[1] + segs[2] + q
    A = len(header) + len(segs[0])
    B = A + len(segs[1])
    C = ids[:A] + ids[B:]
    print(f"session={len(ids)} delete=[{A},{B}) compact={len(C)}", flush=True)

    llm = LLM(model=MODEL, max_model_len=16384, gpu_memory_utilization=0.85,
              enable_prefix_caching=True, enforce_eager=False,
              tensor_parallel_size=4, max_num_seqs=1, trust_remote_code=True)
    from cache_edit_plugin.surgery_planner import SurgeryPlanner
    core = getattr(llm.llm_engine.engine_core, "engine_core",
                   llm.llm_engine.engine_core)
    P = SurgeryPlanner(core)
    bs = P.bs
    sampling = SamplingParams(temperature=0, max_tokens=96)

    c1, t1, _ = timed_gen(llm, ids, sampling)
    print(f"turn1 cached={c1} {t1:.1f}s", flush=True)

    # D0 / D1 基线（图模式确定性确认）
    cD0, tD0, gD0 = timed_gen(llm, C, sampling)
    P.uncache(C)
    cD1, tD1, gD1 = timed_gen(llm, C, sampling)
    P.uncache(C)
    m_base = match_len(gD0, gD1)
    print(f"[D0] {tD0:.1f}s [D1] {tD1:.1f}s 基线匹配 {m_base}/96", flush=True)

    # ---- EXACT 手术：skip 接缝后全部块（本几何 F_C-start_j=1 块）----
    skip = 1
    t0 = time.time()
    r = P.delete_span(ids, A, B, skip_blocks=skip)
    t_surg = time.time() - t0
    compact = r["compact_ids"]
    print(f"surgery(skip={skip}) {t_surg*1000:.0f}ms "
          f"injected={r['blocks_injected']} skipped={r['blocks_skipped']}",
          flush=True)
    # mini-prefill：重算被跳过的块（fresh KV 按链哈希自动注册）
    end = min((A // bs + skip) * bs, len(compact))
    t0 = time.time()
    llm.generate({"prompt_token_ids": compact[:end]},
                 sampling_params=SamplingParams(temperature=0, max_tokens=1),
                 use_tqdm=False)
    t_mp = time.time() - t0
    print(f"mini-prefill C[:{end}] {t_mp:.1f}s", flush=True)

    # A：压缩流全量重发（块0 自动命中 + 重算块命中）
    cA, tA, gA = timed_gen(llm, compact, sampling)
    m_exact = match_len(gA, gD0)
    print(f"[A-EXACT] cached={cA}/{len(compact)} {tA:.1f}s "
          f"匹配 {m_exact}/96（基线 {m_base}/96）", flush=True)
    print(f"[A-EXACT] A: {tok.decode(gA)[:50]!r}", flush=True)
    print(f"[A-EXACT] D0: {tok.decode(gD0)[:50]!r}", flush=True)

    ok = m_exact >= m_base - 4
    print(f"\nGRAPH_EXACT_RESULT: {'PASS' if ok else 'FAIL'} "
          f"(m_exact={m_exact}/96, m_base={m_base}/96, "
          f"tA={tA:.1f}s, tD0={tD0:.1f}s)", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
