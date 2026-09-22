#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""AMORTIZE cache edit on vLLM-Ascend —— e2e 图模式（入图）变体。

与 test_surgery_e2e.py 完全同一套流程与 PASS 判据，唯一差异：
  enforce_eager=False（vLLM 默认 cudagraph_mode；NPU 上由 vllm-ascend
  平台层决定生效模式，通常为 ACLGraph FULL_DECODE_ONLY）。

额外动作：引擎就绪后 dump cache_edit_probe —— 记录图模式下的 KV/mamba
张量布局，与 eager 版实测布局（[nb*12,128,1,256] / [444,3,2560]+
[444,12,128,128]）对拍。若布局变化，后续 compare/surgery 会直接暴露。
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


def answer_of(text):
    if "</think>" in text:
        return text.split("</think>")[-1].strip()
    return None


def k_stats(raw):
    per = raw["per_layer"]
    shallow = {k: v for k, v in per.items() if int(k) <= 15}
    deep = {k: v for k, v in per.items() if int(k) > 15}

    def gmax(src, stat):
        vals = [v[stat]["max"] for v in src.values() if stat in v]
        return max(vals) if vals else None

    def gbad(src, stat):
        vals = [v[stat]["bad_frac"] or 0 for v in src.values()
                if stat in v and v[stat]["bad_frac"] is not None]
        return max(vals) if vals else None

    return {
        "layers": len(per),
        "layer3": per.get("3"),
        "sh_kpre_max": gmax(shallow, "kpre"),
        "sh_kpre_bad": gbad(shallow, "kpre"),
        "sh_ksuf_bad": gbad(shallow, "ksuf"),
        "sh_vpre_bad": gbad(shallow, "vpre"),
        "sh_vsuf_bad": gbad(shallow, "vsuf"),
        "deep_kpre_bad": gbad(deep, "kpre"),
    }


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

    print("engine: enforce_eager=False (graph mode)", flush=True)
    llm = LLM(model=MODEL, max_model_len=16384, gpu_memory_utilization=0.85,
              enable_prefix_caching=True, enforce_eager=False,
              tensor_parallel_size=4, max_num_seqs=1, trust_remote_code=True)
    from cache_edit_plugin.surgery_planner import SurgeryPlanner
    core = getattr(llm.llm_engine.engine_core, "engine_core",
                   llm.llm_engine.engine_core)
    P = SurgeryPlanner(core)
    bs = P.bs

    # ---- 图模式布局探针（与 eager 版对拍） ----
    probe = P.mex.collective_rpc("cache_edit_probe", args=())
    ptxt = probe[0] if isinstance(probe, list) else probe
    print(f"[probe-graph] {str(ptxt)[:1500]}", flush=True)

    sampling = SamplingParams(temperature=0, max_tokens=96)

    # turn1
    c1, t1, _ = timed_gen(llm, ids, sampling)
    print(f"turn1 cached={c1} {t1:.1f}s", flush=True)

    # ---- D0 / D1：两次从零重算（非确定性基线） ----
    cD0, tD0, gD0 = timed_gen(llm, C, sampling)
    d0_blocks = P.block_ids_of(C)
    P.mex.collective_rpc("cache_edit_snapshot", args=(json.dumps(
        {"blocks": {str(j): b for j, b in enumerate(d0_blocks)},
         "layer_indices": P.fa_layers}),))
    P.uncache(C)
    cD1, tD1, gD1 = timed_gen(llm, C, sampling)
    P.uncache(C)
    m_base = match_len(gD0, gD1)
    print(f"[D0] cached={cD0} {tD0:.1f}s  [D1] cached={cD1} {tD1:.1f}s  "
          f"基线 gen 匹配 {m_base}/96", flush=True)

    # ---- 原链再播种：uncache(C) 连带弹出 ids 与 C 共享的首块哈希（见
    # eager 版注释），重发 ids 恢复注册，保证手术源链完整。----
    c_rs, t_rs, _ = timed_gen(
        llm, ids, SamplingParams(temperature=0, max_tokens=1))
    print(f"[reseed] ids cached={c_rs} {t_rs:.1f}s", flush=True)

    # ---- 手术 + A ----
    t0 = time.time()
    r = P.delete_span(ids, A, B)
    t_surg = time.time() - t0
    print(f"surgery {t_surg*1000:.0f}ms "
          f"{ {k: v for k, v in r.items() if k != 'compact_ids'} }", flush=True)
    # 预期命中 = 压缩链已缓存整块深度 × 块大小（取代已移除的
    # expected_hit_tokens，语义等价且更准）
    expected = r.get("cached_full_blocks", 0) * bs
    cA, tA, gA = timed_gen(llm, r["compact_ids"], sampling)
    print(f"[A] cached={cA}/{expected} {tA:.1f}s", flush=True)
    m_surg = match_len(gA, gD0)
    ansA, ansD = answer_of(tok.decode(gA)), answer_of(tok.decode(gD0))
    sem_ok = (ansA is not None and ansD is not None and ansA == ansD)
    print(f"[gen] A vs D0 匹配 {m_surg}/96（基线 {m_base}/96）"
          f" 答案一致: {sem_ok} ansA={ansA!r} ansD={ansD!r}", flush=True)
    print(f"[gen] A: {tok.decode(gA)[:60]!r}", flush=True)
    print(f"[gen] D0: {tok.decode(gD0)[:60]!r}", flush=True)

    # ---- K/V 对账 ----
    a_blocks = P.block_ids_of(C)
    print(f"[debug] d0_blocks={d0_blocks} a_blocks={a_blocks}", flush=True)
    seam_j = A // bs
    res = P.mex.collective_rpc("cache_edit_compare", args=(json.dumps(
        {"blocks": {str(j): b for j, b in enumerate(a_blocks)},
         "seams": {str(seam_j): A % bs},
         "layer_indices": P.fa_layers, "tol": 0.5}),))
    raw = json.loads(res[0] if isinstance(res, list) else res)
    print(f"[debug] compare: compared={raw['compared']} "
          f"debug={json.dumps(raw['debug'])}", flush=True)
    ks = k_stats(raw)
    print(f"[KV-check] layers={ks['layers']} layer3={json.dumps(ks['layer3'])}",
          flush=True)
    print(f"[KV-check] 浅层: kpre(max/bad)={ks['sh_kpre_max']}/{ks['sh_kpre_bad']} "
          f"ksuf_bad={ks['sh_ksuf_bad']} vpre_bad={ks['sh_vpre_bad']} "
          f"vsuf_bad={ks['sh_vsuf_bad']} | 深层kpre_bad={ks['deep_kpre_bad']}"
          f"（跨 batch 形状固有发散，以 gen 一致性为准）", flush=True)

    smp = P.mex.collective_rpc("cache_edit_sample", args=(json.dumps(
        {"blocks": {str(j): b for j, b in enumerate(a_blocks)},
         "rows": [100, 101, 800, 801, 1400], "layer": 3}),))
    print(f"[sample] {smp[0][:900] if isinstance(smp, list) else smp[:900]}",
          flush=True)

    def _lt(v, t):
        return v is not None and v < t

    ok = (cA == expected) and (sem_ok or m_surg >= m_base - 4) \
        and (tA < tD0) and _lt(ks["sh_kpre_bad"], 1e-4) \
        and _lt(ks["sh_ksuf_bad"], 0.01) \
        and _lt(ks["sh_vpre_bad"], 1e-4) \
        and _lt(ks["sh_vsuf_bad"], 0.01)
    print(f"\nSURGERY_E2E_GRAPH_RESULT: {'PASS' if ok else 'FAIL'} "
          f"(hit={cA}/{expected}, gen {m_surg}/96 + 答案一致={sem_ok}, "
          f"tA={tA:.1f}s<tD0={tD0:.1f}s, "
          f"sh_kpre_bad={ks['sh_kpre_bad']}, sh_ksuf_bad={ks['sh_ksuf_bad']})",
          flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
