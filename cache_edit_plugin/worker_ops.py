# SPDX-License-Identifier: Apache-2.0
"""Worker-side cache edit surgery (runs in each TP-rank worker process).

张量布局（vllm-ascend 0.23 / Qwen3.6-27B TP=4 实测）：
  kv_caches: list[64]，按 decoder layer 序号索引
    - full attention 层（3,7,...,63）：[K, V]，各 [num_blocks*12, 128, 1, 256]
      bf16；块 b 的 token t → flat_page = b*12 + (t%1536)//128,
      row = (t%1536)%128，取 [flat_page, row, 0, :]
    - GDN linear 层（其余 48 层）：[conv, ssm]
      conv: [num_blocks, 3, 2560] bf16；ssm: [num_blocks, 12, 128, 128] fp32
      槽位号 = mamba 组的 block_id

手术（AMORTIZE）：
  - full attn：K/V 行拷贝到新块；K 的 rotary 维（64/256，NeoX 半分，
    θ=1e7）对后缀行施加 R(-Δ)。行级协议用绝对源 token 号定位源页，
    天然支持接缝块跨两个源块。
  - GDN：状态槽整槽拷贝（保留对被删段的记忆 = 残影语义）
"""

import json

import torch

THETA = 1e7          # Qwen3.6 rope base
ROTARY_DIM = 64      # partial RoPE：仅前 64/256 维携带位置
SUB_PAGES = 12       # 1536-token 块 = 12 × 128-token kernel 页


def _iter_kv(mr):
    kvc = getattr(mr, "kv_caches", None)
    if kvc is None:
        return []
    if isinstance(kvc, dict):
        return list(kvc.items())
    return [(i, t) for i, t in enumerate(kvc)]


def cache_edit_probe(self):
    mr = self.model_runner
    out = {"rank": self.rank if hasattr(self, "rank") else -1,
           "kv_caches_type": type(getattr(mr, "kv_caches", None)).__name__}
    shapes = {}
    for name, t in _iter_kv(mr):
        if hasattr(t, "shape"):
            shapes.setdefault((tuple(t.shape), str(t.dtype)), []).append(str(name))
    out["kv_caches"] = [
        {"shape": list(s), "dtype": d, "count": len(n), "names": n[:4]}
        for (s, d), n in shapes.items()]
    return json.dumps(out)


def _rotary_factors(delta: int, dtype, device):
    """R(-Δ) 的 cos/sin（NeoX 半分配对，前 rotary_dim 维）。"""
    import math
    half = ROTARY_DIM // 2
    pos = -float(delta)
    inv = [1.0 / (THETA ** (2.0 * i / ROTARY_DIM)) for i in range(half)]
    cos = torch.tensor([math.cos(pos * f) for f in inv],
                       dtype=dtype, device=device)
    sin = torch.tensor([math.sin(pos * f) for f in inv],
                       dtype=dtype, device=device)
    return cos, sin  # [32]


def cache_edit_surgery(self, spec_json: str):
    """执行手术（本 rank 分片）。spec 由 engine-core 侧 planner 构造：

    {
      "delta": int,
      "full_attn": {
        "layer_indices": [3,7,...,63],
        "copies": [
          {"dst_block": int,
           "src_abs":   [int,...],   # 每行的绝对源 token 号（原流坐标）
           "dst_rows":  [int,...],   # 目标块内行号 0..1535
           "rotate":    [bool,...]}  # 后缀行（需 R(-Δ)）
        ]
      },
      "mamba": {
        "groups": [
          {"layer_indices": [0,4,...], "src_slot": int, "dst_slot": int}
        ]
      }
    }
    """
    spec = json.loads(spec_json)
    mr = self.model_runner
    delta = spec["delta"]
    bs = spec.get("block_size", 1536)
    src_blocks = spec["src_blocks"]  # 链块号 → 物理块号（分配顺序决定）

    def _phys_page(src_abs_val):
        """绝对源 token 号 → (物理页, 行)。链块号经 src_blocks 映射到物理块。"""
        chain_blk, off = divmod(int(src_abs_val), bs)
        phys = src_blocks[chain_blk]
        return phys * SUB_PAGES + off // 128, off % 128

    fa = spec.get("full_attn")
    if fa:
        cos = sin = None
        if delta:
            cos, sin = _rotary_factors(delta, torch.float32, mr.device)
        for li in fa["layer_indices"]:
            K, V = mr.kv_caches[li][0], mr.kv_caches[li][1]
            for c in fa["copies"]:
                src_abs = c["src_abs"]
                dst_rows = c["dst_rows"]
                rot = c["rotate"]

                # 源/目标页（行级，支持接缝块跨物理块）
                s_idx = [_phys_page(sp) for sp in src_abs]
                d_idx = [(c["dst_block"] * SUB_PAGES + dr // 128, dr % 128)
                         for dr in dst_rows]
                s_page = torch.tensor([x[0] for x in s_idx],
                                      device=K.device)
                s_row = torch.tensor([x[1] for x in s_idx], device=K.device)
                d_page = torch.tensor([x[0] for x in d_idx],
                                      device=K.device)
                d_row = torch.tensor([x[1] for x in d_idx], device=K.device)
                rot_t = torch.tensor(rot, device=K.device)

                V[d_page, d_row, 0] = V[s_page, s_row, 0]
                k = K[s_page, s_row, 0].to(torch.float32)  # [n, 256]
                if delta:
                    half = ROTARY_DIM // 2
                    x1, x2 = k[:, :half], k[:, half:ROTARY_DIM]
                    x1n = x1 * cos - x2 * sin
                    x2n = x1 * sin + x2 * cos
                    k_rot = torch.cat([x1n, x2n, k[:, ROTARY_DIM:]], dim=-1)
                    k = torch.where(rot_t[:, None], k_rot, k)
                K[d_page, d_row, 0] = k.to(K.dtype)

    mb = spec.get("mamba")
    if mb:
        for g in mb["groups"]:
            src, dst = g["src_slot"], g["dst_slot"]
            for li in g["layer_indices"]:
                conv, ssm = mr.kv_caches[li][0], mr.kv_caches[li][1]
                conv[dst].copy_(conv[src])
                ssm[dst].copy_(ssm[src])

    torch.npu.synchronize()

    # ---- 写回自检（第一层，前缀行应逐位等于源行） ----
    verify = {"checked": 0, "mismatch": 0}
    if fa and fa["copies"]:
        li0 = fa["layer_indices"][0]
        K = mr.kv_caches[li0][0]
        c = fa["copies"][0]
        for sp, dr in zip(c["src_abs"], c["dst_rows"]):
            s_pg, s_rw = _phys_page(sp)
            d_pg = c["dst_block"] * SUB_PAGES + dr // 128
            d_rw = dr % 128
            verify["checked"] += 1
            if verify["checked"] <= 64:
                diff = float((K[d_pg, d_rw, 0] - K[s_pg, s_rw, 0])
                             .abs().max())
                if diff > 0.01:
                    verify["mismatch"] += 1
        if verify["checked"] == 0:
            verify["note"] = "seam block has no prefix rows"

    return json.dumps({"status": "ok", "delta": delta,
                       "fa_copies": len(fa["copies"]) if fa else 0,
                       "mamba_groups": len(mb["groups"]) if mb else 0,
                       "verify": verify})


# ---------------- 验证辅助：K/V 快照与对账（按逻辑块号键控） ----------------
_SNAP = {}


def cache_edit_snapshot(self, spec_json: str):
    """克隆指定逻辑块的 K 与 V（attention 层）做后续对账。

    spec: {"blocks": {"<逻辑块号>": 物理块id, ...}, "layer_indices": [...]}
    """
    spec = json.loads(spec_json)
    mr = self.model_runner
    for li in spec["layer_indices"]:
        KV = mr.kv_caches[li]
        _SNAP[li] = {
            int(j): tuple(KV[t][int(b) * SUB_PAGES:(int(b) + 1) * SUB_PAGES]
                          .clone() for t in (0, 1))
            for j, b in spec["blocks"].items()}
    torch.npu.synchronize()
    return json.dumps({"status": "ok", "layers": len(_SNAP),
                       "blocks": sum(len(v) for v in _SNAP.values())})


def cache_edit_compare(self, spec_json: str):
    """对比当前逻辑块的 K/V（[0]/[1] 两通道）与快照。

    spec: {"blocks": {"<逻辑块号>": 物理块id},
           "seams": {"<逻辑块号>": 接缝行号},
           "layer_indices": [...], "tol": 0.5}
    返回逐层 {k_prefix_bad, k_suffix_bad, v_prefix_bad, v_suffix_bad, ...}
    """
    spec = json.loads(spec_json)
    mr = self.model_runner
    seams = {int(k): v for k, v in spec.get("seams", {}).items()}
    tol = spec.get("tol", 0.5)
    out, n_cmp = {}, 0
    for li in spec["layer_indices"]:
        KV = mr.kv_caches[li]
        snap = _SNAP.get(li)
        if snap is None:
            continue
        acc = {}
        for j, b in spec["blocks"].items():
            j, b = int(j), int(b)
            if j not in snap:
                continue
            n_cmp += 1
            seam = seams.get(j, 0)
            for t in (0, 1):
                cur = KV[t][b * SUB_PAGES:(b + 1) * SUB_PAGES].to(
                    torch.float32)
                ref = snap[j][t].to(torch.float32)
                d = (cur - ref).abs()
                for r in range(1536):
                    page, row = r // 128, r % 128
                    dr = d[page, row, 0]
                    key = ("k" if t == 0 else "v") + \
                          ("pre" if r < seam else "suf")
                    a = acc.setdefault(key, [0.0, 0, 0])
                    a[0] = max(a[0], float(dr.max()))
                    a[1] += int((dr > tol).sum())
                    a[2] += 256
        out[li] = {k: {"max": round(v[0], 4),
                       "bad_frac": round(v[1] / v[2], 6) if v[2] else None}
                   for k, v in acc.items()}
    first = next(iter(_SNAP), None)
    return json.dumps({"compared": n_cmp, "tol": tol, "per_layer": out,
                       "debug": {"snap_layers": len(_SNAP),
                                 "snap_blocks_l0": len(_SNAP[first])
                                 if first is not None else 0,
                                 "req_blocks": spec["blocks"],
                                 "seams": spec.get("seams")}})


def cache_edit_sample(self, spec_json: str):
    """抽样 dump：当前块与快照对应行的若干维（诊断差异结构）。

    spec: {"blocks": {"<逻辑块号>": 物理块id}, "rows": [...块内行号...],
           "layer": int}
    """
    spec = json.loads(spec_json)
    mr = self.model_runner
    li = spec["layer"]
    KV = mr.kv_caches[li]
    snap = _SNAP.get(li, {})
    out = {"layer": li, "rows": {}}
    for j, b in spec["blocks"].items():
        j, b = int(j), int(b)
        ref = snap.get(j)
        for r in spec["rows"]:
            page, row = r // 128, r % 128
            cur0 = [round(float(KV[0][b * SUB_PAGES + page, row, 0][i]), 3)
                    for i in (0, 31, 32, 63, 200)]
            ent = {"curK": cur0}
            if ref is not None:
                rv = [round(float(ref[0][page, row, 0][i]), 3)
                      for i in (0, 31, 32, 63, 200)]
                ent["snapK"] = rv
                cur1 = [round(float(KV[1][b * SUB_PAGES + page, row, 0][i]), 3)
                        for i in (0, 200)]
                ent["curV"] = cur1
                ent["snapV"] = [round(float(ref[1][page, row, 0][i]), 3)
                                for i in (0, 200)]
            out["rows"][f"blk{j}_r{r}"] = ent
    return json.dumps(out)
