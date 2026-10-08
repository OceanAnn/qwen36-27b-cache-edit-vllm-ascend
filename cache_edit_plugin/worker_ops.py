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
import os

import torch

THETA = 1e7          # Qwen3.6 rope base
ROTARY_DIM = 64      # partial RoPE：仅前 64/256 维携带位置
SUB_PAGES = 12       # 1536-token 块 = 12 × 128-token kernel 页
# 手术 gather/scatter 分批（行数）；0 = 不分批。控制 NPU 临存峰值。
_SURGERY_BATCH = int(os.environ.get("CACHE_EDIT_SURGERY_BATCH", "0"))


def _iter_kv(mr):
    """展平 kv_caches 供形状采集：支持 list/dict × 单张量/[K,V] 对两代形态。"""
    kvc = getattr(mr, "kv_caches", None)
    if kvc is None:
        return []
    items = list(kvc.items()) if isinstance(kvc, dict) \
        else list(enumerate(kvc))
    out = []
    for name, t in items:
        if hasattr(t, "shape"):
            out.append((str(name), t))
        else:
            try:  # [K, V] 对（vllm-ascend 布局）→ 展开为 name[0]/name[1]
                for j, sub in enumerate(t):
                    if hasattr(sub, "shape"):
                        out.append((f"{name}[{j}]", sub))
            except TypeError:
                pass
    return out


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


_INV_FREQ_CACHE = {}


def _inv_freq(device):
    """inv_freq [half] 张量（每进程缓存一次，逐行旋转复用）。"""
    half = ROTARY_DIM // 2
    key = f"{device}:{half}"
    if key not in _INV_FREQ_CACHE:
        inv = [1.0 / (THETA ** (2.0 * i / ROTARY_DIM)) for i in range(half)]
        _INV_FREQ_CACHE[key] = torch.tensor(inv, dtype=torch.float32,
                                            device=device)
    return _INV_FREQ_CACHE[key]


def _fa_layout(mr, fa, bs):
    """从实际张量推导 full-attn 页布局（跨构建自适应）。

    vllm-ascend 的 K/V 张量布局由构建/内核配置决定（worker/v2/attn_utils.py
    `num_blocks *= block_size // kernel_block_size`——仅当 backend 传入
    kernel_block_size 时做子页展开）：
      - 0.23 pip 构建：K = [num_blocks*12, 128, 1, 256]（12 个 128-token
        kernel 子页/块）→ page_rows=128, pages_per_block=12
      - 无子页展开的构建：K = [num_blocks, bs, 1, 256]（整块一行）
        → page_rows=bs, pages_per_block=1
    返回 (page_rows, pages_per_block)；flat_page = 物理块 × pages_per_block
    + off // page_rows，row = off % page_rows。布局形状不支持时明确报错。
    """
    li0 = fa["layer_indices"][0]
    K0 = mr.kv_caches[li0][0]
    shape = tuple(int(x) for x in K0.shape)
    if len(shape) != 4 or shape[2] != 1:
        raise RuntimeError(
            f"unsupported K layout {shape} (expected 4-D "
            "[pages, rows, 1, dim]) - probe: /v1/cache/edit/health workers")
    page_rows = shape[1]
    if page_rows <= 0 or bs % page_rows != 0:
        raise RuntimeError(
            f"layout mismatch: block_size {bs} not divisible by page_rows "
            f"{page_rows} (K {shape}) - probe: /v1/cache/edit/health workers")
    return page_rows, max(1, bs // page_rows)


def _preflight(mr, spec, src_blocks, bs, page_rows, pages_per_block):
    """CPU 侧索引/布局预检（防 vector core 崩溃）。

    任何索引送上 NPU 前先在此校验边界——不匹配时抛 RuntimeError 并
    dump 形状与越界值（可诊断），而不是 vector core 异常炸掉整个 serve。

    返回 diag dict（探针/日志用）；violation 抛 RuntimeError。
    """
    fa = spec.get("full_attn")
    mb = spec.get("mamba")
    errs, diag = [], {"page_rows": page_rows,
                      "pages_per_block": pages_per_block,
                      "block_size": bs, "n_src_blocks": len(src_blocks)}
    if fa and fa.get("copies"):
        li0 = fa["layer_indices"][0]
        K0, V0 = mr.kv_caches[li0][0], mr.kv_caches[li0][1]
        diag["fa_layer0"] = {"layer": li0, "shape": list(K0.shape),
                             "dtype": str(K0.dtype),
                             "v_shape": list(V0.shape)}
        if pages_per_block > 1 and K0.shape[0] % pages_per_block != 0:
            errs.append(
                f"layout mismatch suspected: K dim0={K0.shape[0]} not "
                f"divisible by pages_per_block={pages_per_block}")
        mx_s = mx_d = mx_sr = mx_dr = -1
        bad = []
        for c in fa["copies"]:
            db = c["dst_block"] * pages_per_block
            if db + pages_per_block > K0.shape[0]:
                bad.append(("dst_block", c["dst_block"]))
            for sp, dr in zip(c["src_abs"], c["dst_rows"]):
                cb, off = divmod(int(sp), bs)
                if cb >= len(src_blocks):
                    bad.append(("src_chain_blk", cb))
                    continue
                spg = src_blocks[cb] * pages_per_block + off // page_rows
                mx_s, mx_d = max(mx_s, spg), max(mx_d, db + dr // page_rows)
                mx_sr, mx_dr = max(mx_sr, off % page_rows), \
                    max(mx_dr, dr % page_rows)
        diag["fa_max_src_page"], diag["fa_max_dst_page"] = mx_s, mx_d
        if mx_s >= K0.shape[0] or mx_d >= K0.shape[0]:
            errs.append(f"full-attn page OOB: max_src={mx_s} max_dst={mx_d}"
                        f" >= K dim0={K0.shape[0]}")
        if max(mx_sr, mx_dr) >= K0.shape[1]:
            errs.append(f"full-attn row OOB: max_row={max(mx_sr, mx_dr)}"
                        f" >= K dim1={K0.shape[1]}")
        if bad:
            errs.append(f"block mapping invalid: {bad[:8]}")
    if mb and mb.get("groups"):
        g0 = mb["groups"][0]
        li0 = g0["layer_indices"][0]
        conv0, ssm0 = mr.kv_caches[li0][0], mr.kv_caches[li0][1]
        diag["mamba_layer0"] = {"layer": li0, "conv_shape": list(conv0.shape),
                                "ssm_shape": list(ssm0.shape)}
        for g in mb["groups"]:
            if max(g["src_slot"], g["dst_slot"]) >= conv0.shape[0]:
                errs.append(f"mamba slot OOB: src={g['src_slot']} "
                            f"dst={g['dst_slot']} >= slots="
                            f"{conv0.shape[0]}")
                break
    if errs:
        raise RuntimeError(
            "cache_edit_surgery PREFLIGHT FAILED (host-side layout/bounds "
            f"check): {errs} | diag={json.dumps(diag)}")
    return diag


def cache_edit_surgery(self, spec_json: str):
    """执行手术（本 rank 分片）。spec 由 engine-core 侧 planner 构造：

    {
      "delta": int,           # 总删除量（单段；多段合并时为 ΣΔ，仅回执用）
      "full_attn": {
        "layer_indices": [3,7,...,63],
        "copies": [
          {"dst_block": int,
           "src_abs":   [int,...],   # 每行的绝对源 token 号（原流坐标）
           "dst_rows":  [int,...],   # 目标块内行号 0..1535
           "deltas":    [int,...]}   # 每行旋转量（0=前缀行，恒等）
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

    fa = spec.get("full_attn")

    # 布局自适应 + 索引/布局预检：任何 gather/scatter 上 NPU 之前完成
    #（CPU 侧纯形状校验，零 kernel）——布局从实际张量推导（128-token
    # kernel 子页 / 整块一行两代布局通吃），不符时明确报错而非崩向量核
    if fa and fa.get("copies"):
        page_rows, pages_per_block = _fa_layout(mr, fa, bs)
    else:
        page_rows, pages_per_block = 128, SUB_PAGES
    _preflight(mr, spec, src_blocks, bs, page_rows, pages_per_block)

    def _phys_page(src_abs_val):
        """绝对源 token 号 → (物理页, 行)。链块号经 src_blocks 映射到物理块。"""
        chain_blk, off = divmod(int(src_abs_val), bs)
        phys = src_blocks[chain_blk]
        return (phys * pages_per_block + off // page_rows,
                off % page_rows)

    if fa:
        for li in fa["layer_indices"]:
            K, V = mr.kv_caches[li][0], mr.kv_caches[li][1]
            # 批量化：合并本层全部 copies 的行计划，一次 gather→rotate→scatter
            # （新块彼此互不相交、源块只读，批量无读写冲突）
            s_pages, s_rows, d_pages, d_rows, deltas = [], [], [], [], []
            for c in fa["copies"]:
                db = c["dst_block"] * pages_per_block
                for sp, dr, dlt in zip(c["src_abs"], c["dst_rows"],
                                       c["deltas"]):
                    spg, srw = _phys_page(sp)
                    s_pages.append(spg)
                    s_rows.append(srw)
                    d_pages.append(db + dr // page_rows)
                    d_rows.append(dr % page_rows)
                    deltas.append(dlt)
            if not s_pages:
                continue
            s_page = torch.tensor(s_pages, device=K.device)
            s_row = torch.tensor(s_rows, device=K.device)
            d_page = torch.tensor(d_pages, device=K.device)
            d_row = torch.tensor(d_rows, device=K.device)
            dlt_t = torch.tensor(deltas, device=K.device)  # [n] int

            n = len(s_pages)
            chunk = _SURGERY_BATCH if _SURGERY_BATCH > 0 else n
            for i in range(0, n, chunk):
                sl = slice(i, i + chunk)
                V[d_page[sl], d_row[sl], 0] = V[s_page[sl], s_row[sl], 0]
                k = K[s_page[sl], s_row[sl], 0].to(torch.float32)  # [m, 256]
                d = dlt_t[sl]
                if bool((d != 0).any()):
                    # 逐行旋转：delta=0 的前缀行角度为 0 → cos=1/sin=0，
                    # 自然恒等，无需 mask；多段合并的行各自带累计 Δ
                    half = ROTARY_DIM // 2
                    inv = _inv_freq(K.device)  # [half]
                    ang = (-d.float()[:, None]) * inv[None, :]  # [m, half]
                    c = torch.cos(ang)
                    s = torch.sin(ang)
                    x1, x2 = k[:, :half], k[:, half:ROTARY_DIM]
                    x1n = x1 * c - x2 * s
                    x2n = x1 * s + x2 * c
                    k = torch.cat([x1n, x2n, k[:, ROTARY_DIM:]], dim=-1)
                K[d_page[sl], d_row[sl], 0] = k.to(K.dtype)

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
            d_pg = c["dst_block"] * pages_per_block + dr // page_rows
            d_rw = dr % page_rows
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
