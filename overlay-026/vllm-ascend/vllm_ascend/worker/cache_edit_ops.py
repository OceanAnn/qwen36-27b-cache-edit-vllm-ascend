# SPDX-License-Identifier: Apache-2.0
"""Ascend worker-side cache edit surgery (runs in each TP-rank worker).

由 engine-core 侧的 ``vllm/v1/core/kv_cache_editor.py`` 经
``executor.collective_rpc`` 触达各 TP rank；协议与张量语义继承自
cache-edit 插件（api-optimize，vLLM 0.23 验证基线）并做了 0.25/混合
硬件适配。

张量布局（vllm-ascend 0.25 / Qwen3.6-27B TP=4，910B3 实测）：
  kv_caches: list[64]，按 decoder layer 序号索引
    - full attention 层（3,7,...,63）：[K, V]，各 [num_blocks*12, 128, 1, 256]
      bf16；块 b 的 token t → flat_page = b*12 + (t%1536)//128,
      row = (t%1536)%128，取 [flat_page, row, 0, :]
      （页布局运行时从张量推导，见 _fa_layout——B3/B4 及不同构建通吃）
    - GDN linear 层（其余 48 层）：[conv, ssm]
      conv: [num_blocks, 3, 2560] bf16；ssm: [num_blocks, 12, 128, 128] fp32
      槽位号 = mamba 组的 block_id

手术（AMORTIZE）：
  - full attn：K/V 行拷贝到新块；K 的 rotary 维对后缀行施加 R(-Δ)
    （NeoX 半分配对）。行级协议用绝对源 token 号定位源页，天然支持
    接缝块跨两个源块。
  - GDN：状态槽整槽拷贝（保留对被删段的记忆 = 残影语义）

910B3 → 910B4 可复用性红线（本模块是唯一的硬件耦合面）：
  1. 布局全部运行时推导（_fa_layout），无硬编码页形状；
  2. rope 常量从 model config 推导（缺失时回退已知值并打日志）；
  3. 不做任何显存容量假设（块数/槽数全部来自实际张量形状）。
"""

import json
import logging
import os
import sys
from typing import NamedTuple

import torch

logger = logging.getLogger(__name__)

# 回退常量（Qwen3.6-27B qwen3_5 实测值；正常路径从 model config 推导）
_DEFAULT_THETA = 1e7          # Qwen3.6 rope base
_DEFAULT_ROTARY_DIM = 64      # partial RoPE：仅前 64/256 维携带位置
# 手术 gather/scatter 分批（行数）；0 = 不分批。控制 NPU 临存峰值。
_SURGERY_BATCH = int(os.environ.get("CACHE_EDIT_SURGERY_BATCH", "0"))

# 布局缓存：{id(model_runner): (theta, rotary_dim)}——每 worker 一次。
_ROPE_CFG_CACHE = {}


def _rope_cfg(worker):
    """(theta, rotary_dim)——从 model config 推导，缺失回退已知值。

    两个值是模型常数（与硬件无关），但上游化要求不硬编码。
    推导失败只打一次 warning（不阻断——回退值对 Qwen3.6-27B 恒正确）。
    """
    mr = worker.model_runner
    key = id(mr)
    if key in _ROPE_CFG_CACHE:
        return _ROPE_CFG_CACHE[key]
    theta, rotary_dim = _DEFAULT_THETA, _DEFAULT_ROTARY_DIM
    try:
        mc = mr.vllm_config.model_config
        hf = getattr(mc, "hf_config", None)
        text_cfg = getattr(hf, "text_config", hf)
        t = getattr(text_cfg, "rope_theta", None)
        if t:
            theta = float(t)
        rd = getattr(text_cfg, "rotary_dim", None)
        if rd:
            rotary_dim = int(rd)
    except Exception as e:  # pragma: no cover - 配置形态跨版本差异
        logger.warning("cache_edit: rope config derivation failed (%r), "
                       "falling back to theta=%s rotary_dim=%s",
                       e, theta, rotary_dim)
    if (theta, rotary_dim) != (_DEFAULT_THETA, _DEFAULT_ROTARY_DIM):
        logger.info("cache_edit: rope cfg derived theta=%s rotary_dim=%s",
                    theta, rotary_dim)
    _ROPE_CFG_CACHE[key] = (theta, rotary_dim)
    return theta, rotary_dim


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
                # 不可迭代且无 shape 的未知形态：不吞——probe 是诊断
                # 通道，输出里少一项必须在日志可追溯（warning 留名与
                # 类型；不炸，剩余层照常采集）
                logger.warning(
                    "cache_edit: unsupported kv_caches entry %r "
                    "(type %s) skipped in shape collection",
                    name, type(t).__name__)
    return out


def _fmt_probe(t):
    """ACL 存储格式探测（torch_npu 各版本 API 名不同，逐个尝试；
    纯只读——ND/NCHW/NZ 等格式差异正是部分构建算子分叉的根源）。"""
    try:
        import torch_npu
    except Exception:  # noqa: BLE001
        return "torch_npu_unavailable"
    for label, fn in (("attr", lambda: t.npu_format),
                     ("fn", lambda: torch_npu.get_npu_format(t)),
                     ("method", lambda: t.get_npu_format())):
        try:
            return f"{label}:{fn()}"
        except Exception:  # noqa: BLE001
            continue
    return "n/a"


def _kv_static(t):
    """张量布局静态元数据（纯属性读取，零 kernel / 零 stream 交互——
    即使流已中毒（507035）依然可靠；异常取证与 probe 深检共用）。

    storage_nbytes / nbytes 的比值即 KV 池交错率（=2 为页级交错，
    更大则交错粒度更细）；page_contig=False 直接证明页视图不连续
    （copy_/高级索引连环炸的几何根因）。
    """
    d = {"shape": list(t.shape), "stride": list(t.stride()),
         "dtype": str(t.dtype).split(".")[-1], "dev": str(t.device),
         "contig": bool(t.is_contiguous()), "ptr": t.data_ptr(),
         "offset": t.storage_offset(), "nbytes": t.numel() * t.element_size()}
    try:
        d["storage_nbytes"] = t.untyped_storage().nbytes()
    except Exception:  # noqa: BLE001
        d["storage_nbytes"] = -1
    if t.dim() >= 2:
        d["page_contig"] = bool(t[0].is_contiguous())
        d["page_stride"] = list(t[0].stride())
    d["fmt"] = _fmt_probe(t)
    return d


def _env_id():
    """构建身份指纹——版本号可能相同、构建路径不同（optchapurtsp 内部
    构建 vs 镜像自带正是这种分叉），远程对齐的关键证据。"""
    d = {"python": sys.version.split()[0],
         "torch": torch.__version__, "torch_file": torch.__file__}
    try:
        import torch_npu
        d["torch_npu"] = torch_npu.__version__
        d["torch_npu_file"] = torch_npu.__file__
    except Exception:  # noqa: BLE001
        d["torch_npu"] = "unavailable"
    return d


def _op_battery(K, V):
    """只读微算子体检（probe 深检核心）：逐项同步隔离——首个 FAIL
    即真凶（同步报错=该算子本身缺陷；其后全是 507035 连坐=首个
    FAIL 的 kernel 异步炸）。全部只读，不触碰 KV 内容。"""
    sm = torch.arange(64, device=K.device)
    ops = (
        ("k_page_clone", lambda: K[0].clone()),
        ("k_page_copy_fresh",
         lambda: torch.empty_like(K[0]).copy_(K[0])),
        ("k_page_to_f32", lambda: K[0].to(torch.float32)),
        ("k_row_max_d2h", lambda: float(K[0][0].abs().max())),
        ("v_page_copy_fresh",
         lambda: torch.empty_like(V[0]).copy_(V[0])),
        ("selfmade_index_select",
         lambda: sm.index_select(0, torch.tensor([1, 5], device=K.device))),
        ("selfmade_unique", lambda: torch.unique(sm)),
        ("selfmade_tolist", lambda: sm[:8].tolist()),
    )
    res = []
    for label, fn in ops:
        try:
            fn()
            torch.npu.synchronize()
            res.append({"op": label, "ok": True})
        except Exception as e:  # noqa: BLE001 —— 体检目的就是吞下并记录
            res.append({"op": label, "ok": False,
                        "err": str(e).splitlines()[0][:160]})
    return res


def _deep_probe(worker):
    """定位首个 FA 形态的 (K, V) 并深检：静态元数据 + 只读算子体检。

    v1：kv_caches 项为 [K,V] 对（GDN 对 conv/ssm 形状不同自动跳过）；
    v2：扁平张量序列按 K,V 相邻交错扫描。两者均以 dim==4 且同形
    判 FA，纯只读、找不到也不炸（返回诊断标记）。
    """
    mr = worker.model_runner
    kvc = getattr(mr, "kv_caches", None)
    pair = None
    if isinstance(kvc, (list, tuple)):
        for e in kvc:
            if (isinstance(e, (list, tuple)) and len(e) == 2
                    and all(hasattr(x, "shape") for x in e)
                    and e[0].dim() == 4 and e[0].shape == e[1].shape):
                pair = (e[0], e[1])
                break
        if pair is None:
            for j in range(0, len(kvc) - 1, 2):
                if (hasattr(kvc[j], "shape") and kvc[j].dim() == 4
                        and kvc[j].shape == kvc[j + 1].shape):
                    pair = (kvc[j], kvc[j + 1])
                    break
    if pair is None:
        return {"fa_pair": "not_found",
                "kv_caches_type": type(kvc).__name__}
    K, V = pair
    return {"fa_pair": {"k": _kv_static(K), "v": _kv_static(V),
                        "ptr_delta_bytes": V.data_ptr() - K.data_ptr()},
            "ops": _op_battery(K, V)}


def _ctx_bind_probe(worker):
    """forward_context 绑定抽样（前 3 项）——内部构建层名/绑定
    结构差异的远程取证（ctx 按名解析是否可用的直接判据）。"""
    mr = worker.model_runner
    ctx = getattr(getattr(mr, "compilation_config", None),
                  "static_forward_context", None)
    if not ctx:
        return {"present": False}
    return {"present": True, "n": len(ctx),
            "sample": [{"key": k, "type": type(v).__name__,
                        "kv": _pair_sig(getattr(v, "kv_cache", None))}
                       for k, v in list(ctx.items())[:3]]}


def _kv_head_probe(worker):
    """kv_caches 前 6 项结构抽样（对/单张量 + 形状）——排列结构
    取证（按组拼接的构建在此现形：FA 对与 GDN 对的位置分布）。"""
    kvc = getattr(worker.model_runner, "kv_caches", None)
    out = []
    try:
        items = list(kvc)[:6]
    except Exception:  # noqa: BLE001 —— 探针不炸，缺项留空
        return out
    for i, ent in enumerate(items):
        if hasattr(ent, "shape"):
            out.append({"i": i, "kind": "tensor",
                        "shape": list(ent.shape)})
        else:
            try:
                out.append({"i": i, "kind": "pair",
                            "shapes": [list(t.shape) for t in ent]})
            except Exception:  # noqa: BLE001
                out.append({"i": i, "kind": type(ent).__name__})
    return out


def cache_edit_probe(worker):
    """各 rank 的 kv_caches 张量形状/dtype 报告（部署诊断/health 端点用）。"""
    mr = worker.model_runner
    out = {"rank": worker.rank if hasattr(worker, "rank") else -1,
           "kv_caches_type": type(getattr(mr, "kv_caches", None)).__name__}
    theta, rotary_dim = _rope_cfg(worker)
    out["rope"] = {"theta": theta, "rotary_dim": rotary_dim}
    out["env"] = _env_id()
    out["deep"] = _deep_probe(worker)
    out["ctx_bind"] = _ctx_bind_probe(worker)
    out["kv_head"] = _kv_head_probe(worker)
    shapes = {}
    for name, t in _iter_kv(mr):
        if hasattr(t, "shape"):
            shapes.setdefault((tuple(t.shape), str(t.dtype)), []).append(str(name))
    out["kv_caches"] = [
        {"shape": list(s), "dtype": d, "count": len(n), "names": n[:4]}
        for (s, d), n in shapes.items()]
    # 布局组织模式（v2 model runner：扁平 kv_caches，手术走层名映射垫片）
    try:
        kvc = getattr(mr, "kv_caches", None)
        flat = kvc is not None and len(kvc) > 0 and hasattr(kvc[0], "shape")
    except Exception:
        flat = False
    out["kv_layout_mode"] = "v2-flat" if flat else "v1-layered"
    return json.dumps(out)


_INV_FREQ_CACHE = {}


def _inv_freq(worker, device):
    """inv_freq [half] 张量（每进程缓存一次，逐行旋转复用）。"""
    theta, rotary_dim = _rope_cfg(worker)
    half = rotary_dim // 2
    key = f"{device}:{half}:{theta}"
    if key not in _INV_FREQ_CACHE:
        inv = [1.0 / (theta ** (2.0 * i / rotary_dim)) for i in range(half)]
        _INV_FREQ_CACHE[key] = torch.tensor(inv, dtype=torch.float32,
                                            device=device)
    return _INV_FREQ_CACHE[key]


def _fa_layout(worker, fa, bs):
    """从实际张量推导 full-attn 页布局（跨构建/跨硬件自适应）。

    vllm-ascend 的 K/V 张量布局由构建/内核配置决定：
      - 910B3/B4 pip 构建（0.23/0.25 实测）：K = [num_blocks*12, 128, 1, 256]
        （12 个 128-token kernel 子页/块）→ page_rows=128, pages_per_block=12
      - 910 多 KV 头（TP=2 实测）：K = [pages, 128, H, 256]，H=每 rank
        KV 头数（TP=4→1、TP=2→2）——行向量 = 头维拼接（H×dim 整行
        拷贝；RoPE 角度仅依赖 token 位置，各头同角，旋转按 [m*H, dim]
        展平逐行做）
      - 无子页展开的构建：K = [num_blocks, bs, 1, 256] → pages_per_block=1
      - 310P3（v0.26.0rc1-310p 实测，W8A8/TP4）：K = [num_blocks*14, 16, 64, 16]
        ——页矩阵 [tokens=64, dim=256] 的 NZ 分块形态：token 轴在 dim 2，
        256 维拆 16×16 环在 token 轴两侧（d//16 在前、d%16 在后），逐
        token 向量 = K[p, :, t, :].reshape(-1)（(d//16)*16 + d%16 = d，
        自然 dim 序）→ page_rows=64, pages_per_block=bs//64
    返回 (page_rows, pages_per_block, nz)；flat_page = 物理块 × pages_per_block
    + off // page_rows，row = off % page_rows。布局不支持时明确报错。
    """
    mr = worker.model_runner
    li0 = fa["layer_indices"][0]
    K0 = _resolve_pair(mr, li0, "fa")[0]
    shape = tuple(int(x) for x in K0.shape)
    nz = False
    if len(shape) == 4 and shape[3] == 16 and bs % shape[2] == 0:
        nz = True                                 # 310P NZ: [pages, dim/16, rows, 16]
        page_rows = shape[2]
    elif len(shape) == 4 and shape[2] >= 1 and shape[3] > 16:
        page_rows = shape[1]          # 910 家族: [pages, rows, kv_heads, dim]
    else:
        raise RuntimeError(
            f"unsupported K layout {shape} (expected 4-D "
            "[pages, rows, kv_heads, dim] (910, heads>=1) or NZ "
            "[pages, dim/16, rows, 16] (310P) "
            "- probe: /v1/cache/edit/health workers")
    if page_rows <= 0 or bs % page_rows != 0:
        raise RuntimeError(
            f"layout mismatch: block_size {bs} not divisible by page_rows "
            f"{page_rows} (K {shape}) - probe: /v1/cache/edit/health workers")
    return page_rows, max(1, bs // page_rows), nz


def _fa_layout_of(worker, layer_indices, bs):
    """(page_rows, pages_per_block, nz)——布局判定唯一入口（非手术路径用）。

    对账/抽样等路径禁止用形状启发自判 nz（如 dim()==4 and
    shape[2]!=1——910 多 KV 头 H>1 时 shape[2]=H≠1 会被误判成 NZ，
    走 NZ permute 读法直接错账甚至越界）；一切以手术路径的
    _fa_layout 同源判定为准。
    """
    return _fa_layout(worker, {"layer_indices": layer_indices}, bs)


def _preflight_fa(mr, fa, src_blocks, bs, page_rows, pages_per_block, nz,
                  diag, errs):
    """full-attn 拷贝计划预检（页/行越界 + 块映射有效性；diag 留痕）。"""
    li0 = fa["layer_indices"][0]
    K0, V0 = _resolve_pair(mr, li0, "fa")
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
    row_bound = K0.shape[2] if nz else K0.shape[1]   # token 轴
    if max(mx_sr, mx_dr) >= row_bound:
        errs.append(f"full-attn row OOB: max_row={max(mx_sr, mx_dr)}"
                    f" >= row bound={row_bound} (K {list(K0.shape)})")
    if bad:
        errs.append(f"block mapping invalid: {bad[:8]}")


def _preflight_mamba(mr, mb, diag, errs):
    """mamba 槽位预检（src/dst 槽均须在张量槽数内）。"""
    g0 = mb["groups"][0]
    li0 = g0["layer_indices"][0]
    conv0, ssm0 = _resolve_pair(mr, li0, "mamba")
    diag["mamba_layer0"] = {"layer": li0, "conv_shape": list(conv0.shape),
                            "ssm_shape": list(ssm0.shape)}
    for g in mb["groups"]:
        if max(g["src_slot"], g["dst_slot"]) >= conv0.shape[0]:
            errs.append(f"mamba slot OOB: src={g['src_slot']} "
                        f"dst={g['dst_slot']} >= slots="
                        f"{conv0.shape[0]}")
            break


def _preflight(worker, spec, src_blocks, bs, page_rows, pages_per_block,
               nz=False):
    """CPU 侧索引/布局预检（防 vector core 崩溃）。

    任何索引送上 NPU 前先在此校验边界——不匹配时抛 RuntimeError 并
    dump 形状与越界值（可诊断），而不是 vector core 异常炸掉整个 serve。

    返回 diag dict（探针/日志用）；violation 抛 RuntimeError。
    """
    mr = worker.model_runner
    fa = spec.get("full_attn")
    mb = spec.get("mamba")
    errs, diag = [], {"page_rows": page_rows,
                      "pages_per_block": pages_per_block,
                      "block_size": bs, "n_src_blocks": len(src_blocks)}
    if fa and fa.get("copies"):
        _preflight_fa(mr, fa, src_blocks, bs, page_rows, pages_per_block,
                      nz, diag, errs)
    if mb and mb.get("groups"):
        _preflight_mamba(mr, mb, diag, errs)
    if errs:
        raise RuntimeError(
            "cache_edit_surgery PREFLIGHT FAILED (host-side layout/bounds "
            f"check): {errs} | diag={json.dumps(diag)}")
    return diag


def _phys_page(src_abs_val, src_blocks, bs, pages_per_block, page_rows):
    """绝对源 token 号 → (物理页, 行)。链块号经 src_blocks 映射。"""
    chain_blk, off = divmod(int(src_abs_val), bs)
    phys = src_blocks[chain_blk]
    return (phys * pages_per_block + off // page_rows,
            off % page_rows)


def _fa_row_plan(fa, src_blocks, bs, page_rows, pages_per_block):
    """合并本层全部 copies 的行计划，一次 gather→rotate→scatter。

    新块彼此互不相交、源块只读，批量无读写冲突。
    返回 (源页, 源行, 目标页, 目标行, 旋转量) 五个等长列表。
    """
    s_pages, s_rows, d_pages, d_rows, deltas = [], [], [], [], []
    for c in fa["copies"]:
        db = c["dst_block"] * pages_per_block
        for sp, dr, dlt in zip(c["src_abs"], c["dst_rows"], c["deltas"]):
            spg, srw = _phys_page(sp, src_blocks, bs, pages_per_block,
                                  page_rows)
            s_pages.append(spg)
            s_rows.append(srw)
            d_pages.append(db + dr // page_rows)
            d_rows.append(dr % page_rows)
            deltas.append(dlt)
    return s_pages, s_rows, d_pages, d_rows, deltas


def _gather_rows_nz(K, V, s_page, s_row, d_page, d_row, dlt_t, sl):
    """310P NZ 路径 gather（K = [pages, dim/16, tokens, 16]）。

    非相邻高级索引（K[p, :, t, :]）在 torch_npu 2.10（310P）上会触
    发未注册流算子——aclrtAllocatorGetByStream 报 "stream is not
    registered with any allocator"（EH0012，异步炸在后续 prefill 的
    ReshapeCacheOperation）。改为展平单轴 index_select/index_copy_
    （注册算子族，与 910 路径同族）：(p, a, t) → 平铺行
    (p*a16 + a)*pr + t；token 的 dim 向量 = a16 行 × 16 元素，行主
    序展开即自然 dim 序（(d//16)*16+d%16=d）。

    返回 (K2 展平视图, k2d[m,dim] fp32, df 写回行号, s3, d2[m])；
    V 通道同步整行拷贝。
    """
    a16, pr, s3 = K.shape[1], K.shape[2], K.shape[3]
    K2 = K.view(-1, s3)
    V2 = V.view(-1, s3)
    ar = torch.arange(a16, device=K.device)
    sf = ((s_page[sl].unsqueeze(1) + ar.unsqueeze(0)) * pr
          + s_row[sl].unsqueeze(1)).reshape(-1)
    df = ((d_page[sl].unsqueeze(1) + ar.unsqueeze(0)) * pr
          + d_row[sl].unsqueeze(1)).reshape(-1)
    V2.index_copy_(0, df, V2.index_select(0, sf))
    k2d = K2.index_select(0, sf).reshape(
        -1, a16 * s3).to(torch.float32)      # [m, dim]
    return K2, k2d, df, s3, dlt_t[sl].float()


def _meta_copy(dst, src, where):
    """copy_ 带故障取证：失败时把两端静态元数据附加进异常——远程
    环境无需任何工具，报错栈里直接看到布局真相（shape/stride/页
    连续性/指针/存储占比/ACL 格式）。元数据读取零 stream 交互，
    流中毒场景下依然可靠。"""
    try:
        dst.copy_(src)
    except RuntimeError as e:
        raise RuntimeError(
            f"{where}; src_meta={_kv_static(src)} "
            f"dst_meta={_kv_static(dst)} "
            f"underlying={str(e).splitlines()[0][:200]}") from e


def _gather_rows_910(K, V, s_pages, s_rows, d_pages, d_rows, deltas, sl):
    """910 家族 gather + V 行拷贝（全保守算子版；行计划为 CPU 列表）。

    用户构建（netrsn_turbo）实测：v2 交错视图上的批量索引族
    （index_select / 行级高级索引 / index_copy_ 落原视图）与
    aclnnUnique2 均不可靠——kernel 异步炸 vector core（507035），
    由首个同步点背锅报错。本路径只保留两类最保守原语：
      1) 标量页索引 + copy_：T[p] 是连续子视图（页内 stride 稠密，
         B4 实测），copy_ 为 memcpy 族最基础 kernel；
      2) 自建连续缓冲上的展平单轴 index_select / index_copy_
         （310P 坑已验证算子族，绝不触碰原视图）。
    行计划本就是 CPU 列表（_fa_row_plan），索引计算全程 host 侧，
    手术链零 D2H 同步（507035 无暴露面）；页号去重纯 Python，
    规避 aclnnUnique2 缺陷。

    返回 (k2d[m*H,dim] fp32, d2[m*H])；K 写回由 _scatter_rows_910 承接。
    """
    H = int(K.shape[2])
    rows = int(K.shape[1])
    sp, sr = s_pages[sl], s_rows[sl]
    dp, dr = d_pages[sl], d_rows[sl]
    dl = deltas[sl]
    m = len(sp)
    uniq = sorted(set(sp))
    pos = {p: i for i, p in enumerate(uniq)}
    # ① 逐页 copy_ 取源页现状（K/V 同页号，一趟循环双通道）
    Kbuf = torch.empty(len(uniq), rows, H, K.shape[-1], dtype=K.dtype,
                       device=K.device)
    Vbuf = torch.empty(len(uniq), rows, H, V.shape[-1], dtype=V.dtype,
                       device=V.device)
    for i, p in enumerate(uniq):
        where = f"gather page copy i={i} p={p} uniq={len(uniq)}"
        _meta_copy(Kbuf[i], K[p], where + " ch=K")
        _meta_copy(Vbuf[i], V[p], where + " ch=V")
    # ② 行级 gather：展平单轴 index_select（连续缓冲上，每通道一次）
    flat = torch.tensor([pos[p] * rows + r for p, r in zip(sp, sr)],
                       device=K.device)
    k2d = (Kbuf.view(len(uniq) * rows, -1).index_select(0, flat)
           .reshape(m * H, -1).to(torch.float32))     # [m*H, dim]
    v3 = Vbuf.view(len(uniq) * rows, -1).index_select(0, flat)
    d2 = torch.tensor([d for d in dl for _ in range(H)],
                      dtype=torch.float32, device=K.device)  # [m*H]
    # ③ V 通道行拷贝（源行 → 目标行，写回走 _page_rows_write）
    _page_rows_write(V, v3, dp, dr)
    return k2d, d2


def _page_rows_write(T, vals, pages, rows_idx):
    """页级行写回（全保守算子版，K/V 通道共用；页/行号为 CPU 列表）。

    vals[m, ...] 与 (pages[m], rows_idx[m]) 一一对应；同页多行在
    唯一页缓冲内合并（(页,行) 对唯一由手术块几何保证）。三步：
    ① 逐页 copy_ 读唯一目标页现状（标量页索引 → 连续子视图）；
    ② 连续缓冲上展平单轴 index_copy_ 行写（310P 已验证算子族）；
    ③ 逐页 copy_ 写回原视图。原视图（含 v2 交错视图）上不再有
    任何批量索引 kernel；页号去重纯 host 侧（页号本就是 CPU
    列表，零 D2H 同步——507035 无暴露面，亦规避 aclnnUnique2）。
    """
    if not pages:
        return
    rows = int(T.shape[1])
    uniq = sorted(set(pages))
    pos = {p: i for i, p in enumerate(uniq)}
    Tbuf = torch.empty(len(uniq), *T.shape[1:], dtype=T.dtype,
                       device=T.device)
    for i, p in enumerate(uniq):
        _meta_copy(Tbuf[i], T[p],
                   f"page_rows_write read i={i} p={p} uniq={len(uniq)}")
    flat = torch.tensor([pos[p] * rows + r
                         for p, r in zip(pages, rows_idx)],
                        device=T.device)
    Tbuf.view(len(uniq) * rows, -1).index_copy_(
        0, flat, vals.reshape(len(pages), -1))
    for i, p in enumerate(uniq):
        _meta_copy(T[p], Tbuf[i],
                   f"page_rows_write writeback i={i} p={p} "
                   f"uniq={len(uniq)}")


def _scatter_rows_910(K, k2d, d_pages, d_rows, sl):
    """K 行写回（旋转后的行落盘，全保守页级 scatter）。"""
    H = int(K.shape[2])
    krows = k2d.to(K.dtype).reshape(-1, H, K.shape[-1])  # [m, H, dim]
    _page_rows_write(K, krows, d_pages[sl], d_rows[sl])


def _rotate_rows(k2d, d2, worker, device, rotary_dim):
    """逐行旋转 R(−Δ)：delta=0 的前缀行角度为 0 → cos=1/sin=0，自然
    恒等，无需 mask；多段合并的行各自带累计 Δ。"""
    half = rotary_dim // 2
    inv = _inv_freq(worker, device)  # [half]
    ang = (-d2[:, None]) * inv[None, :]  # [m2, half]
    c = torch.cos(ang)
    s = torch.sin(ang)
    x1, x2 = k2d[:, :half], k2d[:, half:rotary_dim]
    x1n = x1 * c - x2 * s
    x2n = x1 * s + x2 * c
    return torch.cat([x1n, x2n, k2d[:, rotary_dim:]], dim=-1)


def _fa_surgery(mr, fa, src_blocks, bs, page_rows, pages_per_block, nz,
                worker, rotary_dim):
    """full-attn 各层批量行手术（行计划合并 + 按 _SURGERY_BATCH 分批，
    控制 NPU 临存峰值）。"""
    if not fa:
        return
    for li in fa["layer_indices"]:
        K, V = _resolve_pair(mr, li, "fa")
        s_pages, s_rows, d_pages, d_rows, deltas = _fa_row_plan(
            fa, src_blocks, bs, page_rows, pages_per_block)
        if not s_pages:
            continue
        # nz 路径（310P）维持 device 张量不变；910 路径行计划留在
        # CPU 列表（零 D2H 同步，原视图上零批量索引 kernel）。
        if nz:
            s_page = torch.tensor(s_pages, device=K.device)
            s_row = torch.tensor(s_rows, device=K.device)
            d_page = torch.tensor(d_pages, device=K.device)
            d_row = torch.tensor(d_rows, device=K.device)
            dlt_t = torch.tensor(deltas, device=K.device)  # [n] int

        n = len(s_pages)
        chunk = _SURGERY_BATCH if _SURGERY_BATCH > 0 else n
        for i in range(0, n, chunk):
            sl = slice(i, i + chunk)
            if nz:
                K2, k2d, df, s3, d2 = _gather_rows_nz(
                    K, V, s_page, s_row, d_page, d_row, dlt_t, sl)
                if bool((dlt_t[sl] != 0).any()):
                    k2d = _rotate_rows(k2d, d2, worker, K.device,
                                       rotary_dim)
                K2.index_copy_(0, df, k2d.to(K.dtype).reshape(-1, s3))
            else:
                k2d, d2 = _gather_rows_910(
                    K, V, s_pages, s_rows, d_pages, d_rows, deltas, sl)
                if any(d != 0 for d in deltas[sl]):
                    k2d = _rotate_rows(k2d, d2, worker, K.device,
                                      rotary_dim)
                _scatter_rows_910(K, k2d, d_pages, d_rows, sl)


def _mamba_surgery(mr, mb):
    """GDN 状态槽整槽拷贝（保留对被删段的记忆 = 残影语义）。"""
    if not mb:
        return
    for g in mb["groups"]:
        src, dst = g["src_slot"], g["dst_slot"]
        for li in g["layer_indices"]:
            conv, ssm = _resolve_pair(mr, li, "mamba")
            conv[dst].copy_(conv[src])
            ssm[dst].copy_(ssm[src])


def _surgery_preflight(worker, spec, fa, bs, src_blocks):
    """布局自适应（_fa_layout）+ 索引/布局预检（_preflight）：任何
    gather/scatter 上 NPU 之前完成（CPU 侧纯形状校验，零 kernel）。

    返回 (page_rows, pages_per_block, nz)。
    """
    if fa and fa.get("copies"):
        page_rows, pages_per_block, nz = _fa_layout(worker, fa, bs)
    else:
        page_rows, pages_per_block, nz = 128, max(1, bs // 128), False
    _preflight(worker, spec, src_blocks, bs, page_rows, pages_per_block, nz)
    return page_rows, pages_per_block, nz


def _verify_writeback(mr, fa, src_blocks, bs, page_rows, pages_per_block,
                      nz):
    """写回自检（第一层，前缀行应逐位等于源行）。"""
    verify = {"checked": 0, "mismatch": 0}
    if not (fa and fa["copies"]):
        return verify
    li0 = fa["layer_indices"][0]
    K = _resolve_pair(mr, li0, "fa")[0]
    c = fa["copies"][0]
    for sp, dr in zip(c["src_abs"], c["dst_rows"]):
        s_pg, s_rw = _phys_page(sp, src_blocks, bs, pages_per_block,
                                page_rows)
        d_pg = c["dst_block"] * pages_per_block + dr // page_rows
        d_rw = dr % page_rows
        verify["checked"] += 1
        if verify["checked"] <= 64:
            if nz:
                # 展平单轴读（同上：避开非相邻高级索引的未注册流算子）
                a16, pr, s3 = K.shape[1], K.shape[2], K.shape[3]
                K2 = K.view(-1, s3)
                offs = torch.arange(a16, device=K.device) * pr
                fs = (torch.tensor([s_pg * a16 * pr + s_rw],
                                   device=K.device).unsqueeze(1)
                      + offs).reshape(-1)
                fd = (torch.tensor([d_pg * a16 * pr + d_rw],
                                   device=K.device).unsqueeze(1)
                      + offs).reshape(-1)
                diff = float((K2.index_select(0, fd)
                              - K2.index_select(0, fs)).abs().max())
            else:
                # 纯标量视图链读（零 kernel）：K[p] 页为连续子视图，
                # [r] 行切片后作差——原视图上的 index_select 与高级
                # 索引同险（用户构建实测异步炸 vector core）
                diff = float((K[d_pg][d_rw] - K[s_pg][s_rw]).abs().max())
            if diff > 0.01:
                verify["mismatch"] += 1
    if verify["checked"] == 0:
        verify["note"] = "seam block has no prefix rows"
    return verify


def _collect_layer_names(spec):
    """spec → {layer_idx: layer_name}（v2 映射用；无 names 时返回空）。"""
    names = {}
    fa = (spec or {}).get("full_attn") or {}
    for li, nm in zip(fa.get("layer_indices") or [],
                      fa.get("layer_names") or []):
        if nm:
            names[int(li)] = nm
    mb = (spec or {}).get("mamba") or {}
    for g in mb.get("groups") or []:
        for li, nm in zip(g.get("layer_indices") or [],
                          g.get("layer_names") or []):
            if nm:
                names[int(li)] = nm
    return names


def _pair_sig(kv):
    """(K,V) 对的紧凑签名（报错/探针取证用）。"""
    if (isinstance(kv, (list, tuple)) and len(kv) >= 2
            and hasattr(kv[0], "shape") and hasattr(kv[1], "shape")):
        return f"[{list(kv[0].shape)}, {list(kv[1].shape)}]"
    return f"<{type(kv).__name__}>"


def _pair_kind_ok(kv, kind):
    """(K,V) 对按用途校验——层错位防线的核心（错层手术会静默写坏
    相邻层缓存，比崩溃严重得多，必须当场拒绝）。

    fa：双双 4-D 且同形（910 [pages,rows,H,dim] 与 310P NZ
    [pages,dim/16,rows,16] 均满足；GDN 的 [conv,ssm]（conv 3-D）
    被拒——正是用户内部构建实测的错位形态）；
    mamba：conv 3-D、ssm 3/4-D 且槽位数一致（FA 对被拒）。
    """
    if not (isinstance(kv, (list, tuple)) and len(kv) >= 2
            and hasattr(kv[0], "shape") and hasattr(kv[1], "shape")):
        return False
    a, b = kv[0], kv[1]
    if kind == "fa":
        return (a.dim() == 4 and b.dim() == 4
                and tuple(a.shape) == tuple(b.shape))
    return (a.dim() == 3 and b.dim() in (3, 4)
            and int(a.shape[0]) == int(b.shape[0]))


def _ctx_pair(mr, li):
    """static_forward_context 按层名解析（层身份权威来源）。

    部分内部构建 kv_caches 按组拼接（位置 ≠ 层号）：raw 索引错层
    实测把 GDN conv [slots,6,2560] 当 FA K 手术；且错位命中"形状
    合法的别的 FA 层"时形状校验也拦不住——bind_kv_cache 的按名
    绑定才是与引擎侧 layer_names 对齐的唯一权威。
    """
    names = getattr(mr, "_names", None)
    ctx = getattr(mr, "_ctx", None)
    name = names.get(li) if names else None
    if not (name and ctx):
        return None
    kv = getattr(ctx.get(name), "kv_cache", None)
    return kv if isinstance(kv, (list, tuple)) else None


def _raw_pair(mr, li):
    """原生位置索引（v1 官方语义：kv_caches[li] = 第 li 层 [K,V]）。

    v2 扁平形态下项为单张量非对 → None（层身份只能走 ctx 按名）。
    """
    try:
        ent = mr.kv_caches[li]
    except Exception:  # noqa: BLE001 —— 索引失败视作不可用，由上层报错
        return None
    return ent if isinstance(ent, (list, tuple)) else None


def _resolve_pair(mr, li, kind):
    """手术层解析唯一入口：ctx 按名（权威）→ raw 位置，逐步校验。

    全部失败即报错并附候选形状签名 + 名字/ctx 可用性取证，与
    /health deep 段对照可直接定位错位结构（远程协作取证设计）。
    """
    tried = []
    for tag, kv in (("ctx", _ctx_pair(mr, li)),
                    ("raw", _raw_pair(mr, li))):
        if kv is None:
            continue
        if _pair_kind_ok(kv, kind):
            return kv
        tried.append(f"{tag}={_pair_sig(kv)}")
    name = (getattr(mr, "_names", None) or {}).get(li)
    raise RuntimeError(
        f"cache_edit: layer {li} ({kind}) unresolvable - kv_caches "
        f"misaddressing suspected (entry at {li} is not a valid "
        f"{kind} cache pair); tried={tried or 'none'} "
        f"ctx_present={bool(getattr(mr, '_ctx', None))} "
        f"name={name!r}; probe: /v1/cache/edit/health")


def _resolve_lenient(mr, li):
    """诊断端点（snapshot/compare/sample）层解析：ctx 按名 → raw，
    不做用途形状校验（诊断只读，保持旧语义兼容）。"""
    kv = _ctx_pair(mr, li)
    if kv is not None:
        return kv
    return mr.kv_caches[li]


def _fa_layers_filter(mr, fa):
    """FA 组伪影过滤（宿主构建分组实测：GDN 层 layers.0.linear_attn
    挂在 FA 组尾，且同层已在 mamba 组内——行手术数学对其无意义）。

    逐层解析：FA 形态（4-D 同形对）保留；GDN 形态（conv 3-D 对）
    剔除并双通道留痕（其 GDN 语义由 mamba 槽拷贝覆盖）；完全不可
    解析仍按真错位拒绝（防线不变）。spec 原地重写 layer_indices/
    layer_names，下游布局推导/预检/手术/自检/留痕自动一致。
    """
    if not fa or not fa.get("layer_indices"):
        return fa
    lis = list(fa["layer_indices"])
    names = list(fa.get("layer_names") or [])
    keep, keep_nm, dropped = [], [], []
    for pos, li in enumerate(lis):
        nm = names[pos] if pos < len(names) else None
        kv = _ctx_pair(mr, li)
        if kv is None:
            kv = _raw_pair(mr, li)
        if kv is not None and _pair_kind_ok(kv, "fa"):
            keep.append(li)
            keep_nm.append(nm)
        elif kv is not None and _pair_kind_ok(kv, "mamba"):
            dropped.append(f"li={li} name={nm!r} sig={_pair_sig(kv)}")
        else:
            _resolve_pair(mr, li, "fa")  # 真错位：完整取证随栈抛出
            keep.append(li)              # 竞态兜底（不期望到达）
            keep_nm.append(nm)
    if lis and not keep:
        raise RuntimeError(
            "cache_edit: no operable FA layer in spec after artifact "
            "filter - kv_caches misaddressing suspected")
    if dropped:
        line = (f"FA group artifact dropped (non-FA pair; mamba slot "
                f"surgery covers them): {'; '.join(dropped)}")
        logger.warning("cache_edit: %s", line)
        print(f"[cache_edit] {line}", file=sys.stderr, flush=True)
    fa["layer_indices"] = keep
    if names:
        fa["layer_names"] = keep_nm
    return fa


def _probe_resolution(mr, li, kind):
    """解析探测（只读，不抛）：(来源标签, 形状签名)——层错位排查的
    取证原语。来源：ctx=按名命中 / raw=位置兜底命中 /
    unresolved=全部失败（附最后候选签名）。"""
    last = "none"
    for tag, kv in (("ctx", _ctx_pair(mr, li)),
                    ("raw", _raw_pair(mr, li))):
        if kv is None:
            continue
        if _pair_kind_ok(kv, kind):
            return tag, _pair_sig(kv)
        last = f"{tag}:{_pair_sig(kv)}"
    return "unresolved", last


def _surgery_resolution_log(mr, fa, mb):
    """手术层解析计划留痕——远程环境无 health 端点时的主取证通道。

    三重保险保证必达（入图模式等极端日志配置下至少一条能出）：
      1) logger.warning（标准 logging 通道）；
      2) print 直写 stderr + flush（绕过一切 logging 配置，进程
         标准流——multiproc worker 的 stderr 与用户贴过的 ERROR
         栈同通道）；
      3) 返回 (stats, samples) 进手术回执（RPC 返回值，随响应
         返回引擎侧）。手术 RPC 经 collective_rpc 在 Python 解释
         器执行（不进 torchair 图——入图的仅 decode forward 算子
         组），Python 层日志通道天然可用。
    """
    stats = {"fa_ctx": 0, "fa_raw": 0, "fa_bad": 0,
             "mb_ctx": 0, "mb_raw": 0, "mb_bad": 0}
    samples = []
    if fa and fa.get("layer_indices"):
        lis = list(fa["layer_indices"])
        for li in lis:
            tag, sig = _probe_resolution(mr, li, "fa")
            stats[f"fa_{tag}" if f"fa_{tag}" in stats else "fa_bad"] += 1
            if li in (lis[0], lis[min(1, len(lis) - 1)], lis[-1]):
                samples.append(f"fa[{li}]={tag}:{sig}")
    if mb and mb.get("groups"):
        g0 = mb["groups"][0]
        li0 = g0["layer_indices"][0]
        tag, sig = _probe_resolution(mr, li0, "mamba")
        stats[f"mb_{tag}" if f"mb_{tag}" in stats else "mb_bad"] += 1
        samples.append(f"mb[{li0}]={tag}:{sig}")
    ctx = getattr(mr, "_ctx", None)
    names = getattr(mr, "_names", None) or {}
    line = (f"cache_edit surgery plan: ctx_present={bool(ctx)} "
            f"names={len(names)} samples=[{'; '.join(samples)}] "
            f"stats={json.dumps(stats)}")
    logger.warning("%s", line)
    print(f"[cache_edit] {line}", file=sys.stderr, flush=True)
    return stats, samples


class _MRShim:
    """model_runner 垫片：层名/ctx 解析信息承载 + 其余属性透传。

    v2（VLLM_USE_V2_MODEL_RUNNER=1）：kv_caches 为扁平 values()
    （每层每通道一项）——位置索引失效，层身份只能经
    static_forward_context 按名解析；v1（对结构）：官方语义
    kv_caches[li] = 第 li 层，但部分内部构建按组拼接（位置 ≠
    层号，实测 FA 手术错取 GDN conv）——故所有手术路径统一走
    _resolve_pair：ctx 按名优先（权威）、raw 兜底、逐步形状校验
    （_pair_kind_ok），错层当场拒绝而非静默写坏相邻层。
    """

    def __init__(self, worker, spec):
        self._raw = worker.model_runner
        names = _collect_layer_names(spec)
        ctx = None
        if names:
            ctx = getattr(getattr(self._raw, "compilation_config", None),
                         "static_forward_context", None)
        self._names = names if names else None
        self._ctx = dict(ctx) if ctx else None

    def __getattr__(self, attr):
        return getattr(object.__getattribute__(self, "_raw"), attr)


class _WorkerShim:
    """worker 垫片：model_runner 换 _MRShim，其余属性（rank 等）透传。"""

    def __init__(self, worker, spec):
        object.__setattr__(self, "_worker", worker)
        object.__setattr__(self, "model_runner", _MRShim(worker, spec))

    def __getattr__(self, attr):
        return getattr(object.__getattribute__(self, "_worker"), attr)


def cache_edit_surgery(worker, spec_json: str):
    """执行手术（本 rank 分片）。spec 由 engine-core 侧 editor 构造：
    {"delta": int, "src_blocks": {链块号: 物理块号},
     "full_attn": {"layer_indices": [3,7,...], "layer_names": [...],
                   "copies": [{"dst_block": int,
                               "src_abs": [int,...],   # 绝对源 token 号
                               "dst_rows": [int,...],  # 目标块内行号
                               "deltas": [int,...]}]},  # 旋转量（0=前缀）
     "mamba": {"groups": [{"layer_indices": [0,4,...],
                           "src_slot": int, "dst_slot": int}]}}
    """
    spec = json.loads(spec_json)
    worker = _WorkerShim(worker, spec)  # v2 垫片（v1 透传）
    mr = worker.model_runner
    _, rotary_dim = _rope_cfg(worker)
    bs = spec.get("block_size", 1536)
    src_blocks = spec["src_blocks"]  # 链块号 → 物理块号
    fa = _fa_layers_filter(mr, spec.get("full_attn"))  # FA 组伪影剔除
    mb = spec.get("mamba")

    # 层解析取证：plan 日志双通道直出 + 回执 resolve 字段（无 health
    # 端点环境的层错位定位通道；纯 CPU 元数据，零 kernel）
    resolve_stats, resolve_samples = _surgery_resolution_log(mr, fa, mb)

    page_rows, pages_per_block, nz = _surgery_preflight(
        worker, spec, fa, bs, src_blocks)

    _fa_surgery(mr, fa, src_blocks, bs, page_rows, pages_per_block, nz,
                worker, rotary_dim)
    _mamba_surgery(mr, mb)
    torch.npu.synchronize()
    verify = _verify_writeback(mr, fa, src_blocks, bs, page_rows,
                               pages_per_block, nz)  # 前缀行=源行自检
    return json.dumps({"status": "ok", "delta": spec["delta"],
                       "fa_copies": len(fa["copies"]) if fa else 0,
                       "mamba_groups": len(mb["groups"]) if mb else 0,
                       "resolve": resolve_stats,
                       "resolve_samples": resolve_samples,
                       "verify": verify})


# ---------------- 验证辅助：K/V 快照与对账（按逻辑块号键控） ----------------
_SNAP = {}


def cache_edit_snapshot(worker, spec_json: str):
    """克隆指定逻辑块的 K 与 V（attention 层）做后续对账。

    spec: {"blocks": {"<逻辑块号>": 物理块id, ...}, "layer_indices": [...],
           "layer_names": [...], "block_size": int}——layer_indices 须为
           full-attn 层（布局推导需要其 4-D K 张量）。
    """
    spec = json.loads(spec_json)
    worker = _WorkerShim(worker, spec)  # v2 垫片（v1 透传）
    mr = worker.model_runner
    bs = spec.get("block_size", 1536)
    ppb = _pages_per_block(worker, spec["layer_indices"][0], bs)
    for li in spec["layer_indices"]:
        KV = _resolve_lenient(mr, li)
        _SNAP[li] = {
            int(j): tuple(
                _block_pages(KV[t], int(b), ppb)
                for t in (0, 1))
            for j, b in spec["blocks"].items()}
    torch.npu.synchronize()
    return json.dumps({"status": "ok", "layers": len(_SNAP),
                       "blocks": sum(len(v) for v in _SNAP.values())})


def _block_pages(T, b, ppb):
    """块的页缓冲（全保守读）。v2 交错视图上的切片 clone / 单点读 /
    index_select 均与行级高级索引同险（部分构建异步炸 vector core，
    507035 同步点背锅）——逐页标量索引 + copy_（memcpy 族）为实测
    安全路径，且产出即新张量（与 clone 语义等价）。"""
    buf = torch.empty(ppb, *T.shape[1:], dtype=T.dtype, device=T.device)
    for i in range(ppb):
        buf[i].copy_(T[b * ppb + i])
    return buf


def _pages_per_block(worker, fa_layer: int, bs: int) -> int:
    """每块的 kernel 子页数（布局自适应；fa_layer 须为 full-attn 层号）。"""
    return _fa_layout_of(worker, [fa_layer], bs)[1]


class _CmpCfg(NamedTuple):
    """对账比较配置（块几何 + 容差；_compare_block/_compare_channel
    传参收敛为单对象，形参 ≤10 规约）。"""
    bs: int
    ppb: int
    page_rows: int
    tol: float
    nz: bool


def _compare_channel(cur, ref, seam, tag, cfg, dim_elems, acc):
    """单通道（K 或 V）逐行对账，累计 acc[tag+pre/suf] = [max, bad, elems]。"""
    d = (cur - ref).abs()
    for r in range(cfg.bs):
        page, row = r // cfg.page_rows, r % cfg.page_rows
        dr = d[page, row]        # 910: [1,dim]；NZ: [dim]
        a = acc.setdefault(tag + ("pre" if r < seam else "suf"),
                           [0.0, 0, 0])
        a[0] = max(a[0], float(dr.max()))
        a[1] += int((dr > cfg.tol).sum())
        a[2] += dim_elems


def _compare_block(KV, snap, j, b, seam, cfg, acc):
    """单逻辑块对账：K/V 双通道 × 前缀/后缀行的 (max, bad, elems) 累计。"""
    for t in (0, 1):
        cur = _block_pages(KV[t], b, cfg.ppb).to(torch.float32)
        ref = snap[j][t].to(torch.float32)
        if cfg.nz:
            # NZ [ppb, dim/16, rows, 16] → [ppb, rows, dim]
            #（permute 后 reshape 行主序 = 自然 dim 序，与手术口径一致）
            s1, s3 = cur.shape[1], cur.shape[3]
            cur = cur.permute(0, 2, 1, 3).reshape(cfg.ppb, -1, s1 * s3)
            ref = ref.permute(0, 2, 1, 3).reshape(cfg.ppb, -1, s1 * s3)
            dim_elems = s1 * s3
        else:
            # 910：行向量 = 头维拼接 [H, dim]（H=1 时与旧值一致）
            dim_elems = KV[t].shape[2] * KV[t].shape[-1]
        _compare_channel(cur, ref, seam, "k" if t == 0 else "v",
                         cfg, dim_elems, acc)


def cache_edit_compare(worker, spec_json: str):
    """对比当前逻辑块的 K/V（[0]/[1] 两通道）与快照。

    spec: {"blocks": {"<逻辑块号>": 物理块id},
           "seams": {"<逻辑块号>": 接缝行号},
           "layer_indices": [...], "layer_names": [...], "tol": 0.5}
    返回逐层 {k_prefix_bad, k_suffix_bad, v_prefix_bad, v_suffix_bad, ...}
    """
    spec = json.loads(spec_json)
    worker = _WorkerShim(worker, spec)  # v2 垫片（v1 透传）
    mr = worker.model_runner
    seams = {int(k): v for k, v in spec.get("seams", {}).items()}
    tol = spec.get("tol", 0.5)
    bs = spec.get("block_size", 1536)
    li0 = spec["layer_indices"][0]
    page_rows, ppb, nz = _fa_layout_of(worker, [li0], bs)
    cfg = _CmpCfg(bs=bs, ppb=ppb, page_rows=page_rows, tol=tol, nz=nz)
    out, n_cmp = {}, 0
    for li in spec["layer_indices"]:
        KV = _resolve_lenient(mr, li)
        snap = _SNAP.get(li)
        if snap is None:
            continue
        acc = {}
        for j, b in spec["blocks"].items():
            j, b = int(j), int(b)
            if j not in snap:
                continue
            n_cmp += 1
            _compare_block(KV, snap, j, b, seams.get(j, 0), cfg, acc)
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


def cache_edit_sample(worker, spec_json: str):
    """抽样 dump：当前块与快照对应行的若干维（诊断差异结构）。

    spec: {"blocks": {"<逻辑块号>": 物理块id}, "rows": [...块内行号...],
           "layer": int, "layer_names": [...]}
    """
    spec = json.loads(spec_json)
    worker = _WorkerShim(worker, spec)  # v2 垫片（v1 透传）
    mr = worker.model_runner
    li = spec["layer"]
    KV = _resolve_lenient(mr, li)
    snap = _SNAP.get(li, {})
    bs = spec.get("block_size", 1536)
    page_rows, ppb, nz = _fa_layout_of(worker, [li], bs)

    def _dims(t, page, row):
        """布局无关：读取该 (页, token) 的向量——标量页索引出连续
        子视图（零 kernel）再行切片；原视图上的 index_select 与
        高级索引同险（用户构建实测）。"""
        pg = t[page]
        if nz:
            return pg[:, row, :].reshape(-1)
        return pg[row, 0]

    out = {"layer": li, "rows": {}}
    for j, b in spec["blocks"].items():
        j, b = int(j), int(b)
        ref = snap.get(j)
        for r in spec["rows"]:
            page, row = r // page_rows, r % page_rows
            cur0 = [round(float(_dims(KV[0], b * ppb + page, row)[i]), 3)
                    for i in (0, 31, 32, 63, 200)]
            ent = {"curK": cur0}
            if ref is not None:
                rv = [round(float(_dims(ref[0], page, row)[i]), 3)
                      for i in (0, 31, 32, 63, 200)]
                ent["snapK"] = rv
                cur1 = [round(float(_dims(KV[1], b * ppb + page, row)[i]), 3)
                        for i in (0, 200)]
                ent["curV"] = cur1
                ent["snapV"] = [round(float(_dims(ref[1], page, row)[i]), 3)
                                for i in (0, 200)]
            out["rows"][f"blk{j}_r{r}"] = ent
    return json.dumps(out)
