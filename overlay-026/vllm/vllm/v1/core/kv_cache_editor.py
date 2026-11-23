# SPDX-License-Identifier: Apache-2.0
"""In-place prefix-cache surgery for hybrid models (cache edit).

对一个已完成（KV 已入前缀缓存）的会话执行 AMORTIZE 删除（纯删除语义，
契约 v2：purge-legacy-contract 已移除 marker 墓碑 / skip_blocks W 窗口 /
洞块补洞机器——现行协议只有 delete_spans 多段纯删除）：
  1. 复算原链 / 压缩链的块哈希（复用引擎的 request_block_hasher 闭包）
  2. full-attn 组：为压缩链的每个"可整块溯源"的块分配新物理块，
     构造行级拷贝计划（接缝块拆 前缀行/后缀行，后缀行 R(-Δ) 旋转）
  3. mamba 组 ×N：分配新槽，整槽拷贝最深状态快照（残影语义）
  4. worker 侧经 collective_rpc 执行张量手术
     （Ascend: vllm_ascend/worker/cache_edit_ops.py）
  5. 哈希注册（set_block_hash + map.insert），free 成"已缓存可逐出"态

之后客户端重发压缩后的 token 流即按普通 prefix-cache 路径命中。

调用通道：EngineCoreRequestType.UTILITY → EngineCore.cache_edit(payload)
→ 本模块 handle()。UTILITY 在引擎主循环线程同步执行（见
core.py::_invoke_utility_method），与调度器天然互斥、天然免空闲——
替代插件时代的 ZMQ 侧信道 + post_step drain + idle 回调机制。

功能与语义基准：cache-edit 插件（api-optimize，vLLM 0.23 端到端验证）
的 surgery_planner.py 移植；块哈希写入用 0.25 的 set_block_hash
（含累计 num_tokens，对齐 BlockPool.cache_full_blocks 语义）。

上游化备注（PR-1 候选）：request_block_hasher 的 SimpleNamespace 垫片
未来应升级为 RequestBlockHasher 的公有 hash_chain(token_ids) 方法——
当前垫片复用引擎自带的闭包（与真实请求哈希路径恒一致，零漂移风险）。
"""

import json
import time
from types import SimpleNamespace
from typing import NamedTuple

from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id


class _ReceiptStats(NamedTuple):
    """手术结果统计（_receipt 的回执原料；形参收敛为单对象传递）。"""
    avail: int
    F_C: int
    depth: int
    n_blocks: int
    n_mamba: int
    n_mamba_degraded: int
    verify: object
    deleted_tokens: int


class _SurgeryCtx(NamedTuple):
    """手术前置上下文（_surgery_ctx 产出）——原 11 项裸元组返回超
    返回值规约（≤5）且位置解包易错位，收敛为单对象命名访问。"""
    C: list              # 压缩流 token（删除 spans 后的 C'）
    spans: list          # 规范化删除区间 [(A, B), ...]
    src_of: list         # C[i] → 原流绝对 token 号（行级源定位）
    delta_of: list       # C[i] → 前移量 Δ（K 旋转量）
    deleted_tokens: int  # Σ(B−A)（回执统计）
    h_orig: list         # 原链块哈希（mamba 源定位）
    h_C: list            # 压缩链块哈希（FA 注入规划/深度对账）
    F_orig: int          # len(h_orig)
    F_C: int             # len(h_C)
    src_block_ids: list  # 可用源物理块号（worker 手术定位）
    avail: int           # 可用源深度（注入深度上限）


class _Plan:
    """手术计划累加器：两个规划器只向本对象追加，分配/释放归属
    _do_surgery 的 try/finally（异常路径不泄漏）；同时收敛规划器
    形参（≤10 规约）。"""

    def __init__(self):
        self.copies = []       # full-attn 行拷贝计划（worker spec）
        self.reg = []          # 哈希注册 (key, blk, num_tokens)
        self.new_blocks = []   # 已分配块（finally 统一释放）
        self.injected_j = []   # C' 侧已注入 full-attn 块号
        self.mamba_specs = []  # mamba 槽整槽拷贝计划
        self.mamba_degraded = []  # 源快照全失被跳过的 mamba 组（降级留痕）


def _compact_map(orig_len, spans):
    """非重叠 spans [(A, B)] → (src_of[p], delta_of[p])，p ∈ 压缩流 C'。

    src_of[p] = C' 第 p 个 token 在原流的位置；delta_of[p] = 该行需旋转
    的净平移量 = 源位置前的累计删除（前缀行 0）。旋转闭包 R(−Δ) 与多
    span 复合可加（数学文档 §1 推论：2D 旋转群交换，Δ 逐行累加）。
    （契约 v1 的 marker 插入维度已随墓碑机器移除——纯删除下与旧实现
    逐位一致。）
    """
    spans = sorted(spans)
    src_of, delta_of = [], []
    i, cumdel = 0, 0
    for A, B in spans:
        while i < A:                      # 保留区 [i, A)：源行 + 净平移
            src_of.append(i)
            delta_of.append(cumdel)
            i += 1
        cumdel += B - A                   # [A, B) 全部删除
        i = B
    while i < orig_len:
        src_of.append(i)
        delta_of.append(cumdel)
        i += 1
    return src_of, delta_of


def _build_compact(orig_ids, spans):
    """spans [(A, B)] → 压缩流 C'（与 _compact_map 的游走一致）。"""
    spans = sorted(spans)
    out, pos = [], 0
    for A, B in spans:
        out.extend(orig_ids[pos:A])
        pos = B
    out.extend(orig_ids[pos:])
    return out


def _validate_spans(spans, orig_len):
    """span 契约校验：非空、二元组、界 0<A<B<=orig_len、排序后互不重叠。

    返回规范化（tuple 化 + 排序）的 span 列表。生产路径一律 ValueError
    （assert 在 python -O 下会被剥离，禁止用于关键校验）；空 / 越界 /
    重叠 span 原先会分别演变成 IndexError / AssertionError /
    _compact_map 静默错账，这里统一前置拦截（重叠判定含相邻可触、
    交叉不可：A < 前一 span 的 B 即拒绝）。
    """
    spans = list(spans)
    if not spans:
        raise ValueError("spans must be non-empty")
    norm = []
    for s in sorted(tuple(sp) for sp in spans):
        if len(s) != 2:
            raise ValueError(f"bad span {s!r}: expected (start, end)")
        A, B = s
        if not (0 < A < B <= orig_len):
            raise ValueError(f"bad span {(A, B)}: expected "
                             f"0 < start < end <= {orig_len}")
        if norm and A < norm[-1][1]:
            raise ValueError(f"overlapping spans {norm[-1]} and {(A, B)}")
        norm.append((A, B))
    return norm


def _make_hasher_shim(token_ids):
    """构造 request_block_hasher 可食的最小请求垫片（与真实 Request 字段对齐，
    block_hashes 置空 = 从头全量重算）。"""
    return SimpleNamespace(
        block_hashes=[], all_token_ids=list(token_ids),
        num_tokens=len(token_ids), mm_features=None, mm_hashes=None,
        mm_positions=None, mm_items=None, lora_request=None, cache_salt=None,
        prompt_embeds=None)


class KVCacheEditor:
    """EngineCore 内的缓存手术规划器（单实例，引擎主循环线程串行调用）。"""

    def __init__(self, core):
        self._mkkey = make_block_hash_with_group_id
        self.core = core
        self.kcm = core.scheduler.kv_cache_manager
        self.bp = self.kcm.block_pool
        self.hasher = core.request_block_hasher
        self.mex = core.model_executor
        groups = self.kcm.kv_cache_config.kv_cache_groups
        self.bs = groups[0].kv_cache_spec.block_size
        self.fa_group_id = None
        self.fa_layers = []
        # v2 model runner（VLLM_USE_V2_MODEL_RUNNER=1）下 kv_caches 为
        # 扁平结构（层号索引失效），spec 须随行层名供 worker 侧映射。
        self.fa_layer_names = []
        self.mamba_groups = []  # [(group_id, [layer_idx...])]
        self.mamba_layer_names = {}  # {group_id: [layer_name...]}
        for gid, g in enumerate(groups):
            names = list(g.layer_names)
            idxs = [int(n.split(".layers.")[1].split(".")[0])
                    for n in names]
            if isinstance(g.kv_cache_spec, FullAttentionSpec):
                self.fa_group_id, self.fa_layers = gid, idxs
                self.fa_layer_names = names
            elif isinstance(g.kv_cache_spec, MambaSpec):
                self.mamba_groups.append((gid, idxs))
                self.mamba_layer_names[gid] = names

    # ---------------- 哈希 ----------------
    def chain_hashes(self, token_ids):
        return self.hasher(_make_hasher_shim(token_ids))

    def cached_block(self, h, gid):
        blk = self.bp.get_cached_block(h, [gid])
        return blk[0] if blk else None

    # ---------------- 手术 ----------------
    def delete_spans(self, orig_ids, spans, compact_ids=None, src_of=None,
                     delta_of=None):
        """一次手术删除多个不重叠 span（[(A,B),...]）。

        旋转按每行净平移 R(−Δ) 分解（前缀行 0 恒等），与逐段手术数学
        等价（R(−Δ₁)·R(−Δ₂) = R(−(ΣΔ))）。
        compact_ids/src_of/delta_of：API 侧重 tokenize 后的对齐结果（修
        边界 BPE 合并），缺省时退化为引擎内纯拼接（旧行为）。
        返回回执（含 compact_ids + spans）；span 非空/界内/不重叠契约
        由 _validate_spans 前置校验，违例 ValueError。
        """
        return self._do_surgery(orig_ids, spans, compact_ids, src_of,
                                delta_of)

    def _surgery_ctx(self, orig_ids, spans, compact_ids, src_of, delta_of):
        """手术前置：span 契约校验 + 压缩流 C' 与映射 + 链哈希 + 源块
        定位，产出 _SurgeryCtx 单对象（返回值 ≤5 规约）；违例
        ValueError/RuntimeError。"""
        spans = _validate_spans(spans, len(orig_ids))
        if src_of is None or delta_of is None:
            src_of, delta_of = _compact_map(len(orig_ids), spans)
        C = compact_ids if compact_ids is not None else \
            _build_compact(orig_ids, spans)
        if len(C) != len(src_of):
            raise ValueError(
                f"compact_ids/src_of misaligned: len(C)={len(C)} "
                f"!= len(src_of)={len(src_of)}")
        h_orig, h_C = self.chain_hashes(orig_ids), self.chain_hashes(C)
        F_orig, F_C = len(h_orig), len(h_C)
        src_block_ids, avail = self._locate_src_blocks(h_orig, F_orig)
        return _SurgeryCtx(
            C=C, spans=spans, src_of=src_of, delta_of=delta_of,
            deleted_tokens=sum(B - A for A, B in spans),
            h_orig=h_orig, h_C=h_C, F_orig=F_orig, F_C=F_C,
            src_block_ids=src_block_ids, avail=avail)

    def _do_surgery(self, orig_ids, spans, compact_ids=None, src_of=None,
                    delta_of=None):
        """核心手术：删除 spans 后的流 C'，行级计划 + mamba 残影 + 注册。

        orig_ids 须已完整入前缀缓存；span 契约由 _validate_spans 前置
        校验。分配全程置于 try/finally 内：两个规划器只向共享 _Plan
        累加器追加，任何一步异常已分配块均由 finally 统一释放。
        """
        ctx = self._surgery_ctx(orig_ids, spans, compact_ids, src_of,
                                delta_of)

        plan = _Plan()
        try:
            self._plan_fa_injection(ctx.h_C, ctx.F_C, ctx.spans,
                                    ctx.src_of, ctx.delta_of, ctx.avail,
                                    plan)
            self._plan_mamba_injection(ctx.h_C, ctx.h_orig, ctx.F_orig,
                                       ctx.F_C, plan)

            # ---- 全缓存 / 无缺失块：直接返回（幂等删除或压缩链已完整缓存）----
            if not plan.copies and not plan.mamba_specs:
                return self._receipt(
                    orig_ids, ctx.C, ctx.spans,
                    _ReceiptStats(ctx.avail, ctx.F_C,
                                  self._chain_depth(ctx.h_C, ctx.F_C),
                                  0, 0, 0, None, ctx.deleted_tokens),
                    already_cached=True)

            # ---- worker 张量手术 → 哈希注册（释放统一走 finally）----
            verify = self._run_worker_surgery(
                ctx.src_block_ids, plan.copies, plan.mamba_specs,
                len(orig_ids) - len(ctx.C))
            self._register_blocks(plan.reg)
        finally:
            # 异常不泄漏：正常注册后释放为"已缓存可逐出"态，异常释放回
            # 普通 free 态（already_cached 分支必空）。
            self.bp.free_blocks(plan.new_blocks)

        # ---- 注入深度对账：压缩链前缀实际已缓存的整块数 ----
        return self._receipt(
            orig_ids, ctx.C, ctx.spans,
            _ReceiptStats(ctx.avail, ctx.F_C,
                          self._chain_depth(ctx.h_C, ctx.F_C),
                          len(plan.copies), len(plan.mamba_specs),
                          len(plan.mamba_degraded), verify,
                          ctx.deleted_tokens))

    def _blk_cached(self, h_C, j):
        """压缩链第 j 块是否已注册进 full-attn 组缓存。"""
        return self.bp.cached_block_hash_to_block.get_one_block(
            self._mkkey(h_C[j], self.fa_group_id)) is not None

    def _locate_src_blocks(self, h_orig, F_orig):
        """源块定位（full-attn 组）：止于连续可用前缀，返回 (块号表, avail)。

        缺失的块（录制回复尾区未入缓存 / LRU 逐出）不硬性报错——手术
        注入深度自动受限（行级检查按 avail 深度判定可溯源），mamba 源
        本就取最深可用。整链全失才无物可做。
        """
        src_block_ids = []
        avail = 0
        for k in range(F_orig):
            blk = self.cached_block(h_orig[k], self.fa_group_id)
            if blk is None:
                break
            src_block_ids.append(blk.block_id)
            avail += 1
        if avail == 0:
            raise RuntimeError(
                "original chain fully evicted; nothing to operate on")
        return src_block_ids, avail

    def _plan_fa_injection(self, h_C, F_C, spans, src_of, delta_of, avail,
                           plan):
        """C' 的注入块规划（full-attn）——只注入缺失的块。

        已缓存块（重复删除 / 部分 LRU 逐出后残留的压缩链块）直接复
        用：既不与既有哈希冲突，也避免为已就绪内容重复分配物理块。
        结果追加进共享 plan 累加器（不在本函数内 try/finally——异常
        时已分配块由 _do_surgery 的 finally 统一释放）。
        """
        bs = self.bs
        start_j = spans[0][0] // bs
        for j in range(start_j, F_C):
            if self._blk_cached(h_C, j):
                continue  # 已缓存 → 复用（幂等重复删除），无需注入
            src_abs, dst_rows, deltas = [], [], []
            ok = True
            for p in range(j * bs, (j + 1) * bs):
                sp = src_of[p]
                if sp >= avail * bs:      # 源行超出连续可用前缀（尾区/逐出）
                    ok = False
                    break
                src_abs.append(sp)
                dst_rows.append(p % bs)
                deltas.append(delta_of[p])
            if not ok:
                break
            blk = self.bp.get_new_blocks(1)[0]
            plan.copies.append({"dst_block": blk.block_id,
                                "src_abs": src_abs,
                                "dst_rows": dst_rows,
                                "deltas": deltas})
            plan.new_blocks.append(blk)
            plan.reg.append((self._mkkey(h_C[j], self.fa_group_id), blk,
                             (j + 1) * bs))
            plan.injected_j.append(j)

    def _plan_mamba_injection(self, h_C, h_orig, F_orig, F_C, plan):
        """mamba 状态注入规划（残影：复用最深可用快照）。

        hybrid 前缀命中被 mamba 门控：C' 链上若无任何 mamba 状态则下一
        请求零命中。已缓存快照复用，这里只注入缺失的。结果追加进共享
        plan 累加器（异常释放同 _plan_fa_injection）。
        """
        if plan.injected_j:
            j_deep = max(plan.injected_j)   # C' 侧最深注入块
        elif F_C > 0:
            j_deep = F_C - 1              # 纯前缀兜底：C' 链最深整块
        else:
            j_deep = None
        if j_deep is None:
            return
        bs = self.bs
        for gid, layer_idxs in self.mamba_groups:
            mkey = self._mkkey(h_C[j_deep], gid)
            hit = self.bp.cached_block_hash_to_block.get_one_block(mkey)
            if hit is not None:
                continue  # 快照已缓存 → 复用
            src_blk = None
            # 深者优先：多次删除后当前链末块未必注册（上次手术的
            # 注入深度受限），取最深可用的状态快照（残影语义）
            for k in range(F_orig - 1, -1, -1):
                src_blk = self.cached_block(h_orig[k], gid)
                if src_blk is not None:
                    break
            if src_blk is None:
                if plan.copies:
                    # 块压力下"FA 块存活而 mamba 快照全被逐出"是上游承认
                    # 的逐出发散态（kv_cache_manager.py
                    # get_computed_blocks_for_connector docstring），32 路
                    # 并发的多段非对齐 prefill 亦无法在重算时重建快照
                    # （is_mamba_prefill_checkpoint_valid 恒 False）。此态
                    # 中断手术会使该会话删除永久失败（源快照不会回来），
                    # 跳过注入只令下一请求回退一次全量 prefill（hybrid 命中
                    # 被 mamba 门控收回，正确性无损），其后引擎在 C' 链上
                    # 重存快照自愈。降级留痕不报错。
                    plan.mamba_degraded.append(gid)
                continue  # 无源可拷则放弃注册（降级不报错）
            dst = self.bp.get_new_blocks(1)[0]
            plan.mamba_specs.append({"layer_indices": layer_idxs,
                                     "layer_names": self.mamba_layer_names.get(gid),
                                     "src_slot": src_blk.block_id,
                                     "dst_slot": dst.block_id})
            plan.new_blocks.append(dst)
            plan.reg.append((mkey, dst, (j_deep + 1) * bs))

    def _run_worker_surgery(self, src_block_ids, copies, mamba_specs, delta):
        """worker 张量手术（各 TP rank）+ 回执校验，返回 verify。

        注意：物理块号 ≠ 链上第 k 块（分配顺序决定），必须传映射表。
        """
        spec = {"delta": delta,
                "block_size": self.bs,
                "src_blocks": src_block_ids,
                "full_attn": {"layer_indices": self.fa_layers,
                              "layer_names": self.fa_layer_names,
                              "copies": copies},
                "mamba": {"groups": mamba_specs}}
        results = self.mex.collective_rpc(
            "cache_edit_surgery", args=(json.dumps(spec),))
        verify = None
        for r in (results if isinstance(results, list) else [results]):
            d = json.loads(r)
            if d.get("status") != "ok":
                raise RuntimeError(f"worker surgery failed: {r}")
            verify = d.get("verify", verify)
        return verify

    def _register_blocks(self, reg):
        """哈希注册（set_block_hash + map.insert）；释放由 _do_surgery 的
        finally 统一负责（正常/异常路径均不泄漏）。

        reg 里都是分配前已确认缺失的块（UTILITY 在引擎主循环线程串行
        执行，无并发注册竞态），直接写入即可。set_block_hash 携带累计
        num_tokens（对齐 BlockPool.cache_full_blocks 的 num_hash_tokens
        语义）。
        """
        for key, blk, nt in reg:
            blk.set_block_hash(key, nt)
            self.bp.cached_block_hash_to_block.insert(key, blk)

    def _receipt(self, orig_ids, C, spans, st, already_cached=False):
        """手术回执（幂等全缓存路径与正常路径同构，仅数值不同）。

        st：_ReceiptStats（avail/F_C/depth/n_blocks/n_mamba/verify/
        deleted_tokens）。
        """
        r = {
            "cache_deleted_input_tokens": st.deleted_tokens,
            "orig_len": len(orig_ids),
            "compact_len": len(C),
            "src_blocks_available": st.avail,
            "blocks_injected": st.n_blocks,
            "mamba_groups_injected": st.n_mamba,
            "mamba_groups_degraded": st.n_mamba_degraded,
            "verify": st.verify,
            "compact_ids": C,
            "spans": spans,
        }
        if already_cached:
            r["already_cached"] = True
        r["compact_full_blocks"] = st.F_C
        r["cached_full_blocks"] = st.depth
        return r

    def _chain_depth(self, h_C, F_C):
        """压缩链前缀实际已缓存的整块数（遇首个缺失即止）。"""
        depth = 0
        for j in range(F_C):
            if self._blk_cached(h_C, j):
                depth += 1
            else:
                break
        return depth

    # ---------------- 验证辅助 ----------------
    def block_ids_of(self, token_ids):
        """token 流的全部 full-attn 缓存块物理 id（须已缓存）。"""
        hashes = self.chain_hashes(token_ids)
        ids = []
        for h in hashes:
            blk = self.cached_block(h, self.fa_group_id)
            ids.append(blk.block_id if blk else None)
        return ids

    def uncache(self, token_ids, gids=None):
        """把 token 流注册的哈希弹出（块回普通 free 态，张量保留）。

        gids：None=全部组（缺省，向后兼容）；"fa"/"mamba"=定向组名。
        取证/确定性注入用——"mamba" 构造"FA 存活而 mamba 快照全失"
        的逐出发散态（混合模型块压力下的官方承认态，见
        kv_cache_manager.py get_computed_blocks_for_connector）。
        """
        if gids is None:
            sel = [self.fa_group_id] + [g for g, _ in self.mamba_groups]
        elif gids == "fa":
            sel = [self.fa_group_id]
        elif gids == "mamba":
            sel = [g for g, _ in self.mamba_groups]
        else:
            raise ValueError(f"bad gids {gids!r}: expected fa/mamba/None")
        hashes = self.chain_hashes(token_ids)
        n = 0
        for gid in sel:
            for h in hashes:
                blk = self.cached_block(h, gid)
                if blk is None:
                    continue
                key = self._mkkey(h, gid)
                self.bp.cached_block_hash_to_block.pop(key, blk.block_id)
                blk.reset_hash()
                n += 1
        return n

    # ---------------- op 分发（UTILITY payload）----------------
    def handle(self, msg: dict) -> dict:
        """API 侧 engine_client.cache_edit(payload) 的引擎侧实现。

        ops：probe / delete_spans / inspect / uncache / reset_cache
        （契约 v2：delete_span 单段 op 已随纯删除收敛移除）。
        """
        op = msg.get("op")
        if op == "probe":
            out = {"status": "ok", "block_size": self.bs,
                   "free_blocks": self.bp.free_block_queue.num_free_blocks,
                   "hash_map_size": len(self.bp.cached_block_hash_to_block)}
            # worker 布局探针：各 TP rank 的 kv_caches 张量形状/dtype
            # （跨环境部署诊断用——布局由 worker 侧运行时推导）。
            wr = self.mex.collective_rpc("cache_edit_probe", args=())
            out["workers"] = [json.loads(r) for r in
                              (wr if isinstance(wr, list) else [wr])]
            return out
        if op == "delete_spans":
            t0 = time.time()
            r = self.delete_spans(msg["ids"], msg["spans"],
                                  msg.get("compact_ids"),
                                  msg.get("src_of"),
                                  msg.get("delta_of"))
            r.pop("verify", None)
            r["status"] = "ok"
            r["surgery_ms"] = round((time.time() - t0) * 1000, 1)
            return r
        if op == "inspect":
            ids = msg.get("ids") or []
            blocks = self.block_ids_of(ids) if ids else []
            return {"status": "ok", "block_size": self.bs,
                    "full_blocks": len([b for b in blocks if b is not None]),
                    "chain_block_ids": blocks,
                    "hash_map_size": len(self.bp.cached_block_hash_to_block),
                    "free_blocks": self.bp.free_block_queue.num_free_blocks}
        if op == "uncache":
            return {"status": "ok",
                    "uncached_entries": self.uncache(
                        msg["ids"], msg.get("gids"))}
        if op == "reset_cache":
            if not self.bp.reset_prefix_cache():
                # 失败必须上报：此前恒返回 ok → 端点照常清注册表，
                # 留下"引擎热、注册表冷"的半复位不一致态
                return {"status": "error",
                        "error": ("reset failed: some blocks are still "
                                  "allocated (requests in flight); retry "
                                  "when the engine is idle")}
            return {"status": "ok",
                    "hash_map_size": len(self.bp.cached_block_hash_to_block),
                    "free_blocks": self.bp.free_block_queue.num_free_blocks}
        return {"status": "error", "error": f"unknown op {op!r}"}
