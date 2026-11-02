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

from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id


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
        self.mamba_groups = []  # [(group_id, [layer_idx...])]
        for gid, g in enumerate(groups):
            idxs = [int(n.split(".layers.")[1].split(".")[0])
                    for n in g.layer_names]
            if isinstance(g.kv_cache_spec, FullAttentionSpec):
                self.fa_group_id, self.fa_layers = gid, idxs
            elif isinstance(g.kv_cache_spec, MambaSpec):
                self.mamba_groups.append((gid, idxs))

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
        返回回执（含 compact_ids + spans）。
        """
        return self._do_surgery(orig_ids, [tuple(s) for s in spans],
                                compact_ids, src_of, delta_of)

    def _do_surgery(self, orig_ids, spans, compact_ids=None, src_of=None,
                    delta_of=None):
        """核心手术：删除 spans 后的流 C'，行级计划 + mamba 残影 + 注册。

        orig_ids 须已完整入前缀缓存。
        """
        bs = self.bs
        spans = sorted(spans)
        for A, B in spans:
            assert 0 < A < B <= len(orig_ids), f"bad span {(A, B)}"
        if src_of is None or delta_of is None:
            src_of, delta_of = _compact_map(len(orig_ids), spans)
        C = compact_ids if compact_ids is not None else \
            _build_compact(orig_ids, spans)
        assert len(C) == len(src_of)
        deleted_tokens = sum(B - A for A, B in spans)
        h_orig = self.chain_hashes(orig_ids)
        h_C = self.chain_hashes(C)
        F_orig, F_C = len(h_orig), len(h_C)

        def _blk_cached(j):
            return self.bp.cached_block_hash_to_block.get_one_block(
                self._mkkey(h_C[j], self.fa_group_id)) is not None

        # 源块定位（full-attn 组）：止于连续可用前缀。缺失的块（录制回复
        # 尾区未入缓存 / LRU 逐出）不硬性报错——手术注入深度自动受限
        # （行级检查按 avail 深度判定可溯源），mamba 源本就取最深可用。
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

        # ---- C' 的注入块（full-attn）----
        # 已缓存块（重复删除 / 部分 LRU 逐出后残留的压缩链块）直接复用：只注入
        # 缺失块，既不与既有哈希冲突，也避免为已就绪内容重复分配物理块。
        copies, reg, new_blocks = [], [], []
        injected_j = []
        start_j = spans[0][0] // bs
        for j in range(start_j, F_C):
            if _blk_cached(j):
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
            copies.append({"dst_block": blk.block_id,
                           "src_abs": src_abs,
                           "dst_rows": dst_rows,
                           "deltas": deltas})
            new_blocks.append(blk)
            reg.append((self._mkkey(h_C[j], self.fa_group_id), blk,
                        (j + 1) * bs))
            injected_j.append(j)

        # ---- mamba 状态注入（残影：复用最深可用快照）----
        # hybrid 前缀命中被 mamba 门控：C' 链上若无任何 mamba 状态则下一请求
        # 零命中。已缓存快照复用，这里只注入缺失的。
        if injected_j:
            j_deep = max(injected_j)      # C' 侧最深注入块
        elif F_C > 0:
            # 纯前缀兜底：C' 链最深整块
            j_deep = F_C - 1
        else:
            j_deep = None
        mamba_specs = []
        if j_deep is not None:
            for gid, layer_idxs in self.mamba_groups:
                mkey = self._mkkey(h_C[j_deep], gid)
                if self.bp.cached_block_hash_to_block.get_one_block(mkey) is not None:
                    continue  # 快照已缓存 → 复用
                src_blk = None
                # 深者优先：多次删除后当前链末块未必注册（上次手术的
                # 注入深度受限），取最深可用的状态快照（残影语义）
                for k in range(F_orig - 1, -1, -1):
                    src_blk = self.cached_block(h_orig[k], gid)
                    if src_blk is not None:
                        break
                if src_blk is None:
                    if copies:
                        raise RuntimeError(f"mamba state block missing (g{gid})")
                    continue  # 纯前缀兜底路径：无源可拷则放弃注册（降级不报错）
                dst = self.bp.get_new_blocks(1)[0]
                mamba_specs.append({"layer_indices": layer_idxs,
                                    "src_slot": src_blk.block_id,
                                    "dst_slot": dst.block_id})
                new_blocks.append(dst)
                reg.append((mkey, dst, (j_deep + 1) * bs))

        # ---- 全缓存 / 无缺失块：直接返回（幂等删除或压缩链已完整缓存）----
        if not copies and not mamba_specs:
            self.bp.free_blocks(new_blocks)
            depth = self._chain_depth(h_C, F_C)
            return {
                "cache_deleted_input_tokens": deleted_tokens,
                "orig_len": len(orig_ids),
                "compact_len": len(C),
                "src_blocks_available": avail,
                "blocks_injected": 0,
                "mamba_groups_injected": 0,
                "verify": None,
                "compact_ids": C,
                "spans": spans,
                "already_cached": True,
                "compact_full_blocks": F_C,
                "cached_full_blocks": depth,
            }

        # ---- worker 张量手术（各 TP rank）----
        # 注意：物理块号 ≠ 链上第 k 块（分配顺序决定），必须传映射表
        spec = {"delta": len(orig_ids) - len(C),
                "block_size": bs,
                "src_blocks": src_block_ids,
                "full_attn": {"layer_indices": self.fa_layers,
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

        # ---- 哈希注册 + 释放为已缓存态 ----
        # reg 里都是分配前已确认缺失的块（UTILITY 在引擎主循环线程串行执行，
        # 无并发注册竞态），直接写入即可。set_block_hash 携带累计 num_tokens
        # （对齐 BlockPool.cache_full_blocks 的 num_hash_tokens 语义）。
        for key, blk, nt in reg:
            blk.set_block_hash(key, nt)
            self.bp.cached_block_hash_to_block.insert(key, blk)
        self.bp.free_blocks(new_blocks)

        # ---- 注入深度对账：压缩链前缀实际已缓存的整块数 ----
        # 手术只能从源链完整块取行，压缩链末块若需源链部分块区域则放弃注入
        # （深度 < F_C）。
        depth = self._chain_depth(h_C, F_C)

        return {
            "cache_deleted_input_tokens": deleted_tokens,
            "orig_len": len(orig_ids),
            "compact_len": len(C),
            "src_blocks_available": avail,
            "blocks_injected": len(copies),
            "mamba_groups_injected": len(mamba_specs),
            "verify": verify,
            "compact_ids": C,
            "spans": spans,
            "compact_full_blocks": F_C,
            "cached_full_blocks": depth,
        }

    def _chain_depth(self, h_C, F_C):
        """压缩链前缀实际已缓存的整块数（遇首个缺失即止）。"""
        depth = 0
        for j in range(F_C):
            if self.bp.cached_block_hash_to_block.get_one_block(
                    self._mkkey(h_C[j], self.fa_group_id)) is not None:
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

    def uncache(self, token_ids):
        """把 token 流注册的哈希全部弹出（块回普通 free 态，张量保留）。"""
        hashes = self.chain_hashes(token_ids)
        gids = [self.fa_group_id] + [g for g, _ in self.mamba_groups]
        n = 0
        for gid in gids:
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
                    "uncached_entries": self.uncache(msg["ids"])}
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
