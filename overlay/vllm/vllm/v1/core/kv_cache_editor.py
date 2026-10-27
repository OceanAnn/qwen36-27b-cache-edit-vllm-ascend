# SPDX-License-Identifier: Apache-2.0
"""In-place prefix-cache surgery for hybrid models (cache edit).

对一个已完成（KV 已入前缀缓存）的会话执行 AMORTIZE 删除：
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


def _compact_map(orig_len, edits):
    """非重叠 edits [(A, B, marker_ids)] → (src_of[p], delta_of[p])，p ∈ 替换流 C'。

    marker_ids 为空/None 即纯删除（与旧实现逐位一致）。src_of[p] = C'
    第 p 个 token 在原流的位置（marker 位置 = None）；delta_of[p] = 该行
    需旋转的净平移量 = 源位置前的累计删除 − 累计插入（前缀行 0，marker
    行 0 且永不注入）。旋转闭包 R(−(Δ−L)) 与多 span 复合同理（数学
    文档 §1 推论：群元素乘法可交换，插入只改变每行的净平移量）。
    """
    edits = sorted((a, b, tuple(m or ())) for a, b, m in edits)
    src_of, delta_of = [], []
    i, cumdel, cumins = 0, 0, 0
    for A, B, marker in edits:
        while i < A:                      # 保留区 [i, A)：源行 + 净平移
            src_of.append(i)
            delta_of.append(cumdel - cumins)
            i += 1
        cumdel += B - i                   # [A, B) 全部删除
        i = B
        src_of.extend([None] * len(marker))   # marker 行：无源、不旋转
        delta_of.extend([0] * len(marker))
        cumins += len(marker)
    while i < orig_len:
        src_of.append(i)
        delta_of.append(cumdel - cumins)
        i += 1
    return src_of, delta_of


def _build_compact(orig_ids, edits):
    """edits [(A, B, marker_ids)] → 替换流 C'（与 _compact_map 的游走一致）。"""
    out, pos = [], 0
    for A, B, marker in edits:
        out.extend(orig_ids[pos:A])
        out.extend(marker or ())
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
    def delete_span(self, orig_ids, A, B, skip_blocks=0, marker_ids=None):
        """删除 orig_ids[A:B]（单段）；marker_ids 非空时原位替换为墓碑
        标记 token（替换语义，净平移旋转）。返回回执。兼容入口。"""
        return self._do_surgery(orig_ids, [(A, B)], skip_blocks,
                                [marker_ids] if marker_ids is not None
                                else None)

    def delete_spans(self, orig_ids, spans, skip_blocks=0, markers=None):
        """一次手术删除多个不重叠 span（[(A,B),...]），接缝注入数收窄为 1。
        markers 与 spans 一一对应（None = 该段纯删除）。

        旋转按每行净平移 R(−(Δ−L)) 分解（前缀行 0 恒等，marker 行不注入），
        与逐段手术数学等价（R(−Δ₁)·R(−Δ₂) = R(−(ΣΔ))；插入只改净平移量）。
        返回回执（含 compact_ids + spans + hole_blocks）。
        """
        return self._do_surgery(
            orig_ids, [tuple(s) for s in spans], skip_blocks, markers)

    def _do_surgery(self, orig_ids, spans, skip_blocks=0, markers=None):
        """核心手术：删除/替换 spans 后的流 C'，行级计划 + mamba 残影 + 注册。

        orig_ids 须已完整入前缀缓存。skip_blocks=k（W 窗口旋钮）：跳过注入
        接缝后的前 k 个块（后续请求自然重算）；k=0 纯 AMORTIZE。
        markers：每段的墓碑 token 序列（None=纯删除）。含 marker 的块为
        **洞块**（新内容无源可拷）——跳过注入，回执 hole_blocks 交由
        API 侧 mini-prefill 精确重算（复用 W 窗口机制）。
        """
        bs = self.bs
        spans = sorted(spans)
        for A, B in spans:
            assert 0 < A < B <= len(orig_ids), f"bad span {(A, B)}"
        markers = list(markers) if markers else [None] * len(spans)
        if len(markers) != len(spans):
            raise ValueError("markers/spans length mismatch")
        edits = []
        for (A, B), m in sorted(zip(spans, markers), key=lambda p: p[0]):
            edits.append((A, B, [int(x) for x in m] if m else []))
        src_of, delta_of = _compact_map(len(orig_ids), edits)
        C = _build_compact(orig_ids, edits)
        assert len(C) == len(src_of)
        deleted_tokens = sum(B - A for A, B, _ in edits)
        marker_tokens = sum(len(mk) for _, _, mk in edits)
        h_orig = self.chain_hashes(orig_ids)
        h_C = self.chain_hashes(C)
        F_orig, F_C = len(h_orig), len(h_C)

        def _blk_cached(j):
            return self.bp.cached_block_hash_to_block.get_one_block(
                self._mkkey(h_C[j], self.fa_group_id)) is not None

        # 洞块：块内含 marker token（新内容）→ 不可行级注入，需 mini-prefill
        hole_js = set()
        for j in range(F_C):
            lo, hi = j * bs, min((j + 1) * bs, len(C))
            if any(src_of[p] is None for p in range(lo, hi)):
                hole_js.add(j)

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
        start_j = edits[0][0] // bs
        for j in range(start_j + skip_blocks, F_C):
            if _blk_cached(j):
                continue  # 已缓存 → 复用（含幂等墓碑的洞块），无需注入
            if j in hole_js:
                continue  # 洞块 → 跳过注入，继续评估更深块（mini-prefill 重算）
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

        # 待补洞块（未缓存的洞；W 窗口内的洞由 W mini-prefill 顺带覆盖）
        pending_holes = sorted(
            j for j in hole_js
            if j >= start_j + skip_blocks and not _blk_cached(j))

        # ---- mamba 状态注入（残影：复用最深可用快照）----
        # hybrid 前缀命中被 mamba 门控：C' 链上若无任何 mamba 状态则下一请求
        # 零命中。已缓存快照复用，这里只注入缺失的。
        if injected_j:
            j_deep = max(injected_j)      # C' 侧最深注入块（必非洞块）
        elif skip_blocks == 0 and F_C > 0:
            # 纯前缀兜底：C' 链最深整块；墓碑场景避开洞块（洞块将由
            # mini-prefill 的请求结束注册自行落快照，预注册会同键冲突）
            j_deep = next((j for j in range(F_C - 1, -1, -1)
                           if j not in hole_js), None)
        else:
            j_deep = None                 # W 窗口：mini-prefill 重算并自行注册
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
                "blocks_skipped": skip_blocks,
                "mamba_groups_injected": 0,
                "verify": None,
                "compact_ids": C,
                "spans": spans,
                "already_cached": not pending_holes,
                "compact_full_blocks": F_C,
                "cached_full_blocks": depth,
                "hole_blocks": pending_holes,
                "marker_tokens": marker_tokens,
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
        # （深度 < F_C）。洞块尚未 mini-prefill 时深度止于首个洞块——
        # API 侧补洞后此值自然恢复（repair_tail 判定按补洞后口径）。
        depth = self._chain_depth(h_C, F_C)

        return {
            "cache_deleted_input_tokens": deleted_tokens,
            "orig_len": len(orig_ids),
            "compact_len": len(C),
            "src_blocks_available": avail,
            "blocks_injected": len(copies),
            "blocks_skipped": skip_blocks,
            "mamba_groups_injected": len(mamba_specs),
            "verify": verify,
            "compact_ids": C,
            "spans": spans,
            "compact_full_blocks": F_C,
            "cached_full_blocks": depth,
            "hole_blocks": pending_holes,
            "marker_tokens": marker_tokens,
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

        ops：probe / delete_span / delete_spans / inspect / uncache /
        reset_cache（与插件时代 ZMQ 协议同构，多一层 status 包装）。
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
        if op == "delete_span":
            t0 = time.time()
            r = self.delete_span(msg["ids"], msg["A"], msg["B"],
                                 skip_blocks=int(msg.get("skip_blocks") or 0),
                                 marker_ids=msg.get("marker"))
            r.pop("verify", None)
            r["status"] = "ok"
            r["surgery_ms"] = round((time.time() - t0) * 1000, 1)
            return r
        if op == "delete_spans":
            t0 = time.time()
            r = self.delete_spans(msg["ids"], msg["spans"],
                                  skip_blocks=int(msg.get("skip_blocks") or 0),
                                  markers=msg.get("markers"))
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
            self.bp.reset_prefix_cache()
            return {"status": "ok",
                    "hash_map_size": len(self.bp.cached_block_hash_to_block),
                    "free_blocks": self.bp.free_block_queue.num_free_blocks}
        return {"status": "error", "error": f"unknown op {op!r}"}
