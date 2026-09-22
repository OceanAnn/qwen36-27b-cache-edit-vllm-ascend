# SPDX-License-Identifier: Apache-2.0
"""Engine-core side surgery planner (runs in the in-proc EngineCore process).

对一个已完成（KV 已入前缀缓存）的会话执行 AMORTIZE 删除：
  1. 复算原链 / 压缩链的块哈希（复用 vLLM 的 request_block_hasher）
  2. full-attn 组：为压缩链的每个"可整块溯源"的块分配新物理块，
     构造行级拷贝计划（接缝块拆 前缀行/后缀行，后缀行 R(-Δ) 旋转）
  3. mamba 组 ×3：分配新槽，整槽拷贝最深状态快照（残影）
  4. worker 侧经 collective_rpc 执行张量手术
  5. 哈希注册（blk.block_hash + map.insert），free 成"已缓存可逐出"态

之后客户端重发压缩后的 token 流即按普通 prefix-cache 路径命中。
"""

import json

from . import compat


class SpanError(ValueError):
    """span 坐标非法（起点为 prompt 首 token / 逆序 / 越界）。

    ValueError 子类：serving 层既有异常映射（ValueError → 400）天然覆盖，
    不落入手术失败 RuntimeError → 409 分支。
    """


def _compact_map(orig_len, spans):
    """非重叠 span [A,B) → (src_of[p], delta_of[p])，p ∈ 压缩流 C。

    src_of[p] = C 第 p 个 token 在原流的位置；delta_of[p] = 该位置之前
    已删除的 token 总数（= 该行需旋转的 R(-Δ) 量；前缀行 delta=0）。
    """
    is_del = [False] * orig_len
    for A, B in spans:
        for i in range(A, B):
            is_del[i] = True
    src_of, delta_of = [], []
    cumdel = 0
    for i in range(orig_len):
        if is_del[i]:
            cumdel += 1
        else:
            src_of.append(i)
            delta_of.append(cumdel)
    return src_of, delta_of


class SurgeryPlanner:
    def __init__(self, core):
        FullAttentionSpec, MambaSpec = compat.get_kv_cache_specs()

        self._mkkey = compat.get_block_hash_factory()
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
        return self.hasher(compat.make_hasher_shim(token_ids))

    def cached_block(self, h, gid):
        blk = self.bp.get_cached_block(h, [gid])
        return blk[0] if blk else None

    # ---------------- 手术 ----------------
    def delete_span(self, orig_ids, A, B, skip_blocks=0):
        """删除 orig_ids[A:B]（单段）。返回回执。兼容入口。"""
        return self._do_surgery(orig_ids, [(A, B)], skip_blocks)

    def delete_spans(self, orig_ids, spans, skip_blocks=0):
        """一次手术删除多个不重叠 span（[(A,B),...]），接缝注入数收窄为 1。

        旋转按复合 R(−ΣΔ) 逐行分解（每行带累计删除量 delta，前缀行 delta=0
        恒等），与逐段手术数学等价（R(−Δ₁)·R(−Δ₂) = R(−(ΣΔ))）。返回回执
        （含 compact_ids + spans）。
        """
        return self._do_surgery(orig_ids, [tuple(s) for s in spans],
                                skip_blocks)

    def _do_surgery(self, orig_ids, spans, skip_blocks=0):
        """核心手术：删除 spans 后压缩流 C，行级计划 + mamba 残影 + 注册。

        orig_ids 须已完整入前缀缓存。skip_blocks=k（W 窗口旋钮）：跳过注入
        接缝后的前 k 个块（后续请求自然重算）；k=0 纯 AMORTIZE。
        """
        bs = self.bs
        spans = sorted(spans)
        for A, B in spans:
            if not 0 < A < B <= len(orig_ids):
                raise SpanError(
                    f"invalid span ({A}, {B}): 需要 0 < A < B <= "
                    f"{len(orig_ids)}"
                    + ("（v1 不支持删除从 prompt 首 token 开始的段）"
                       if A == 0 else
                       "（span 为空或逆序）" if B <= A else
                       "（span 越界）"))
        src_of, delta_of = _compact_map(len(orig_ids), spans)
        C = [orig_ids[i] for i in src_of]
        total_delta = len(orig_ids) - len(C)
        h_orig = self.chain_hashes(orig_ids)
        h_C = self.chain_hashes(C)
        F_orig, F_C = len(h_orig), len(h_C)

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

        # ---- C 的注入块（full-attn）----
        # 已缓存块（重复删除 / 部分 LRU 逐出后残留的压缩链块）直接复用：只注入
        # 缺失块，既不与既有哈希冲突，也避免为已就绪内容重复分配物理块。
        copies, reg, new_blocks = [], [], []
        injected_j = []
        start_j = spans[0][0] // bs
        for j in range(start_j + skip_blocks, F_C):
            key = self._mkkey(h_C[j], self.fa_group_id)
            if self.bp.cached_block_hash_to_block.get_one_block(key) is not None:
                continue  # 已缓存 → 复用，无需注入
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
            reg.append((key, blk))
            injected_j.append(j)

        # ---- mamba 状态注入（残影：复用最深可用快照）----
        # hybrid 前缀命中被 mamba 门控：C 链上若无任何 mamba 状态则下一请求
        # 零命中。已缓存快照复用，这里只注入缺失的。
        if injected_j:
            j_deep = max(injected_j)      # C 侧最深注入块
        elif skip_blocks == 0 and F_C > 0:
            j_deep = F_C - 1              # 纯前缀场景兜底：C 链最深整块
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
                reg.append((mkey, dst))

        # ---- 全缓存 / 无缺失块：直接返回（幂等删除或压缩链已完整缓存）----
        if not copies and not mamba_specs:
            self.bp.free_blocks(new_blocks)
            return {
                "cache_deleted_input_tokens": total_delta,
                "orig_len": len(orig_ids),
                "compact_len": len(C),
                "src_blocks_available": avail,
                "blocks_injected": 0,
                "blocks_skipped": skip_blocks,
                "mamba_groups_injected": 0,
                "verify_checked_rows": 0,
                "verify_mismatch": 0,
                "verify_coverage": "none (no tensor surgery)",
                "compact_ids": C,
                "spans": spans,
                "already_cached": True,
                "compact_full_blocks": F_C,
                "cached_full_blocks": F_C,
            }

        # ---- worker 张量手术（4 rank）----
        # 注意：物理块号 ≠ 链上第 k 块（分配顺序决定），必须传映射表
        spec = {"delta": total_delta,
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
        # reg 里都是分配前已确认缺失的块（引擎主循环单线程，无并发注册竞态），
        # 直接写入即可。
        for key, blk in reg:
            blk.block_hash = key
            self.bp.cached_block_hash_to_block.insert(key, blk)
        self.bp.free_blocks(new_blocks)

        # ---- 注入深度对账：压缩链前缀实际已缓存的整块数 ----
        # 手术只能从源链完整块取行，压缩链末块若需源链部分块区域则放弃注入
        # （深度 < F_C）。独立端点删除后无重发兜底，API 侧据此触发补算，
        # 否则连续删除时 avail 逐轮缩水（级联）直至 409。
        depth = 0
        for j in range(F_C):
            if self.bp.cached_block_hash_to_block.get_one_block(
                    self._mkkey(h_C[j], self.fa_group_id)) is not None:
                depth += 1
            else:
                break

        return {
            "cache_deleted_input_tokens": total_delta,
            "orig_len": len(orig_ids),
            "compact_len": len(C),
            "src_blocks_available": avail,
            "blocks_injected": len(copies),
            "blocks_skipped": skip_blocks,
            "mamba_groups_injected": len(mamba_specs),
            # 写回自检摘要（worker 侧诊断性抽样，范围随回执披露）
            "verify_checked_rows": (verify or {}).get("checked", 0),
            "verify_mismatch": (verify or {}).get("mismatch", 0),
            "verify_coverage": (verify or {}).get(
                "coverage", "unavailable"),
            "compact_ids": C,
            "spans": spans,
            "compact_full_blocks": F_C,
            "cached_full_blocks": depth,
        }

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
