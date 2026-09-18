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
from types import SimpleNamespace


def _shim(token_ids):
    """构造 request_block_hasher 可食的最小请求垫片。"""
    return SimpleNamespace(
        block_hashes=[], all_token_ids=list(token_ids),
        num_tokens=len(token_ids), mm_features=None, mm_hashes=None,
        mm_positions=None, mm_items=None, lora_request=None, cache_salt=None,
        prompt_embeds=None)


class SurgeryPlanner:
    def __init__(self, core):
        from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec
        from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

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
        return self.hasher(_shim(token_ids))

    def cached_block(self, h, gid):
        blk = self.bp.get_cached_block(h, [gid])
        return blk[0] if blk else None

    # ---------------- 手术 ----------------
    def delete_span(self, orig_ids, A, B, skip_blocks=0):
        """删除 orig_ids[A:B]。orig_ids 须已完整入前缀缓存。

        skip_blocks=k（W 窗口旋钮）：跳过注入接缝后的前 k 个块 —— 这些块
        不注入哈希，后续请求自然重算（fresh KV 自动按链哈希注册），其后
        的块仍注入（旋转 AMORTIZE）。k=0 纯 AMORTIZE；k 覆盖全部后缀
        块即 EXACT 语义。

        返回回执。
        """
        assert 0 < A < B <= len(orig_ids)
        bs = self.bs
        C = orig_ids[:A] + orig_ids[B:]
        delta = B - A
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
        copies, reg, new_blocks = [], [], []
        start_j = A // bs
        for j in range(start_j + skip_blocks, F_C):
            src_abs, dst_rows, rotate = [], [], []
            ok = True
            for p in range(j * bs, (j + 1) * bs):
                sp = p if p < A else p + delta
                if sp >= avail * bs:      # 源行超出连续可用前缀（尾区/逐出）
                    ok = False
                    break
                src_abs.append(sp)
                dst_rows.append(p % bs)
                rotate.append(p >= A)
            if not ok:
                break
            blk = self.bp.get_new_blocks(1)[0]
            copies.append({"dst_block": blk.block_id,
                           "src_abs": src_abs,
                           "dst_rows": dst_rows,
                           "rotate": rotate})
            new_blocks.append(blk)
            reg.append((self._mkkey(h_C[j], self.fa_group_id), blk))

        # ---- mamba 状态注入（残影：复用最深可用快照）----
        # hybrid 前缀命中被 mamba 门控：C 链上若无任何已注册的 mamba 状态，
        # 下一请求零命中——即使 full-attn 纯前缀块全部在缓存（实测：
        # 删除靠会话尾部的段时 start_j ≥ F_C → copies=0 → 旧代码跳过
        # mamba 注册 → 压缩流完全丢失前缀命中）。因此 copies=0 且非
        # W 窗口（mini-prefill 会自行注册）时，也必须在 C 链最深块
        # 注册一份 mamba 快照（源取原链最深可用快照 = 残影语义）。
        if copies:
            j_deep = start_j + skip_blocks + len(copies) - 1  # C 侧最深注入块
        elif skip_blocks == 0 and F_C > 0:
            j_deep = F_C - 1  # 纯前缀场景兜底：C 链最深整块
        else:
            j_deep = None  # W 窗口：mini-prefill 重算并自行注册
        mamba_specs = []
        if j_deep is not None:
            for gid, layer_idxs in self.mamba_groups:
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
                reg.append((self._mkkey(h_C[j_deep], gid), dst))

        # ---- worker 张量手术（4 rank）----
        # 注意：物理块号 ≠ 链上第 k 块（分配顺序决定），必须传映射表
        spec = {"delta": delta,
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
        for key, blk in reg:
            blk.block_hash = key
            self.bp.cached_block_hash_to_block.insert(key, blk)
        self.bp.free_blocks(new_blocks)

        return {
            "cache_deleted_input_tokens": delta,
            "orig_len": len(orig_ids),
            "compact_len": len(C),
            "src_blocks_available": avail,
            "blocks_injected": len(copies),
            "blocks_skipped": skip_blocks,
            "mamba_groups_injected": len(mamba_specs),
            "expected_hit_tokens": (
                (start_j + skip_blocks + len(copies)) * bs if copies
                else min(start_j + skip_blocks, F_C) * bs if skip_blocks
                else F_C * bs),
            "verify": verify,
            "compact_ids": C,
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
