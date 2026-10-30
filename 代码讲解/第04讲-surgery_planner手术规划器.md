# 第 4 讲：surgery_planner.py —— 手术规划器（算法核心）

> 对应文件：`cache_edit_plugin/surgery_planner.py`（342 行）
> 前置知识：第 1 讲（哈希链/两层架构）、第 2 讲（链与 span 坐标）
> 运行位置：**EngineCore 子进程内**（不在 API 进程！）由 serving 的 ZMQ 命令通道触发
> 本讲地位：删除手术的**大脑**——它不动张量，它只计算出"该怎么动"，然后交给 worker 执行

---

## 4.1 全景：一次手术的七个步骤（docstring 4-12 行）

```
1. 复算原链/压缩链的块哈希（复用 vLLM 的 request_block_hasher）
2. full-attn 组：为压缩链每个"可整块溯源"的块分配新物理块，构造行级拷贝计划
   （接缝块拆前缀行/后缀行，后缀行 R(-Δ) 旋转）
3. mamba 组 ×3：分配新槽，整槽拷贝最深状态快照（残影）
4. worker 侧经 collective_rpc 执行张量手术
5. 哈希注册（blk.block_hash + map.insert），free 成"已缓存可逐出"态
→ 之后客户端重发压缩后的 token 流，按普通 prefix-cache 路径命中
```

先记住三个名字：

| 名字 | 含义 |
|---|---|
| `orig_ids` | 原始 token 流（手术靶子，已完整入前缀缓存） |
| `C`（compact） | 手术后的压缩流（删除/替换后的新 token 序列） |
| span `(A, B)` | 要删除的区间，原流坐标（A 含 B 不含） |

## 4.2 _compact_map —— 压缩流的坐标系（20-46 行，全文件数学核心）

### 输出两张表

```python
def _compact_map(orig_len, edits):
    """非重叠 edits [(A, B, marker_ids)] → (src_of[p], delta_of[p])"""
```

对压缩流 C' 的**每个位置 p** 生成两个值：

- `src_of[p]`：C' 第 p 个 token 在**原流**的位置（marker token 为 `None`——它是新内容，没有源）
- `delta_of[p]`：这一行需要旋转的**净平移量**（源位置前的累计删除 − 累计插入）

### 逐步走一遍（例子）

原流 10 个 token，删除 (3,6)，插入 2 个墓碑 marker：

```
原流:      t0 t1 t2 [t3 t4 t5] t6 t7 t8 t9        删 3 个，插 2 个
压缩流 C': t0 t1 t2  M  M  t6 t7 t8 t9            （9 个）
位置 p:     0  1  2  3  4  5  6  7  8
```

| p | src_of | delta_of | 解释 |
|---|---|---|---|
| 0,1,2 | 0,1,2 | 0,0,0 | 前缀行：前面的删插还没发生，不动 |
| 3,4 | None,None | 0,0 | marker 行：新内容，无源、永不旋转 |
| 5 | 6 | **1** | t6 左移了 1 位（删 3 插 2，净平移 3−2=1） |
| 6,7,8 | 7,8,9 | 1,1,1 | 同上 |

**delta_of 就是这一行的 RoPE 校正量**：t6 原来在位置 6，现在在位置 5，它的 K 向量带的是旧位置的旋转 → 需要转回来 R(−1)。多个 span 时每行的 delta 是"到它为止"的累计值——这正是数学文档 §1 的群性质（旋转可交换、可累加）。

### 代码怎么走（单遍线性扫描）

```python
    edits = sorted((a, b, tuple(m or ())) for a, b, m in edits)
    src_of, delta_of = [], []
    i, cumdel, cumins = 0, 0, 0
    for A, B, marker in edits:
        while i < A:                      # 保留区 [i, A)：源行 + 当前净平移
            src_of.append(i)
            delta_of.append(cumdel - cumins)
            i += 1
        cumdel += B - i                   # [A, B) 全部删除
        i = B                             # 游标跳过被删区
        src_of.extend([None] * len(marker))   # marker 行
        delta_of.extend([0] * len(marker))
        cumins += len(marker)
    while i < orig_len:                   # 尾部保留区
        src_of.append(i)
        delta_of.append(cumdel - cumins)
        i += 1
```

三状态游标 `i` 扫一遍原流，两个累计器 `cumdel/cumins` 随编辑推进。O(N) 单遍，没有任何二次循环。

`_build_compact`（49-57 行）用**同样的游走顺序**拼出 C' 本身——两个函数必须保持同步（代码里用 `assert len(C) == len(src_of)` 守护）。

## 4.3 __init__ —— 从引擎里挖出所有依赖（61-81 行）

```python
    def __init__(self, core):
        FullAttentionSpec, MambaSpec = compat.get_kv_cache_specs()
        self._mkkey = compat.get_block_hash_factory()
        self.core = core
        self.kcm = core.scheduler.kv_cache_manager
        self.bp = self.kcm.block_pool
        self.hasher = core.request_block_hasher
        self.mex = core.model_executor
        groups = self.kcm.kv_cache_config.kv_cache_groups
        self.bs = groups[0].kv_cache_spec.block_size          # 1536
        self.fa_group_id = None
        self.fa_layers = []
        self.mamba_groups = []   # [(group_id, [layer_idx...])]
        for gid, g in enumerate(groups):
            idxs = [int(n.split(".layers.")[1].split(".")[0])
                    for n in g.layer_names]
            if isinstance(g.kv_cache_spec, FullAttentionSpec):
                self.fa_group_id, self.fa_layers = gid, idxs
            elif isinstance(g.kv_cache_spec, MambaSpec):
                self.mamba_groups.append((gid, idxs))
```

拿着 EngineCore 实例（serving 侧钩进来时传入），一次性抓全：

- `kcm`（KV 缓存管理器）→ `bp`（**块池**：分配/释放/哈希查询的中央机构）
- `hasher`：vLLM 的块哈希计算函数（吃第 1 讲讲的垫片）
- `mex`：模型执行器（`collective_rpc` 的入口，通向 4 个 worker）
- 然后把缓存组**分类**：full-attn 组（16 层，3/7/.../63）vs mamba 组（48 层，实际有 3 个组）。层名形如 `"model.layers.3.self_attn..."`，字符串切割取层号
- 两类组走完全不同的手术路径（行级拷贝 vs 整槽拷贝），所以必须先分类

## 4.4 哈希与查询辅助（84-89 行）

```python
    def chain_hashes(self, token_ids):
        return self.hasher(compat.make_hasher_shim(token_ids))
```

任意 token 流 → 块哈希列表（每块一个哈希，链式）。垫片技术在第 1 讲讲过。

```python
    def cached_block(self, h, gid):
        blk = self.bp.get_cached_block(h, [gid])
        return blk[0] if blk else None
```

问块池："这个哈希（在组 gid 里）有缓存块吗？" 手术的"源块定位"和"幂等判断"都靠它。

## 4.5 两个入口（92-108 行）

```python
    def delete_span(self, orig_ids, A, B, skip_blocks=0, marker_ids=None):
        return self._do_surgery(orig_ids, [(A, B)], skip_blocks, ...)

    def delete_spans(self, orig_ids, spans, skip_blocks=0, markers=None):
        return self._do_surgery(orig_ids, [tuple(s) for s in spans], skip_blocks, markers)
```

- `delete_span`：单段删除（`marker_ids` 非空 = 墓碑替换语义）
- `delete_spans`：**一次手术删多个不重叠段**——接缝注入数收窄为 1（多段只付一次接缝成本），数学上与逐段手术等价（R(−Δ₁)·R(−Δ₂) = R(−ΣΔ)，旋转群可加）
- `skip_blocks`：W 窗口旋钮（见 4.6 第 2 步）

## 4.6 _do_surgery —— 核心手术逐段（110-305 行）

### 第 0 步：校验与准备（119-135 行）

```python
        bs = self.bs
        spans = sorted(spans)
        for A, B in spans:
            assert 0 < A < B <= len(orig_ids), f"bad span {(A, B)}"
        ...
        src_of, delta_of = _compact_map(len(orig_ids), edits)
        C = _build_compact(orig_ids, edits)
        deleted_tokens = sum(B - A for A, B, _ in edits)
        marker_tokens = sum(len(mk) for _, _, mk in edits)
        h_orig = self.chain_hashes(orig_ids)    # 原链哈希
        h_C = self.chain_hashes(C)              # 压缩链哈希
        F_orig, F_C = len(h_orig), len(h_C)     # 两条链的整块数
```

原链和压缩链的哈希都算出来——后面所有判断（哪些块要注入、注入了多深、幂等）都是对这两条哈希链的查询。

### 第 1 步：洞块识别（143-147 行）

```python
        hole_js = set()
        for j in range(F_C):
            lo, hi = j * bs, min((j + 1) * bs, len(C))
            if any(src_of[p] is None for p in range(lo, hi)):
                hole_js.add(j)
```

**洞块 = 含 marker token 的压缩链块**。marker 是新内容（墓碑文本），没有源行可拷——行级手术对它无能为力。处理方式：跳过注入，由 serving 侧的 `_fill_holes` 走 **mini-prefill**（把压缩流前缀真跑一遍引擎，算出这些块的 KV 并自然注册）。这也解释了为什么墓碑删除的回执里有 `hole_blocks` 字段。

### 第 2 步：源块定位（152-162 行）

```python
        src_block_ids = []
        avail = 0
        for k in range(F_orig):
            blk = self.cached_block(h_orig[k], self.fa_group_id)
            if blk is None:
                break
            src_block_ids.append(blk.block_id)
            avail += 1
        if avail == 0:
            raise RuntimeError("original chain fully evicted; nothing to operate on")
```

沿原链哈希逐块查缓存，**止于第一个缺失**（`avail` = 连续可用前缀深度）。缺失原因通常是 LRU 逐出（录制回复尾区没入缓存）。

两个决策：
- **不硬性报错**（除非全没了）：行级注入按 `avail` 深度自动受限（后面第 3 步会看到 `sp >= avail * bs` 的检查），注入多少算多少
- `src_block_ids` 是**链位置 → 物理块号**的映射表（"链上第 k 块"≠"物理块 k"，分配顺序决定物理号）——worker 侧靠它翻译坐标

### 第 3 步：full-attn 注入循环（167-194 行）——行级拷贝计划

```python
        copies, reg, new_blocks = [], [], []
        injected_j = []
        start_j = edits[0][0] // bs                    # 首个编辑点所在块
        for j in range(start_j + skip_blocks, F_C):
            if _blk_cached(j):
                continue    # 已缓存 → 复用（幂等重删 / LRU 残留），不注入
            if j in hole_js:
                continue    # 洞块 → 跳过，mini-prefill 补
            src_abs, dst_rows, deltas = [], [], []
            ok = True
            for p in range(j * bs, (j + 1) * bs):      # 块内逐行
                sp = src_of[p]
                if sp >= avail * bs:                   # 源行超出可用前缀
                    ok = False
                    break
                src_abs.append(sp)                     # 绝对源位置
                dst_rows.append(p % bs)                # 目标块内行号
                deltas.append(delta_of[p])             # 该行旋转量
            if not ok:
                break                                  # 深度到头，停止
            blk = self.bp.get_new_blocks(1)[0]         # 分配新物理块
            copies.append({"dst_block": blk.block_id,
                           "src_abs": src_abs, "dst_rows": dst_rows,
                           "deltas": deltas})
            new_blocks.append(blk)
            reg.append((self._mkkey(h_C[j], self.fa_group_id), blk))
            injected_j.append(j)
```

循环体的六个关键点：

1. **`start_j = edits[0][0] // bs`**：首个编辑点**之前**的块在压缩流里完全没变（前缀恒等），不用注入——直接省掉前面所有块
2. **`skip_blocks`（W 窗口）**：跳过接缝后的前 k 个块不注入，让下一次请求自然重算它们。k=0 纯 AMORTIZE（省算力）；k≥后缀块数 = EXACT（后缀全部重算，逐位精确）。这是**精度/性能的旋钮**
3. **`_blk_cached(j)` 幂等**：压缩链的块已经在缓存里（重复执行同一删除、或上次手术后 LRU 残留）→ 复用，不重复分配。这让删除操作天然幂等
4. **逐行三元组** `(src_abs, dst_row, delta)`：源绝对位置 / 目标块内行号 / 旋转量——worker 侧的输入就是它
5. **`sp >= avail * bs` 断深**：源行超出可用前缀 → 这一块注入不了 → `break`（注入深度止步于此）
6. **`reg` 暂存注册对**：块分配了、计划好了，但**哈希注册延迟到手术成功之后**（见第 6 步）——失败时不能留下半套账

### 第 4 步：mamba 状态注入（201-235 行）——残影语义

```python
        if injected_j:
            j_deep = max(injected_j)      # C' 侧最深注入块
        elif skip_blocks == 0 and F_C > 0:
            j_deep = next((j for j in range(F_C - 1, -1, -1)
                           if j not in hole_js), None)   # 纯前缀兜底
        else:
            j_deep = None                 # W 窗口：mini-prefill 自己注册
```

**为什么 mamba 必须注入**（docstring 202-203 行）：hybrid 模型的前缀命中被 **mamba 门控**——压缩链上若没有任何 mamba 状态槽，下一请求**零命中**（即使 full-attn 块全在）。所以 mamba 快照不是可选项，是命中的前提。

注入逻辑：

```python
        for gid, layer_idxs in self.mamba_groups:
            mkey = self._mkkey(h_C[j_deep], gid)
            if self.bp.cached_block_hash_to_block.get_one_block(mkey) is not None:
                continue    # 快照已缓存 → 复用
            src_blk = None
            for k in range(F_orig - 1, -1, -1):        # 深者优先
                src_blk = self.cached_block(h_orig[k], gid)
                if src_blk is not None:
                    break
            if src_blk is None:
                if copies:
                    raise RuntimeError(f"mamba state block missing (g{gid})")
                continue    # 纯前缀兜底路径：降级不报错
            dst = self.bp.get_new_blocks(1)[0]
            mamba_specs.append({"layer_indices": layer_idxs,
                                "src_slot": src_blk.block_id,
                                "dst_slot": dst.block_id})
```

- **挂靠块 `j_deep`**：mamba 状态按"链上某块的哈希"注册（引擎右到左搜索时按块找状态）。选**最深的注入块**——下一请求的命中搜索能走到最深
- **深者优先找源**：从原链最深的块往回找第一个有 mamba 快照的（多次删除后链末块未必注册过状态）
- **整槽拷贝 = 残影**：拷的是"看过全部原文（含被删段）"的状态——GDN 是递归状态，没有位置概念，无法像 K 一样旋转校正；保留它意味着模型对被删内容还有"记忆残影"。这正是墓碑机制的存在理由（文本层面告诉模型"数据已删，别凭印象答"）
- 源找不到时：有 full-attn 拷贝却没 mamba 源 → 报错（状态会缺，门控会杀命中）；纯前缀兜底路径 → 静默放弃注册（降级）

### 第 5 步：全缓存短路（238-257 行）

```python
        if not copies and not mamba_specs:
            self.bp.free_blocks(new_blocks)
            depth = self._chain_depth(h_C, F_C)
            return {..., "blocks_injected": 0, "already_cached": not pending_holes, ...}
```

什么都没分配 = 压缩链已完整在缓存（幂等删除）→ 直接返回回执，零成本。`_chain_depth`（307-316 行）数压缩链前缀**实际**已缓存的整块数（遇缺即止）——这是回执里 `cached_full_blocks` 的口径，serving 用它判断要不要尾块补算。

### 第 6 步：worker 张量手术 + 哈希注册（259-282 行）

```python
        spec = {"delta": len(orig_ids) - len(C),
                "block_size": bs,
                "src_blocks": src_block_ids,        # 链位置→物理块号映射
                "full_attn": {"layer_indices": self.fa_layers, "copies": copies},
                "mamba": {"groups": mamba_specs}}
        results = self.mex.collective_rpc("cache_edit_surgery", args=(json.dumps(spec),))
        for r in ...:
            if d.get("status") != "ok":
                raise RuntimeError(f"worker surgery failed: {r}")

        for key, blk in reg:                        # 手术成功后才注册
            blk.block_hash = key                    # write-once（compat 讲过）
            self.bp.cached_block_hash_to_block.insert(key, blk)
        self.bp.free_blocks(new_blocks)
```

- spec 序列化成 JSON 广播给 4 个 rank（`collective_rpc`），每个 worker 各自执行自己卡上的分片（第 5 讲）
- 任何一个 rank 失败 → 整体失败
- **注册在手术成功之后**：`blk.block_hash = key` 写入一次性哈希（write-once 语义），`insert` 进全局哈希表——从此压缩链的块可以被前缀缓存找到了
- **`free_blocks` 的反直觉用法**：free 不是清数据！在 vLLM 的块池语义里，free 一个**已注册哈希**的块 = 把它标记为"已缓存、可被 LRU 逐出"——张量内容保留，块回到 free 队列尾部（最不优先逐出）。这是让引擎"自然接管"这些块的关键一步

### 第 7 步：回执（290-305 行）

```python
        return {
            "cache_deleted_input_tokens": deleted_tokens,   # 删了多少
            "orig_len": ..., "compact_len": ...,
            "src_blocks_available": avail,                  # 源链可用深度
            "blocks_injected": len(copies),                 # 注入块数
            "blocks_skipped": skip_blocks,                  # W 窗口
            "mamba_groups_injected": len(mamba_specs),
            "compact_ids": C,                               # 压缩流本身！
            "spans": spans,
            "compact_full_blocks": F_C,                     # 压缩链应有块数
            "cached_full_blocks": depth,                    # 实际已缓存深度
            "hole_blocks": pending_holes,                   # 待 mini-prefill 的洞
            "marker_tokens": marker_tokens,
        }
```

注意 `compact_ids`：**压缩流随回执传回 API 进程**——serving 用它更新账本里链的 `ids`（下一轮删除的坐标系）。

## 4.7 uncache —— 验证辅助（328-342 行）

```python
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
```

把一个 token 流注册的所有哈希**弹出**（哈希表删除 + `reset_hash` 解除 write-once），块回到普通空闲态（张量内容还在，只是不再被前缀缓存认领）。`/v1/cache/verify` 端点用它做 A/B 双算对照（先命中续算，再 uncache 后从零重算，比对一致性）。

## 4.8 心智模型与关键权衡

> `surgery_planner` = **手术方案生成器**。输入原链+span，输出一张"哪行从哪拷到哪、转多少度"的施工图（copies/mamba_specs），物理块号全部翻译好，交 worker 施工；施工完验收（worker status），然后去块池"上户口"（哈希注册），最后开回执。

| 权衡点 | 选择 | 理由 |
|---|---|---|
| 逐段手术 vs 合并手术 | 合并（delete_spans） | 旋转群可加，接缝成本只付一次 |
| 源块缺失 | 注入深度受限而非报错 | LRU 逐出是常态，降级优于失败 |
| 墓碑块（洞） | 跳过注入，mini-prefill 补 | 新内容无源可拷，只有真算 |
| mamba 源 | 最深快照整槽复用（残影） | 无位置概念无法校正；残影由墓碑文本在语义层对冲 |
| 哈希注册时机 | 手术成功后 | 失败不留半套账 |
| 幂等 | 压缩链块已缓存 → 复用跳过 | 重复删除零成本 |

## 下一讲预告

第 5 讲：`worker_ops.py`——施工队。规划器的施工图在这里变成真实的 NPU 张量操作：页布局自适应、CPU 侧预检（防向量核崩溃）、批量化 gather→rotate→scatter、RoPE 旋转的逐 token 数学，以及 snapshot/compare/sample 三个验证工具。
