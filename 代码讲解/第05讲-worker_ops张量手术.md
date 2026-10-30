# 第 5 讲：worker_ops.py —— Worker 侧张量手术（δ-旋转数学）

> 对应文件：`cache_edit_plugin/worker_ops.py`（417 行）
> 前置知识：第 1 讲（full-attn vs GDN 两类层）、第 4 讲（手术规划器产出的 spec）
> 运行位置：**每个 TP rank 的 worker 进程**（4 个进程各跑一份，由 `collective_rpc` 触发）
> 本讲地位：整个插件最底层——真实改动 NPU 显存里 KV 张量的地方。前四讲的所有抽象，最终都落到这里的几十行张量操作上

---

## 5.1 张量布局：手术对象的解剖图（docstring 4-11 行）

```python
kv_caches: list[64]——按 decoder layer 序号索引（Qwen3.6-27B 共 64 层）
  full attention 层（3,7,...,63 共 16 层）：[K, V] 两个张量
    各 [num_blocks*12, 128, 1, 256] bf16
    块 b 的 token t → flat_page = b*12 + (t%1536)//128
                     row       = (t%1536)%128
                     取 [flat_page, row, 0, :]
  GDN linear 层（其余 48 层）：[conv, ssm] 两个张量
    conv: [num_blocks, 3, 2560] bf16
    ssm:  [num_blocks, 12, 128, 128] fp32
    槽位号 = mamba 组的 block_id
```

逐层解读：

- **full-attn 的四维形状 `[页, 行, 1, 256]`**：一个物理块 1536 token 被内核切成 **12 个 128-token 的"kernel 子页"**（vllm-ascend 的注意力内核按 128 行一页操作）。所以第 0 维是 `num_blocks*12`。256 = K/V 的 head_dim（64 维 rotary + 192 维非旋转，见 5.3）
- **token → (页, 行) 的翻译公式**：`t % 1536` 得块内偏移，`//128` 得子页号，`%128` 得页内行号。**这就是第 4 讲 spec 里 `src_abs`/`dst_rows` 的最终归宿**——worker 把"绝对 token 位置"翻译成张量下标
- **GDN 的两个张量**：conv（卷积状态）+ ssm（状态空间状态）。`[num_blocks, ...]` 第 0 维就是"槽位号"——每个 mamba 块一个槽，整槽拷贝就是一条 `copy_`

## 5.2 常量与工具（25-64 行）

```python
THETA = 1e7          # Qwen3.6 rope base（旋转频率基数）
ROTARY_DIM = 64      # partial RoPE：仅前 64/256 维携带位置
SUB_PAGES = 12       # 1536-token 块 = 12 × 128-token kernel 页
_SURGERY_BATCH = int(os.environ.get("CACHE_EDIT_SURGERY_BATCH", "0"))  # 分批大小，0=不分批
```

`_iter_kv`（32-50 行）：把 kv_caches 展平成 `(名字, 张量)` 列表，兼容 list/dict × 单张量/[K,V] 对两代形态——纯探测辅助。

`cache_edit_probe`（53-64 行）：dump 本 rank 全部张量的 `(shape, dtype) → 数量 → 名字样本`。部署到新环境时先跑它核对布局（`/v1/cache/edit/health` 的 workers 字段透出）——因为手术的索引数学是按实测布局推的，布局变了会算错位置，宁可先探后动。

## 5.3 RoPE 与 δ-旋转：为什么删 token 要转 K 向量（本讲的核心数学）

### RoPE 是什么（30 秒版）

注意力分数 = 查询 q 和键 k 的点积。RoPE（旋转位置编码）把"位置"编进 k 和 q：**位置 n 的 k 向量，其前 64 维是某个基础向量旋转 n·θ 的结果**。这套设计的妙处：q_m·k_n 的点积只依赖**相对位置 m−n**（旋转群的正交性），所以模型能感知"谁在谁后面多远"。

- **partial RoPE**：Qwen3.6 只有前 64/256 维做旋转（`ROTARY_DIM=64`），后 192 维不携带位置
- **NeoX 半分配对**：前 64 维内部，[0:32] 和 [32:64] 配成 32 对 (x1, x2)，每一对独立旋转
- `θ`（THETA=1e7）：频率基数，第 i 对的旋转角频率是 `1/θ^(2i/64)`——低维转得快（编码细粒度位置），高维转得慢（编码长程位置）

### 删除为什么破坏它，旋转为什么修复它

```
删除前: token X 在位置 P，它的 K = R(P·θ) · k_base
删除后: token X 移到位置 P−Δ（Δ=净平移量，第 4 讲的 delta_of）
引擎重算时会给它: R((P−Δ)·θ) · k_base

手术修复: 把存的 K 乘上 R(−Δ·θ):
  R(−Δ·θ) · R(P·θ) · k_base
  = R((P−Δ)·θ) · k_base        ← 旋转群乘法：角度相加
  = 引擎重算的结果              ← 逐位等价（float 舍入内）
```

**这就是"后缀零重算"的数学根基**：不需要重算，只需要把每个 K 向量"往回转" Δ 个位置的角度。而 V（value）向量**不携带位置**（位置只在 K/Q 的点积里起作用）→ V 纯拷贝即可。多段删除同理：每行转自己的累计净 Δ（群元素乘法可交换，角度直接相加）。

> 完整推导见 `docs/position-calibration-math.md`（含实测锚点）。

### _rotary_factors 与 _inv_freq（67-91 行）

```python
def _inv_freq(device):
    """inv_freq [half] 张量（每进程缓存一次，逐行旋转复用）。"""
    half = ROTARY_DIM // 2
    key = f"{device}:{half}"
    if key not in _INV_FREQ_CACHE:
        inv = [1.0 / (THETA ** (2.0 * i / ROTARY_DIM)) for i in range(half)]
        _INV_FREQ_CACHE[key] = torch.tensor(inv, ...)
    return _INV_FREQ_CACHE[key]
```

32 个旋转角频率 `[θ^0, θ^(2/64), θ^(4/64), ...]` 的倒数，算一次缓存住（每行旋转都要用）。

## 5.4 _fa_layout —— 布局自适应（94-119 行）

```python
def _fa_layout(mr, fa, bs):
    li0 = fa["layer_indices"][0]
    K0 = mr.kv_caches[li0][0]
    shape = tuple(int(x) for x in K0.shape)
    if len(shape) != 4 or shape[2] != 1:
        raise RuntimeError(f"unsupported K layout {shape} ...")
    page_rows = shape[1]                       # 128（子页）或 bs（整块）
    if page_rows <= 0 or bs % page_rows != 0:
        raise RuntimeError(f"layout mismatch: block_size {bs} ...")
    return page_rows, max(1, bs // page_rows)  # (每页行数, 每块页数)
```

**为什么不硬编码 12×128**：vllm-ascend 的张量布局由构建/内核配置决定——0.23 pip 构建是 12 子页，其他构建可能是整块一行（`[num_blocks, 1536, 1, 256]`）。这里从**实际张量形状**反推 `(page_rows, pages_per_block)`，两种布局通吃；推不动就明确报错（附上 probe 端点提示），绝不猜。

## 5.5 _preflight —— 上 NPU 前的 CPU 侧安检（122-185 行）

**动机**（docstring 123-127 行）：任何越界索引一旦送上 NPU，崩的不是 Python 异常而是**向量核**（vector core）——整个 serve 进程陪葬。所以所有索引先在 CPU 上验一遍边界：

```python
def _preflight(mr, spec, src_blocks, bs, page_rows, pages_per_block):
    errs, diag = [], {...}
    # 1) full-attn：dst 页越界 / 源链块号越界 / 页行号越界 全查
    for c in fa["copies"]:
        db = c["dst_block"] * pages_per_block
        if db + pages_per_block > K0.shape[0]:
            bad.append(("dst_block", c["dst_block"]))
        for sp, dr in zip(c["src_abs"], c["dst_rows"]):
            cb, off = divmod(int(sp), bs)
            if cb >= len(src_blocks):
                bad.append(("src_chain_blk", cb))
            ...
    # 2) mamba：槽位号越界查
    for g in mb["groups"]:
        if max(g["src_slot"], g["dst_slot"]) >= conv0.shape[0]:
            errs.append(f"mamba slot OOB: ...")
    if errs:
        raise RuntimeError("cache_edit_surgery PREFLIGHT FAILED ... | diag=...")
    return diag
```

失败时抛的错带完整 diag（形状、越界值、页布局）——**可诊断的失败**而不是玄学崩溃。这是生产插件和玩具代码的分水岭。

## 5.6 cache_edit_surgery —— 主手术（188-311 行）

### 索引翻译

```python
    def _phys_page(src_abs_val):
        """绝对源 token 号 → (物理页, 行)。链块号经 src_blocks 映射到物理块。"""
        chain_blk, off = divmod(int(src_abs_val), bs)   # 绝对位置 → (链块, 块内偏移)
        phys = src_blocks[chain_blk]                    # 链块 → 物理块（第 4 讲的映射表）
        return (phys * pages_per_block + off // page_rows, off % page_rows)
```

规划器给的是**原流绝对 token 位置**；这里经 `divmod(bs)` 拆成链块号+偏移，查 `src_blocks` 映射表得物理块，再按页布局拆成 (页, 行)。**两级翻译：逻辑坐标 → 链坐标 → 物理坐标**。

### 批量化 gather → rotate → scatter（233-276 行）

```python
    if fa:
        for li in fa["layer_indices"]:                 # 16 个 full-attn 层逐层
            K, V = mr.kv_caches[li][0], mr.kv_caches[li][1]
            # ① 合并本层全部 copies 的行计划为五个平行索引数组
            s_pages, s_rows, d_pages, d_rows, deltas = [], [], [], [], []
            for c in fa["copies"]:
                db = c["dst_block"] * pages_per_block
                for sp, dr, dlt in zip(c["src_abs"], c["dst_rows"], c["deltas"]):
                    spg, srw = _phys_page(sp)
                    ...
            # ② 索引上卡，一次性批量操作
            s_page = torch.tensor(s_pages, device=K.device)
            ...
            for i in range(0, n, chunk):               # ③ 可选分批控显存峰值
                sl = slice(i, i + chunk)
                # V：位置无关 → 纯拷贝
                V[d_page[sl], d_row[sl], 0] = V[s_page[sl], s_row[sl], 0]
                # K：升 fp32 做旋转数学
                k = K[s_page[sl], s_row[sl], 0].to(torch.float32)   # [m, 256]
                d = dlt_t[sl]
                if bool((d != 0).any()):
                    half = ROTARY_DIM // 2
                    inv = _inv_freq(K.device)                       # [32]
                    ang = (-d.float()[:, None]) * inv[None, :]      # [m, 32] 角度矩阵
                    c = torch.cos(ang); s = torch.sin(ang)
                    x1, x2 = k[:, :half], k[:, half:ROTARY_DIM]     # NeoX 对半
                    x1n = x1 * c - x2 * s
                    x2n = x1 * s + x2 * c
                    k = torch.cat([x1n, x2n, k[:, ROTARY_DIM:]], dim=-1)
                K[d_page[sl], d_row[sl], 0] = k.to(K.dtype)
```

这段是全插件的"心脏"，几个技术点：

1. **高级索引批量 gather/scatter**：`K[s_page, s_row, 0]` 用两个索引数组一次取出 m 行（`[m, 256]`），写回同理——避免 Python 逐行循环（几千次小核调用会慢到不可用）
2. **逐行角度**：`ang = -d * inv` 是 `[m, 32]` 矩阵——每行自己的 Δ、32 对各自的频率。**Δ=0 的行角度为 0 → cos=1/sin=0 → 恒等变换**，所以前缀行和后缀行混在一个批次里无需 mask，自然正确
3. **NeoX 对旋转**：`x1n = x1·cos − x2·sin; x2n = x1·sin + x2·cos` 就是二维旋转公式；`[64:256]` 维 `cat` 原样接回（partial RoPE 不动它们）
4. **fp32 中转**：bf16 精度不够做三角数学，升 fp32 算完再降回去
5. **新块互不相交、源块只读**（236-237 行注释）——所以批量操作没有读写冲突
6. `_SURGERY_BATCH`：行数分批，控制 NPU 临存峰值（默认 0 = 不分批）

### mamba 整槽拷贝（278-285 行）

```python
    mb = spec.get("mamba")
    if mb:
        for g in mb["groups"]:
            src, dst = g["src_slot"], g["dst_slot"]
            for li in g["layer_indices"]:
                conv, ssm = mr.kv_caches[li][0], mr.kv_caches[li][1]
                conv[dst].copy_(conv[src])
                ssm[dst].copy_(ssm[src])
```

一行拷 conv、一行拷 ssm，完事。没有位置编码问题（GDN 状态与位置无关），代价是**残影**（状态还记着被删内容——墓碑在语义层对冲）。

### 同步与写回自检（287-311 行）

```python
    torch.npu.synchronize()                     # 等 NPU 真正写完
    verify = {"checked": 0, "mismatch": 0}
    if fa and fa["copies"]:
        li0 = fa["layer_indices"][0]
        K = mr.kv_caches[li0][0]
        c = fa["copies"][0]                     # 第一份拷贝（通常是接缝块）
        for sp, dr in zip(c["src_abs"], c["dst_rows"]):
            ...  # 读回目标行 vs 源行，diff > 0.01 计 mismatch（最多抽 64 行）
```

设计意图（289 行注释）：接缝块的**前缀行**（Δ=0 恒等）读回后应与源行逐位相等——写回通路 sanity check。后缀行因旋转必然不同（这是预期行为），checked/mismatch 计数交给引擎级测试判读；serving 路径直接丢弃 verify 字段（`_delete_span_impl` 里 `r.pop("verify", None)`）。真正严格的接缝感知验证在下面三个工具里。

## 5.7 验证三件套：snapshot / compare / sample（315-417 行）

这三个方法服务于**引擎级 e2e 测试**（`test_surgery_e2e*.py`），证明手术正确性：

### cache_edit_snapshot —— 手术前留底

```python
    spec: {"blocks": {"<逻辑块号>": 物理块id}, "layer_indices": [...]}
    # 把指定块的 K/V 各 12 个子页 clone 到进程内存 _SNAP
```

### cache_edit_compare —— 手术后对账（接缝感知）

```python
    spec: {"blocks": {...}, "seams": {"<逻辑块号>": 接缝行号}, "tol": 0.5}
    # 对每块 1536 行：接缝前的行（pre）应与快照逐位一致；
    # 接缝后的行（suf）被旋转过，统计 max diff 和超容差比例
    # 输出 {k_prefix_bad, k_suffix_bad, v_prefix_bad, v_suffix_bad}
```

**这是手术正确性的核心验证**：prefix 行 0 差异 + suffix 行"旋转后与直接重算等价"（后者由端到端生成对比兜底）。

### cache_edit_sample —— 差异结构诊断

dump 指定行的若干维（第 0/31/32/63/200 维——0/31 是一对旋转维，200 是非旋转维）当前值 vs 快照值。当年排查"旋转数学对不对、非旋转维是否被误伤"全靠它。

## 5.8 心智模型

> `worker_ops` = **施工队 + 质检科**。开工前先看图纸能不能施工（布局自适应）、所有尺寸先在纸上验一遍（preflight）；施工就是把规划器的行级三元组翻译成张量下标，批量"取出 K 行 → 转角度 → 放进新块；V 行直接搬；GDN 整槽克隆"；完工后 torch.npu.synchronize 等灰落定，抽几行读回来验工。
>
> 全插件最深的数学（RoPE 群性质）在这里，但代码只有 20 行——因为第 4 讲已经把"每行转多少度"算好了，这里只负责转。

## 与前四讲的完整闭环

```
serving._apply_edits (第6讲)          surgery_planner (第4讲)        worker_ops (第5讲)
  claim_refs 占用 ref      ──ids/A/B──▶  _compact_map: 每行 Δ
  (第2讲 账本)                          行级三元组 (src,row,Δ) ──spec──▶  K旋转搬运/V拷贝/GDN克隆
                                       哈希注册(块池上户口)  ◀──status──  preflight+写回自检
  链账本更新+回执组装 ◀────compact_ids+depth────┘
```

## 下一讲预告

第 6 讲：`serving.py`（1349 行）——总装车间。API 进程侧的 HTTP 中间件/路由/请求流水线，EngineCore 进程侧的 ZMQ 命令通道与"免空闲手术"调度，把前五讲的零件全部串起来。
