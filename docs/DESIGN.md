# 设计文档：Qwen3.6-27B Cache Edit 插件（vLLM-Ascend）

> 目标：在 vLLM-Ascend（NPU）上对 Qwen3.6-27B 的**前缀缓存链**实现打标段删除
> ——上下文真缩短、KV 窗口真释放、后缀零重算（AMORTIZE）或受控重算（W 窗口）。
> 约束：**零 vLLM / vllm-ascend 源码修改**，以插件形式注入。
> 完整数学推导见 [position-calibration-math.md](position-calibration-math.md)。

## 1. 背景与架构事实

Qwen3.6-27B（qwen3_5 混合架构，实测确认）：

| 层 | 数量 | 缓存形态 | 位置编码 |
|---|---|---|---|
| full attention（Qwen3_5Attention）| 16 | 逐 token paged KV | partial RoPE：rotary_dim=64 / head_dim=256（25% 维度承载位置），interleaved mRoPE sections [11,11,10]（text 下 t=h=w=p，退化为标量），θ=1e7，NeoX half-split |
| linear attention（Qwen3_5GatedDeltaNet）| 48 | 递推状态（conv + ssm），无逐 token KV | 无 RoPE（位置只通过数据依赖衰减隐式存在）|

vLLM v1 引擎侧（实测，block_size=1536 由 mamba 对齐模式强制）：

- cache 组 = 1 个 FullAttentionSpec + 3 个 MambaSpec（AscendMambaManager）；
- attention 层 `kv_caches[li] = [K, V]`，各 `[num_blocks*12, 128, 1, 256]` bf16
  ——1536-token 块 = 12 个 kernel 子页（128 token），**flat 页号 = 物理块号×12 + 子页**；
- GDN 层 `[conv [444,3,2560] bf16, ssm [444,12,128,128] fp32]`，槽号 = mamba 组块号；
- 前缀缓存 = 块哈希链（`request_block_hasher`）+ `cached_block_hash_to_block` 映射
  + 右到左最长匹配；`KVCacheBlock.block_hash` 为 write-once（清除须 `reset_hash()`）。
- **hybrid 前缀命中被 mamba 状态门控**（实测确认）：请求链上任一位置若无已注册的
  mamba 状态快照，前缀命中在该处截断——即使 full-attn 块全部在缓存。mamba 状态
  由**请求结束时**在其最后一个整块边界注册（而非每块）。因此手术必须保证压缩链
  上有 mamba 快照：注入路径注册于最深注入块（`j_deep`）；**纯前缀几何
  （start_j ≥ F_C，即删除靠近会话尾部）下 copies=0 时，也必须在 C 链最深整块
  兜底注册一份**（源取原链最深可用快照，残影语义）——否则压缩流下一请求零命中
  （实测：真实轨迹回放中删尾段后命中 0 → 修复后 6144 = F_C×bs）。

## 2. 语义定义

删除区间 [A, B)（Δ = B−A），压缩流 C = ids[:A] + ids[B:]：

```
attention 层 ×16:  后缀 K ← R₆₄(−Δ)·K   （位置校准，群逆运算，数学精确）
                    K/V 行 [A,B) 移除    （后缀不再直接 attend 被删段）
GDN 层 ×48:        状态原样复用          （残影：被删段 (k,v) 关联残留，
                                           随衰减自然消退——衰减半群无逆元，
                                           不可校准，见数学文档 §4）
W 窗口 k:          接缝后 k 个块不注入，mini-prefill 精确重算
                    （k=0 纯 AMORTIZE；k ≥ 后缀块数 = EXACT 真遗忘）
```

**为什么 GDN 不动是设计而非妥协**：AMORTIZE 的定义就是"后缀保持原样"。
32B 参照实现的 δ-rotation 也从不修正后缀 V 中已被被删段污染的值；GDN 状态
没有需要校准的位置编码，删除留下的误差是"内容残留"而非"位置错误"，
性质与后缀 V 污染同类。实测该残留把端到端 argmax 压到 97.5%（W=0），
对删除点后 512 token 精确重算可恢复 100%（即 W 窗口的依据）。

## 3. 数学基础（摘要）

RoPE 编码是群同态：位置 p 的 K(p) = exp(pΩ)·K_raw，Ω 为分块反对称频率矩阵。
由闭包性 exp(−ΔΩ)·exp(pΩ) = exp((p−Δ)Ω)：

```
K(p−Δ) = R(−Δ) · K(p)     —— 缓存中的已编码 K 左乘一次群元素即等于新位置重编码
```

Qwen3.6-27B 的三层"包装"逐层剥开后均不破坏闭包性：

1. **partial RoPE** → 块对角 `R(p) = R₆₄(p) ⊕ I₁₉₂`，校准只碰前 64 维；
2. **interleaved mRoPE** → text token t=h=w=p，三 section 角度同为 p·ω_j，
   交错置换成 no-op，整体塌缩为单个 64 维旋转，平移均匀 (−Δ,−Δ,−Δ)；
3. **混合层** → 校准只覆盖 16/64 层，计算量比 32B 低一个数量级。

多 span 可组合：R(−Δ₁)·R(−Δ₂) = R(−(Δ₁+Δ₂))——多段删除的校准可任意顺序叠加
（服务端右到左逐段手术即此性质的应用）。

数值路径：一步法（角度 −Δ·ω_j 直接旋转，fp32 计算后回写）比 32B 的两步
fused 内核精确两个数量级（abs_max ~5×10⁻⁴ vs 0.0625）。

## 4. 系统架构（零源码修改的插件注入）

> 运行形态：**标准 `vllm serve`**（EngineCore 恒为子进程）。下图"进程 0"在
> serve 模式下对应 EngineCore 子进程，API 进程通过 ZMQ 命令通道下达手术指令
> （`cache_edit_plugin/serving.py`，端口 `CACHE_EDIT_RPC_PORT`，默认 25890）。
> 原图所示的 in-process 服务（vllm_service.py +
> `VLLM_ENABLE_V1_MULTIPROCESSING=0`）**已移除**，仅引擎级 e2e 测试
> （test_surgery_e2e*.py，离线 LLM()）仍使用该直连形态验证手术机制。

```
┌─ EngineCore 子进程（vllm serve）───────────────────────────────────────┐
│ scheduler.kv_cache_manager / block_pool                                │
│   SurgeryPlanner（cache_edit_plugin/surgery_planner.py）                │
│     · chain_hashes(ids)：request_block_hasher + SimpleNamespace 垫片    │
│     · delete_span(...)：压缩流哈希链 → 块分配 → 行级手术计划             │
│     · 哈希注册（block_hash + map.insert + free_blocks）→ 可逐出          │
│   ZMQ REP 命令通道（probe/delete_span/inspect/uncache，引擎空闲时执行）  │
└──────────────┬─────────────────────────────────────────────────────────┘
               │ executor.collective_rpc("cache_edit_surgery", spec)
               │ （vLLM 通用 RPC 派发，multiproc_executor.py:978）
┌──────────────┴─────────────┬────────────┬────────────┬────────────────┐
│ NPUWorker rank 0           │ rank 1     │ rank 2     │ rank 3         │
│ worker_ops.py（补丁注入）  │  同左       │  同左       │  同左           │
│  · paged K δ-rotation      │            │            │                │
│  · K/V 行拷贝（行级计划）   │            │            │                │
│  · GDN conv/ssm 槽拷贝     │            │            │                │
│  · snapshot/compare（审计） │            │            │                │
└────────────────────────────┴────────────┴────────────┴────────────────┘

┌─ API 进程（vllm serve 主进程）─────────────────────────────────────────┐
│ serving.py：build_app 包装 → /v1/cache_edits、/v1/cache/inspect、      │
│ /v1/cache/verify、/v1/cache/edit/health 路由 + chat 中间件             │
│ （cache_labels/cache_edits 扩展字段、无状态链注册表 LRU-4、             │
│ RequestOutput.num_cached_tokens 计量）→ ZMQ REQ 发手术指令              │
└────────────────────────────────────────────────────────────────────────┘
```

**插件加载**：`pyproject.toml` 声明 `vllm.general_plugins` entry point
（`cache_edit_plugin:register`）；vLLM 启动时在**所有进程**（API 进程 +
EngineCore + 4 个 spawn worker）执行 `register()`。API 侧补丁
`vllm.entrypoints.openai.api_server.build_app`（含 `__main__` 直跑兜底）；
EngineCore 侧钩 `get_supported_tasks`（post-init，起 ZMQ 监听）；worker 侧
给 `NPUWorker` 类打方法补丁（`cache_edit_probe / cache_edit_surgery /
cache_edit_snapshot / ...`）。环境变量 `CACHE_EDIT_PLUGIN=1` 为总开关。

## 5. 手术算法（delete_span）

对已注入哈希链的会话流删除 [A, B)：

1. **哈希链复算**：用引擎自带 `core.request_block_hasher` + SimpleNamespace
   垫片（`block_hashes=[], all_token_ids, num_tokens, mm_*/lora_request/
   cache_salt/prompt_embeds=None`）复算原链与压缩链 C 的逐块哈希——
   不需要知道引擎内部如何构造请求对象。
2. **块分配**：为 C 的每个可整块溯源的块 `j ≥ ⌈A/bs⌉`（接缝块起）从
   `block_pool` 分配新物理块；`j < ⌈A/bs⌉` 的块是纯前缀，无需处理
   （原链块自动命中）。
3. **行级拷贝计划**：C 块 j 的第 p 行（全局行 r = j·bs + p）：
   - r < A → 源行 = r（前缀，原样拷贝）；
   - r ≥ A → 源行 = r + Δ（后缀），K 的前 64 维（32 旋转对）施加 R(−Δ)
     ——一步旋转，θ=1e7，NeoX 半分；V 与 K 的后 192 维纯拷贝；
   - 源行须可整块溯源（源块在原链上已缓存），否则停止注入。
   ⚠ **物理块号 ≠ 链块号**（块池分配顺序决定）——必须经 `src_blocks`
   映射表（链块号 → 物理块号）定位源页。此处踩过坑：曾直接用链块号当
   物理块号，产生 −1536 页偏移，靠样本值对拍定位。
4. **GDN 状态**：新槽整槽拷贝最深可用快照（conv + ssm）——残影语义。
   多次删除后末块未必注册，故取"最深可用"。
5. **哈希注册**：`blk.block_hash = make_block_hash_with_group_id(hash, gid)`
   （block_hash 是 write-once，重用块前须 `reset_hash()`）→ `map.insert`
   → `free_blocks`（成"已缓存可逐出"态，参与正常逐出）→ mamba 末块注册
   使右到左搜索命中。
6. **客户端效果**：下一请求发 C（服务端自动），走**普通 prefix-cache 路径**
   命中注入块——引擎完全无感知。

**多段删除**：右到左逐段手术（左侧 span 不失效），旋转群复合
R(−Δ₁)·R(−Δ₂) 数学成立；每段独立回执。

**W 窗口**：`skip_blocks=k` 时接缝后 k 个块不注入（跳过），由服务端对
`C[: (⌈A/bs⌉+k)·bs]` 做一次 mini-prefill 精确重算，fresh KV 按链哈希
自动注册（引擎自带机制）。

### 5.1 墓碑替换手术（tombstone，cache-edit-tombstone）

删除语义推广为**替换**：C' = `ids[:A] + marker + ids[B:]`（marker =
服务端模板标记 token，默认 `[tool_result {ref} 已删除，数据不可用]\n`）。

- **净平移旋转**：后缀行（源位置 sp、新位置 p）的校准量为
  R(p−sp) = R(−(累计删除 − 累计插入))——`_compact_map` 推广为
  edits `[(A, B, marker_ids)]` 映射（L=0 纯删除与旧实现逐位一致），
  worker 侧逐行 delta 机制**零改动**消费。
- **洞块（hole block）**：块内含 marker token（新内容无源可拷）→ 跳过
  注入、`continue` 评估更深块（源可用性截断的 `break` 语义保留）；
  同块多标记天然合并；已缓存块复用检查对 C' 照常（幂等墓碑）。
- **洞块补算**：手术后按洞块升序逐个 `_mini_prefill(C'[: (m+1)·bs])`
  ——终点即洞块边界，引擎在请求结束自动注册该边界 mamba 快照，为更深的
  注入块提供命中锚（与 W 窗口补算同构）。实测（example3 删 10 段）：
  命中 23040/23967（96.1%），inspect 链 15/15 整块连续。
- **mamba 深快照照旧**（AMORTIZE+T 档）：注入路径 `j_deep` 逻辑不变
  （ghost 源 = 原链最深可用快照）；纯前缀兜底避开洞块（洞块由
  mini-prefill 的请求结束注册自行落快照，预注册会同键冲突）。
- **坐标系统**：标签/pending 平移推广为净平移
  `new = old − Σ(删前累计) + Σ(插前累计)`（每段贡献 (B−A)−L）；
  `serving._shift_span` 与 `session_state.shift_span` 双份实现同步
  （随机对拍单测守护）。
- **token 边界安全（探针 P2 实测）**：标记模板必须以 `\n` 结尾——无尾
  `\n` 时标记 `]` 与后继 `[` 在客户端重渲染中 BPE 合并成单 token
  `"]["`，与手术拼接的独立编码错位 → 替换链零命中；尾 `\n` 复现被删段
  自身尾随换行的 junction 形状（合并安全），`_tombstone_markers` 对
  自定义模板自动补齐。协议契约：回执 `deleted[].tombstone_text` 为
  客户端替换重发的**精确**文本（单一事实源）。

## 6. 接口契约

（完整 curl 示例见 [../README.md](../README.md)）

- **打标**：chat content 块 `{type: cache_reference|tool_result,
  cache_reference, content}`，content 兼容字符串与 text 块数组；
- **删除**：独立 `POST /v1/cache_edits {edits, window_blocks}` 或 chat 内联
  `{type:"edit", edits:[...]}`（先删后答，一次请求）；
- **原子性**：全有或全无；批内重复 → 409；未知引用 → 404；已删 → 409；
- **回执**：`cache_deleted_input_tokens`（本请求删除总数）+ `deleted[]`
  （逐段 tokens / surgery_ms / blocks_injected / blocks_skipped）。

## 7. 验证方法学与结果

### 方法论（踩坑记录，复现必读）

- **NPU prefill 跨 batch 形状数值发散**：同 tokens 不同长度 batch 的两次
  prefill，深层 K 可差 O(10)（GEMM/GDN 分块舍入不同 + 深度混沌放大）；
  同形状重跑近乎逐位（bad 5e-6）。→ **张量对账用浅层**（拷贝/旋转精度），
  **语义一致性用生成对比**（与基线分叉点一致 = 合格），且基线必须 D0/D1
  双算取平台噪声地板，否则会把平台噪声误判为手术误差。
- 验证黄金组合：写回自检（注入块回读对拍）+ 浅层 K 对账（前缀精确/
  旋转达 bf16 地板）+ 生成对比（分叉点）+ A/B 同流双算（token 级）。

### 实测结果（910B×4 TP=4，2026-09-18）

**引擎级 e2e**（test_surgery_e2e.py）：

| 判据 | 结果 |
|---|---|
| 命中 | cached=3072/3072（= expected_hit，注入块精确命中）|
| 手术耗时 | 193ms（删 2256 token：哈希+分配+4 rank 张量手术）|
| 写回自检 | 1536 行 0 mismatch |
| K 对账（浅层）| 前缀 max\|ΔK\|=0.11 / bad **0**（拷贝精确）；后缀（旋转）bad **0.4%**（bf16 地板）；V 全 0 |
| 生成 vs 全量重算 | 49/96 token 一致，**分叉点与平台基线（D0 vs D1）完全相同**——手术路径 ≡ 确定性重跑 |

**服务级**（原 standalone 套件 test_vllm_service.py，22 PASS / 0 FAIL，工具
已随 standalone 服务移除，结论由 serve 模式套件继承）：
API 契约 6、功能场景 8、inspect/多段/W 窗口 4、并发/竞态 3、健康 1；
亮点：删中段 3391 tok 下轮命中 3072+/重算 <50%；verify A/B **96/96 token
逐位一致**；W 窗口 skip=1 注入其余块；并发 chat+delete 竞态无损坏。

**性能**（原 standalone 路径 test_perf_vllm.py，会话 10.8K tok 删中段
3311 tok，同删除双策略；机制结论仍适用）：

| 指标 | AMORTIZE (W=0) | EXACT (W=99) |
|---|---|---|
| 删除耗时（含 mini-prefill）| **287ms**（手术 285ms，注入 3 块）| 331ms（手术 2.3ms + 重算 3 块）|
| 下轮命中 / 重算 | 6144 / 1430 | 6144 / 1430 |
| 下轮墙钟 | 5.82s | 5.80s |

解读：EXACT 的 mini-prefill 重算块按链哈希自动注册，故下轮命中两路收敛；
差异在删除时——手术是**纯数据搬运**（无前向 FLOPs，不与在线推理争算力），
本规模下 ~15% 更快；手术吞吐 ~95ms/块（含 4-rank RPC 广播）。
两路生成回复逐字一致。

### 图模式（入图，ACLGraph）验证（2026-09-18 补充）

`enforce_eager=False`（vllm-ascend 对 qwen3_5 混合架构启用 FULL decode +
PIECEWISE mixed prefill-decode 图捕获；捕获 4s / 0.37GiB；首次启动编译
~55s 有缓存）。实测三项：

| 验证 | 结果 |
|---|---|
| 手术机制（e2e 图模式变体）| **完全正常**：KV/mamba 张量布局与 eager 相同；手术 193ms、写回 0 mismatch、命中 3072/3072、前缀行逐位、旋转 bf16 地板（sh_kpre_bad=0 / sh_ksuf_bad=0.38%）|
| EXACT 归因实验（skip=1 + mini-prefill）| **A ≡ D0 96/96 逐位一致**（同轮 D0-vs-D1 基线才 49）——手术+重算路径逐位复现全量重算，证明图模式下手术零引入误差 |
| 服务级全套（QWEN36_EAGER=0）| **22 PASS / 0 FAIL**（与 eager 完全同套判据）|

**关键归因**：图模式确定性高于 eager（decode 图回放逐位确定），把 eager 中
被平台噪声掩盖的 AMORTIZE 残影精确暴露：W=0 时 A-vs-D0 分叉于 ~49 token
（GDN 残影 + V 陈旧，语义固有）；W 窗口 EXACT 则逐位复原。**图模式下
AMORTIZE/EXACT 的语义差异首次可精确测量**。

**性能红利**：图模式 decode ~5×（96 token 生成 17.4s → 3.1s；服务 T4 并发
17.5s → 4.2s）。生产部署建议开图（`QWEN36_EAGER=0`）。

图模式与 eager 的运行间差异：图模式内单次运行 decode 确定性强，但 prefill
侧跨运行仍有非确定性（不同轮次 D0-vs-D1 基线 96/96 与 49/96 都出现过），
验证方法学（基线双算）在两种模式下都必要。

## 8. 限制与后续

### 已消除（cache-edit-prod-hardening 加固后）

- **免空闲手术**：手术不再要求调度器全空——手术闭包经 patched
  `EngineCore.post_step`（繁忙 decode 每步触发）+ `_idle_state_callbacks`
  （空闲）投递到引擎主循环线程执行，与调度器互斥。长生成在途时删除 ~0.1s
  完成（实测），手术源块逐出风险由主循环线程原子性 + `avail` 降级消除。
- **会话规模**：链注册表由单链 LRU-4 改为 `session_id` 键控多会话（上限
  `CACHE_EDIT_MAX_SESSIONS`，默认 32）+ WAL 持久化（`CACHE_EDIT_STATE_DIR`）
  + API 进程重启重建；`cache_labels` 支持 `occurrence` 消歧重复内容。
- **多段合并手术**：`CACHE_EDIT_MERGE_SPANS=1` 时一次删除多个 span（单次
  surgery、接缝收窄为 1），旋转按复合 R(−ΣΔ) 逐行分解。
- **批次手术 + 逐行 delta 旋转**：worker 侧同层 copies 合并为单次
  gather→rotate→scatter；逐行 delta（前缀行 0 恒等，免 mask）。
- **版本适配层**：内部 API 五处依赖收拢到 `cache_edit_plugin/compat.py`，
  启动 `compat.check()` 探测 + 不兼容时明确禁用（health 端点暴露
  `compat` 报告）。

### 仍保留

- 命令通道仍为 ZMQ REQ/REP + API 侧锁串行（D3 并发化未做——手术本就
  经引擎主循环串行，读 op 并发收益有限，留作后续）。
- 手术源块依赖原链仍被缓存——若原链已被逐出，planner 停止注入，压缩流
  自然回退为部分重算（安全降级，不报错）。
- text-only：vision token 的 mRoPE 平移不均匀（t≠h≠w），本插件不处理
  （数学文档 §3.2 边界说明）。
- 多请求真并行下的逐出竞争（手术新块在注册后被逐出）与 LRU 压力下的
  审计未全量压测。
- eager 与图模式（入图）均已验证（见 §7 图模式小节）；图模式首次启动有
  ~1 分钟编译开销（有缓存），后续启动恢复正常。
