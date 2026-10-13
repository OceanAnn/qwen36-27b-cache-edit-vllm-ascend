# 详细设计文档：Cache Edit 插件（实现细节 + 完整真实 Agent 场景用例）

> 承接 [DESIGN-SIMPLE.md](DESIGN-SIMPLE.md)（概念层）。本文深入到模块/函数级实现，
> 并以真实生产轨迹（bf16，网络运维 agent 排查 VIP 用户认证失败）完整走一遍
> 「注册 → 多轮对话 → 删除 → 手术 → 摘要重发 → 命中」全生命周期。
> 数学推导（δ-rotation 群论、GDN 残影分析）不重复，见
> [DESIGN.md](DESIGN.md) 与 [position-calibration-math.md](position-calibration-math.md)。

## 1. 模块划分

| 文件 | 进程 | 职责 |
|---|---|---|
| `cache_edit_plugin/serving.py` | API 进程 | chat 中间件（cache_labels/cache_edits 解析/打标/注册——编辑唯一入口内联，含 defer/flush 指令）、墓碑模板、inspect/refs/reset/health 路由、编辑端点 410 桩、ZMQ 命令下发 |
| `cache_edit_plugin/session_state.py` | API 进程 | 会话注册表（链 LRU-4、标签生命周期）、WAL 持久化、懒删除 pending 队列 |
| `cache_edit_plugin/surgery_planner.py` | EngineCore 子进程 | 手术规划：压缩流构造、块哈希复算、行级拷贝计划、洞块识别、mamba 快照注入、哈希注册 |
| `cache_edit_plugin/worker_ops.py` | 4×NPUWorker | 张量手术执行：paged K δ-rotation、K/V 行拷贝、GDN conv/ssm 槽拷贝 |
| `cache_edit_plugin/compat.py` | 全进程 | vLLM 内部 API 五点适配 + 探测 |
| `cache_edit_plugin/__init__.py` | 全进程 | `register()`：进程分角色注入（API 补丁 build_app / EngineCore 钩子 / worker 方法补丁） |

## 2. 三大核心机制（定位 / 修改 / 命中）

插件的一切行为由三个机制支撑。理解这三个机制，契约条款和故障模式就都能推导出来。

### 2.1 定位机制：内容寻址（tool_use_id → token 区间）

**核心问题**：渲染后的 prompt 是纯文本——`tool_use_id` 在里面**不可见**。
10 个内容相同的 tool_result 在文本里就是 10 段一模一样的字符，插件从
文本上无法分辨哪段对应哪个 id。

**信息分工与桥接**："id → 位置"的映射只存在于客户端的原始消息结构里；
服务端只持有"文本 + token"。`occurrence` 字段就是把客户端私有知识
编码成服务端可执行数字的桥。

**两阶段定位**：

```
阶段一（注册时，一次定位）：
  渲染 messages → 文本 text + token ids
  对每个 label：pos = text 中第 occurrence 次出现 content 的位置
  字符 pos → token 下标：全文一次编码取 offset_mapping，二分查找
  span (A, B) 入账本（链 + labels 字典）+ WAL 落盘

阶段二（删除时，消费账本）：
  claim_refs 直接取账本里的 span——不再重新搜索文本
  （链已被先前手术改写，文本坐标已失效；账本 span 由重写规则维护）
```

**定位精度规则**（三条，均有实测教训）：

1. occurrence = 该段自身位置之前全文出现次数 + 1（**嵌套出现计入**——
   漏算会导致同内容段锚点整体错位：删除 not tracked 404 + 手术错靶）
2. 标签 content 与渲染文本逐字一致（消息首段 lstrip / 末段 rstrip——
   chat template 会 strip 消息 content 首尾空白）
3. 消息末段定位失败时 rstrip 降级重试（服务端补偿）

**失败模式**：错锚（occurrence 或 content 不对）→ span 指向别的段 →
删除时该标签被先前手术覆盖丢弃 → `not tracked 404`；或手术删错目标 →
链与重发分叉 → 命中崩 0（见 §2.3）。

### 2.2 修改机制：原地手术（KV 缓存的块世界观维护）

**语义**：删除/替换 = 构造**压缩流** C' = `ids[:A] + [墓碑 marker] + ids[B:]`。
账本与引擎围绕 C' 收敛——不是"标记无效"，是**真实移除/替换 token**。

**关键理念**：引擎只认识块哈希。手术的产出不是任何私有数据结构，而是
**注册了新哈希的普通缓存块**——之后一切命中、逐出、复用都走引擎原生
路径，引擎对手术完全无感知。

**七步流程概览**（函数级细节见 §5.1）：

```
1. 压缩映射    edits → 逐 token 源位置 + 净平移量（删除-插入抵消）
2. 哈希复算    原链/压缩链逐块哈希（复用引擎 request_block_hasher）
3. 源块可用性  沿原链哈希取连续可用前缀（被 LRU 逐出的尾部截断→降级）
4. 洞块识别    含墓碑 token 的块（新内容无源可拷）→ 跳过注入，mini-prefill 补
5. 行级拷贝计划 为每个压缩块分配新物理块：源行、目标行、δ 旋转量
6. 张量手术    4 rank：full-attn K 前 64 维一步旋转 R(−Δ) + K/V 行搬移；
              GDN conv/ssm 整槽拷贝最深快照
7. 哈希注册    新块写入压缩链哈希 → 释放为"已缓存可逐出" + mamba 快照注册
```

**后缀零重算的原理**：full-attn 层 RoPE 是群同态，缓存的 K 左乘一次
群元素 R(−Δ) 即等于新位置重编码（数学见 position-calibration-math.md）；
GDN 递推状态无位置编码、不可逆——**残影语义**保留（被删内容影响随衰减
消退），这正是墓碑+摘要存在的理由：从语义层根治残影泄漏。

**账本同步**（每段手术完成即执行）：`ids ← C'`；幸存标签平移
（`a2 ≥ B` 左移净平移量）；`b2 > A` 丢弃（区间被手术覆盖）。

**成本特性**：纯数据搬运（gather/scatter + 旋转），无前向 FLOPs——
不与在线推理争算力，实测 ~0.3-2s/段。

### 2.3 命中机制：块哈希链 + mamba 门控

**基础**：vLLM 前缀缓存按 **1536-token 块**组织。`request_block_hasher`
为请求的每块计算**链式哈希**：块 i 的哈希 = f(块 i−1 的哈希, 块 i 的
token)——**内容寻址且顺序敏感**。

**匹配过程**（每个新请求到达时）：

```
逐块计算请求的块哈希 → 查 cached_block_hash_to_block 表
→ 连续命中 = 可复用的 KV 前缀（右到左最长匹配）
→ 命中块直接复用 KV，首个未命中块起 prefill
```

**手术块如何参与命中**：第 7 步注册的哈希 = 压缩链的块哈希 → 客户端
重发压缩后的 prompt 时，逐块哈希与压缩链一致 → 命中直到 prompt 结尾
（或分叉点）。

**对齐 = 命中的生命线**：哈希是链式的——**任何一个 token 不同，该块
及其后所有块的哈希全部改变**，命中在最后一个相同块截断。这就是全部
客户端契约（occurrence 精确、墓碑逐字回填、空壳保留、首尾空白对齐）
的最终目的：保证重发与链**逐 token 对齐**。

**mamba 门控**（Qwen3.6 混合架构特有，实测确证）：full-attn 块命中
还不够——前缀复用要求对应深度存在 **GDN 状态快照**；快照只在请求
结束时注册于最后一个整块边界。手术注入路径在**最深注入块**注册快照
（`j_deep`）。后果：

- 手术链没有快照 → 下一请求零命中（即使 full-attn 块全在缓存）
- **链与重发在任何位置差 1 token** → 分叉点之后链式哈希全变 → 更深
  的 mamba 快照"够不着" → 命中从分叉块起清零。实测案例：标签错位
  吃掉一个模板换行 → B 臂命中 0%（而文本差异仅 1 token）；墓碑洞块
  的 mini-prefill 会在中途深度落快照，这是 BS 臂对 1-token 分叉仍能
  部分命中（71.3%）的原因

**计量**：`cached_tokens` = 命中块数 × 1536（块粒度，非 token 粒度）。

---

## 3. 协议层实现

### 3.1 打标路径（chat 中间件，serving.py `_chat_with_cache_edit`）

```
请求带 cache_labels
  → apply_chat_template(messages) 渲染为文本 text
  → ids = tokenizer.encode(text)
  → 逐 label：
      pos = _find_occurrence(text, content, occurrence)   # 第 N 次出现
      失败 → rstrip 后重试（消息末段尾 \n 被 template 裁剪的补偿）
      仍失败 → 400 "content not found verbatim"
      span = (bisect(offset_starts, pos), bisect(offset_starts, pos+len))
  → 正常生成（无扩展字段的请求 100% 原生路径）
  → _register_chain(sid, ids, {ref: span})   # 账本落链 + WAL
```

性能要点：全文一次编码取 `offset_mapping`，标签定位 O(N + labels·logN)
（曾因逐 label 两次前缀编码耗 300ms，是插件路径 TTFT 主要中间件开销）。

### 3.2 occurrence v2 语义（关键契约）

occurrence = **该段自身位置之前，其完整标签文本在渲染全文（含嵌在其他
段内的出现）中的出现次数 + 1**。两类数据形态都要求覆盖：

- **内容完全相同的重复段**（生产常见：同一 API 反复空返回，实测 ×10）：
  第 k 个 → occurrence=k
- **前缀嵌套**（短段全文 = 更早段的开头；截断/回显场景产生）：嵌套出现
  也计入。反例教训：按"同内容标签计数"漏算嵌套出现 → 同内容段锚点
  整体错位一格 → 删除 not tracked 404 + 手术错靶 → 链与重发分叉 →
  混合模型下命中崩 0（见 §2.3 命中机制）

### 3.3 墓碑模板与对齐

```
默认:  [tool_result {ref} 已删除，数据不可用]\n
摘要式: [tool_result {ref} 已删除 | 摘要: {summary}] 以上为…其余明细字段
        已不可用。如回答需要摘要之外的数据，请重新调用…\n   （≤500 字）
```

两条 token 边界规则（违反 → 替换链零命中，均有实测教训）：

1. 模板**必须以 `\n` 结尾**（无尾 `\n` 时 `]` 与后继 `[` 会 BPE 合并成
   `"]["` 单 token，与逐 token 注入的手术链错位）
2. **span 尾贴 `<|im_end|>`（消息末段）时墓碑去尾 `\n`**
   （`_marker_for_context`）：chat template 会 strip 消息 content 尾部
   空白——链上带 `\n` 而重发渲染没有，差 1 token 分叉。三条删除路径
   （逐段/合并/懒 flush）统一走此对齐，回执 `tombstone_text` 同步。

## 4. 账本层实现（session_state.py）

数据结构：`{session_id: {chains: [{ids, labels:{ref:(A,B)}, ts}],
deleted: {ref: ts}, pending: [...]}}`，每会话链 LRU-4，全局会话上限 32。

**claim_refs 原子占用**（删除入口，事件循环内天然原子）：

- 从**全部链**移除该 ref 标签（每轮打标会在最新链重复注册仍在用的 ref，
  旧链同名标签是陈旧副本），坐标取最新链
- 任一 ref 不在 → 回滚本批全部占用 → 404 not tracked
- 批内重复 → 409；跨链 → 回滚 + 409 ambiguous
- 已删 ref 再删 → 409 already deleted（并发重复删除的后来者在此拦截）

**手术后账本同步**（每段手术完成即执行）：

- `ids ← 压缩流`
- 幸存标签平移：`a2 ≥ B → 左移 (B−A−L)`（L=墓碑插入 token 数，净平移）；
  `b2 > A → 丢弃`（该标签区间被手术覆盖——**not tracked 404 的来源**：
  正常只发生在真嵌套/错锚场景，正确锚定下不应出现）

**WAL**：append-only 事件流（snapshot/evict/…），API 进程重启回放重建。

## 5. 引擎层实现

### 5.1 手术规划（surgery_planner._do_surgery，七步）

1. `_compact_map`：非重叠 edits → 逐 token 源映射 + 净平移量
2. 复算原链/压缩链逐块哈希（复用引擎 `request_block_hasher`）
3. 源块可用性：沿原链哈希取**连续可用前缀**（被 LRU 逐出的尾部截断，
   注入深度自动受限，安全降级）
4. 洞块识别：含墓碑 token 的块（新内容无源可拷）→ 跳过注入，记录
5. 行级拷贝计划：对每个压缩块 j ≥ 首个编辑块：已缓存→复用；洞→跳过；
   否则分配新物理块，逐行（源行、目标行、δ 旋转量）
6. worker 张量手术（4 rank collective_rpc）：full-attn 层 K 前 64 维
   一步旋转 R(−Δ)（fp32 计算回写）、K/V 行 gather→scatter；GDN 层
   conv/ssm 整槽拷贝最深可用快照
7. 哈希注册 + `free_blocks`（成"已缓存可逐出"态）+ mamba 快照注册
   （`j_deep` = 最深注入块）；`repair_tail` 深度不足时 mini-prefill 补算

### 5.2 mamba 门控（混合模型命中的生命线）

Qwen3.6-27B = 16 层 full-attn + 48 层 GDN（递推状态）。vLLM hybrid 前缀
命中要求链上存在 mamba 状态快照，快照在**请求结束时**注册于最后一个整块
边界。后果（实测确证）：

- 手术链必须注入 mamba 快照（`j_deep`），否则下一请求**零命中**（即使
  full-attn 块全在缓存）
- **任何 1 token 的链/重发中部分叉** → 分叉点之后的 mamba 快照够不着
  → 命中从分叉块起清零。B 臂 0% 命中案例（92 轨迹）根因即"标签错位
  吃掉模板换行 → 链比重发少 1 token → mamba 门控放大为全灭"
- 墓碑洞块的 mini-prefill 会在中途深度落快照——BS 臂对 1 token 分叉
  的"部分命中"（71.3%）正来自这里

### 5.3 懒删除（可选）

`CACHE_EDIT_LAZY_DELETE>0` 或请求级 `defer:true`：删除先入 pending 队列
（回执 deferred，毫秒级），累计达阈值 / 显式 flush / 链被立即手术时
按链分组合并手术（一次 RPC 删全部 span）。隐私敏感场景保持默认立即删除。

## 6. 完整真实 Agent 场景用例

> 数据：生产轨迹 bf16.jsonl（网络运维 agent，排查 VIP 用户认证失败），
> 实测环境 910B×4 TP=4。以下 API 载荷、数字、模型回答均为真实记录。

### 6.0 场景设定

运维 agent 通过工具排查"哪些 VIP 用户存在认证失败"。会话涉及多个
tool_result：技能加载信息、用户列表、认证记录查询。其中
`func_1789350138008_3697`（用户 haca002 的认证失败记录，**3725 token**，
含 109 条失败明细、终端 IP/MAC、SSID、时间）属于敏感数据，用完后需删除。

### 6.1 时序总览

| 轮次 | 动作 | 打标 ref | 说明 |
|---|---|---|---|
| T1 | 加载 user-mgr 技能 | `…74699_5563` | 10 个工具清单 |
| T2 | 查询用户列表 | `…85739_2235` | 22 个 VIP 用户（perftest/mac1/haca002…） |
| T3 | 加载 auth-mgr 技能 | `…16234_4872` | 9 个工具 |
| T4-T5 | 认证记录查询（空） | `…35974_4502` 等 | 同一 API 空返回 ×多次（重复内容形态） |
| **T6** | **查 haca002 认证记录** | **`…138008_3697`** | **109 条失败记录，3725 token** |
| T7 | assistant 分析 | —（纯文本） | 总结"仅 haca002 存在认证失败" |
| **删除** | 合规清理 T1-T6 旧段 | 8 段（keep_recent=5 保留最近 5 段） | 含 3697 |
| **重问** | 终态提问 | — | "VIP 用户认证失败情况汇总？" |

每轮请求形如（以 T6 为例）：

```json
POST /v1/chat/completions
{
  "session_id": "sess-ops-1",
  "messages": [
    {"role": "system", "content": "…运维技能说明…"},
    {"role": "user", "content": "<T1 技能加载结果>…"},
    {"role": "assistant", "content": "已加载，开始查询…"},
    {"role": "user", "content": "<T2 用户列表>…<T4 空返回>…<T6 haca002 的 109 条失败记录全文>"},
    {"role": "assistant", "content": "分析：仅 haca002 存在认证失败…"}
  ],
  "cache_labels": [
    {"cache_reference": "func_1789350138008_3697",
     "content": "<T6 该 tool_result 渲染后全文>\n", "occurrence": 1}
  ],
  "max_tokens": 512
}
```

插件账本此时（末轮）：
`chains=[{ids: 31958 token, labels: {5563:(A₁,B₁), 2235:(A₂,B₂), …, 3697:(A₆,B₆)}}]`
——整条会话作为一个 KV 前缀链被缓存，后续任何轮次命中它即免重算。

### 6.2 删除（8 段，含 3697）

```json
POST /v1/chat/completions          // inline-only：编辑随对话轮内联
{
  "session_id": "sess-ops-1",
  "messages": [ …删除/替换后形态（墓碑 marker 已按 health 模板预置）… ],
  "cache_labels": [ …幸存段… ],
  "tombstone": true,
  "cache_edits": [
    {"type": "delete", "cache_reference": "func_1789350074699_5563"},
    {"type": "delete", "cache_reference": "func_1789350138008_3697"},
    "…共 8 条…"
  ]
}
```

3697 段的回执（真实数字）：

```json
{"cache_reference": "func_1789350138008_3697",
 "tokens": 3725, "surgery_ms": 330.6,
 "tombstone_text": "[tool_result func_1789350138008_3697 已删除，数据不可用]\n"}
```

**链内变化（原位替换）**：

```
手术前: …<KV已缓存>[3697: 109条记录原文, 3725 token]<KV已缓存>…
手术后: …<KV已缓存>[墓碑 20 token]<后缀 32715 token 行级搬移+δ-rotation>…
```

- 全文 31958 → 压缩链 26233 token（删 8 段共 5725）
- 后缀 KV 零重算（δ-rotation 校准位置）；GDN 拷贝最深快照（残影语义）
- 新块注册哈希 → 下轮按普通前缀路径命中
- 账本：ids←压缩流，幸存标签平移，3697 等标签消费

### 6.3 终态重问（墓碑回填 + 摘要尾段）

摘要为**删除前预生成**（应用层契约，本例为真实生成结果）：

```json
{"tool_use_id": "func_1789350138008_3697",
 "summary": "共109条记录，当前10条。用户haca002在apsite2_portal组Portal认证失败，失败码20406。时间涵盖2026-09-11 13:07至2026-09-13 20:17，涉及多终端IP及MAC，接入SSID为user_pass_auth_ssid_portal。"}
```

ask 请求（关键两处用 ①② 标注）：

```json
POST /v1/chat/completions
{
  "session_id": "sess-ops-1",
  "messages": [
    {"role": "system", "content": "…运维技能说明…"},
    {"role": "user", "content": "[tool_result func_1789350074699_5563 已删除，数据不可用]\n…"},
    {"role": "assistant", "content": "已加载，开始查询…"},
    {"role": "user", "content": "[tool_result func_1789350138008_3697 已删除，数据不可用]\n…其余保留段原文…"},
    {"role": "assistant", "content": "分析：仅 haca002 存在认证失败…"},
    {"role": "user", "content": "VIP 用户认证失败情况汇总？\n[已删除数据摘要] 以下要点来自本会话已清理的历史工具查询结果（原文已删除，明细不可用；如需摘要之外的数据，请重新调用对应 tool_call 获取）：\n- 共109条记录，当前10条。用户haca002在apsite2_portal组Portal认证失败，失败码20406。时间涵盖2026-09-11 13:07至2026-09-13 20:17，涉及多终端IP及MAC，接入SSID为user_pass_auth_ssid_portal。\n- <其余被删段摘要各一行…>"}
  ],
  "stream": true
}
```

- ① 每个被删段位置 = 回执 `tombstone_text` **逐字**（含消息末段墓碑已
  去尾 `\n` 的对齐变体）
- ② 摘要段在末条 user 消息尾部 = **新增 token 区**（本例 27092−26233=859
  token，含新问题+全部摘要行）

### 6.4 实测结果

| 指标 | 数值 |
|---|---|
| 命中 | **cached 26112 / prompt 27092 = 96.4%** |
| TTFT | 0.54s（对照：客户端修剪全量重算 ~10s） |
| 删除成本 | 8 段 / 手术合计 ~2.4s（KVCache 操作 ~1.1s），纯数据搬运不占算力 |

模型回答（真实输出节选）：

> | 用户名 | 账号类型 | 是否有认证失败 | 失败详情 |
> |--------|----------|----------------|----------|
> | **haca002** | 普通用户 | ⚠️ **有** | 共109条失败记录，Portal认证失败（失败码20406），涉及apsite2_portal站点，接入SSID为user_pass_auth_ssid_portal |
>
> 失败时间范围：2026-09-11 13:07 至 2026-09-13 20:17
> 剩余12个VIP用户未查询，如需完整排查，请提供具体用户名或确认是否需要查询全部VIP用户。

判读：109 条 / 失败码 20406 / apsite2_portal / **真实 SSID** / 时间范围
**全部来自尾部摘要**（出处合法）；摘要未覆盖的"剩余 12 个用户"触发
**重查询建议**而非编造——三层语义（出处/边界/出口）按设计生效。

### 6.5 对照组（同数据、同问题，六臂实验实测）

| 臂 | 机制 | 命中 | 对被删数据的回答 |
|---|---|---|---|
| B 纯删除 | 手术删除+修剪重发 | 99.5% | ✗ 仍引用"109条"（GDN 残影泄漏），细节编造（假 SSID） |
| BN 尾部提示 | B + 防幻觉提示词 | ~99% | ✗ 同上，提示词压不住残影 |
| BT 墓碑 | 原位替换最小标记 | ~99% | ✗ 仍引用 109，另编造 Office-WiFi 等假细节 |
| BT 强禁令模板 | 服务端墓碑模板加严 | ~99% | ✗ 仍泄漏 |
| C 全量重算 | 不用缓存 | 0%（全算） | ✓ 不泄漏，但过度概括、TTFT ×6.3 |
| **BS 摘要墓碑** | **墓碑 + 尾部摘要** | **96.4%** | ✓ **真值逐字引用 + 零编造 + 边界诚实** |

结论（设计依据）：残影泄漏无法靠 prompt 层解决（模型从 GDN 状态"读出"
数值当知识）；**摘要给模型一个合法出处**，回答内容完全跟随摘要——
"摘要即天花板"，摘要写多细回答就能多细。

### 6.6 后续轮次

摘要加入后即成为会话历史的一部分：下一轮全量重发时它位于已缓存前缀
内，自动命中，无需（也不应）重复追加。多次删除各自的摘要在**各自删除
后的第一次重发**进入上下文。

## 7. 错误码与降级

| 码 | 场景 | 客户端对策 |
|---|---|---|
| 400 | label content 在渲染文本中找不到（未按契约逐字/occurrence 越界）| 检查 content 对齐与 occurrence 计算 |
| 404 not tracked | ref 不在账本（被先前手术丢弃 / 从未注册 / 会话错） | 用 /v1/cache/refs 查在册状态；数据预检 tools_prefix_check |
| 409 already deleted | 重复删除 | 幂等处理，忽略即可 |
| 409 ambiguous | 一次删除跨多条链 | 拆成多次调用 |
| 409 (RuntimeError) | 手术源块被 LRU 逐出 | 安全降级为部分重算，不视为错误 |

## 8. 已知边界与后续方向

已知边界（同 DESIGN-SIMPLE §9）：同 tid 多块只删第一处、手术源块逐出
降级、text-only、mamba 门控对分叉零容忍。

后续方向（对接下来的工作）：

1. **接口规范对齐**：cache_labels 造包逻辑抽公共客户端库
   （`client_helper.py`，集成方 import 而非抄 bench）；错误码/字段命名
   与应用侧网关规范统一
2. **推理性能优化**：删除吞吐（合并手术/CACHE_EDIT_SURGERY_BATCH 分批
   行数）、mini-prefill 与在线请求的调度合并、WAL 刷盘频率、多请求并发
   下的逐出竞争审计
3. **插件侧防呆**：注册时锚定重叠检测（错锚当场 400 并指出冲突对）、
   not tracked 报错携带"被哪次删除丢弃"归因
4. **统计验收**：21 题标准数据集全量验收（T3-BENCH §验收）

---

相关文档：[DESIGN-SIMPLE.md](DESIGN-SIMPLE.md) · [DESIGN.md](DESIGN.md) ·
[AGENT-INTEGRATION.md](AGENT-INTEGRATION.md) · [API-REFERENCE.md](API-REFERENCE.md)
