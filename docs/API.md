# API 请求体规范（严格版）

> 本文按 `vllm_service.py` 的实际校验/处理逻辑逐字段核对，是移植到其他机器时
> 构造请求数据的**唯一权威依据**。所有示例可直接作为测试数据使用。
> 传输约定：HTTP + JSON（`Content-Type: application/json`，UTF-8），
> 服务默认监听 `0.0.0.0:8000`。

---

## 0. 总则（先读）

1. **单会话服务**：本版本无 session_id 路由，一个服务进程 = 一个全局会话。
   多会话需求 = 多服务实例。`/v1/session/reset` 清空重来。
2. **全局锁串行**：所有写操作（chat / cache_edits / reset）互斥串行执行，
   并发请求安全但会排队。
3. **客户端发送裸文本**：服务端自动用 chat template 包裹
   （`<|im_start|>user\n…<|im_end|>\n<|im_start|>assistant\n`）。
   **不要**自己拼模板标记、不要发 role 字段。
4. **错误响应统一格式**：`{"detail": "<原因>"}` + 对应 HTTP 状态码
   （FastAPI HTTPException 格式）。
5. **块大小 1536 token**（mamba 对齐模式强制），`window_blocks` 以此为单位。
6. 引擎配置（模型路径等）在 `vllm_service.py` 顶部常量
   （`MODEL = "/models/Qwen3.6-27B"`），移植机器须先改。

---

## 1. POST /v1/session/reset — 重置会话

**请求体**：

| 字段 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `system` | string | 否 | `"You are a helpful assistant."` | 新会话的 system 提示词 |

```json
{"system": "你是数据分析助手。回答必须基于工具数据，引用具体数字，简短作答。"}
```

**响应**：

```json
{"ok": true, "system_tokens": 25}
```

规则：清空会话 token 流与**全部段落账本**（含已删段记录）；system_tokens 为
system 轮编码后的 token 数。服务启动时已用默认 system 初始化过，reset 可选。

---

## 2. POST /v1/chat — 聊天 / 打标注入 / 内联删除

### 2.1 请求体顶层

| 字段 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `content` | string 或 Block[] | **是** | — | 纯文本快捷方式，或内容块数组 |
| `max_tokens` | int | 否 | `128` | 生成上限。注意模型是 thinking 型，问答建议 ≥384 |
| `recorded_reply` | string | 否 | 无 | **轨迹回放模式**：给定时跳过生成，灌入录制的 assistant 回复（仍做 1-token 探测测量前缀命中并预热缓存；探测 token 丢弃，其 KV 落在未注册的部分尾块，下一轮自然重算，无污染）。响应多一个 `"replayed": true` |

`content` 为字符串时等价于单个 text 块：`[{"type":"text","content":"..."}]`。

### 2.2 Block 的四种类型（严格表）

| type | 必填字段 | 可选字段 | 语义 |
|---|---|---|---|
| `"text"` | `content`（string 或 TextPart[]） | — | 普通文本，照常参与推理 |
| `"cache_reference"` | `cache_reference`、`content` | — | 打标注入：内容参与推理，同时登记为可删除段 |
| `"tool_result"` | `cache_reference`、`content` | — | 与 `cache_reference` **完全等价**（别名） |
| `"edit"` | `edits`（DeleteEdit[]，非空） | `window_blocks`（int，默认 0） | 内联删除指令：**先删后喂**，一次请求完成 |

**TextPart**（content 为数组时的元素）：

| 字段 | 类型 | 必填 | 默认 | 约束 |
|---|---|---|---|---|
| `type` | string | 否 | `"text"` | 数组内**只允许** `"text"`，其他值 → 400 |
| `text` | string | 否 | `""` | 文本片段，多片段按序拼接 |

**DeleteEdit**：

| 字段 | 类型 | 必填 | 约束 |
|---|---|---|---|
| `type` | string | 是 | **必须** `"delete"`，其他值 → 400 |
| `cache_reference` | string | 是 | 要删除的段 id |

**Block 上多余字段**：`cache_reference`/`content`/`edits`/`window_blocks`
在不对应的 type 上**被忽略**（Pydantic 不拒绝），但不要发送——按本表构造。

### 2.3 场景全示例

#### 场景 A：纯文本提问（content 为字符串）

```json
{"content": "根据成本数据，2026-Q3 哪个区域的毛利率最高？", "max_tokens": 384}
```

#### 场景 B：纯文本提问（content 为块数组，效果同 A）

```json
{"content": [{"type": "text", "content": "根据成本数据，2026-Q3 哪个区域的毛利率最高？"}],
 "max_tokens": 384}
```

#### 场景 C：打标注入（tool_result 类，content 为纯字符串）

```json
{"content": [
    {"type": "tool_result",
     "cache_reference": "toolu_sales_001",
     "content": "[tool query_sales_db] 2026-Q3 区域总销售额: 华东 7,460.1 万 (rank 1), 华南 5,830.2 万"},
    {"type": "text", "content": "销售明细已入库，稍后提问。简短确认。"}
], "max_tokens": 64}
```

#### 场景 D：打标注入（cache_reference 类，content 为块数组 —— 32B 规范形状）

```json
{"content": [
    {"type": "cache_reference",
     "cache_reference": "toolu_costs_001",
     "content": [{"type": "text", "text": "[tool query_cost_db] 2026-Q3 区域毛利率: 西南 38.5% (rank 1)"}]},
    {"type": "text", "content": "成本数据也存一下。简短确认。"}
], "max_tokens": 64}
```

C 与 D 等价（type 二选一、content 两种形态任选，可交叉组合）。
一个请求可含**多个打标块**（顺序保留，逐个登记），也可穿插 text 块。

#### 场景 E：内联删除 + 重问（核心场景，先删后答一次完成）

```json
{"content": [
    {"type": "edit",
     "edits": [{"type": "delete", "cache_reference": "toolu_sales_001"}]},
    {"type": "text", "content": "销售数据删掉了。现在总销售额最高的区域是哪个？"}
], "max_tokens": 384}
```

处理顺序：**校验全部块 → 校验全部 edits → 执行删除（右到左）→ 追加本轮
user 内容 → 生成**。即提问文本追加时，删除已生效（位置正确）。

#### 场景 F：内联多段删除（一次删两段，原子）

```json
{"content": [
    {"type": "edit", "edits": [
        {"type": "delete", "cache_reference": "toolu_d1"},
        {"type": "delete", "cache_reference": "toolu_d2"}]},
    {"type": "text", "content": "两段都删了，继续。"}
], "max_tokens": 128}
```

#### 场景 G：内联删除 + W 窗口（接缝后重算 2 块 → 真遗忘范围扩大）

```json
{"content": [
    {"type": "edit",
     "edits": [{"type": "delete", "cache_reference": "toolu_sales_001"}],
     "window_blocks": 2},
    {"type": "text", "content": "现在总销售额最高的区域是哪个？"}
], "max_tokens": 384}
```

`window_blocks` 放在 **edit 块**上（chat 路径）；同一请求多个 edit 块时取
**max**。`0` = 纯 AMORTIZE（零重算）；≥ 后缀块数 = EXACT（全重算）。

#### 场景 H：打标 + 删除混合（删旧段、注新段，一个请求）

```json
{"content": [
    {"type": "edit", "edits": [{"type": "delete", "cache_reference": "toolu_old"}]},
    {"type": "cache_reference", "cache_reference": "toolu_new",
     "content": "[tool query_db v2] 新数据内容..."},
    {"type": "text", "content": "换新数据了。基于新数据回答。"}
], "max_tokens": 384}
```

#### 场景 I：edit-only（只删不问 —— 合法但不推荐）

```json
{"content": [{"type": "edit", "edits": [{"type": "delete", "cache_reference": "toolu_x"}]}],
 "max_tokens": 32}
```

无任何非 edit 块时不追加 user 轮，直接从当前会话末尾生成（模型会试图新开
一轮，输出通常无意义）。**建议永远带一个 text 块**，或改用 `/v1/cache_edits`。

### 2.4 响应字段全解

```json
{
  "reply": "用户询问... 根据工具数据 `...`",
  "prompt_tokens": 4926,
  "cached_tokens": 3072,
  "recomputed_tokens": 1854,
  "total_tokens": 5350,
  "declared": ["toolu_new"],
  "cache_deleted_input_tokens": 3391,
  "deleted": [
    {"cache_reference": "toolu_sales_001", "tokens": 3391,
     "surgery_ms": 110.0, "blocks_injected": 2, "blocks_skipped": 0}
  ],
  "timing": {"gen_s": 17.7}
}
```

| 字段 | 说明 |
|---|---|
| `reply` | 生成文本（已裁剪：停止串 `\nUser`、`<think>` 标签、首尾空白；**保留 `<tool_call>`**——工具调用型响应是主要判据）|
| `prompt_tokens` | 本轮实际喂入的 prompt 总长（= 会话 + 本轮 user 轮）|
| `cached_tokens` | **前缀命中数（零重算证据）**，来自引擎 `num_cached_tokens` |
| `recomputed_tokens` | `prompt_tokens − cached_tokens`，本轮实际新算 |
| `total_tokens` | 本轮结束后会话总长（含回复 + 轮次收尾符）|
| `declared` | **本轮**新登记的 ref 列表（块顺序）；无打标块为 `[]` |
| `cache_deleted_input_tokens` | **本轮**内联删除的 token 总数；无删除为 `0` |
| `deleted` | 逐段回执，**执行顺序 = 段落位置从右到左**（不是请求顺序！）|
| `deleted[].tokens` | 该段删除的 token 数（= 段落 span 长度）|
| `deleted[].surgery_ms` | 该段手术耗时（哈希+分配+4 rank 张量操作+注册）|
| `deleted[].blocks_injected` | 手术注入的块数（0 = 无可注入后缀，纯记账）|
| `deleted[].blocks_skipped` | W 窗口跳过待重算的块数 |
| `timing.gen_s` | 生成调用墙钟（秒）|

### 2.5 校验规则与错误（严格）

校验顺序 = 原子性保障：**所有块静态校验 → 所有 edits 校验 → 才开始执行**。
任何一步失败 → 整批不生效（404 场景实测会话 token 数不变）。

| 状态码 | 触发条件（精确）|
|---|---|
| 400 | 未知块 `type`（不在 text/cache_reference/tool_result/edit 四种内）|
| 400 | `edit` 块的 `edits` 缺失或为空数组 |
| 400 | 打标块的 `cache_reference` 缺失 / `content` 缺失 |
| 400 | text 块的 `content` 缺失 |
| 400 | 打标块 content 数组内出现非 `text` 类型的元素 |
| 400 | **打标 ref 与账本中任何已有 ref 重复**（含已删除的！ref 全局单次使用）|
| 400 | `DeleteEdit.type != "delete"` |
| 409 | 同一请求内对同一 ref 重复删除 |
| 409 | 删除的 ref 曾存在但已删过 |
| 404 | 删除的 ref 从未声明过 |

### 2.6 边界规则（易踩坑，严格记住）

1. **`cache_reference` 全局唯一、单次使用**：声明→（可删除）→作废，永不复用。
   同一请求里"删旧 ref + 用同名 ref 注新段"**也会 400**（块校验先于删除执行）。
   新内容永远用新 ref（建议带自增序号或 tool_use_id）。
2. **段不交叉**：打标段之间不能交叉（按声明顺序天然不交叉，无显式检查）。
3. **删除执行顺序**：多段删除按段起点**从右到左**执行（保证左侧段 span 不
   失效）；回执 `deleted[]` 同序。请求里的书写顺序不影响结果。
4. **W 窗口作用域**：chat 路径取所有 edit 块 `window_blocks` 的 **max**，
   应用于**该请求的全部删除**；`/v1/cache_edits` 路径为顶层字段。
5. **坐标语义**：`/v1/session` 中已删段的 `span` 是**删除时刻的历史坐标**
   （冻结）；存活段的 span 是当前坐标（右侧删除会左移）。
6. 停止行为：生成遇 `\nUser` / `[tool` / `<tool` / EOS 停止；`max_tokens`
   建议问答 384、确认类 64。

---

## 3. POST /v1/cache_edits — 独立删除（不生成）

**请求体**：

| 字段 | 类型 | 必填 | 默认 | 约束 |
|---|---|---|---|---|
| `edits` | DeleteEdit[] | **是** | — | 同 2.2；空数组会 422（Pydantic）|
| `mode` | string | 否 | `"amortize"` | **仅接受 `"amortize"`**，其他 → 400 |
| `window_blocks` | int | 否 | `0` | W 窗口，作用于本次全部删除 |

```json
{"edits": [
    {"type": "delete", "cache_reference": "toolu_d1"},
    {"type": "delete", "cache_reference": "toolu_d2"}
], "window_blocks": 1}
```

**响应**：

```json
{
  "cache_deleted_input_tokens": 3130,
  "deleted": [
    {"cache_reference": "toolu_d2", "tokens": 1565, "surgery_ms": 178.6,
     "blocks_injected": 1, "blocks_skipped": 0},
    {"cache_reference": "toolu_d1", "tokens": 1565, "surgery_ms": 1.5,
     "blocks_injected": 0, "blocks_skipped": 0}
  ],
  "total_ms": 183.4,
  "total_tokens_after": 5290,
  "note": "AMORTIZE: attention δ-rotation + 哈希注入（普通 prefix-cache 命中）；GDN 状态保留（残影）；window_blocks 重算接缝后 N 块"
}
```

原子性、错误码、右到左顺序与 chat 内联路径**完全一致**（同一套校验/执行代码）。
W 窗口生效时本接口内联完成 mini-prefill 重算（响应含其耗时）。

---

## 4. POST /v1/verify — A/B 同流双算（一致性审计）

**请求体**：

| 字段 | 类型 | 必填 | 默认 |
|---|---|---|---|
| `text` | string | 否 | `"Question: what is x plus 5? Answer with a number only."` |
| `max_tokens` | int | 否 | `96` |

```json
{"text": "根据成本数据，2026-Q3 哪个区域的毛利率最高？", "max_tokens": 96}
```

**响应**：

```json
{
  "A": {"cached_tokens": 4608, "total_s": 5.78, "text": "用户询问..."},
  "B": {"cached_tokens": 0, "total_s": 6.46, "text": "用户询问..."},
  "token_match": 96,
  "gen_len": 96,
  "uncached_entries": 4,
  "note": "A=手术链命中续算；B=同流从零重算。平台存在跨运行数值发散（混沌放大），token_match 为参考；语义以 A/B 文本一致性为准。"
}
```

A = 手术链**命中**续算（cached_tokens 应显著 > 0）；B = uncache 后同 prompt
从零重算（cached_tokens = 0）。`token_match` 为两路生成的前缀一致 token 数。
副作用：B 的重算会重新注册同链哈希，会话后续照常命中。

---

## 5. GET 端点（无 body）

### GET /v1/session — 会话账本

```json
{
  "num_tokens": 7608,
  "segments": [
    {"cache_reference": "toolu_a", "span": [18, 2449], "tokens": 2431,
     "deleted": false, "preview": "A | structured scan row with index and p"},
    {"cache_reference": "toolu_b", "span": [2493, 5804], "tokens": 3311,
     "deleted": true, "preview": "B | structured scan row with index and p"}
  ]
}
```

### GET /v1/cache/inspect — 块级审计

```json
{
  "num_tokens": 7608, "block_size": 1536, "full_blocks": 4,
  "session_chain_block_ids": [63, 64, 65, 196],
  "hash_map_size": 9, "free_blocks": 443,
  "segments": [
    {"cache_reference": "toolu_a", "span_blocks": [0, 2], "deleted": false},
    {"cache_reference": "toolu_b", "span_blocks": [1, 4], "deleted": true}
  ]
}
```

`span_blocks` 为段覆盖的块区间（上界进位）；已删段为历史坐标。
`session_chain_block_ids` 是会话当前流在哈希链上的**物理块号**（与链块序号
不同，分配顺序决定）；`free_blocks` 含手术注册进逐出池的块。

---

## 6. 错误码总表

| 码 | 语义 | Agent 侧建议 |
|---|---|---|
| 400 | 请求构造错（type/ref/content/edits/mode 非法）| 修正请求，勿重试 |
| 404 | 删除的 ref 未声明过 | 当作已删，跳过 |
| 409 | ref 已删过 / 批内重复删 | 当作成功 |
| 422 | 请求体不合 Pydantic schema（缺必填/类型错）| 修正请求 |
| 500 | 服务端内部错（看服务日志）| 可重试 |

---

## 7. 典型时序（完整会话，可直接照抄改数据）

```
1. POST /v1/session/reset            {"system": "你是数据分析助手..."}
2. POST /v1/chat                     场景 C：打标注入 sales（ref: toolu_sales_001）
3. POST /v1/chat                     场景 D：打标注入 costs（ref: toolu_costs_001）
   → 响应 cached_tokens > 0（多轮前缀命中证据）
4. POST /v1/chat                     场景 A：提问（删前，答案来自 sales 段）
5. POST /v1/chat                     场景 E：内联删 sales + 重问
   → 响应 deleted[0].tokens ≈ 段长；cached_tokens > 0（手术链命中证据）
6. POST /v1/chat                     场景 A：再问 costs 相关（未删段正常）
7. POST /v1/verify                   A/B 双算核对
8. GET  /v1/session | /v1/cache/inspect   账本/块级审计
```

**数据构造检查单**（移植机器联调前过一遍）：

- [ ] 所有 ref 全局唯一且永不复用（含跨 reset 前的失败重试场景）
- [ ] 打标段 ≥2 块（3072+ token）才能形成有意义的手术注入几何；
      删除中段且段后有足够内容时 `blocks_injected > 0`
- [ ] 内联删除请求**必须**带 text 块（场景 I 的坑）
- [ ] thinking 模型：问答 `max_tokens ≥ 384`，确认类 64
- [ ] 段内容不要以模板标记开头（`<|im_start|>` 等）——服务端负责包裹
