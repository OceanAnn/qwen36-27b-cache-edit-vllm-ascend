# Spec: inline-cache-edits

内联编辑协议——chat body `cache_edits` 指令块的完整语义。所有编辑操作
（删除/墓碑/W 窗口/懒删除/结算）仅经 `/v1/chat/completions` body 携带，
agent 侧不调用任何独立编辑端点。

## ADDED Requirements

### Requirement: 内联 delete 指令（立即删除）
系统 SHALL 支持在 `/v1/chat/completions` body 的 `cache_edits` 数组中携带
`{"type": "delete", "cache_reference": "<ref>"}` 指令（可多个）：服务端在
渲染 prompt 与生成之前，对本会话上一条链执行删除手术；本请求 messages 须为
删除后形态。回执 SHALL 在 `usage.deleted[]` 中逐段给出
`cache_reference/tokens/surgery_ms/blocks_injected/blocks_skipped`。

#### Scenario: 内联多段立即删除后命中压缩链
- **WHEN** 客户端发送 chat 请求：messages 为去掉 2 个已打标段后的形态，
  `cache_edits` 含对应 2 个 delete 指令，`session_id` 一致
- **THEN** 服务端先执行合并/逐段删除手术（HTTP 200），`usage.deleted[]`
  含 2 段回执且 `tokens` 之和等于两段 token 量；生成完成后下一请求（同形态
  messages）`usage.cached_tokens` 达压缩链长度量级（对齐纯删除内联现状）

#### Scenario: W 窗口与墓碑字段内联可用
- **WHEN** delete 指令随 body 顶层 `window_blocks: 2` 或 `tombstone: true`
  一起发送
- **THEN** 行为与现状内联语义一致：W 窗口生效（`blocks_skipped` 回显）；
  墓碑删除回执 `deleted[].tombstone_text` 与 `marker_tokens` 非空

### Requirement: 内联 defer（懒删除）
chat body 顶层 SHALL 支持可选布尔字段 `defer`：为真且 `window_blocks == 0`
时，本请求 delete 指令不立即手术，入本会话 pending 队列（原子占用 ref、
坐标锁定链快照、墓碑项携带 marker 文本），回执 SHALL 给出
`usage.deferred[]`（`cache_reference/tokens`，墓碑时含 `tombstone_text`）
与 `usage.deferred_total_tokens`。缺省值 SHALL 跟随
`CACHE_EDIT_LAZY_DELETE`（>0 即默认 defer）；`window_blocks != 0` 时 defer
SHALL 强制为假（W 窗口删除恒立即）。

#### Scenario: defer 入队回执与阈值自动结算
- **WHEN** `CACHE_EDIT_LAZY_DELETE=4000` 下客户端发送带 2 个 delete 指令、
  `defer` 缺省的 chat 请求（合计 token 未达 4000）
- **THEN** HTTP 200，`usage.deferred[]` 含 2 项、`usage.deleted[]` 为空；
  再次发送累计超过 4000 token 的 defer 请求后，回执 `usage.deleted[]`
  含此前全部 pending 段（合并手术），`usage.deferred[]` 为空

#### Scenario: defer 轮命中分叉（固有代价）
- **WHEN** defer 入队后客户端立即以删除后形态 messages 发起下一轮 chat
- **THEN** 该轮 `usage.cached_tokens` 仅覆盖首个删除点之前的块（链未手术、
  后缀分叉重算）；显式/阈值 flush 完成后，同形态请求命中恢复至压缩链全长

### Requirement: 内联 flush 指令
`cache_edits` 数组 SHALL 支持 `{"type": "flush"}` 指令：先处理同请求全部
delete 指令（立即或入队），再对本请求 `session_id` 的 pending 队列执行合并
手术（按链分组）。回执 SHALL 在 `usage.flushed[]`（结构同 `deleted[]`）与
`usage.flushed_total_tokens` 中给出结算明细；失败组（链被逐出/淘汰）SHALL
计入 `usage.edit_errors[]` 且 HTTP 保持 200（尽力而为语义）。

#### Scenario: 删除并立即结算
- **WHEN** 客户端发送 `cache_edits: [{"type":"delete","cache_reference":"a"},
  {"type":"flush"}]` 且 `defer` 为真、会话已有历史 pending
- **THEN** delete "a" 先入队，随后 pending（含 "a"）全量结算，
  `usage.flushed[]` 含全部结算段，`usage.deferred[]` 为空

#### Scenario: 纯 flush 搭载最小生成
- **WHEN** 客户端发送仅含 `{"type":"flush"}` 的 `cache_edits`、
  `max_tokens: 1` 与任意合法 messages
- **THEN** HTTP 200，pending 队列清空（`usage.flushed[]` 给出明细），
  `usage.completion_tokens <= 1`；会话无 pending 时 `usage.flushed[]` 为空
  且不报错

### Requirement: 编辑原子性与错误码
内联 delete 指令的校验 SHALL 保持原子：任一指令无效（未声明的
`cache_reference` → 404；已删 → 409；批内重复/跨链混删/非法类型 → 400）
时整请求失败，且不执行任何手术、不注册本请求链。flush 指令本身不产生
4xx（其失败组走 `edit_errors[]`）。

#### Scenario: 批内一个 ref 未声明整体失败
- **WHEN** `cache_edits` 含 2 个 delete 指令，其中 1 个 ref 未在册
- **THEN** HTTP 404（错误消息指明未声明的 ref），`/v1/cache/inspect` 显示
  会话链与 pending 均无变化（零手术零入队）

### Requirement: 墓碑 marker 预知（模板发布）
`GET /v1/cache/edit/health` 响应 SHALL 新增 `tombstone_template`、
`tombstone_summary_template`（环境变量覆盖后的生效文本）与
`lazy_delete_threshold` 字段，使客户端能在删除轮本地预计算 marker 文本
（`{ref}`/`{summary}` 替换）以对齐压缩链。回执
`deleted[].tombstone_text` SHALL 保持权威文本地位（含消息末段去尾 `\n`
语境修正）；客户端预计算与回执不一致时命中从该块起清零（可经
`cached_tokens` 观测）。

#### Scenario: health 发布生效模板
- **WHEN** 以 `CACHE_EDIT_TOMBSTONE_TEMPLATE="X{ref}Y\n"` 启动服务后
  GET `/v1/cache/edit/health`
- **THEN** 响应 `tombstone_template` 为 `"X{ref}Y\n"`；未设置环境变量时
  为默认模板 `[tool_result {ref} 已删除，数据不可用]\n`

#### Scenario: 预计算 marker 的删除轮全命中
- **WHEN** 客户端按 health 模板本地计算 marker 并置于被删段位置，发送
  墓碑内联删除请求（messages 为替换后形态，`tombstone: true`）
- **THEN** 该轮 `usage.cached_tokens` 达删除点之前的链全长（marker 对齐，
  无分叉重算）；`deleted[].tombstone_text` 与客户端预计算逐字一致
  （非消息末段语境）

### Requirement: 流式口径一致
`stream: true` 的内联编辑请求 SHALL 在 usage 尾帧（`choices: []` 帧）携带
与非流式完全一致的编辑回执字段（`deleted[]/deferred[]/flushed[]/
edit_errors[]` 及各项 total）。校验与删除 SHALL 在流开始前完成，错误仍以
标准 4xx JSON 返回。

#### Scenario: 流式 defer 回执
- **WHEN** 客户端以 `stream: true` 发送含 defer delete 指令的 chat 请求
- **THEN** SSE 各增量帧正常下发；尾帧 usage 含 `deferred[]` 与
  `deferred_total_tokens`，与同参数非流式请求的 usage 字段逐键一致

### Requirement: 原生透传不变
不带 `cache_labels`/`cache_edits` 扩展字段的请求 SHALL 100% 走 vLLM 原生
路径（行为与无插件完全一致）。本变更 SHALL NOT 改变该透传边界。

#### Scenario: 无扩展字段请求零干扰
- **WHEN** 客户端发送标准 OpenAI chat 请求（无任何扩展字段）
- **THEN** 响应与未安装插件的原生 vllm serve 一致；`/v1/cache/inspect`
  不出现新会话/新链记账
