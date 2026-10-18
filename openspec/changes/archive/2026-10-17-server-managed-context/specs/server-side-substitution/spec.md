# Spec: server-side-substitution

已删段服务端替换——托管路径的删除效果层：客户端永远重发全量原始
历史，服务端按 tool_use_id 在消息树块级替换/移除已删 tool_result，
有效 prompt 与压缩链逐字对齐。

## ADDED Requirements

### Requirement: 已删段块级替换
会话账本中已删 ref 的 tool_result 块 SHALL 在物化时按删除方式处理：
墓碑删除 → 该块序列化为删除回执的 tombstone_text（含消息末段去尾
语境修正）；纯删除 → 该块从序列化中移除，段全删的消息保留空壳。
替换 SHALL 按 tool_use_id 块级进行（不依赖文本搜索/occurrence）。

#### Scenario: 墓碑删除后全量重发不复活且命中
- **WHEN** 客户端删除 ref X（墓碑）后，下一请求仍发送含 X 原始
  tool_result 块的全量历史（无任何修剪）
- **THEN** 服务端渲染的有效 prompt 中 X 的位置为 tombstone_text 逐字
  文本（模型不可见 X 原文），该请求 `usage.cached_tokens` 达压缩链
  长度量级（与客户端手动回填墓碑的旧契约命中同级，偏差 ≤1 块）

#### Scenario: 纯删除后全量重发
- **WHEN** 纯删除 ref Y 后客户端全量重发（含 Y 块）
- **THEN** 有效 prompt 不含 Y 段文本（Y 所在消息保留空壳若段全删），
  命中压缩链同级；模型对 Y 数据不可见

### Requirement: 替换触发条件与幂等
替换 SHALL 在"会话存在已删 ref 且请求消息含对应 tool_use_id 块"时
生效；块不存在（客户端自行修剪过）→ 幂等跳过；会话无删除记录 → 无
替换。无任何扩展字段（无 session_id/cache_labels/cache_edits）的请求
SHALL 100% 走 vLLM 原生路径，不受托管层影响。

#### Scenario: 无扩展字段请求零干扰
- **WHEN** 同一 serve 上其他客户端发送标准 OpenAI 请求（无扩展字段）
- **THEN** 响应与未安装插件的原生 vllm serve 一致（冒烟 T1 口径保持）

#### Scenario: 客户端自修剪共存
- **WHEN** 托管会话的某请求已自行去掉已删 ref 的块
- **THEN** 替换幂等跳过，其余已删 ref 照常替换，无 404/400

### Requirement: 替换记录生命周期与可观测
已删 ref 的替换记录 SHALL 随会话存活（会话 LRU 淘汰即停止替换），
不受 CACHE_EDIT_REF_TTL（仅管 409 重复删除判定）淘汰。`GET
/v1/cache/refs` 响应 SHALL 为已删 ref 增加 `mode`（tombstone/pure）
与 `tombstone_text` 字段。

#### Scenario: refs 可观测替换状态
- **WHEN** 墓碑删除 ref X 后 GET `/v1/cache/refs?session_id=<sid>`
- **THEN** deleted 中 X 带 `mode: "tombstone"` 与回执一致的
  `tombstone_text`；纯删除 ref 带 `mode: "pure"`

### Requirement: 托管路径删除指令语义不变
托管路径的 cache_edits 指令语义 SHALL 与 inline-only 规格逐项一致：
delete/flush 指令块、defer、W 窗口、错误码（400/404/409）、回执字段
（usage.deleted[]/deferred[]/flushed[]/edit_errors[]）。

#### Scenario: 托管路径删除+defer+flush 全语义
- **WHEN** 托管会话请求携带 delete 指令（defer: true）随后携带
  `{"type":"flush"}` 指令
- **THEN** 回执与 inline-only 规格逐键一致（deferred[]/flushed[]/
  edit_errors[]），与既有冒烟 T4c 口径相同
