# Spec: server-materialization

结构化消息服务端物化与自动打标——托管路径的消息层：客户端发送自然
agent 格式消息（user content 块数组含 tool_result[tool_use_id]、
assistant 含 tool_use 块），服务端完成序列化渲染与 tool_result 段自动
注册，客户端不发送 cache_labels。

## ADDED Requirements

### Requirement: 结构化消息自动物化
服务端 SHALL 识别托管形态消息（任一 user content 为块数组且含
tool_result 块，或任一 assistant content 含 tool_use 块）并完成物化：
块数组 → 序列化 messages（tool_result 块 → 段文本、assistant tool_use
块 → `<tool_call>` 格式、text 块 → 文本、system/tools 拼装），物化输出
SHALL 与既有客户端契约（bench build_msgs）逐字节一致。

#### Scenario: 结构化消息等价于旧契约序列化
- **WHEN** 客户端发送结构化消息（含 tool_result[tool_use_id] 块与
  assistant tool_use 块），另一请求发送等价的预序列化纯文本消息
- **THEN** 两请求渲染出的 prompt token 序列逐 token 一致（位对齐），
  命中口径一致

#### Scenario: text-only 块数组安全物化
- **WHEN** user content 为仅含 text 块的块数组（无 tool_result）
- **THEN** 物化输出与等价纯字符串消息的渲染逐字一致，无自动标签产生

### Requirement: tool_result 块自动打标
托管路径下，服务端 SHALL 为每个带 tool_use_id 的 tool_result 块自动
注册标签（ref = tool_use_id，content = 物化段文本，occurrence 按
渲染全文出现序 v2 语义含嵌套计算），span 定位口径与显式 cache_labels
完全一致。同 tool_use_id 多处出现只标第一处；无 tool_use_id 的
tool_result 块 SHALL 跳过打标且不报错。

#### Scenario: 自动标签支撑后续删除
- **WHEN** 客户端发送结构化消息（无 cache_labels），下一请求携带
  `cache_edits: [{"type":"delete","cache_reference":"<某 tool_use_id>"}]`
- **THEN** 删除成功（200 回执含 tokens/surgery_ms），行为与该段曾以
  显式 cache_labels 声明完全一致

#### Scenario: 嵌套/重复内容段 occurrence 正确
- **WHEN** 轨迹含前缀嵌套或内容相同的重复 tool_result（error_dataset
  实数据形态）
- **THEN** 自动标签的 occurrence 与 bench build_msgs 计算值逐段相等
  （对拍断言），删除不 404 不错靶

### Requirement: 显式 cache_labels 共存
body 显式携带的 cache_labels SHALL 覆盖同 ref 的自动标签；未覆盖的
tool_result 块仍自动注册；显式声明的 ref 在渲染文本中定位失败 → 400
（同既有口径）。

#### Scenario: 显式覆盖自动
- **WHEN** 请求同时携带结构化消息与某 ref 的显式 cache_labels
- **THEN** 该 ref 以显式声明注册，其余 tool_result 块自动注册，无冲突
  报错

### Requirement: 纯文本消息走旧路径
全部消息为纯字符串/无 tool_use 结构的请求 SHALL 走 inline-only 既有
路径（显式 cache_labels 契约），行为与本 change 之前完全一致。

#### Scenario: 旧客户端零影响
- **WHEN** 客户端按 inline-only 契约发送预序列化消息 + cache_labels
  + cache_edits
- **THEN** 全链路行为（打标/删除/命中/错误码/回执）与 server-managed-
  context 之前逐项一致（既有测试全量回归通过）
