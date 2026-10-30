# inplace-delete-marks Specification

## Purpose
TBD - created by archiving change multi-instance-cache-edit. Update Purpose after archive.
## Requirements
### Requirement: 在位删除标记的挂载形态
删除指令 SHALL 以字段 `cache_control: {"type": "delete"}` 直接挂在待删内容上，值 MUST 为对象形态且 `type` 字段 MUST 等于 `"delete"`（对象上的额外键 MUST 被忽略）。系统 MUST 支持三种等价挂法：消息级（tool 消息）、块级（user content parts 中的 text part）、消息级简写（字符串 content 的 user 消息）。

#### Scenario: tool 消息标记删除
- **WHEN** 请求中某条 tool 消息携带 `cache_control: {"type": "delete"}`
- **THEN** 该 tool 结果整段成为删除目标，服务端按三态分类（fresh / carried-locally-missing / carried-local）处理

#### Scenario: 块级 text part 标记
- **WHEN** user 消息 content 数组中某个 text part 携带 `cache_control: {"type": "delete"}`
- **THEN** 仅该 part 成为删除目标，同消息其余 part 照常渲染

#### Scenario: 消息级简写
- **WHEN** 字符串 content 的 user 消息携带 `cache_control: {"type": "delete"}`
- **THEN** 整条消息成为一个可删段

### Requirement: 标记永久携带且值不可变
`cache_control` 标记 SHALL 在首次设置后由客户端永久携带于每轮全量重发中，值 MUST NOT 变化为 `{"type": "delete"}` 以外的任何形态；服务端 MUST 拒绝其他一切取值，错误信息 MUST 说明唯一合法形态。

#### Scenario: 删除后持续携带
- **WHEN** 某段在第 N 轮首次被标记删除
- **THEN** 第 N+1 轮起客户端持续重发该段原文与同一标记，服务端物化时将其剥离

#### Scenario: 非法值显式拒绝
- **WHEN** `cache_control` 取值非法——非对象（如旧裸常量 `"delete"`、`"deleted"`、`"pending"`）或对象 `type` 非 `"delete"`（如 `{"type": "ephemeral"}`）
- **THEN** 服务端返回 400，错误信息说明唯一合法形态为对象 `{"type": "delete"}`

#### Scenario: 额外键忽略
- **WHEN** `cache_control` 为 `{"type": "delete"}` 附加额外键的对象
- **THEN** 标记按合法处理，额外键被忽略

### Requirement: 全量重发与消息壳保留
客户端 SHALL 每轮原样重发全部消息（含已删段原文与标记），MUST NOT 修剪已删段。服务端物化剥离已删段时 MUST 保留消息结构壳（整条消息内容全删时空消息保留占位），以维持与前缀链的逐字节对齐。

#### Scenario: 整消息全删保留空壳
- **WHEN** 某 user 消息的全部内容段均为已删状态（carried）
- **THEN** 物化后该消息保留为空壳消息，不整条丢弃

#### Scenario: 未标记内容照常渲染
- **WHEN** 已删段与未删段共存于重发历史
- **THEN** 仅已删段被剥离，其余内容逐字渲染进 prompt

### Requirement: 先答后删时序
fresh 标记（∉ 共享账本）SHALL 在首次出现的当轮照常渲染进 prompt——本轮回答基于含被删内容的全文；删除手术 MUST 在本轮生成完成后执行；压缩自下一轮生效。删除轮的前缀命中 MUST 与不带删除的请求一致（TTFT 零损）。

#### Scenario: 删除轮回答基于全文
- **WHEN** 第 N 轮请求携带首次出现的 fresh 标记
- **THEN** 本轮 prompt 含该段全文（prompt_tokens 计入该段），回答正常生成，手术在生成完成后执行且不影响首字时延

#### Scenario: 删除下一轮生效
- **WHEN** 第 N 轮 fresh 删除执行完毕，第 N+1 轮全量重发
- **THEN** 第 N+1 轮有效 prompt 不含该段，本轮回执 `cache_deleted_input_tokens` 为 0

### Requirement: 回执语义
`usage.prompt_tokens_details.cache_deleted_input_tokens` SHALL 仅计本轮 fresh 删除的实际 token 总量；追平执行与 carried 剥离 MUST NOT 计入。回执中删除项的身份：tool 块用 `tool_call_id`，文本块用 fresh 标记的文档序。

#### Scenario: fresh 删除轮回执
- **WHEN** 本轮执行 fresh 删除
- **THEN** `cache_deleted_input_tokens` 大于 0 且等于被删 fresh 段 token 总和

#### Scenario: 无 fresh 的轮回执为 0
- **WHEN** 本轮仅发生追平手术或 carried 剥离
- **THEN** `cache_deleted_input_tokens` 等于 0

### Requirement: 摘要为普通消息
删除摘要 SHALL 由 Agent 自撰为普通消息随上下文每轮重发；服务端 MUST NOT 提供 summary 字段、墓碑模板或任何摘要渲染。摘要消息自身可再被 `cache_control: {"type": "delete"}` 标记（作为普通可删段）。

#### Scenario: 摘要作为上下文
- **WHEN** Agent 在删除轮随请求发送自撰摘要消息
- **THEN** 该消息按普通内容渲染进本轮及后续 prompt，参与前缀命中

### Requirement: 分流与原生路径
携带 `cache_control` 标记（任意取值——非法值也进托管路径以获得显式 400）或 `session_id` 的请求 SHALL 走 cache_edit 托管流程（物化 + 分类 + 手术管线）；无任何扩展的请求 MUST 走 100% 原生路径（与上游 vLLM 行为一致）；门禁关闭（`CACHE_EDIT_API` 非 1）时携带扩展的请求 MUST 400 显式拒绝。

#### Scenario: 纯 OpenAI 请求原生路径
- **WHEN** 请求不含 `session_id` 且无任何 `cache_control` 标记
- **THEN** 走原生路径，行为与上游 vLLM 完全一致

#### Scenario: 非法标记值也进托管路径
- **WHEN** 请求的消息携带 `cache_control` 但取值非法
- **THEN** 请求被分流到托管路径并返回显式 400（不静默走原生）

#### Scenario: 门禁关闭显式拒绝
- **WHEN** `CACHE_EDIT_API` 关闭且请求携带 `cache_control` 标记或 `session_id`
- **THEN** 返回 400（不静默忽略），错误信息附开启指引

