# inplace-delete-marks Delta

## MODIFIED Requirements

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

## REMOVED Requirements

### Requirement: 已退役扩展字段显式拒绝
**Reason**: 契约干净切换——退役字段（`cache_edits`、`window_blocks`、`tombstone`、`defer`、`text_id`，连同 `cache_labels`、`cache_edit_id`）从协议声明与服务端语义中整体移除；"显式拒绝哨兵"存在的前提（字段仍被声明）消失，随机器一并删除。
**Migration**: 客户端删除请求体中的全部旧扩展字段：会话标识只用 `session_id`；删除指令只用消息上的 `cache_control: {"type": "delete"}` 标记。携带旧字段的请求不再因此进入托管路径或得到 cache-edit 层的专项 400（按上游未知字段行为处理）。
