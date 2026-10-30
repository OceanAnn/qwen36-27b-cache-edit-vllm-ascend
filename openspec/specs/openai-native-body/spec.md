# openai-native-body Specification

## Purpose
TBD - created by archiving change purge-legacy-contract. Update Purpose after archive.
## Requirements
### Requirement: 唯一扩展字段 session_id
请求体除 OpenAI Chat Completions 标准字段外，cache-edit 扩展 SHALL 仅识别顶层 `session_id`（str，会话标识；缺省回落 `"default"`）。历史扩展字段（`cache_edit_id`、`cache_labels`、`cache_edits`、`window_blocks`、`tombstone`、`defer`）MUST NOT 被声明、识别或赋予任何语义；携带旧字段本身 MUST NOT 构成托管路径信号（干净切换）。

#### Scenario: session_id 唯一会话标识
- **WHEN** 请求携带 `session_id`
- **THEN** 请求走托管流程，会话态（注册表/账本）按该 id 隔离

#### Scenario: 旧顶层字段不再分流
- **WHEN** 请求仅携带 `cache_edits`（无 `session_id`、无任何 `cache_control` 标记）
- **THEN** 请求走原生路径，旧字段按上游未知字段行为处理（cache-edit 层不解释、不拒绝）

#### Scenario: 消息内 text_id 不再被解释
- **WHEN** 消息携带 `text_id` 字段（无标记）
- **THEN** 字段被忽略，内容照常渲染；不因 `text_id` 报错或触发删除

### Requirement: 消息体纯 OpenAI 形态
托管路径的消息列表 SHALL 仅接受 OpenAI Chat Completions 形态：user/system 消息为字符串 content 或 text part 数组；assistant 消息为字符串 content（可空）与可选 `tool_calls` 数组；tool 消息为标准 content + `tool_call_id`。服务端 MUST NOT 接受或解释任何 Claude 形态内容（`tool_use`/`tool_result`/`thinking` 块形态输入）；托管路径遇到不认识的 content part 类型（非 text）MUST 返回 400。

#### Scenario: 标准三角色物化
- **WHEN** 请求包含 user（字符串与 text parts 两种 content）、assistant（`tool_calls`）、tool 消息
- **THEN** 物化渲染成功：工具调用按 hermes 格式序列化、tool 结果并入 user 侧、tools 烘焙进 system（渲染字节与变更前实现一致）

#### Scenario: 非 text part 拒绝
- **WHEN** user content 数组包含 `type` 非 `text` 的 part
- **THEN** 返回 400，错误信息说明托管路径仅支持 text part

#### Scenario: assistant content 为空
- **WHEN** assistant 消息 content 为 null 且携带 `tool_calls`
- **THEN** 物化正常（无文本前缀，仅渲染工具调用）

### Requirement: 渲染字节稳定
物化渲染机器（工具调用 hermes 序列化、tool 消息并入 user 消息、tools 烘焙文本、段拼接与首尾空白对齐、消息壳保留）MUST 与本变更前的实现对同一 OpenAI 输入产生**逐字节一致**的渲染文本；本契约变更 MUST NOT 引起渲染漂移（前缀缓存命中与手术坐标对齐依赖字节稳定）。

#### Scenario: 新旧实现对拍
- **WHEN** 同一 OpenAI 形态请求分别经变更前后的 materialize 物化
- **THEN** 输出消息序列的渲染文本逐字节相等

#### Scenario: tools 烘焙格式不变
- **WHEN** 请求携带 OpenAI function 形态 tools
- **THEN** 烘焙进 system 的文本与变更前逐字节一致（内部 schema 形状转换保留为渲染步骤）
