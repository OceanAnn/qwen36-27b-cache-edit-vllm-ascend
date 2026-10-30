# Cache Edit 接口文档

标准 `POST /v1/chat/completions` 接口，加两个扩展字段即可。不新增任何端点，`max_tokens`、`temperature`、`stream` 等标准字段照常使用。

## 1. 扩展字段

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `session_id` | string | 是 | 会话标识，每个请求都带 |
| `cache_edits` | array | 否 | 删除指令列表，要删内容时才带 |

vLLM 原生支持的其他请求参数（如 `chat_template_kwargs`）在本路径下行为不变。

## 2. messages 构造

自然的 OpenAI 风格结构化消息：

- `system`：content 为字符串
- `assistant`：content 为字符串，或块数组（`text` / `tool_use` / `thinking`）
- `user`：content 为字符串，或块数组（`text` / `tool_result`）

| 块类型 | 必需字段 |
|---|---|
| `{"type": "text", "text": "..."}` | `text` |
| `{"type": "tool_use", "name": "...", "input": {...}}` | `name`, `input` |
| `{"type": "tool_result", "tool_use_id": "...", "content": "..."}` | `tool_use_id`, `content`（字符串或 text 块数组） |

**`tool_result` 是唯一可删除的内容类型**，以它的 `tool_use_id` 为引用 ID。图片等非文本块不支持（返回 400）。

## 3. 删除指令（cache_edits 数组元素）

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `type` | string | 是 | 固定 `"delete"` |
| `cache_reference` | string | 是 | 要删的 tool_result 的 `tool_use_id` |
| `summary` | string | 否 | 该条结果的要点摘要。给了模型可引用要点，不给就是普通"已删除"标记 |

要点：

- 指令随任意一轮请求发送；**下一轮起生效**，届时 messages 仍原样重发即可
- 一次请求可带多条删除指令

## 4. 示例

第 2 轮（删除 toolu_01A）：

```json
POST /v1/chat/completions
{
  "model": "qwen36-27b",
  "session_id": "agent-session-001",
  "messages": [
    {"role": "system", "content": "你是一个网络运维助手。"},
    {"role": "user", "content": "排查 haca002 的认证失败问题"},
    {"role": "assistant", "content": [
      {"type": "text", "text": "我先查询认证日志。"},
      {"type": "tool_use", "name": "query_logs", "input": {"host": "haca002"}}
    ]},
    {"role": "user", "content": [
      {"type": "tool_result", "tool_use_id": "toolu_01A", "content": "（完整原始日志）"},
      {"type": "text", "text": "请分析原因"}
    ]}
  ],
  "cache_edits": [
    {"type": "delete", "cache_reference": "toolu_01A",
     "summary": "haca002 认证失败 109 次，原因是该账号被手动锁定"}
  ],
  "max_tokens": 1024,
  "temperature": 0
}
```

第 3 轮起（正常请求，**去掉 cache_edits，messages 原样重发**）：

```json
{
  "model": "qwen36-27b",
  "session_id": "agent-session-001",
  "messages": [
    ...与上一轮完全相同的历史（toolu_01A 的 tool_result 块保留在原地）...,
    {"role": "assistant", "content": "根据查询结果，..."},
    {"role": "user", "content": "那 haca003 呢？"}
  ],
  "max_tokens": 1024
}
```

第 2 轮的响应（标准 `chat.completion`，`usage` 内新增一个字段）：

```json
{
  "id": "chatce-...",
  "object": "chat.completion",
  "created": 1729500000,
  "model": "qwen36-27b",
  "choices": [{
    "index": 0,
    "finish_reason": "stop",
    "message": {"role": "assistant", "content": "根据查询结果，haca002 的认证失败共 109 次，原因是该账号被手动锁定。"}
  }],
  "usage": {
    "prompt_tokens": 21532,
    "completion_tokens": 350,
    "total_tokens": 21882,
    "cache_deleted_input_tokens": 5120
  }
}
```

`cache_deleted_input_tokens`：本请求删除指令删掉的 token 总数，未携带删除指令时为 0（流式时该字段在 usage 尾帧中，始终下发）。

## 5. 注意事项

1. **历史原样重发**：不修剪、不改写，被删的 tool_result 块也保留——服务端按 `tool_use_id` 自动替换
2. 已发送过的消息内容不要修改（缓存会从修改点失效，功能不受影响，性能退化）
3. 保证 `tool_use_id` 唯一（重复 ID 只有第一处可删）
4. HTTP 200 即本轮全部删除指令执行成功，删除的 token 总数见响应 `usage.cache_deleted_input_tokens`
