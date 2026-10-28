# 缓存删除接口（最小改动版）

> **请求**：现有 OpenAI 请求基础上，新增 1 个顶层字段 `cache_edit_id`（会话
> 唯一标识，原 `session_id`）；删除轮再新增 1 个顶层字段 `cache_edits`
> **响应**：现有 OpenAI 响应基础上，`usage.prompt_tokens_details` 内**新增 1 个字段**
> **摘要删除**：删除指令可选携带 `summary` 子字段（不新增顶层字段）
> **消息格式**：tool 结果**零改动**（`tool_call_id` 即删除 ID）；需要删除的
> 文本段加 `text_id`（仅该条消息）

---

## 0. 开放范围与总开关（internal-only）

**本接口仅用于内部调试与通信，暂不开放给外部部署。**

全部扩展面（请求字段 `cache_edit_id` / `cache_edits` / `session_id` /
`cache_labels`、`window_blocks`、`tombstone`、`defer`，以及运维/调试端点
`/v1/cache/*`）统一受服务端总开关 `CACHE_EDIT_API` 门禁，**默认关闭**：

| 部署形态 | CACHE_EDIT_API | 行为 |
|---|---|---|
| 内部（调试/通信） | `1`（`deploy/run_vllm_serve.sh` 内部部署默认置 1） | 完整契约（本文档全部行为） |
| 外部/未知 | 未设置或非 `1` | 携带扩展字段的请求 **400 显式拒绝**（错误信息附开启指引，流式/非流式一致）；`/v1/cache/*` 端点不挂载（404）；普通请求（无扩展字段）100% 原生路径，与上游 vLLM 行为一致 |

> 设计要点：关闭态**不静默忽略**扩展字段——客户端误以为会话/删除已
> 生效是最危险状态，宁可显式 400。删除回执等扩展 usage 字段仅在
> 开启态且实际发生编辑时出现。负向验收：`deploy/test_gate_off.py`。

---

## 1. 正常轮（与现在完全一样，无需任何新字段）

```jsonc
{
  "model": "qwen36-27b",
  "cache_edit_id": "",
  "messages": [
    {"role": "assistant", "content": null, "tool_calls": [
      {"id": "call_001", "type": "function",
       "function": {"name": "query", "arguments": "{...}"}}]},
    {"role": "tool", "tool_call_id": "call_001", "content": "<工具结果全文>"},
    {"role": "user", "content": [
      {"type": "text", "text_id": "note_01", "text": "<这段文本以后可能要删>"},
      {"type": "text", "text": "数据入库。"}
    ]}
  ],
  "max_tokens": 512,
  "temperature": 0
}
```

说明：
- **tool 结果**：`tool_call_id` 就是删除用的 ID，消息格式**不用改**；
- **文本段**：两种等价形态——**块级**（如上例，主形态）：content 为块数组、
  目标段加 `text_id`，可只标消息内的部分段；**消息级简写**：content 保持
  字符串、消息上加 `"text_id": "..."`，整条消息作为一个可删段。其余消息
  保持原样；
- `cache_edit_id`：会话唯一标识（原 `session_id`），同一会话恒定不变。

## 2. 删除轮（随正常请求内联发送，新增 1 个字段 `cache_edits`）

**纯删除**——段整体移除（下一轮起从上下文消失）：

```jsonc
{
  "model": "qwen36-27b",
  "cache_edit_id": "sess-001",
  "messages": [ ...与正常轮完全相同，原样全量重发... ],
  "cache_edits": [
    {"type": "delete", "cache_reference": "call_001"},
    {"type": "delete", "cache_reference": "note_01"}
  ],
  "max_tokens": 512
}
```

**摘要删除**——段删除、原位保留一份摘要（同一字段，指令多 1 个可选子字段）：

```jsonc
"cache_edits": [
  {"type": "delete", "cache_reference": "call_001",
   "summary": "终端共 68722，在线 9311，数据每日凌晨刷新"}
]
```

同一批可混用（带 `summary` 的摘要删除，不带的纯删除）。有 `summary` 的段
删除后原位保留服务端包装的摘要标记（防幻觉三层：要点可用 / 其余明细已
不可用 / 需要时重新获取）；包装文本由服务端模板固定，agent 只传裸摘要。
tool 结果与文本段均可使用。

**执行时序（先答后删，下一轮生效）**：删除与提问同一请求，顺序固定
**先生成本轮回答、后执行删除**——本轮回答基于当前上下文（含将被删内容），
**首字/增量时延与不带删除的请求完全一致**；删除手术在生成完成后执行
（实测 10–130ms，随链长与批内段数增长），本回合照常携带删除结果，
**压缩自下一轮生效**。

重算摊销口径：删除点**之前**的前缀块保持命中；删除点**之后**的链段由
下一轮 prefill **一次性重算**后恢复命中（手术的行级注入止于源链完整块
前缀——该成本与删除时序无关，任何删除方案都付同一笔；先答后删仅把它
从删除轮挪到了下一轮）。删除的本质收益 = KV 显存释放 + 上下文窗口
缩短 + 删除点前缓存保持与后续轮次命中。

确定性错误（ID 未注册 / 已删过）在生成前校验，照常 404/409 快速返回；
极少数运行期失败（目标块被缓存逐出）计入回执、HTTP 200。手术在引擎
主循环内串行执行（毫秒级），**不中断、不修改其他会话的请求与缓存**
（共享前缀块由引用计数保护；多会话并发删除经压测验证）。

## 3. 响应（标准响应 + `prompt_tokens_details` 内 1 个字段）

```jsonc
{
  "id": "chatcmpl-8c1d40e2f5a3",
  "object": "chat.completion",
  "created": 1792921538,
  "model": "qwen36-27b",
  "choices": [
    {"index": 0, "finish_reason": "stop",
     "message": {"role": "assistant", "content": "已确认，在线 VIP 终端共 9311。"}}
  ],
  "usage": {
    "prompt_tokens": 2465,
    "completion_tokens": 18,
    "total_tokens": 2483,
    "prompt_tokens_details": {
      "cached_tokens": 2440,
      "cache_deleted_input_tokens": 1988   // ← 唯一新增：本轮删除的 token 总数
    }
  }
}
```

> 注：`prompt_tokens_details` 为 OpenAI/vLLM 官方既有字段（复数），
> 本字段挂在其内——对标准响应的改动为 0 个新顶层键。

## 4. 规则

1. `cache_edit_id`：会话唯一标识（原 `session_id`），同一会话恒定不变；
2. messages 每轮**原样全量重发**，已删段由服务端自动移除/替换，客户端不修剪；
3. ID 会话内唯一（`tool_call_id` 与文本段 `text_id` 不能重复）；
4. 删除未注册的 ID → `404`；重复删除同一 ID → `409`；运行期失败
   （目标块被逐出）计入回执、HTTP 200；
5. **先答后删**：删除在本轮生成完成后执行、下一轮生效——首字/增量时延
   与不带删除的请求完全一致；
6. `cache_deleted_input_tokens` 恒存在（`usage.prompt_tokens_details` 内）：
   正常轮为 0，删除轮为实际删除总数（按被删原文全长计；摘要标记保留在
   上下文中，其长度体现在 `prompt_tokens`）；
7. `summary` 可选（非空字符串、≤500 字）：携带 = 摘要删除，不携带 = 纯删除；
8. 会话状态由服务端管理：默认 32 会话按活跃度 LRU、已删记录 24h 过期
   （均可用环境变量调整）——ID 唯一性的有效期即会话存续期。WAL 落盘保的
   是**删除记录**（防服务重启后全量重发时已删内容复活）；KV 缓存本身
   重启即冷、由后续请求正常重建（与原生 vLLM 一致）。
