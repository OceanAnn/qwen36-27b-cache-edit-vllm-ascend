# API 速查手册（Cache Edit 插件）

> 所有扩展字段可选；**无扩展字段的请求 100% 走 vLLM 原生路径**。
> 契约语义与排错见 [AGENT-INTEGRATION.md](AGENT-INTEGRATION.md)。

## 1. 端点总览

| 端点 | 方法 | 用途 |
|---|---|---|
| `/v1/chat/completions` | POST | 标准 OpenAI chat + 扩展字段（打标 / 内联删除） |
| `/v1/cache_edits` | POST | 独立删除端点（推荐） |
| `/v1/cache_edits/flush` | POST | 强制执行懒删除 pending 队列 |
| `/v1/cache/inspect` | GET | 账本 + 引擎缓存对账（排查必备） |
| `/v1/cache/refs?session_id=` | GET | 会话在册 / 已删 ref 查询 |
| `/v1/cache/reset` | POST | 清空引擎前缀缓存（测试隔离用，不影响账本/WAL） |
| `/v1/cache/edit/health` | GET | 插件健康 + 兼容性探测报告 |
| `/v1/cache/verify` | POST | A/B 同流双算（调试用） |

## 2. chat 扩展字段

```jsonc
POST /v1/chat/completions
{
  "messages": [...],                  // 标准；每轮全量（无状态协议）
  "session_id": "sess-1",            // 可选，缺省 "default"；按会话隔离账本
  "cache_labels": [                   // 可选；为本轮 messages 中的段打标
    {
      "cache_reference": "<tool_use_id>",
      "content": "<该段渲染后全文（首段lstrip/末段rstrip）>",
      "occurrence": 1                 // 可选；= 自身位置前全文出现次数+1（嵌套计入）
    }
  ],
  "cache_edits": [ ... ],            // 可选；先删后答（一次请求，手术计入 TTFT）
  "window_blocks": 0,                // 可选；W 窗口（接缝后 k 块精确重算）
  "chat_template_kwargs": {"enable_thinking": false},
  "stream": true                     // 标准 SSE 流式
}
```

occurrence 语义错误会导致删除 404 / 命中崩 0——务必使用
[AGENT-INTEGRATION.md](AGENT-INTEGRATION.md) §2 参考客户端的计算逻辑。

## 3. 删除（/v1/cache_edits）

### 请求

```jsonc
{
  "session_id": "sess-1",
  "tombstone": true,                 // 墓碑替换（防残影幻觉，推荐 true）
  "defer": false,                    // true=懒删除（入队，回执 deferred）
  "window_blocks": 0,                // W 窗口（与 tombstone 组合暂不支持）
  "edits": [
    {"type": "delete", "cache_reference": "<tid>"},
    // 方式A（摘要嵌墓碑）才需要 summary；方式B（推荐）不传，
    // 摘要由客户端尾部追加：
    {"type": "delete", "cache_reference": "<tid>",
     "summary": "≤500字要点"}
  ]
}
```

### 回执（立即删除）

```jsonc
{
  "session_id": "sess-1",
  "cache_deleted_input_tokens": 5725,
  "deleted": [
    {"cache_reference": "<tid>",
     "tokens": 3725,                 // 该段删除的 token 数
     "surgery_ms": 330.6,
     "blocks_injected": 21,
     "blocks_skipped": 0,
     "tombstone_text": "[tool_result <tid> 已删除，数据不可用]\n",
     // ↑ 重发时被删段位置必须逐字回填此文本（单一事实源）；
     //   消息末段语境服务端已自动去尾 \n
     "marker_tokens": 20}
  ],
  "errors": []
}
```

### 回执（懒删除，未达阈值时 HTTP 200）

```jsonc
{"deferred": [{"cache_reference": "<tid>", "tokens": 1234,
               "tombstone_text": "..."}],
 "deferred_total_tokens": 1234}
```

## 4. 查询与运维

```bash
# 账本 + 引擎对账（链长/标签数/每链 engine_cached_blocks）
curl -s http://localhost:8915/v1/cache/inspect

# 会话在册/已删 ref
curl -s "http://localhost:8915/v1/cache/refs?session_id=sess-1"

# 健康检查（含 vLLM 内部 API 五点兼容探测）
curl -s http://localhost:8915/v1/cache/edit/health
```

## 5. 错误码

| HTTP | 场景 | 客户端动作 |
|---|---|---|
| 400 | label content 不在渲染文本中 / occurrence 越界 / summary 超 500 字 | 修 content 对齐或 occurrence 计算 |
| 404 | ref not tracked（未注册 / 已被先前手术丢弃） | 查 /v1/cache/refs；数据预检 tools_prefix_check |
| 409 | already deleted / 批内重复 / 跨链 ambiguous | 幂等忽略 / 去重 / 拆分 |
| 409 | 手术源块被 LRU 逐出（RuntimeError 语义） | 安全降级为部分重算，非错误 |

## 6. 服务端环境变量（常用）

| 变量 | 默认 | 说明 |
|---|---|---|
| `CACHE_EDIT_PLUGIN` | `1` | 总开关 |
| `CACHE_EDIT_TOMBSTONE` | `0` | `1`=墓碑删除全局默认（请求级 `tombstone` 可覆盖） |
| `CACHE_EDIT_TOMBSTONE_TEMPLATE` | `[tool_result {ref} 已删除，数据不可用]\n` | 墓碑模板（必须尾 `\n`，缺失自动补） |
| `CACHE_EDIT_LAZY_DELETE` | `0` | `>0`=懒删除累计阈值（token 数） |
| `CACHE_EDIT_MERGE_SPANS` | `0` | `1`=多段单次合并手术 |
| `CACHE_EDIT_MAX_SESSIONS` / `CACHE_EDIT_MAX_CHAINS` | `32` / `4` | 账本容量 |
| `CACHE_EDIT_STATE_DIR` | `/tmp/cache_edit_state` | WAL 目录 |
| `CACHE_EDIT_SUMMARY_MAX` | `500` | 方式A 摘要上限（字符） |
| `CACHE_EDIT_RPC_PORT` | `25890` | API↔EngineCore 命令通道 |

完整列表见 [../README.md](../README.md) 环境变量表。

## 7. 一次性 curl 示例

```bash
# 打标 + 生成
curl -s http://localhost:8915/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "session_id": "demo", "max_tokens": 1,
  "messages": [{"role": "user",
    "content": "TOOL_RESULT demo_001\n<查询结果全文>\n数据入库。"}],
  "cache_labels": [{"cache_reference": "demo_001",
                    "content": "TOOL_RESULT demo_001\n<查询结果全文>\n"}]
}'

# 墓碑删除
curl -s http://localhost:8915/v1/cache_edits -H 'Content-Type: application/json' -d '{
  "session_id": "demo", "tombstone": true,
  "edits": [{"type": "delete", "cache_reference": "demo_001"}]
}'

# 重发（被删段位置 = 回执 tombstone_text 逐字）
curl -s http://localhost:8915/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "session_id": "demo",
  "messages": [{"role": "user",
    "content": "[tool_result demo_001 已删除，数据不可用]\n数据入库。继续。"}]
}'
```
