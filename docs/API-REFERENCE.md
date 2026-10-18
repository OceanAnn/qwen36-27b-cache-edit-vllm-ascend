# API 速查手册（Cache Edit 插件 · inline-only + server-managed-context）

> 所有扩展字段可选；**无扩展字段的请求 100% 走 vLLM 原生路径**。
> 编辑操作唯一入口 = `/v1/chat/completions` body 的 `cache_edits` 指令块
> （独立编辑端点已移除，路由留 410 Gone 过渡桩）。
> 契约语义与排错见 [AGENT-INTEGRATION.md](AGENT-INTEGRATION.md)。

## 1. 端点总览

| 端点 | 方法 | 用途 |
|---|---|---|
| `/v1/chat/completions` | POST | 标准 OpenAI chat + 扩展字段（打标 / **内联删除 / defer / flush**） |
| `/v1/cache_edits` | POST | ~~独立删除~~ **已移除（410）**——用 chat 内联 `cache_edits` |
| `/v1/cache_edits/flush` | POST | ~~懒删除结算~~ **已移除（410）**——用 `{"type":"flush"}` 指令 |
| `/v1/cache/inspect` | GET | 账本 + 引擎缓存对账（排查必备） |
| `/v1/cache/refs?session_id=` | GET | 会话在册 / 已删 ref 查询 |
| `/v1/cache/reset` | POST | 清空引擎前缀缓存（测试隔离用，不影响账本/WAL） |
| `/v1/cache/edit/health` | GET | 插件健康 + 兼容性探测 + **生效配置**（墓碑模板/懒删阈值） |
| `/v1/cache/verify` | POST | A/B 同流双算（调试用） |

## 2. chat 扩展字段（编辑唯一入口）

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
  "cache_edits": [                    // 可选；先删后答（手术计入本请求）
    {"type": "delete", "cache_reference": "<tid>", "summary": "≤500字要点"},
    {"type": "delete", "cache_reference": "<tid2>"},
    {"type": "flush"}                 // 可选；结算本会话懒删除 pending 队列
  ],
  "tombstone": true,                  // 可选；墓碑替换（防残影幻觉，推荐 true）
  "defer": false,                     // 可选；delete 指令懒删除（入队，回执 deferred[]）
                                      //   缺省跟随 CACHE_EDIT_LAZY_DELETE；W 窗口下恒立即
  "window_blocks": 0,                 // 可选；W 窗口（接缝后 k 块精确重算；与 tombstone
                                      //   组合暂不支持，W 优先降级纯删除）
  "chat_template_kwargs": {"enable_thinking": false},
  "stream": true                      // 标准 SSE 流式（usage 尾帧含全部编辑回执）
}
```

规则：
- `cache_edits` 指令原子：任一 delete 无效（未声明 404 / 已删 409 /
  重复或跨链 400 / 非法 type 400）→ 整请求失败，零手术零入队；
- `{"type":"flush"}` 幂等（首个结算 pending，后续队列已空自然空转），
  按本请求 `session_id` 作用域，失败组进 `usage.edit_errors[]`（HTTP 仍
  200）；纯 flush 可搭载任意对话轮 + `max_tokens: 1` 最小化生成成本；
- 删除指令处理完毕后才执行 flush 指令（"删这批并立刻结算"语义）。

occurrence 语义错误会导致删除 404 / 命中崩 0——务必使用
[AGENT-INTEGRATION.md](AGENT-INTEGRATION.md) §2 参考客户端的计算逻辑。

## 2b. 托管形态（server-managed-context，推荐新集成）

**客户端零契约**：只发自然结构化消息 + 删除指令——序列化、打标、
被删段替换全部在服务端完成。

```jsonc
POST /v1/chat/completions
{
  "session_id": "sess-1",              // 托管触发字段之一（见下）
  "messages": [
    {"role": "system", "content": "..."},        // 原样；tools 会烘焙进此文本
    {"role": "user", "content": [               // 结构化块数组 ⇒ 托管
      {"type": "tool_result",
       "tool_use_id": "toolu_01",               // 内容寻址主键
       "content": "<工具结果全文>"},
      {"type": "text", "text": "数据入库。"}
    ]},
    {"role": "assistant", "content": [          // 原样（tool_use 块照发）
      {"type": "tool_use", "id": "toolu_01",
       "name": "query", "input": {...}},
      {"type": "text", "text": "已确认。"}
    ]}
    // …… 全量历史，每轮原样重发（含已被删除的块——服务端替换）
  ],
  "tools": [...],                      // 可选；服务端烘焙进 system（转发前移除）
  "cache_edits": [                     // 删除指令与手动契约完全一致
    {"type": "delete", "cache_reference": "toolu_01"}
  ],
  "tombstone": true                    // 墓碑口径与手动契约一致
}
```

规则与语义：

- **触发**：body 含 `session_id` / `cache_labels` / `cache_edits` 任一即进
  插件路径；任一消息 content 为**块数组** ⇒ 托管物化（纯字符串消息 =
  手动契约路径，行为不变）；
- **自动打标**：`tool_result` 块按 `tool_use_id` 自动注册标签（occurrence
  v2 服务端计算）——不再发送 `cache_labels`；显式 `cache_labels` 仍可用
  （覆盖同 ref 自动标签）；
- **替换**：已删 ref 的 `tool_result` 块在**后续请求**中被服务端按
  `tool_use_id` 块级替换——`tombstone` 删除 → 回执墓碑文本原位替换；
  纯删除 → 块跳过、保留空壳消息。客户端**永远全量重发原始历史**，
  无需修剪、无需回填 marker；
- **替换记录生命周期**：随会话存活（会话 LRU 淘汰即停止替换——之后
  的原始块按未删渲染）；不受 `CACHE_EDIT_REF_TTL` 影响（TTL 只管
  409 重复删除判定）；defer 入队即记录（指令即删除语义）；
- **未知块类型**（vision 等）→ 400 明确报错，不静默丢弃；
- 回执（`usage.deferred[]/flushed[]/edit_errors[]/deleted[]`）与
  `/v1/cache/refs`、`/v1/cache/inspect` 等端点两种形态通用。

| 对比 | 手动契约（§2） | 托管形态（§2b） |
|---|---|---|
| messages | 客户端序列化字符串 | 原始结构化块数组 |
| cache_labels | 必发（occurrence 自算） | 不发（服务端自动） |
| 删除后历史 | 客户端修剪/回填 marker 重发 | 原样全量重发（服务端替换） |
| tools | 客户端烘焙进 system | `body.tools`（服务端烘焙） |
| 删除指令 | `cache_edits`（同） | `cache_edits`（同） |
| 位对齐保证 | — | 物化输出与手动契约逐字节一致（`test_materialize_align.py` 对拍守护） |

## 3. 编辑回执（统一在 usage）

非流式响应与流式 usage 尾帧（`choices: []` 帧）口径**逐键一致**：

```jsonc
"usage": {
  "prompt_tokens": 5625, "completion_tokens": 384, ...,
  "cached_tokens": 4608,              // 前缀命中
  "recomputed_tokens": 1017,
  "cache_deleted_input_tokens": 3725, // 本请求 delete 指令的立即删除量
  "deleted": [                        // 立即删除回执（每段）
    {"cache_reference": "<tid>",
     "tokens": 3725,                  // 该段删除的 token 数
     "surgery_ms": 330.6,
     "blocks_injected": 21, "blocks_skipped": 0,
     "tombstone_text": "[tool_result <tid> 已删除，数据不可用]\n",
     // ↑ 墓碑删除时下发；重发时被删段位置必须逐字回填此文本（单一
     //   事实源；消息末段语境服务端已自动去尾 \n）
     "marker_tokens": 20}
  ],
  "deferred": [                       // defer 入队明细（未手术）
    {"cache_reference": "<tid>", "tokens": 1234,
     "tombstone_text": "..."}         // 墓碑 defer 时下发（结算前即可预置）
  ],
  "deferred_total_tokens": 1234,
  "flushed": [ ... ],                 // flush 指令结算回执（结构同 deleted[]）
  "flushed_total_tokens": 1234,
  "edit_errors": []                   // flush 失败组（链逐出/淘汰；HTTP 仍 200）
}
```

**defer 轮的命中代价（固有）**：defer 时链未手术，本请求 messages
（删除后形态）与未压缩链从首个删除点起分叉 → 该轮后缀重算；flush 完成
后同形态请求恢复全命中。

## 4. 墓碑 marker 预计算（删除轮全命中）

`GET /v1/cache/edit/health` 发布生效配置：

```jsonc
{"ok": true, ...,
 "tombstone_template": "[tool_result {ref} 已删除，数据不可用]\n",
 "tombstone_summary_template": "[tool_result {ref} 已删除 | 摘要: {summary}]…\n",
 "lazy_delete_threshold": 0}
```

客户端启动时读 health 拿模板，删除轮本地计算
`template.replace("{ref}", tid)`（摘要墓碑再填 `{summary}`）原位置入
messages → 删除轮即与替换链对齐（对齐纯删除的内联形态）。回执
`tombstone_text` 仍是**权威文本**（含消息末段去尾 `\n` 语境修正）——
后续轮按回执回填；预计算与回执不一致时命中从该块清零（`cached_tokens`
可观测）。回退形态：删除轮 messages 用纯删除形态（段直接移除、无
marker），该轮从首个删除点起重算，回执拿到 marker 后下一轮起回填恢复
命中——可用但有一轮重算代价，次选。

## 5. 查询与运维

```bash
# 账本 + 引擎对账（链长/标签数/每链 engine_cached_blocks/pending）
curl -s http://localhost:8915/v1/cache/inspect

# 会话在册/已删 ref（已删条目含 mode/tombstone_text——托管替换可观测）
curl -s "http://localhost:8915/v1/cache/refs?session_id=sess-1"
# → {"registered": {...}, "deleted": {"toolu_01":
#      {"ts": ..., "mode": "tombstone", "tombstone_text": "[tool_result toolu_01 已删除，数据不可用]\n"}}}

# 健康检查（含 vLLM 内部 API 五点兼容探测 + 生效配置发布）
curl -s http://localhost:8915/v1/cache/edit/health
```

## 6. 错误码

| HTTP | 场景 | 客户端动作 |
|---|---|---|
| 400 | label content 不在渲染文本中 / occurrence 越界 / edits 重复 / 跨链混删 / 非法 edit type / summary 超 500 字 / **托管消息含未知块类型（vision 等）** | 修 content 对齐或 occurrence 计算；拆分批次；托管路径降级为手动契约（文本+tool_result/tool_use 块） |
| 404 | ref not tracked（未注册 / 已被先前手术丢弃） | 查 /v1/cache/refs；数据预检 tools_prefix_check |
| 409 | already deleted / 手术源块被 LRU 逐出（链不足一块） | 幂等忽略 / 安全降级为部分重算，非错误 |
| 410 | POST /v1/cache_edits（含 /flush） | 独立编辑端点已移除——迁移到内联（见 §8） |

## 7. 服务端环境变量（常用）

| 变量 | 默认 | 说明 |
|---|---|---|
| `CACHE_EDIT_PLUGIN` | `1` | 总开关 |
| `CACHE_EDIT_TOMBSTONE` | `0` | 1=墓碑删除全局默认（请求级 `tombstone` 可覆盖） |
| `CACHE_EDIT_TOMBSTONE_TEMPLATE` | `[tool_result {ref} 已删除，数据不可用]\n` | 墓碑模板（必须尾 `\n`，缺失自动补） |
| `CACHE_EDIT_LAZY_DELETE` | `0` | >0=内联 delete 指令的 defer 缺省开启（累计 token 阈值；请求级 `defer` 可覆盖） |
| `CACHE_EDIT_MERGE_SPANS` | `0` | 1=多段单次合并手术 |
| `CACHE_EDIT_MAX_SESSIONS` / `CACHE_EDIT_MAX_CHAINS` | `32` / `4` | 账本容量 |
| `CACHE_EDIT_STATE_DIR` | `/tmp/cache_edit_state` | WAL 目录 |
| `CACHE_EDIT_SUMMARY_MAX` | `500` | 摘要墓碑 summary 上限（字符） |
| `CACHE_EDIT_RPC_PORT` | `25890` | API↔EngineCore 命令通道 |

完整列表见 [../README.md](../README.md) 环境变量表。

## 8. 迁移映射（独立端点 → 内联）

| 旧调用（已移除，410） | 内联等价 |
|---|---|
| `POST /v1/cache_edits` `{"session_id", "edits":[delete…], "tombstone", "defer", "window_blocks"}` | `POST /v1/chat/completions` `{"session_id", "messages"(删除/替换后形态), "cache_labels"?, "cache_edits":[delete…], "tombstone", "defer", "window_blocks"}` |
| `POST /v1/cache_edits/flush` `{"session_id"}` | `POST /v1/chat/completions` `{"session_id", "messages"(任意轮), "cache_edits":[{"type":"flush"}], "max_tokens":1}` |
| 回执顶层 `deleted[] / deferred[] / errors[]` | `usage.deleted[] / usage.deferred[] / usage.edit_errors[]`（另增 `usage.flushed[]`） |

## 9. 一次性 curl 示例

```bash
# 打标 + 生成
curl -s http://localhost:8915/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "session_id": "demo", "max_tokens": 1,
  "messages": [{"role": "user",
    "content": "TOOL_RESULT demo_001\n<查询结果全文>\n数据入库。"}],
  "cache_labels": [{"cache_reference": "demo_001",
                    "content": "TOOL_RESULT demo_001\n<查询结果全文>\n"}]
}'

# 内联墓碑删除（messages 已按 health 模板预置 marker，回执确认）
curl -s http://localhost:8915/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "session_id": "demo", "max_tokens": 16, "tombstone": true,
  "messages": [{"role": "user",
    "content": "[tool_result demo_001 已删除，数据不可用]\n数据入库。继续。"}],
  "cache_edits": [{"type": "delete", "cache_reference": "demo_001"}]
}'

# 内联 defer 入队 + flush 结算（纯 flush 搭载最小生成）
curl -s http://localhost:8915/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "session_id": "demo", "max_tokens": 1, "defer": true,
  "messages": [{"role": "user", "content": "数据归档。"}],
  "cache_edits": [{"type": "delete", "cache_reference": "demo_002"},
                  {"type": "flush"}]
}'
```
