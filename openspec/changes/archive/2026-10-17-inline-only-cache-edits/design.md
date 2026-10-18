# Design: inline-only-cache-edits

## Context

插件当前有两条编辑路径：

1. **独立端点**：`POST /v1/cache_edits`（批量删除，支持 `defer` 懒删除 /
   `repair_tail` 补算 / `tombstone`）与 `POST /v1/cache_edits/flush`（强制执行
   pending 队列）。设计初期为调试与提前暴露能力而设。
2. **内联路径**：chat body 的 `cache_edits` 字段（先删后答），已支持删除 /
   墓碑 / W 窗口，但**不支持 defer 与 flush**。

实际使用确定 agent 只走内联（只在 body 里发指令块），独立端点成为多余暴露面，
且两条路径语义分叉（defer/repair_tail 仅独立端点有）。本设计将编辑能力收敛为
单一内联协议，移除独立端点。

关键现状约束（阅读代码确认）：

- `_chat_with_cache_edit()`（serving.py:514）：内联删除在渲染 prompt 前执行，
  本请求 messages 须已是删除/替换后形态（与压缩链逐字对齐才命中）。
- `_apply_edits()`（serving.py:207）：delete/defer/tombstone/合并手术逻辑已
  参数化，独立端点与内联共用——defer 移植主要是参数贯通而非重写。
- **墓碑鸡生蛋**：内联墓碑删除时，本请求 messages 需在段位置预置 marker 文本
  才能命中压缩链，但 marker 文本出自服务端回执（sliding_window_test BS 臂
  注释明确因此用独立端点先拿回执）。模板是确定性的（`{ref}` 替换），客户端
  可本地预计算，但模板可被 `CACHE_EDIT_TOMBSTONE_TEMPLATE` 环境变量定制，
  客户端无从得知生效值。
- 内联路径 `repair_tail=False`：本请求自身的 prefill 即压缩链尾部补算（prompt
  与压缩链对齐，缺失尾块在生成时自然回填）；`_flush_pending()` 内部自带
  mini-prefill 尾修。该不对称是合理的，保持。
- bench B/BT/BS 臂删除计独立墙钟（删除不计入 ask TTFT）；B2 臂才是内联。
  独立端点移除后需要保持"删除耗时可单独测量"。

## Goals / Non-Goals

**Goals:**

- 移除 `POST /v1/cache_edits`、`POST /v1/cache_edits/flush` 两个 agent 编辑
  端点（保留 inspect/refs/reset/verify/health 运维端点）。
- 内联协议补齐 defer（懒删除）与 flush 能力，回执口径与原独立端点一致。
- 解决内联墓碑的 marker 预知问题（模板服务端发布 + 客户端本地预计算）。
- 移除端点返回 410 Gone + 迁移提示（一个版本的过渡），不再是裸 404。
- 测试/基准/文档全量迁移到内联形态，行为不回退（命中率/语义对齐现状）。

**Non-Goals:**

- 不改手术机制（surgery_planner/worker_ops 不动）。
- 不改账本/WAL 数据模型（session_state 仅按需微调）。
- 不做多会话批量 flush（内联 flush 按请求 session_id 作用域；全量 flush 场景
  不存在了——独立端点没了）。
- 不做 per-edit 粒度 defer（body 顶层一个开关，整批同语义）。
- 不保留任何 agent 侧非 vLLM 编辑端点。

## Decisions

### D1: 编辑端点移除方式——410 Gone 过渡桩

移除两个路由处理器，替换为固定返回 `410 Gone` + JSON body（含迁移指引：
"edits are inline-only: send cache_edits in /v1/chat/completions body"）。
一个版本后删除桩。

- **为什么不是裸移除**：agent 开发者升级后拿到 404 {"detail":"Not Found"}
  无从排查；410 + 迁移文案把破坏性变更变成可自诊断的失败。
- **为什么不是环境变量门控**：用户已确认生产形态就是内联 only；门控会永久
  维护两条分叉路径，与收敛目标矛盾。

### D2: defer 内联化——body 顶层布尔字段

chat body 新增可选顶层字段 `defer`（与 `tombstone`/`window_blocks` 同级）：

```
defer 缺省 → CACHE_EDIT_LAZY_DELETE > 0 且 window_blocks == 0
defer 显式 → bool 值生效（window_blocks != 0 时强制 False，W 窗口删除恒立即）
```

- 语义与原独立端点 `defer` 完全一致：delete 指令入 pending 队列（claim_refs
  原子占用、坐标锁定链快照、墓碑项携带 marker 文本），达阈值自动 flush，
  回执 `deferred[]`。
- **回执位置**：非流式在 `usage.deferred[]` + `usage.deferred_total_tokens`
  （与现有 `usage.deleted[]` 并列）；流式在 usage 尾帧同字段。
- **为什么 body 顶层而不是 edit 内字段**：一批 edits 共享 defer 意图（要么都
  攒批要么都立即），per-edit 粒度只制造歧义组合；与原独立端点字段名一致，
  迁移零学习成本。
- **defer 轮的命中代价（固有，非新引入）**：defer 时链未手术，本请求
  messages（删除后形态）与未压缩链从首个删除点起分叉 → 该轮后缀重算；
  flush 后下一轮起恢复全命中。与原独立端点 defer 的行为对称，文档明示。

### D3: flush 内联化——`{"type": "flush"}` 指令

`cache_edits` 数组支持第二种指令类型：

```jsonc
{"cache_edits": [
  {"type": "delete", "cache_reference": "toolu_001"},   // 删除（可多个）
  {"type": "flush"}                                     // 强制执行本会话 pending
]}
```

- **执行顺序**：先处理全部 delete 指令（立即或入队），再执行 flush——覆盖
  "删这批并立刻结算"与"纯 flush"（数组只含 flush）两种意图。
- **作用域**：本请求 `session_id`（不提供全会话聚合——那是运维动作，随端点
  一起消失）。
- **搭载形态**：flush 指令随正常对话轮发送（messages 照常，生成照常）。纯
  flush 可用 `max_tokens: 1` 最小化生成成本。
- **回执**：`usage.flushed[]`（结构同 `deleted[]`：tokens/surgery_ms/
  blocks_injected/tombstone_text/marker_tokens）+ `usage.flushed_total_tokens`。
- **错误语义**：delete 指令校验失败（400/404/409）整请求失败、零手术（现有
  `_apply_edits` 原子性不变）；flush 是尽力而为——失败组（链逐出/淘汰）进
  `usage.edit_errors[]`，HTTP 仍 200（与原 flush 端点口径一致）。
- **为什么是指令而不是 body 字段**：flush 与 deletes 的先后关系是指令序列
  语义，放进同一数组自然表达；独立布尔字段（如 `defer_flush: true`）需要额
  外的顺序规则说明。

### D4: 墓碑 marker 预知——模板经 health 发布 + 客户端预计算

内联墓碑删除轮要命中压缩链，messages 须在段位置预置 marker 文本。方案：

1. `GET /v1/cache/edit/health`（保留端点）响应新增字段：
   `tombstone_template`、`tombstone_summary_template`（生效值，含环境变量
   覆盖后的实际文本）、`lazy_delete_threshold`。
2. 客户端启动时读 health 拿模板，删除轮本地计算 marker
   （`template.replace("{ref}", ref)`，摘要墓碑再填 `{summary}`）置入
   messages → 删除轮即全命中（对齐纯删除的内联形态）。
3. 回执 `deleted[].tombstone_text` 仍是**权威文本**（含消息末段去尾 `\n` 的
   语境修正）——客户端后续轮按回执回填；若客户端预计算与回执不一致（模板
   漂移），命中从该块清零，`cached_tokens` 可观测。
4. **回退形态**（客户端不预计算的简化实现）：删除轮 messages 用纯删除形态
   （段直接移除、无 marker），该轮从首个删除点起重算，回执拿到 marker 文本
   后下一轮起回填恢复命中。可用但有一轮重算代价，文档标注为次选。

- **为什么不是服务端替换渲染**（服务端收到 messages 后自行把段替换成
  marker）：渲染文本与客户端所发 messages 不再一致，违背"客户端对齐责任 +
  服务端零魔法"的既有契约哲学（occurrence/lstrip 等契约全部是客户端责任），
  且需在 claim 消费后保留 label 文本、文本级替换再处理空白语境，复杂度高。
- **边缘规则沿用**：marker 非消息末段时无修正；建议 marker 后接说明文字
  （现有文档建议），末段语境的 rstrip 规则文档已有。

### D5: repair_tail 不变——内联请求自身 prefill 即尾部修复

内联立即删除保持 `repair_tail=False`：本请求 prompt（删除后形态）与压缩链
对齐，prefill 自然补齐手术注入深度不足的尾块。`_flush_pending()` 内部的
mini-prefill 尾修保持（阈值自动 flush 没有搭载请求，必须自带）。行为与现状
一致，无代码变化，仅文档化。

### D6: 基准"删除计时"保持——B 臂改用 priming 请求模式

bench B/BT/BS 臂需要"删除耗时单独测量、不计入 ask TTFT"。迁移模式
（precision_test_serve B 臂已验证的同构形态）：

```
priming 请求：messages(删除后形态) + cache_labels + cache_edits + max_tokens=1
             （删除在此发生；墙钟/回执 surgery_ms 记为删除耗时）
ask 请求：    messages + question（正常生成，TTFT 从此计）
```

BS 臂（滑窗节奏）按 D4 本地预计算 marker，删除内联进当轮请求；ask 时残余
删除 + 最终 journal 批同样内联。B 与 B2 臂从此仅在 priming/ask 是否合并上
有差别（B 分两请求，B2 一请求），保留双臂语义。

### D7: 迁移映射（文档交付物）

| 旧调用 | 新等价 |
|---|---|
| `POST /v1/cache_edits {session_id, edits, tombstone, defer, window_blocks}` | `POST /v1/chat/completions {session_id, messages(删除后形态), cache_labels?, cache_edits, tombstone, defer, window_blocks}` |
| `POST /v1/cache_edits/flush {session_id}` | `POST /v1/chat/completions {session_id, messages(任意轮), cache_edits: [{"type":"flush"}], max_tokens:1}` |
| 回执顶层 `deleted[]/deferred[]/errors[]` | `usage.deleted[]/usage.deferred[]/usage.edit_errors[]` |

写入 API-REFERENCE.md 与 AGENT-INTEGRATION.md。

## Risks / Trade-offs

- [客户端模板漂移：环境变量定制模板后客户端预计算错误 → 删除轮命中崩 0]
  → health 发布生效模板；回执权威文本对账；生产建议用默认模板；命中数
  （cached_tokens）可观测、契约表明示。
- [纯 flush 需要搭载一个对话轮（生成 1 token 的开销）] → 文档化 max_tokens=1
  模式；懒删除阈值自动 flush 已覆盖绝大多数结算场景，显式 flush 低频。
- [defer 轮后缀重算（链未手术期间 messages 与链分叉）] → 与原独立端点 defer
  行为对称，非新引入；文档明示代价曲线（入队→flush 之间的轮全重算后缀）。
- [破坏性变更：既有独立端点调用方全部失效] → 410 过渡桩 + 迁移映射表；仓库
  内全部调用方（测试/基准/工具）在同一 change 内迁移完毕，grep 验证零残留。
- [B/BT/BS 臂迁移引入测量口径漂移（删除墙钟变成 priming 请求墙钟）]
  → priming 模式与 precision_test_serve B 臂同构（已验证）；bench 报告
  meta 记录协议版本，跨版本数据不直接对比 delete wall 字段。
- [concurrency_test 删除竞态用例迁移到内联后，并发请求形态变化（同会话并发
  chat 而非并发端点调用）] → claim_refs 原子性在协议层不变；用例改为并发
  chat+cache_edits，断言口径（后来者 409）不变。

## Migration Plan

1. 插件侧：路由替换（410 桩）、defer/flush 指令贯通、health 模板字段。
2. 测试/基准/工具侧：全量内联迁移（见 tasks.md 清单），先改冒烟
   （test_serve_mode）再改 agent_flow/concurrency，最后 bench 与滑窗。
3. 文档侧：README/API-REFERENCE/AGENT-INTEGRATION/T3-BENCH 同步。
4. 验证：单元（无 NPU）→ 冒烟 10 项 → agent flow 29 用例 → 小数据集
   bench 对比（命中率与迁移前同量级：B ≥96%、BS ≥93%）。
5. 回滚：单 commit 级回滚（端点恢复 + 测试恢复）；无数据格式变更
   （WAL/账本模型不动），回滚无状态残留。

## Open Questions

（无——三个范围问题已与用户确认：只收编辑端点、defer 内联化、内联回执够用。）
