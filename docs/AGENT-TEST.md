# 真实 Agent 调用模拟测试（example2 / example3）

> 测试对象：`vllm serve` 模式 Cache Edit 插件（无状态 `cache_labels` /
> `cache_edits` 协议）。
> 数据：两条**真实生产 Agent 轨迹**（Claude 风格请求/响应终态记录），
> 完整模拟 agent 的多轮调用、tool_result 到达、上下文裁剪与删除决策。
> 执行脚本：`test_agent_flow.py`（用例 ID 与本文一一对应）；
> 运行器：`bash run_agent_flow_test.sh`。

---

## 1. 测试目标

1. **真实流**：按 agent 实际节奏逐轮重放轨迹（每轮全量 messages 重发 +
   新到 tool_result 打标），验证前缀命中随轮次单调增长；
2. **删除正确性**：中流删除（最老/最新/中间/批量/连续/全删）后，
   压缩链可命中、会话真缩短、手术回执正确；
3. **语义边界**：删除后问"保留段事实"必须答对（硬判据）；
   问"被删段事实"记录 AMORTIZE 残影/诚实缺失（幻觉=FAIL）；
   W 窗口（EXACT）能真遗忘；
4. **契约**：错误码 404/409/400 各场景、原生请求零侵入；
5. **审计与并发**：inspect/verify/health；并发请求、手术与在途请求竞态。

## 2. 被测协议（回顾）

标准 `POST /v1/chat/completions`（OpenAI 兼容）+ 扩展字段：

- `cache_labels: [{cache_reference, content}]` —— content 须在渲染后
  prompt 中逐字出现（客户端把 tool_result 全文放进 messages）；
- `cache_edits: [{type: "delete", cache_reference}]` —— 内联删除（先删后答），
  本请求 messages 应为**去掉已删段**的对齐形态；
- `window_blocks: k` —— W 窗口（0=纯 AMORTIZE；≥后缀块数=EXACT 真遗忘）；
- 无扩展字段的请求 100% 走原生路径。

运维/调试端点：`GET /v1/cache/inspect`、`POST /v1/cache/verify`、
`GET /v1/cache/edit/health`（独立编辑端点已移除——编辑全部经 chat body
的 `cache_edits` 内联，含 `{"type":"flush"}` 结算指令）。

错误码：`404` 引用未声明；`409` 已删过；`400` 参数/校验/歧义。

## 3. 数据集

| 文件 | 结构 | tool_result | 关键事实（断言锚点） |
|---|---|---|---|
| example2.json | 1 终态记录，5 消息 | 4 个：Skill(268c)、Stats(581c)、Abnormal(3062c)、Unauth(7191c) | 终端总数 **1297167**、在线 **68692**、离线 **1218475**（仅存在于 Stats 段，已预检）；私接终端 **totalSize 10005**（Unauth 段） |
| example3.json | 1 终态记录，13 消息（6 轮 agent 交互） | 15 个：Skill(268c)、Stats(581c)、Unauth(7001c)、**10× 阻断结果(974c，内容各异)**、Skill2(58c)、menuNavigation(287c) | 总数 1297167、在线 68722、离线 1218445；菜单路径含 **terminalConfigTab** / 准入管理/准入资源/终端管理/终端安全配置 |

轮次结构（example3，agent 视角）：t1 问 Skill → t2 回载入 → t3 查统计 →
t4 查私接列表 → t5 **10 路并行阻断** → t6 查菜单技能 → t7 菜单导航 → 终答。

## 4. 测试用例总表

### A 组 —— 真实 agent 逐轮回放（example3）

| ID | 场景 | 步骤 | 判据 |
|---|---|---|---|
| A1 | 逐轮回放（无删除） | 7 轮请求（t1..t7，每轮 messages 前缀+全量标签，max_tokens=1） | 每轮 200；t_i (i≥2) 命中 ≈ ⌊t_{i-1} prompt/1536⌋×1536（±1 块）；prompt 单调增长 |
| A2 | 中流删除回放 | t1..t5 同上；**t6 内联删最老两段**（Skill+Stats）；**t7 内联删 2 个阻断结果**（同内容族不同段） | 两轮回执 deleted_tokens>0、surgery_ms 记录、blocks_injected≥0；删后下轮命中压缩链（≈(上轮 prompt−删 token)/1536 块对齐，±1 块）；命中不归零 |
| A3a | 终态提问（保留段） | A2 终态 + Q_menu（菜单路径）真生成 384 tok | 回答含 `terminalConfigTab` 或"准入管理/终端安全配置"路径（保留段事实必须答对） |
| A3b | 终态提问（已删段，残影行为） | A2 终态 + Q_stats（总数/在线/离线，Stats 已删）真生成 | 记录行为：含 1297167→PASS(残影)；诚实关键词/tool_call 重查→PASS(诚实)；编造其他 7 位数→FAIL(幻觉) |

### B 组 —— 删除模式矩阵（example2 终态，4 tool_result）

每组独立：注入（全量打标，max_tokens=1）→ 删除 → 提问（真生成 384）。

| ID | 删除目标 | 方式 | 提问 | 判据 |
|---|---|---|---|---|
| B0 | 无（基线） | — | Q_stats | 三个数字 **1297167/68692/1218475** 全在回答中（保留段硬判据） |
| B1 | 最老（Skill） | 内联 | Q_stats | 三数字全对；回执 tokens>0 |
| B2 | 最新（Unauth） | 内联 | Q_stats | 三数字全对 |
| B3 | 中间（Stats） | 内联 W=0 | Q_stats | 残影行为记录（同 A3b 判据） |
| B4 | 批量 2（Skill+Stats，一次 edits） | 内联 | Q_unauth | 回答含 **10005**（Unauth 保留段硬判据） |
| B5 | 连续 2 次独立删除（Abnormal→Stats，第二次用第一次手术后压缩链坐标） | standalone ×2 | Q_unauth | 两次回执均 200；回答含 10005 |
| B6 | 全删 4 个 | 内联 | Q_stats | 残影或诚实（幻觉=FAIL）；meta 回答正常 |

### C 组 —— W 窗口语义（example2）

| ID | 场景 | 步骤 | 判据 |
|---|---|---|---|
| C1 | W=0 残影（≡B3） | 引用 B3 结果 | 同 A3b 判据 |
| C2 | W=24（EXACT 真遗忘） | 注入 → 内联删 Stats（window_blocks=24，接缝后全重算）→ Q_stats | 回答**不含 1297167**（预检该数字仅存在于 Stats 段）；诚实/重查/缺数据均可接受；含该数字→FAIL（EXACT 失效） |

### D 组 —— 契约与错误码（小注入，快）

| ID | 场景 | 判据 |
|---|---|---|
| D1 | 原生透传（无扩展字段，流中） | 200，usage 无 cache 扩展字段 |
| D2 | 删未声明 ref | 404 |
| D3 | 删除后重复删 | 200 → 409 |
| D4 | 标签 content 不在 prompt 中 | 400 |
| D5 | edits 内重复 ref | 400 |
| D6 | stream=true + cache_labels | 200 SSE（流式已支持：帧序 role/增量/finish/usage/[DONE]，usage 尾帧含扩展字段；流式注册的链可删除） |
| D7 | 跨链混合删除（链1 ref + 链2 ref 一次请求） | 400（span multiple chains） |
| D8 | 非法 edit type（"truncate"） | 400 |

### E 组 —— 审计端点

| ID | 场景 | 判据 |
|---|---|---|
| E1 | health | ok:true, engine_core:up |
| E2 | inspect | 200；engine.status ok；registry_chains≥1；known_deleted 与 D3/B 组删除一致增长 |
| E3 | verify 自包含 A/B | A cached>0 且 B cached=0 |

### F 组 —— 并发与竞态

| ID | 场景 | 判据 |
|---|---|---|
| F1 | 并发 2 个原生请求 | 均 200 |
| F2 | 并发 2 个打标请求（不同内容/不同链） | 均 200，链注册 2 条 |
| F3 | 手术 vs 在途长生成 | 先发起 max_tokens=256 原生长生成，立即独立删除 → 生成 200 且删除等待引擎空闲后 200（记录等待时长；120s 超时报 busy 亦记录） |

## 5. 通过标准

- **硬判据**（保留段事实数字、命中块对齐、错误码、EXACT 遗忘）：全部 PASS；
- **行为记录**（残影/诚实，A3b/B3/B6/C1）：二选一即 PASS，幻觉才 FAIL；
- 汇总行 `AGENT_FLOW_TEST_RESULT: PASS` 要求 0 FAIL。

### 实测沉淀的协议规则（v2 修订）

1. **删除后命中允许 ±2 块缺口**：中流手术后 mamba 快照门控可能使命中
   止于最后带快照的块边界（A2 判据放宽至 ±2×1536）；
2. **标签段尾随空白**：chat template 会 trim 消息尾部空白——标签恰为
   消息末段时其尾部 `\n` 不在渲染文本中；服务端已做 rstrip 降级匹配
   （客户端仍建议标签后接说明文字）；
3. **短链删除 → 409**：打标链不足一个块（1536 tok）时无缓存块可手术，
   删除返回 409"original chain fully evicted"（测试合成段一律 ≥2 块）；
4. **全删后无标签的请求走原生路径**（B6）：此时无 cache 扩展字段，
   usage.cached_tokens 不存在属预期。

## 6. 执行

```bash
# 前置：bash run_vllm_serve.sh 已启动（图模式，QWEN36_MAX_LEN=32768）
bash run_agent_flow_test.sh          # 后台跑全量（首跑约 30 分钟，热缓存约 3 分钟）
tail -f /tmp/agent_flow_test.log     # 看进度
# 结束看：AGENT_FLOW_TEST_RESULT + results_agent_flow/report.json
```

## 7. 结果记录（2026-09-19，图模式 32K，vllm serve）

**27 PASS / 0 FAIL，`AGENT_FLOW_TEST_RESULT: PASS`**（热缓存 164s；冷缓存首跑约 15 分钟）。

| 组 | 关键结果 |
|---|---|
| A1 | 7 轮命中块对齐全过：10752/13824/13824/16896/27648/27648（=⌊上轮 prompt/1536⌋×1536，零偏差）；prompt 11719→28508 单调增长 |
| A2 | t6 删 Skill+Stats（243 tok，手术 1551.7ms）→ 命中 27648；t7 删 2 阻断段（592 tok，820.2ms）→ 命中 24576（±2 块内，mamba 快照门控缺口） |
| A3 | A3a 菜单路径答对（formatPath 原文）；A3b **残影**：Stats 已删仍答出 1297167 |
| B | B0 三数字全对（1297167/68692/1218475）；B1 删 67 tok、B2 删 2740 tok 后三数字仍全对；B3 删 Stats（176 tok）→ **lookup**（回查模式未编造）；B4 批量 [176,67] → 10005 答对；B5 连续删 [176,176] → 10005 答对（压缩链坐标链式更新正确）；B6 全删 4 段 [2740,1376,176,67] → **honest**（诚实缺失，无幻觉） |
| C | C1 ≡B3（W=0 无强制遗忘）；C2 **EXACT 真遗忘**：删 Stats（window_blocks=24，blocks_skipped=24）后回答不含 1297167 |
| D | D1 透传 200 无扩展字段；D2 404；D3 200→409；D4/D5/D6/D8 400；D7 跨链混合删除 400 |
| E | E1 ok；E2 inspect 账本一致；E3 verify A 命中 1536 / B 命中 0 |
| F | F1/F2 并发均 200；F3 手术在途生成排队 **5.7s** 后成功，生成不受影响 |

语义结论：**保留段事实零错误；被删段无幻觉**（残影/诚实/回查三态均符合 AMORTIZE 语义）；EXACT 窗口可验证地真遗忘。

