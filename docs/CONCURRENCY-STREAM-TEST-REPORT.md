# 多并发验证 + 流式返回支持 · 测试报告

> 日期：2026-09-22（远程实测）· 报告整理：2026-09-23
> 范围：两个问题 —— ① 多并发场景验证（此前仅 agent_flow F 组 2 线程
> 基础用例，高并发/同会话竞争/并发删除/读压力/流式并发未覆盖）；
> ② 流式返回（原 `stream=true + 扩展字段` 直接 400 拒绝）。
> **结论：两个并发缺陷被发现并修复，流式支持实现并验证；
> 全部套件通过（concurrency 27/27 + serve_mode 9/9 + agent_flow 27/27），
> 后四卡已释放。**

---

## 1. 测试环境

| 项 | 值 |
|---|---|
| 服务器 | 121.37.53.41:20002，容器 `lmcache-blend-test` |
| 硬件 | Ascend 910B × 4（TP=4，后四卡 4-7；期间 0-3 为他租户 TP4 服务占用）|
| 软件 | vLLM 0.23.0 + vllm-ascend，图模式（`QWEN36_EAGER=0` 默认）|
| 模型 | /models/Qwen3.6-27B，`block_size=1536`，`max_model_len=32768` |
| 插件 | cache-edit-plugin editable → `/workspace/qwen36-27b-cache-edit-vllm-ascend` |
| serve 启动 | `bash run_vllm_serve.sh`（端口 8000，RPC 25890）|

## 2. 被测改动（本次新增代码）

### 2.1 流式返回（`serving.py` +117 行）
- `_chat_with_cache_edit` 拆分：校验/内联删除/标签定位**全部在流开始前**
  完成（错误仍以标准 4xx JSON 返回，不存在"流中报 4xx"的歧义）；
- 新增 `_stream_chat_response`：SSE `chat.completion.chunk` 流——
  role 首帧 → content 增量（累积文本尾部差分，异常收缩全量重发兜底）
  → `finish_reason` 终帧 → **usage 尾帧始终下发**（`choices:[]` +
  扩展字段 `cached_tokens`/`recomputed_tokens`/`cache_deleted_input_tokens`/
  `deleted` 回执；`cache_labels_registered` 在事件顶层，与非流式结构
  一致；比 OpenAI `include_usage` 约定更宽松——cache-edit 客户端依赖
  命中数做调度）→ `[DONE]`；
- 中途异常：日志 + **不发 [DONE]** 直接断流（客户端以异常终止感知）；
- 链注册放 `finally`：客户端提前断开也保留账本（后续删除按链块缺失
  安全降级 409）；
- 中间件直通 `StreamingResponse`。

### 2.2 并发缺陷修复（`session_state.py` +43 行）
- **claim_refs 原子占用**（修复缺陷 #1）：原流程 resolve→手术→
  mark_deleted 之间无原子性，并发同删一个 ref 时双方都能通过 resolve，
  引擎幂等手术双双放行 → **2×200 违反"已删→409"契约**。新增
  `claim_refs(sid, refs)`：同步无 await（事件循环内天然原子），
  resolve+占用一步完成——最新链出现提供坐标、**全部链**移除标签
  （含陈旧副本）、记 deleted；批内任一失败整体回滚；跨链回滚 + ValueError。
  三条手术路径（懒删除/合并/逐段）统一走 claim，与懒删除路径
  "先消费后手术"语义对齐。
- **陈旧标签副本清理**（修复缺陷 #2，#1 的初版引入、被回归套件捕获）：
  每轮打标 chat 在最新链重复注册在用 ref，旧链同名标签坐标已过期；
  初版 claim 只清找到的那条链 → 旧链副本可被二次 claim（复现：
  test_serve_mode T4 re-delete 得 200）。修复：claim 从全部链移除，
  回滚按 (ref, chain, span) 记录恢复。

## 3. 测试矩阵与结果

### 3.1 新增并发压测 `concurrency_test.py` —— 27/27 PASS（108s）

| 用例 | 场景 | 结果 |
|---|---|---|
| C1 | 异会话并发打标 8 线程 × 两轮 | PASS：全 200；二轮各自命中 **4608×8** tok |
| C2 | 同会话并发打标 8 线程（同 sid） | PASS：全 200；inspect 链=4（LRU 上限）注册表一致 |
| C3 | 并发独立删除 4 会话 | PASS：全 200；幸存 ref 可续删 |
| C4 | **同会话并发删同一 ref 8 线程** | PASS：**恰好 1×200 + 7×409**（claim 原子性；0.02s 内裁决，手术 0.4ms）|
| C5 | 删除与长生成交织（同会话） | PASS：384 tok 生成完成 + 在途删除 200，引擎健康 |
| C6 | 读 op 压力 16 线程 × 25s 与 3 台手术并发 | PASS：**917 读 op 零错误**，手术全 200 |
| C7 | 4 路并发流式 + 2 非流式 + 1 删除 | PASS：SSE 帧序全部合法（role/增量/finish/usage/[DONE]）|
| — | 收尾 health | PASS：`ok:true`，无死锁（全部 join 正常）|

### 3.2 流式功能验证（冒烟 + C7 + D6）

- 单请求：`200 + text/event-stream`，51 事件，增量拼接 178 字符，
  `finish=length`，usage 尾帧含扩展字段；
- **流式注册的链闭环**：二轮命中 `cached=1536/1702`；对链删除
  `200 / 1686 tok`；
- agent_flow D6（契约用例，已从"期望 400"更新为新契约）：帧序、
  usage 扩展字段、顶层 `cache_labels_registered`、流式链可删除，全过。

### 3.3 回归套件

| 套件 | 结果 | 说明 |
|---|---|---|
| test_serve_mode.py | **9 PASS / 0 FAIL** | 非流式基线无回归；T4 re-delete→409 恢复正确 |
| test_agent_flow.py | **27 PASS / 0 FAIL**（174s）| D6 更新为流式新契约；A 组逐轮回放命中对齐 |

## 4. 发现的问题与修复过程（按时间线）

| # | 发现 | 定性 | 处置 |
|---|---|---|---|
| 1 | 首轮压测全场 `TypeError`（seg() 对字符串做 `%` 格式化）| **测试脚本 bug** | 修复 |
| 2 | C6 读线程等 stop 事件、set 在 join 后 → 设计性死锁（ssh 超时根因）| **测试脚本 bug** | 改为截止时间自退 |
| 3 | C4 全体 -1（传带参函数给 run_parallel）| **测试脚本 bug** | 修复；修复后暴露真问题 #4 |
| 4 | 并发同删同一 ref 双 200（代码级预判 + C4 实测）| **插件缺陷** | claim_refs 原子占用；实测 1×200+7×409 |
| 5 | claim 初版后 T4 re-delete 得 200 | **修复引入的回归**（旧链陈旧副本）| claim 清全部链；T4 恢复 409 |
| 6 | agent_flow 第二轮 A2-t7 命中 7 块 vs 期望 18±2 块 | **环境性（LRU 逐出）**：前序 ~40 个测试会话压逐出 A2 源链块 → 手术注入深度受 avail 限制；非代码回归（清引擎缓存后同用例通过）| `/v1/cache/reset` 后复跑通过；A2 对缓存压力敏感属已知特性（AGENT-TEST v2 规则 ±2 块容差的设计背景）|
| 7 | agent_flow D6 断言从 usage 内部读顶层字段 | **测试断言 bug** | 修正读取位置 |

## 5. 结论与遗留事项

1. **多并发**：修复两缺陷后，8 线程并发打标/删除、16 线程读压力、
   手术与生成交织、并发流式全部通过，无死锁、无 5xx、无状态损坏；
   `重复删除→409` 契约在并发下严格成立。
2. **流式**：`stream=true + cache_labels/cache_edits` 全链路可用
   （打标/内联删除/链注册/后续删除闭环），协议规则已更新（README 规则 5）。
3. 遗留观察（非缺陷）：
   - A2 类"长会话逐轮删除"用例对引擎缓存压力敏感——大流量后跑
     agent_flow 建议先 `POST /v1/cache/reset`（本次已验证有效）；
   - C4 场景的 7 个 409 在手术前即裁决（claim 阶段失败），无引擎开销。
4. 环境复位：后四卡已释放（HBM 回 2873MB 基线），容器内无残留
   vllm 进程；`/tmp/cache_edit_state`（测试 WAL）已在重启前清除。
5. 原始日志（容器内，随容器存续）：
   - `/tmp/agent_flow_test.log`（最终 27/27 全文）
   - `/tmp/vllm_serve.log`（serve 期间含手术/流式服务端日志）

## 附录：关键输出摘录

```
concurrency_test.py（修复后终跑）
  C4 恰好一次成功  codes=[200, 409, 409, 409, 409, 409, 409, 409]
  C6 读 op 零错误  ok=917 err=0
  C7 SSE 帧序合法  s0-s3: 200, len≈170, fin=length, done=True
  SUMMARY: 27 PASS / 0 FAIL（108.0s）

test_serve_mode.py
  T4 re-delete -> 409  st=409        ← 修复 #5 后恢复
  SUMMARY: 9 PASS / 0 FAIL

test_agent_flow.py（清缓存后终跑）
  SUMMARY: 27 PASS / 0 FAIL (174s)

流式冒烟
  status: 200 | ctype: text/event-stream; charset=utf-8
  events=51 done=True first_role=assistant finish=length
  round2: st=200 cached=1536/1702
  delete-on-stream-chain: st=200 tokens=1686
```
