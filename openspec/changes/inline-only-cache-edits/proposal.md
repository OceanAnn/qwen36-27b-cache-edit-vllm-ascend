# Proposal: inline-only-cache-edits

## Why

当前插件暴露了独立的编辑端点（`POST /v1/cache_edits`、`POST /v1/cache_edits/flush`）。
这些端点在设计初期是为了方便调试、提前给 agent 暴露删除能力。实际使用中确定采用
**内联操作**形态：agent 侧只在 `/v1/chat/completions` body 里发送 `cache_edits`
指令块，不再单独调用编辑端点。独立端点成为多余的攻击面/维护面，且造成两条语义
分叉的编辑路径（独立端点支持 `defer`/`repair_tail`，内联路径不支持），需要收敛为
单一内联协议。

## What Changes

- **BREAKING** 移除 `POST /v1/cache_edits`（独立批量删除端点）——删除能力收敛到
  chat body 的 `cache_edits` 字段（现有内联路径，语义保持）。
- **BREAKING** 移除 `POST /v1/cache_edits/flush`（懒删除强制执行端点）——flush
  能力内联化为 `cache_edits` 指令块中的 `{"type": "flush"}` 指令。
- **懒删除 defer 内联化**：chat body 顶层新增可选 `defer` 字段，控制本请求
  `cache_edits` 中 delete 指令的懒删除行为（与原独立端点 `defer` 语义一致：
  入 pending 队列、回执 `deferred` 明细、达阈值自动 flush）。
- 内联删除回执增强：`deleted[]` / `deferred[]` 明细对齐原独立端点回执口径
  （tombstone_text / marker_tokens / surgery_ms / blocks_injected，现状已具备，
  补齐 deferred 口径）。
- 保留运维/调试端点不动：`/v1/cache/inspect`、`/v1/cache/refs`、
  `/v1/cache/reset`、`/v1/cache/verify`、`/v1/cache/edit/health`。
- 客户端工具与测试基准同步：AGENT-INTEGRATION 参考客户端 `delete_segments`
  改为内联形态（或提供迁移说明）；bench/test 脚本中调用独立端点的臂
  （B2 之外的 standalone 路径、BS 臂的 standalone tombstone 删除）切换到内联。

## Capabilities

### New Capabilities

- `inline-cache-edits`: 内联编辑协议——chat body `cache_edits` 指令块的完整语义：
  delete 指令（立删/墓碑/W 窗口）、defer 懒删除、flush 指令、回执口径
  （deleted[]/deferred[]）、错误码与幂等语义。
- `edit-endpoint-removal`: 编辑端点退役——独立端点移除后的行为契约：未识别
  路由 404、无回归残留、运维端点不受影响、迁移映射（旧调用 → 内联等价调用）。

### Modified Capabilities

（无——openspec/specs/ 目前为空，本 change 为首批规格。）

## Impact

- **插件核心**：`cache_edit_plugin/serving.py`——`_build_router()` 移除
  `/v1/cache_edits`、`/v1/cache_edits/flush` 路由；`_chat_with_cache_edit()`
  支持 body 顶层 `defer` 与 `cache_edits` 内 `{"type":"flush"}`；`_apply_edits()`
  的 defer/repair_tail 语义移植到内联路径。
- **协议文档**：`docs/API-REFERENCE.md`（端点表、curl 示例）、
  `docs/AGENT-INTEGRATION.md`（参考客户端 `delete_segments`、三步集成流程）、
  `README.md`（协议章节、专属端点表）。
- **测试与基准**：`test_serve_mode.py`（冒烟用例改内联）、`test_agent_flow.py`
  （standalone 删除用例改内联）、`bench_lazy_delete.py`（B/BN/BT/BS 臂的删除
  调用）、`sliding_window_test.py`（BS 臂 standalone tombstone 删除）、
  `concurrency_test.py`（若涉及独立端点用例）、`test_tombstone_unit.py`
  （不受影响，纯本地）。
- **兼容性**：使用独立端点的既有客户端（若有）需迁移到内联协议——提供迁移
  映射表；无扩展字段请求 100% 原生透传的承诺不变。
- **环境变量**：`CACHE_EDIT_LAZY_DELETE` 语义保留（阈值自动 flush），作用对象
  从独立端点改为内联 defer 缺省值。
