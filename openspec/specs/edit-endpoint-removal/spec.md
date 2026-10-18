# edit-endpoint-removal Specification

## Purpose
TBD - created by archiving change inline-only-cache-edits. Update Purpose after archive.
## Requirements
### Requirement: 编辑端点返回 410 Gone 过渡桩
`POST /v1/cache_edits` 与 `POST /v1/cache_edits/flush` 路由 SHALL 替换为
固定 `410 Gone` 响应：JSON body 含 `error.type = "cache_edit_removed"` 与
迁移指引文案（指向内联协议：`cache_edits` in `/v1/chat/completions` body）。
过渡期一个版本，之后删除桩。

#### Scenario: 调用已移除端点获得迁移指引
- **WHEN** 客户端 POST `/v1/cache_edits` 携带合法删除 body
- **THEN** HTTP 410，响应 JSON 含 `error.type == "cache_edit_removed"` 且
  错误消息包含 `cache_edits` 与 `/v1/chat/completions` 字样；服务端不执行
  任何手术/入队（`/v1/cache/inspect` 无变化）

#### Scenario: flush 端点同样退役
- **WHEN** 客户端 POST `/v1/cache_edits/flush`
- **THEN** HTTP 410，语义同上（`cache_edit_removed`）；pending 队列不受
  影响，仍可经内联 flush 指令结算

### Requirement: 运维/调试端点不受影响
下列运维/调试端点 SHALL 保持可用且行为不变：`GET /v1/cache/inspect`、
`GET /v1/cache/refs`、`POST /v1/cache/reset`、`POST /v1/cache/verify`、
`GET /v1/cache/edit/health`（health 按内联协议规格新增**增量**字段除外）。

#### Scenario: 运维端点全量可用
- **WHEN** 服务运行中依次调用 inspect / refs / reset / verify / health
- **THEN** 全部返回 200 且响应结构与移除前一致（health 仅多出模板/阈值
  增量字段）

### Requirement: 迁移映射文档化
`docs/API-REFERENCE.md` 与 `docs/AGENT-INTEGRATION.md` SHALL 包含旧独立
端点调用 → 内联等价调用的迁移映射表（含回执字段位置变化：顶层
`deleted[]/deferred[]/errors[]` → `usage.*`），参考客户端代码 SHALL 全部
为内联形态（`delete_segments` 改为内联 chat 调用）。

#### Scenario: 参考客户端零独立端点依赖
- **WHEN** 阅读 AGENT-INTEGRATION.md 的参考客户端并按其实现 agent
- **THEN** 客户端全部编辑操作仅经 `/v1/chat/completions` body 完成；
  文档 grep `cache_edits"` 不出现对独立端点的调用示例

### Requirement: 仓库内调用方零残留
本仓库的测试、基准与工具脚本 SHALL NOT 再调用已移除端点（服务端 410 桩
自身与迁移文档中的示例除外）；全部编辑类用例 SHALL 走内联协议且断言口径
（命中量、回执结构、错误码）与迁移前等价。

#### Scenario: 全仓 grep 验证
- **WHEN** 在仓库根执行 `rg '/v1/cache_edits' --glob '!docs/**'` 且排除
  serving.py 的 410 桩路由定义行
- **THEN** 测试/基准/工具脚本零匹配（tools_diag* 历史诊断脚本可随桩一起
  标注弃用或删除）

#### Scenario: 冒烟与 agent 流全过
- **WHEN** 运行 `test_serve_mode.py`（冒烟）与 `test_agent_flow.py`
- **THEN** 全部用例 PASS，其中原独立删除/defer/flush 用例的断言改由内联
  回执字段（`usage.deleted[]/deferred[]/flushed[]`）承载，数值口径不放宽

