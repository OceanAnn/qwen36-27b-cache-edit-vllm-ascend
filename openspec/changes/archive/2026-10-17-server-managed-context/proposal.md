# Proposal: server-managed-context

## Why

inline-only 协议把对齐责任放在客户端：打标（cache_labels 声明段全文 +
occurrence）、删除后形态重发（修剪/墓碑逐字回填/空壳保留）。实际产品
形态确定为**客户端零契约**：客户端只发自然格式的全量消息（结构化
tool_result 块，与生产轨迹同构）+ 删除指令（ref 列表），不感知修剪过程。
需要一个服务端托管模式：物化、打标、已删段替换全部服务端自理。

## What Changes

- **服务端自动物化（materialization）**：结构化消息（user content 块数组
  含 tool_result[tool_use_id]、assistant 含 tool_use 块）→ 序列化渲染——
  将测试侧已验证位对齐的序列化逻辑（_serialize_tool_result /
  _serialize_assistant / tools 文本拼装）移植进插件服务端。
- **自动打标**：每个 tool_result 块自动注册 ref（tool_use_id）+ 段文本 +
  occurrence v2（渲染全文出现序，含嵌套）定位——**客户端不再发送
  cache_labels**。
- **服务端替换（substitution）**：会话内已删 ref（账本留档段原文 +
  tombstone_text）在每个后续请求的渲染文本上定位并替换（墓碑）/移除
  （纯删）——**客户端永远重发全量原始历史**，被删段不会在 prompt 复活。
- **触发条件**：body 带 `session_id`（或 cache_edits / cache_labels）即走
  托管路径；完全无扩展字段的请求 100% 原生透传（不变）。
- 删除指令形态不变：`cache_edits: [{"type":"delete","cache_reference":
  "<tool_use_id>"}]`（对自动标签解析）。
- **BREAKING（仅对托管路径）**：结构化消息形态成为托管路径的输入契约
  （纯文本消息无 tool_result 块 → 无自动标签，删除未注册 ref 404，需
  回退显式 cache_labels 旧契约）。
- 显式 cache_labels 与自动标签共存：显式声明优先，未覆盖的 tool_result
  块仍自动注册。

## Capabilities

### New Capabilities

- `server-materialization`: 结构化消息服务端物化——序列化渲染（与既有
  链位对齐）、tool_result 块自动注册（自动打标，occurrence v2 服务端
  计算）、显式 cache_labels 共存规则。
- `server-side-substitution`: 已删段服务端替换——触发条件（session_id +
  会话删除状态）、替换语义（墓碑/移除）、与压缩链逐字对齐（命中不回退）、
  定位失败降级、账本留档（段原文/tombstone_text）与生命周期。

### Modified Capabilities

（无——inline-cache-edits 规格不变：cache_edits 指令块语义、错误码、
回执口径全部沿用；本 change 是在其上叠加托管层。）

## Impact

- **插件核心**：`cache_edit_plugin/serving.py`——中间件触发条件扩展
  （session_id）；新增物化/自动打标/替换管线（建议独立模块
  `materialize.py` 防止 serving.py 膨胀）；`session_state.py`——已删 ref
  留档 {段原文, tombstone_text, 删除方式}（现仅记时间戳）。
- **序列化逻辑来源**：`replay_trajectory.py` / `bench_lazy_delete.build_msgs`
  的 _serialize_* 与 occurrence v2 计算（移植进插件，保持位对齐——
  既有链与重发不因序列化漂移分叉）。
- **测试**：新增托管路径 serve 测试（结构化消息 + 删除指令 + 后续全量
  重发 → 命中 + 被删数据不可见）；既有 inline-only 测试全量回归不回退。
- **文档**：API-REFERENCE（托管请求形态）、AGENT-INTEGRATION（零契约
  客户端——删除指令成为唯一必发扩展字段）、README。
- **语义边界**：已删 ref 的替换记录生命周期（会话 LRU / TTL 语义）需
  明确——过期后替换停止，被删内容复活为可见（文档化）。
