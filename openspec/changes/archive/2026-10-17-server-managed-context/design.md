# Design: server-managed-context

## Context

inline-only 协议（已实施并全量验证）的客户端契约：打标（cache_labels：
段全文 + occurrence v2）、删除后形态重发（修剪 / tombstone_text 逐字回填 /
空壳保留）。产品形态确定为**客户端零契约**：

- 客户端发送**自然 agent 格式**消息（与生产轨迹同构：user content 块数组
  含 tool_result[tool_use_id]，assistant 含 tool_use 块），永远全量重发，
  从不修剪；
- 客户端唯一的扩展指令是删除：`cache_edits: [{"type":"delete",
  "cache_reference": "<tool_use_id>"}]`（指明 ref/id）。

服务端必须自理：结构化消息 → 序列化渲染（物化）、tool_result 段自动
注册（自动打标）、已删段在后续请求中替换/移除（否则被删内容在 prompt
复活——删除语义落空，且链分叉全重算）。

关键现状资产（全部位对齐已验证）：

- `replay_trajectory._serialize_tool_result / _serialize_assistant /
  _tools_text`：轨迹结构 → 文本的序列化（测试侧多年使用）；
- `bench_lazy_delete.build_msgs`：段级 drop/tombstone 替换 + 空壳保留 +
  首尾空白对齐 + occurrence v2（渲染全文出现序，嵌套计入）；
- `serving.py` 标签定位：渲染文本搜索 + offset_mapping 二分（O(N)）；
- `session_state.claim_refs`：原子占用 ref（删除互斥）。

## Goals / Non-Goals

**Goals:**

- 托管路径：结构化消息自动物化 + tool_result 自动打标（occurrence v2
  服务端计算），客户端不发 cache_labels。
- 已删段服务端替换：后续全量重发请求中，被删 tool_result 块按
  tool_use_id 替换为 tombstone_text（墓碑删除）或移除（纯删除）——
  有效 prompt 与压缩链逐字对齐，命中不回退，被删数据不可见。
- 触发边界清晰：无任何扩展字段请求 100% 原生透传不变。
- 显式 cache_labels 旧契约完全兼容（混合可共存）。

**Non-Goals:**

- 不改手术机制 / 账本数据模型主体 / cache_edits 指令语义（defer/flush/
  W 窗口/错误码/回执全部沿用 inline-only 规格）。
- 不做服务端摘要生成（摘要仍由应用层预生成，经独立机制注入——托管
  路径下摘要注入方式见 D7 开放点）。
- 不支持纯文本消息的自动识别（无 tool_use_id 结构，物理上无法映射——
  纯文本消息走旧显式 cache_labels 契约）。

## Decisions

### D1: 结构判别——块结构即托管路径的判据

请求进入中间件后判别消息形态：**任一 user content 为块数组且含
tool_result 块，或任一 assistant content 含 tool_use 块 → 托管管线**；
全纯字符串消息 → 旧管线（显式 cache_labels，行为与 inline-only 完全
一致）。判别是结构性的（不猜内容），text-only 块数组安全落入托管管线
（无 tool_result 块则无自动标签，物化输出与等价纯字符串一致——单测
对拍守护）。

- **为什么不按 body 字段判别**：`session_id` 标识会话但标识不了消息
  形态；结构判别让同一会话内新旧客户端消息可预测地分流。
- 触发替换的条件（独立于判别）：会话账本存在已删 ref 且该请求含对应
  tool_result 块 → 替换生效；块不在（客户端自己修剪过）→ 幂等跳过。

### D2: 物化管线独立成模块，单一事实源

新增 `cache_edit_plugin/materialize.py`：结构化消息 → 序列化 messages
（与测试侧逐字节一致）。序列化逻辑**移植**（非引用）自
replay_trajectory / bench build_msgs——插件不能 import 仓库测试脚本
（部署形态只有 cache_edit_plugin 目录）；移植后加**位对齐单测**（无
NPU）：对 error_dataset 全部轨迹，materialize(raw) 输出与
bench.build_msgs(raw) 逐字节相等，防两份实现漂移。

### D3: 自动打标——tool_result 块即标签

物化时收集 `(tool_use_id, 段文本, 消息位置)`；序列化完成后在全文上按
occurrence v2 计算出现序（嵌套计入），生成与显式 cache_labels 同构的
标签集；span 定位复用 serving 现有 offset_mapping 路径。同 tool_use_id
多处出现只标第一处（与 build_msgs 一致）。

- **显式 cache_labels 共存**：显式声明覆盖同 ref 的自动标签；显式声明
  的 ref 不在结构化块中（漂移）→ 400（定位失败同今日口径）。
- 标签口径与今日完全一致 → 删除解析（claim_refs）、手术、409/404
  语义零改动。

### D4: 已删段替换在**块级**（按 tool_use_id），不做文本搜索

替换发生在物化的消息树上游：遍历结构化消息时，块 `tool_use_id ∈
会话已删(墓碑)集合` → 该块序列化为 tombstone_text（删除回执时留档，
含消息末段去尾修正——服务端在序列化时应用与 build_msgs 相同的段级
规则）；`∈ 已删(纯删)集合` → 跳过该块（消息空则保留空壳）。

- **为什么块级而非文本级**：删除目标是 id 确定的块，块级替换无定位
  歧义、无 occurrence 依赖、对客户端历史内容漂移免疫；文本级搜索只在
  需要兜底时才有价值（不做，见 Risks）。
- 账本扩展：`session_state` 的 deleted 记录从 `{ref: ts}` 扩展为
  `{ref: {ts, mode, tombstone_text}}`（tombstone_text 删除时已知；
  纯删除无文本需求）。WAL 兼容：旧格式记录视为纯删除。
- **对齐保证**：替换后的序列化 ≡ 今日客户端契约的删除后形态（因为
  就是同一套 build_msgs 语义服务端化）≡ 压缩链 → 前缀命中保持。

### D5: 请求处理顺序（托管路径）

```
中间件捕获（session_id / cache_edits / cache_labels 任一存在）
→ 消息形态判别（D1）
→ [托管] 物化 + 块级替换（D4）→ 序列化 messages
→ 应用 chat template 渲染 → tokenize
→ 自动/显式标签 span 定位（occurrence v2 + offset_mapping）
→ cache_edits 指令执行（不变：先删后答，本请求已替换形态天然对齐）
→ 生成 → 注册链（标签=自动+显式合并集）
```

删除指令在本请求内先作用于上一链（不变），本请求的替换使有效 prompt
与术后压缩链对齐——与 inline-only 的"删除后形态重发"完全同构，只是
形态构造从客户端移到服务端。

### D6: 生命周期与可观测

- 替换记录随**会话**存活：会话 LRU 淘汰（CACHE_EDIT_MAX_SESSIONS）→
  替换停止（被删内容在后续请求可见）——文档化 + `/v1/cache/refs` 可
  观测（响应增加 mode/tombstone_text 字段）。
- CACHE_EDIT_REF_TTL（24h）继续只管 409 重复删除判定，**不**淘汰替换
  记录（淘汰即复活，语义撕裂）。

### D7: 摘要注入的托管形态（开放点，本 change 只留接口）

BS 语义的摘要日志/尾部摘要在旧契约里由客户端拼接。托管路径下客户端
不构造文本 → 摘要注入需新机制（如删除指令携带 summary 时由服务端在
替换位置/尾部注入）。本 change 范围：删除指令的 `summary` 字段语义
保持（摘要墓碑三层模板），独立摘要段注入**不在本期**（Non-Goal），
后续 change 处理。

## Risks / Trade-offs

- [双实现漂移：materialize.py 与 bench build_msgs 序列化不一致 → 托管
  链与测试链分叉] → 位对齐单测（全 error_dataset 对拍，无 NPU，进
  冒烟前置）；materialize 移植后 bench 改为调用插件实现（反向单一化，
  任务内完成）。
- [text-only 块数组落入托管管线，物化输出与旧路径不等价] → 单测对拍
  （等价纯字符串消息逐字节一致）。
- [会话淘汰后被删内容复活] → D6 文档化 + refs 可观测；淘汰本身有
  CACHE_EDIT_MAX_SESSIONS 上限可调。
- [结构化消息里的 tool_result 无 tool_use_id（畸形数据）] → 块跳过
  自动打标（无 ref 无法管理），序列化照常——不报错（与今日纯文本块
  同待遇）。
- [中间件判别开销] → 结构判别 O(消息数)，物化/occurrence 与今日
  标签定位同量级（bench 23K tok × 5 label 实测 ~几十 ms 量级）。

## Migration Plan

纯叠加式：旧契约（显式 cache_labels + 客户端修剪）路径不动；托管路径
由消息结构自然启用。部署后同一 serve 同时服务两类客户端。回滚 = 还原
插件目录（无数据格式变更；WAL 新字段向后兼容读旧格式）。

## Open Questions

- 摘要独立段注入的托管机制（D7，后续 change）。
