# Tasks: server-managed-context

## 1. 物化模块（cache_edit_plugin/materialize.py）

- [x] 1.1 移植序列化逻辑：`_serialize_tool_result` / `_serialize_assistant`
       （tool_use → `<tool_call>`）/ text 块拼接 / system+tools 文本拼装
       ——来源 replay_trajectory.py（插件不得 import 测试脚本，纯移植）
- [x] 1.2 移植消息装配语义：段级 drop（纯删跳过块）/ tombstone 替换
       （块 → tombstone_text）/ 空壳保留 / 消息首尾空白对齐
       （build_msgs 的 segs 规则）——替换输入：{ref: mode/tombstone_text}
       替换表（块级按 tool_use_id）
- [x] 1.3 移植 occurrence v2 计算（SEP join 全文出现序，嵌套计入），
       输出自动标签集（ref/content/occurrence）
- [x] 1.4 结构判别函数：is_managed(messages)（任一 user 块数组含
       tool_result 块，或 assistant 含 tool_use 块）
- [x] 1.5 位对齐单测（无 NPU）：对 error_dataset 全部 5 文件 + dataset/
       example2/3，materialize(raw) 与 bench.build_msgs(raw) 的
       messages+labels 逐字节/逐项相等；text-only 块数组 vs 等价纯字符串
       渲染一致

## 2. 账本扩展（cache_edit_plugin/session_state.py）

- [x] 2.1 deleted 记录 `{ref: ts}` → `{ref: {ts, mode, tombstone_text}}`；
       WAL 读写兼容旧格式（无 mode 视为 pure）；`is_deleted`/TTL 语义
       不变（TTL 只管 409 判定，不淘汰替换记录）
- [x] 2.2 claim 路径写入 mode/tombstone_text（serving._apply_edits 在
       claim 后把删除方式与回执 marker 文本记入账本）
- [x] 2.3 `/v1/cache/refs` 响应为已删 ref 透出 mode/tombstone_text
- [x] 2.4 单测（无 NPU）：WAL 新旧格式互读、替换记录不随 TTL 过期、
       会话 LRU 淘汰后替换记录随会话消失

## 3. serving.py 托管管线

- [x] 3.1 中间件触发条件扩展：body 含 session_id / cache_labels /
       cache_edits 任一即进入插件路径（现状仅后两者）；无扩展字段仍
       100% 原生透传（T1 冒烟口径保持）
- [x] 3.2 托管分支：is_managed → materialize（含已删块替换）→ 序列化
       messages → 现有渲染/打标/删除/生成链路（自动标签与显式
       cache_labels 合并，显式覆盖同 ref）
- [x] 3.3 旧路径不变量守护：纯文本消息请求走原路径（无任何行为变化）
- [x] 3.4 本地验证：py_compile + 既有单元测试（test_tombstone_unit）
       不回退 + 新增托管路径无 NPU 单测（物化/替换/合并逻辑）

## 4. 测试迁移与新增

- [x] 4.1 冒烟新增托管用例（test_serve_mode.py T7 组）：结构化消息
       打标命中（无 cache_labels）→ 内联墓碑删除 → **全量重发（含被删
       块）**命中压缩链 + 被删数据不可见（问被删段数据 → 诚实/回查，
       不复述原文）→ defer+flush 托管口径 → refs 可观测 mode/
       tombstone_text
- [x] 4.2 agent_rhythm_shadow_test.py 增加 `--zero-contract` 模式：
       测试客户端直接发送轨迹原始结构化消息（不再 build_msgs 客户端
       序列化）+ cache_edits 指令；逐轮对比逻辑复用
- [x] 4.3 （NPU 机）冒烟全过（既有 17 项 + 托管 T7 组）
- [x] 4.4 （NPU 机）零契约影子模式跑 error_dataset 全量（5 文件 ×
       A/B/BS/C）：BS 命中与手动契约版本同级（.88 量级）、被删段
       数据不可见抽检（f694 语义判读）、全程重算不劣于手动契约版本
       ±5%
- [x] 4.5 既有 inline-only 测试全量回归（冒烟/agent flow/并发/基准）
       ——旧契约零影响

## 5. 文档同步

- [x] 5.1 API-REFERENCE.md：托管请求形态章节（结构化消息 + 仅
       cache_edits 指令；触发条件；与旧契约的对比表）
- [x] 5.2 AGENT-INTEGRATION.md：零契约参考客户端（发原始消息 + 删除
       指令，~30 行）；旧契约章节标注"高级/兼容"
- [x] 5.3 README.md：协议章节补托管形态；会话淘汰替换停止的语义边界

## 6. 收尾验证

- [x] 6.1 全仓一致性：materialize 与 bench build_msgs 的位对齐单测进
       冒烟前置；bench_lazy_delete.build_msgs 改为薄封装调用插件
       materialize（单一事实源，防双实现漂移）
- [x] 6.2 变更总结：托管路径行为差异清单（触发条件扩展对透传边界的
       影响、refs 新字段、WAL 格式兼容）交付用户确认
