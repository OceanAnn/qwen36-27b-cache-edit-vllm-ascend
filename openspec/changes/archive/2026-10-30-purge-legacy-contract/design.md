# Design: purge-legacy-contract

## Context

现状（见 docs/讲解/逐行13-20 全量注释版）：契约面 = 裸常量 `cache_control: "delete"`
+ 七个顶层扩展字段（六个已退役但仍以 400 哨兵接住）+ 消息内 `text_id` 检查 +
两个 410 迁移桩；materialize 层支持 OpenAI 与内部 Claude 形态两套输入
（`is_openai_native` 双形态门 + `normalize_openai` 归一化 + thinking 块处理）；
引擎侧 `kv_cache_editor._do_surgery` 携带 `skip_blocks`（W 窗口）与
`markers`（墓碑）参数及整条洞块/mini-prefill 机器——而现行 `flow` 恒传
`skip_blocks=0`、`markers=None`，机器永不触发。生产输入已确定为纯 OpenAI
风格；用户声明最终契约：仅 `session_id` + `cache_control: {"type":"delete"}`
（三种挂法：tool 消息级 / user text part 块级 / 字符串 content user 消息级）。

约束：前缀缓存命中与手术数学依赖**渲染字节稳定**；手术核心经过 91 轮 A/B
回放验证，改动需保守；overlay/ 与 overlay-026/ 双树必须逐字节同步；
验证环境 = 910B3 远端机（DEPLOY.md 流程）。

## Goals / Non-Goals

**Goals:**
- 输入契约收敛：`session_id` 唯一顶层扩展字段；标记严格 `{"type":"delete"}`；
- 删除全部过渡机器：退役字段哨兵、text_id、410 桩、Claude 形态输入路径、
  thinking 块、双形态判别；
- 引擎侧死代码全清（已与用户确认）：`delete_span` 单段 op、`skip_blocks`、
  `markers` 及洞块/mini-prefill 补洞整条链；
- 渲染字节与手术输出**逐字节不变**（新旧实现可对拍）；
- 双 overlay 树同步、测试与文档同步。

**Non-Goals:**
- 不改张量手术层 `cache_edit_ops.py`（spec 协议本就不含 markers/skip_blocks，
  worker 侧零感知——顺带把 NZ 索引疑似 bug 排除在本 change 外，见 Open Questions）；
- 不改回执语义（`cache_deleted_input_tokens`/`cache_marks`/`deleted` 等保留）；
- 不改账本/注册表/三态分类/追平机器；
- 不做多版本兼容（干净切换，无过渡期双契约并存）。

## Decisions

### D1 标记值校验：严格对象形态
`materialize._mark_value` 改为：值 MUST 为 dict 且 `v.get("type") == "delete"`；
额外键忽略（控制对象可携带元数据，忽略不破坏"设一次永久携带"纪律）；
其余一切取值——含旧裸常量 `"delete"`、`{"type":"ephemeral"}`、字符串
`"deleted"` 等——`ValueError`（flow 转 400），错误信息给出合法形态示例。
`has_marks` 保持"只查存在不查值"（非法值也要分流进托管路径拿显式 400，
不得静默走原生）。

### D2 protocol.py：字段块收敛为仅 `session_id`
删除 `cache_labels/cache_edits/cache_edit_id/window_blocks/tombstone/defer`
六条声明与 400 哨兵循环（flow 内），`--8<-- cache-edit-params` 标记保留、
注释改为"仅 session_id；旧扩展字段不再被识别（干净切换，携带旧字段不构成
托管信号，按上游未知字段行为处理）"。sid 解析：`request.session_id or
"default"`。实施第一步验证 `OpenAIBaseModel` 的 pydantic extra 配置并记录
实际行为（预期 extra=allow 静默容忍；若 forbid 则旧字段请求得到上游 422，
同样可接受，写入契约文档）。

### D3 分流判据收敛
`flow.is_cache_edit_request` = `request.session_id` truthy **或**
`materialize.has_marks(messages)`。删除七个字段元组检查与
`has_retired_text_id`（函数一并删除）。

### D4 materialize 重写：单一 OpenAI 路径，渲染字节不变（本 change 最大风险点）
**方案**：删除中间块形态（`tool_use`/`tool_result`/`thinking` 合成块、
`_mark`/`_mark_pos` 私有字段、`is_openai_native`/`normalize_openai`/
`_tool_blocks`/`_check_blocks`），主循环直接消费 OpenAI 消息：
- system 提取 + tools 烘焙：不变。`normalize_tools` **保留**——降级为纯
  内部渲染步骤（烘焙字节与生产轨迹逐字一致的机器不动，它不再是输入契约
  的一部分）；替代方案"原样烘焙 OpenAI schema"会改变烘焙字节、令全部在途
  会话缓存 miss，无收益，弃。
- assistant 消息：`_serialize_assistant` 改签名为消费 OpenAI 形态
  （content: str|None + tool_calls 数组 → hermes `工具调用` 文本，输出
  逐字节同现状）；thinking/块数组输入路径删除。
- tool 消息：连续合并进后继 user 消息（块序在前）；序列化规则不变
  （content str 直取 / list 取 text 块拼接 / 其他 json.dumps）；
  携带标记的 tool 消息注册可删段 `pos=str(i)`，`ref=tool_call_id`。
- user 消息：字符串 content → 原文+`\n` 段（消息级标记 = 整段可删，
  `pos=str(i)`）；content 数组 → 逐 text part 成段（带标记 part =
  可删段 `pos=f"{i}.{j}"`，非 text part → 400），段间拼接、首尾空白
  对齐、保壳（全剥离消息留空壳）规则逐字保留。
- segments 六字段契约（pos/ref/mi/off/text/occurrence）与 occurrence
  消歧机器不变——下游 `flow._locate_segments` 零改动。
**验收**：新旧对拍单测——同一 OpenAI 输入下新旧 `materialize().out`
序列化文本逐字节相等（旧实现从 git 历史检出为参照模块）。

### D5 引擎侧清理边界：editor 全清，worker 零改动
- `_compact_map(orig_len, spans)`：edits 退化为 `[(A,B)]` 元组，删除
  marker/None 语义与 `cumins`（delta = 累计删除）；纯删除路径与旧实现
  **逐位一致**（旧 docstring 明言），数学零漂移。
- `_build_compact` 同步简化；`delete_span` 方法与 `handle` 的
  `delete_span` 分支删除（已核实全仓无调用方）；`skip_blocks` 参数与
  注入起点 `start_j + skip_blocks`、mamba 第三分支（W 窗口）删除。
- 洞块机器删除：`hole_js`/`pending_holes` 全链；无洞后 mamba
  "纯前缀兜底"分支简化为 `j_deep = F_C - 1`（F_C > 0）；
  `_blk_cached` 幂等复用检查**保留**（不依赖洞）。
- 回执字段删除：`hole_blocks`/`marker_tokens`/`blocks_skipped`；
  `already_cached`/`cached_full_blocks` 等保留。
- `flow`：`_fill_holes`/`_mini_prefill`/`_get_bs`/`_BLOCK_SIZE` 删除；
  `_execute_fresh`/`_catchup` 去补洞调用与 skip_blocks 传参。
- `core.py`/`core_client.py`/`async_llm.py` docstring 的 op 列表去
  `delete_span`。
- `cache_edit_ops.py` **零改动**（spec 无 markers/skip_blocks 概念，
  worker 侧无死代码）。

### D6 410 迁移桩删除
`api.py` 两个桩路由与 docstring 端点表条目删除——其文案宣传的是裸常量
旧契约，在新契约下具误导性；替代方案"保留+改文案"无长期价值，弃。

### D7 测试与文档同步策略
- 契约冒烟（test_openai_contract.py）：标记全部重打对象形态；退役字段
  用例改写为"不再分流"（携带 cache_edits 但无 session_id/标记 → 原生
  路径正常 200）；新增裸常量 → 400 用例。
- 本地单测（test_local_units.py）：materialize 新旧对拍 + 对象标记；
  门禁负向（test_gate_off.py）与多实例（test_multi_instance.py）字段替换。
- 回放资产：dataset_openai/ 与 replay/convert 脚本标记重打。
- 文档：docs/cache-delete-api.md 契约 v2 化；README 转正映射表/TODO 同步；
  docs/讲解/逐行14/16/17/18/19 加"契约 v2 注记"并修正受影响小节
  （不全文重写）。

## Risks / Trade-offs

- [materialize 重写引入渲染字节漂移 → 缓存 miss / 追平守卫拒绝]
  → D4 新旧对拍单测逐字节验收 + 契约冒烟全量重跑 + A/B 回放复验。
- [手术核心简化改错 → 删除语义损坏]
  → 纯删除路径与旧实现逐位一致（结构保证）；回放 A/B 双臂重跑（B3）；
  差异集中审查 `_compact_map`/注入循环/mamba 分支三处。
- [旧客户端未迁移 → 行为意外]
  → 裸常量标记 = 显式 400 附新契约指引（has_marks 不查值，保证分流）；
    纯旧顶层字段 = 不分流（干净切换语义，契约文档声明）；旧实例重启后
    链本就冷，无跨版本缓存纠缠。
- [pydantic extra 行为未证实]
  → 实施第一步实测并记录（extra=allow → 静默容忍；forbid → 上游 422，
    两者都可接受，写进契约文档）。
- [双 overlay 树漂移]
  → 任务纪律：每个文件任务"改 overlay/ 即同步 overlay-026/"，
    收尾用 overlay-pristine-check/比对工具复核。

## Migration Plan

单次部署切换（无灰度形态）：`apply_overlay.sh` 应用新 overlay → 重启
serve → 契约冒烟 + 门禁负向 + 回放验证。回滚 = `apply_overlay.sh --revert`
恢复上游原版（旧契约客户端随之失效，回滚即整体回退）。部署前向客户端
发布新契约（docs/cache-delete-api.md v2）。

## Open Questions

1. **NZ 手术索引公式疑似 bug**（逐行20 §6.3 发现：`cache_edit_ops.py`
   L332-335 的 `(page+a)*pr+row` 与注释/verify/findings 三处记载的
   `(page*a16+a)*pr+t` 不一致）：建议**另立 change** 修复（正确性修复与
   契约清理分离，本 change 保持 cache_edit_ops.py 零改动），在 310P 上
   修复后需补带内容断言的验证。
2. ~~`OpenAIBaseModel` extra 配置实测~~ **已实测收口（2026-10-29，容器
   cache-edit-dev / vllm 0.25.1）**：
   - `OpenAIBaseModel.model_config = {'extra': 'allow'}`；
   - 顶层未知字段（cache_edits/window_blocks/tombstone/defer/cache_labels/
     cache_edit_id）**验证通过**（不 422），且保留在 `dict(request)` 中
     （旧客户端请求体不炸，字段无人读取 → 语义忽略）；
   - `messages` 解析为**纯 dict**，消息内/part 内 extras（cache_control、
     text_id）原样存活——标记分流与值校验不受字段删除影响；
   - 结论：契约文档「旧字段行为」= **携带旧顶层字段：验证通过、语义忽略、
     不构成托管信号**；消息内 `text_id`：忽略不报错。
