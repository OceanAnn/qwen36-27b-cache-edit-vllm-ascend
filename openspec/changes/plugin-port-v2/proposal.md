## Why

侵入式契约 v2（purge-legacy-contract）已在 10007 全绿：冒烟 45/45、门禁负向 16/16、A/B 回放 91 轮×3 臂（B age:3 删 52,430 与 v1 一字不差、删除量对账 273 轮 receipt==expected）、M1-M5 25/25。用户要求：**按侵入式代码生成非侵入插件版**（api-optimize 形态：general_plugins 注册 + 猴补 + ZMQ 侧信道，免改 vllm 源码），在 10007 同机同卡跑**完全相同的测试**，并对拍精度与性能。插件版是可分发/上游化候选形态，也是两条实现路径功能等价性的最终实证。

## What Changes

api-optimize 插件（`cache_edit_plugin/`）从 v1 老契约（`cache_labels`/`cache_edits` + tombstone/defer/替换机器）整体移植为**契约 v2**：

- `materialize.py`：重写为侵入式 v2 同款纯 OpenAI 单路径——对象标记
  `cache_control: {"type": "delete"}`（三挂法 + 值校验 + 额外键忽略）、
  `scan_marks`/`has_marks`/`strip_positions`/segments（pos/ref/occurrence）；
  删除 Claude 块形态（tool_result/tool_use/thinking/text_id/替换/labels）。
- `session_state.py`：替换为侵入式 `state.py` 同构（单链 + deleted 集；
  删 WAL/pending/subst/多链）。
- `ledger.py`：**新增**（侵入式同款共享删除账本 memory/http/redis）——
  三态分类与多实例 M1-M5 语义的载体。
- `serving.py` 聊天流：`_chat_with_cache_edit`/`_apply_edits`/`_flush_pending`/
  `_mini_prefill`/tombstone 机器 → v2 handle_chat 管线（三态分类 →
  追平 → 有效 prompt 物化 → 生成 → fresh 手术 → 注册/写透 → 回执）；
  中间件分流判据 → `session_id` 存在或 `has_marks`；路由删
  `/v1/cache_edits` 410 桩；补 `CACHE_EDIT_API` 门禁（关闭 → 携带扩展
  显式 400，与侵入式一致）。
- `surgery_planner.py`：纯删除收敛（删 `delete_span` 单段 op、
  markers/skip_blocks/洞块补洞；`_compact_map`/`_build_compact` 2 元组），
  与侵入式 `kv_cache_editor.py` 对齐。
- 引擎 op 分发（serving.py `handle()`）：删 `delete_span` op 与
  `marker`/`markers`/`skip_blocks` 参数。
- **不动**：ZMQ 侧信道 + post_step drain（`_rpc`/`patch_build_app`/
  `patch_engine_core`）、`worker_ops.py`、`compat.py`、注册入口
  （`__init__.py`）。
- 测试资产：侵入式 deploy 套件（契约冒烟/门禁/多实例/回放含删除量对账）
  适配插件 serve（同端口/同数据集/同 policy age）；插件旧 v1 测试
  （tombstone/labels 系）退役或改写。
- 10007 对拍：插件版同套测试全绿 + 与侵入式的删除量/精度/性能对比报告。

## Capabilities

### New Capabilities
- `plugin-port`: 非侵入插件形态交付契约 v2——general_plugins 注册 +
  猴补挂载 + ZMQ 侧信道的**形态要求**，与侵入式实现的**行为等价要求**
  （同测试同判据、渲染字节一致、删除量一致），插件级总开关门禁。

### Modified Capabilities

（无——`openai-native-body` / `inplace-delete-marks` /
`cache-catchup-surgery` / `shared-deletion-ledger` 的 requirement 不变；
插件是这些契约的第二个满足者。）

## Impact

- **代码**：api-optimize 仓库 `cache_edit_plugin/`（7 文件中 5 个重改 +
  新增 ledger.py；worker_ops/compat 零改动）；本仓库仅新增测试适配脚本
  与对比报告文档。
- **兼容**：**BREAKING**（插件自身契约面）——`cache_labels`/`cache_edits`/
  `tombstone`/`defer` 请求字段与 `/v1/cache_edits` 端点从插件中消失，
  与侵入式 v2 的干净切换语义一致（旧字段不再分流）。
- **部署**：10007 卡 0-3 TP=4，`CACHE_EDIT_PLUGIN=1` 插件模式 serve
  （`CACHE_EDIT_PLUGIN=0` 即完全原生）；多实例验证用双实例 + http 账本。
- **对照物**：侵入式 v2 的全部实测数字（删 52,430 / prompt 总量
  3,025,276 / 冒烟 45 项判据）为对拍基准。
