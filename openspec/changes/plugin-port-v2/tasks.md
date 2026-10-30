## 1. 本地对拍基线（api-optimize 侧参照物）

- [ ] 1.1 导出插件 v1 `materialize.py` 为参照快照（`test_v1_snapshot/`，不进安装包），确认 v1↔v2 语料口径（沿用侵入式 `materialize_corpus.py` + `legacy_materialize_v1.py`，只需指到插件路径重跑）
- [ ] 1.2 插件版 v2 `materialize.py` 落地（侵入式 overlay 逐字复制 + 包头注记），本地对拍：插件 v2 vs 插件 v1 快照（OpenAI-native 路径渲染字节一致）+ 插件 v2 vs 侵入式 v2（逐字节一致）

## 2. 核心移植（cache_edit_plugin）

- [ ] 2.1 `state.py` 语义落地：`session_state.py` 重写为侵入式 `state.py` 同构（单链 + deleted 集 LRU；删 WAL/pending/subst/labels）
- [ ] 2.2 `ledger.py` 新增（侵入式逐字复制：memory/http/redis + TTL 滑动 + get_ledger）
- [ ] 2.3 `surgery_planner.py` 纯删除化（对齐侵入式 `kv_cache_editor.py`：删 delete_span/markers/skip_blocks/洞块；`_compact_map`/`_build_compact` 2 元组；回执字段收敛）
- [ ] 2.4 `serving.py` 引擎分发收敛：`handle()` 删 `delete_span` op 与 marker/markers/skip_blocks 参数；ZMQ 通道/drain/compat 探测零改动复核
- [ ] 2.5 `serving.py` 聊天流 v2：中间件分流判据（session_id/has_marks，raw body）+ `_chat_with_cache_edit` 重写为 v2 管线（scan_marks 400 → 三态 → 追平 → 有效 prompt → 生成 → fresh 手术 → 注册/写透 → 回执），流式 `_stream_chat_response` 同步 v2 化（usage 尾帧 + cache_marks）
- [ ] 2.6 路由与门禁：删 `/v1/cache_edits[/flush]` 410 桩；ops 端点（reset/inspect/refs/verify/health）适配 v2 回执；`CACHE_EDIT_API` 门禁（关闭 → 400 + 404 + 原生）
- [ ] 2.7 v1 机器清除复核：`_apply_edits`/`_flush_pending`/`_mini_prefill`/`_fill_holes`/tombstone 模板/`_SUMMARY_MAX`/`CACHE_EDIT_MERGE_SPANS`/`CACHE_EDIT_LAZY_DELETE` 等无悬挂引用；全包 import 检查 + 语法编译

## 3. 测试资产（api-optimize 侧适配副本）

- [ ] 3.1 契约冒烟（45 项，含 S2b 删除量对账）：从侵入式 deploy 复制，改 materialize 导入路径为插件包；本地语法检查
- [ ] 3.2 门禁负向（16 项）+ 多实例 M1-M5：复制适配（双实例 + http 账本）
- [ ] 3.3 回放（A/B + 逐轮删除量对账）：复制适配（`_ce_mat` 指向插件包）；v1 旧测试（tombstone/labels 系）头部标注退役
- [ ] 3.4 本地无 NPU 单测：materialize/state/ledger 单元级自测（无 vllm 依赖部分）

## 4. 10007 部署与验证（卡 0-3 · TP=4 · 131072）

- [ ] 4.1 源码树还原上游（apply_overlay --revert）+ api-optimize 同步 + `CACHE_EDIT_PLUGIN=1` 插件模式 serve 起动（health 探针过）
- [ ] 4.2 契约冒烟 45/45（含 S2b 删除 token 数对账）
- [ ] 4.3 门禁负向（`CACHE_EDIT_PLUGIN=1` + `CACHE_EDIT_API=0` 重启）16/16
- [ ] 4.4 A/B 回放（A 臂 + B age:3，91 轮 ×2，含逐轮删除量对账）；不变量对拍侵入式：B 删 52,430 / A·B prompt 处理 3,483,394 / 3,025,276 / A 臂 names 53/83
- [ ] 4.5 双实例 M1-M5（25 项）+ http 账本
- [ ] 4.6 对比报告 `docs/plugin-vs-invasive-report.md`：精度/性能并排（含差异解释）+ 双形态等价性结论

## 5. 文档与归档

- [ ] 5.1 api-optimize README（v2 契约口径、部署/测试指引）+ 侵入式仓库 README 注记插件版结果
- [ ] 5.2 tasks 勾选收尾 + openspec validate + 归档建议
