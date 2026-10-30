# Tasks: purge-legacy-contract

> 纪律：每个改动 overlay/ 的任务完成后**立即同步 overlay-026/**（同款文件），
> 不攒批；`cache_edit_ops.py` 与 `worker.py` 在本 change 中**零改动**
> （见 design Non-Goals，收尾有复核任务）。

## 1. 前置验证与对拍基线

- [x] 1.1 实测 `ChatCompletionRequest` 的 pydantic extra 行为（携带未声明顶层字段：容忍 / 422？），结论回填 design.md Open Questions 并作为契约文档「旧字段行为」的依据
- [x] 1.2 从 git 历史导出变更前 `materialize.py` 为本地参照模块（不进 overlay），构造新旧对拍语料：三种挂法 / 连续 tool 消息合并 / assistant tool_calls（content null 与字符串）/ tools 烘焙 / 剥离保壳 / 空消息

## 2. 协议层收敛（overlay/vllm）

- [x] 2.1 `chat_completion/protocol.py`：cache-edit-params 段收敛为仅 `session_id`，注释改为干净切换声明（旧字段不再被识别、携带不构成托管信号）

## 3. materialize 重写（单一 OpenAI 路径）

- [x] 3.1 `_mark_value` 改对象形态校验（dict 且 `type=="delete"` 必需、额外键忽略、其余 ValueError）；`scan_marks` 删除 `text_id` 检查
- [x] 3.2 删除 `has_retired_text_id` / `is_openai_native` / `normalize_openai` / `_tool_blocks` / `_check_blocks`（Claude 块形态输入与 thinking 处理路径整体移除）
- [x] 3.3 `_serialize_assistant` 改为消费 OpenAI 形态（content: str|None + tool_calls 数组），hermes 序列化输出与旧实现逐字节一致
- [x] 3.4 主循环重写为直接消费 OpenAI 消息：tool 消息合并进后继 user（段注册 `pos=str(i)`、`ref=tool_call_id`）、user 字符串 content / text parts 逐段（`pos=str(i)` / `pos=f"{i}.{j}"`）、剥离保壳、首尾空白对齐、occurrence 消歧机器原样保留；非 text part → ValueError
- [x] 3.5 `normalize_tools` 保留并加注释声明为内部渲染步骤（非输入契约）；`is_managed` 判据收敛
- [x] 3.6 新旧对拍本地单测通过（任务 1.2 语料，渲染文本逐字节相等）

## 4. flow 清理

- [x] 4.1 `is_cache_edit_request` 收敛为 `session_id` 或 `has_marks`（删七字段元组与 text_id 判据）
- [x] 4.2 `handle_chat`：`sid = request.session_id or "default"`；删 `cache_labels` 告警与退役字段 400 循环
- [x] 4.3 删 `_fill_holes` / `_mini_prefill` / `_get_bs` / `_BLOCK_SIZE`；`_catchup` 与 `_execute_fresh` 的手术调用去 `skip_blocks` 传参与补洞调用，回执消费去 `hole_blocks` / `blocks_skipped`

## 5. api.py 与路由

- [x] 5.1 删除两个 410 桩（`/v1/cache_edits`、`/v1/cache_edits/flush`）及 docstring 端点表对应条目

## 6. 引擎侧清理（kv_cache_editor + 通道 docstring）

- [x] 6.1 `_compact_map` / `_build_compact` 去 marker 维度（edits 退化为 `[(A, B)]`，纯删除路径与旧实现逐位一致）
- [x] 6.2 `_do_surgery`：删 `markers` / `skip_blocks` 参数、`hole_js` / `pending_holes` / 洞块跳过逻辑；mamba `j_deep` 分支简化（`max(injected_j)` 或 `F_C-1`）；回执删 `hole_blocks` / `marker_tokens` / `blocks_skipped`
- [x] 6.3 删 `delete_span` 方法与 `handle` 的 `delete_span` 分支；`handle` docstring op 集更新为五 op
- [x] 6.4 `core.py` / `core_client.py` / `async_llm.py` 的 docstring 协议描述去 `delete_span`

## 7. overlay-026 同步与差异复核

- [x] 7.1 将任务 2-6 的全部改动同步到 `overlay-026/`（0.26 基线同款文件）
- [x] 7.2 重导出 `diffs/vllm-cache-edit.patch`，diff 口径复核（删除行数与预期清单一致）
- [x] 7.3 复核 `cache_edit_ops.py` / `worker.py` 在两棵树中零改动（NZ 疑似 bug 留待独立 change）

## 8. 测试资产更新（本地可跑）

- [x] 8.1 `deploy/test_local_units.py`：标记与字段全部改对象形态 / `session_id`；新增 materialize 新旧对拍用例（任务 1.2/3.6 的语料固化）
- [x] 8.2 `deploy/test_openai_contract.py`：全部标记重打 `{"type":"delete"}`；退役字段用例改写为「不再分流」（仅带旧字段 → 原生路径正常）；新增裸常量 `"delete"` → 400 用例
- [x] 8.3 `deploy/test_gate_off.py` 与 `deploy/test_multi_instance.py`：字段与标记形态替换
- [x] 8.4 `dataset_openai/` 数据集与 `tools/convert_dataset_openai.py`：标记重打对象形态
- [x] 8.5 本地全量单测通过（用例数不回退）

## 9. 远端验证（10007 服务器 · 910B 卡 0-3 · TP=4，按 DEPLOY.md）

> 用户补充要求（2026-10-30）：除精度与性能外，**必须验证回执删除 token 数
> 的正确性**（cache_deleted_input_tokens == 被删段真实 token 数，
> 冒烟内用容器内 tokenizer 精确对账）。

- [x] 9.1 `sync-invasive.ps1 push` → `apply_overlay.sh` → `run_vllm_serve.sh` 重启（卡 0-3）
- [x] 9.2 契约冒烟全过（新契约口径，含删除 token 数对账）
- [x] 9.3 门禁负向验收全过（CACHE_EDIT_API=0 双态）
- [x] 9.4 A/B 双臂回放（91 轮）：零协议错误；**删除量对账**（回执累计
      删除 token 数与数据集标记内容 token 数一致）；prompt 处理降幅 /
      命中率 / TTFT 与基线同形态；精度无删除机制性损坏
- [x] 9.5 （可选，时间允许）双实例多实例用例 M1-M5 复跑

## 11. 后续独立 change：非侵入插件版生成与对拍（不在本 change 实施）

> 用户要求（2026-10-30）：侵入式验证通过后，**根据侵入式代码生成非侵入
> 插件版本**（api-optimize 形态：general_plugins 入口 + 猴补 + 侧信道），
> 契约与行为与本 change 的 v2 侵入式实现完全一致；在 10007 同机同卡
> 跑同套测试（冒烟 + 回放 + 门禁负向），**对拍精度与性能差异**。
> 本 change 完成后立项提案（openspec new change plugin-port-v2）。

## 10. 文档同步

- [x] 10.1 `docs/cache-delete-api.md` 契约 v2：字段表（仅 session_id）、标记对象形态与三挂法示例、干净切换声明（旧字段行为 = 任务 1.1 实测结论）、手术协议收敛说明
- [x] 10.2 `README.md`：转正映射表 / Phase 记账 / 对拍结果表补本 change 行
- [x] 10.3 `docs/讲解/逐行14/16/17/18/19` 顶部加「契约 v2 注记」并修正受影响小节（字段清单 / _mark_value / 分流判据 / op 集 / 回执字段；不全文重写）
