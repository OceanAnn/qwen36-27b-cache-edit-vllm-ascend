# Proposal: purge-legacy-contract

## Why

契约自 multi-instance-cache-edit 落地后仍携带大量过渡期机器：六个已退役顶层字段
（`cache_edit_id`/`cache_labels`/`cache_edits`/`window_blocks`/`tombstone`/`defer`）
仍被 pydantic 声明并以 400 哨兵接住、消息层仍检查退役 `text_id`、两个 410 迁移桩
还在 advertise 已废弃的裸常量标记契约、materialize 层仍保留插件时代 Claude 形态
输入（内部 `tool_use`/`tool_result`/`thinking` 块、双形态归一化）；引擎侧更有一整条
**只由墓碑（markers）触发的死机器**——现行 flow 永不传 markers/skip_blocks，
"洞块 → mini-prefill 补洞"链（`_fill_holes`/`_mini_prefill`/`_get_bs`、
`_do_surgery` 的 `hole_js`/`pending_holes`、mamba 避洞分支）实际永不执行。
生产输入已是纯 OpenAI 风格，本轮把契约收敛为最终形态，删除全部老旧逻辑。

## What Changes

- **BREAKING** `cache_control` 值从裸常量 `"delete"` 改为对象
  `{"type":"delete"}`（唯一合法形态）；三种挂法不变（tool 消息级 /
  user content 中 text part 块级 / 字符串 content 的 user 消息级简写）；
  其他取值（含旧裸常量 `"delete"`）→ 400 并说明合法形态。
- **BREAKING** 顶层扩展字段收敛为**仅 `session_id`**：上述六个字段声明、
  400 哨兵、分流判据检查全部删除；消息内 `text_id` 检查删除。旧字段不再
  被识别，携带旧字段本身不再构成托管路径信号（干净切换）。
- **BREAKING** materialize 层只接受 **OpenAI 形态**消息：删除内部
  Claude 形态块（`tool_use`/`tool_result`/`thinking`）作为输入的路径、
  双形态判别（`is_openai_native`）与 thinking 处理；托管路径遇到
  不认识的形态（非 text 的 content part 等）→ 400。
- 渲染字节**保持不变**：hermes 工具调用序列化、tool 消息并入 user 消息、
  tools 烘焙文本（含内部 schema 形状转换，降级为纯内部渲染步骤）原样
  保留——前缀缓存命中与手术数学零扰动。
- 删除两个 410 Gone 迁移桩（`/v1/cache_edits`、`/v1/cache_edits/flush`）——
  其文案仍在宣传裸常量旧契约，已具误导性。
- **引擎侧死代码全清**（逐行核对确认无调用方/永不触发）：
  `delete_span` 单段 op、`skip_blocks`（W 窗口）、`markers`（墓碑）及
  其触发的洞块/mini-prefill 补洞整条链；手术协议收敛为
  `delete_spans(ids, spans)`；回执删除恒零字段
  （`hole_blocks`/`marker_tokens`/`blocks_skipped`）。
- 分流判据收敛为：`session_id` 存在，或消息携带 `cache_control` 标记。
- 同步测试资产与文档（两棵 overlay 树 + 契约冒烟/门禁负向/本地单测/
  多实例用例/回放数据集/契约文档/逐行讲解）。

## Capabilities

### New Capabilities
- `openai-native-body`: 托管路径输入契约——请求体除 `session_id` 外
  100% OpenAI Chat Completions 形态；Claude 形态内容与退役字段不再被
  识别或解释；非法/未知形态显式 400。

### Modified Capabilities
- `inplace-delete-marks`: 标记值形态改为 `{"type":"delete"}`（值不可变
  要求同步收紧到对象形态）；「已退役扩展字段显式拒绝」要求整体移除；
  「分流与原生路径」判据改为 `session_id` + 标记。
- `cache-catchup-surgery`: 手术机器表述收敛为 `delete_spans`
  （`delete_span` 单段 op 移除）。

## Impact

- **代码（overlay/ 与 overlay-026/ 双树同步）**：
  - `vllm/entrypoints/openai/chat_completion/protocol.py`：字段块收敛为
    仅 `session_id`
  - `vllm/entrypoints/openai/chat_completion/api_router.py`：分流调用不变
    （判据语义在 flow 内变化）
  - `vllm/entrypoints/openai/cache_edit/flow.py`：分流判据、sid 解析、
    退役字段循环、标记扫描值校验、`_fill_holes`/`_mini_prefill`/`_get_bs`
    删除、手术调用去 markers/skip_blocks
  - `vllm/entrypoints/openai/cache_edit/materialize.py`：**重写为单一
    OpenAI 输入路径**（标记扫描/剥离/段定位机器保留，Claude 形态输入
    路径删除）
  - `vllm/entrypoints/openai/cache_edit/api.py`：410 桩删除
  - `vllm/v1/core/kv_cache_editor.py`：`_compact_map`/`_build_compact`
    去 marker 维度、`_do_surgery` 洞块机器删除、`delete_span`/
    `skip_blocks`/回执死字段删除、`handle` op 集收敛
  - `vllm/v1/engine/{core,core_client,async_llm}.py`：docstring 协议
    描述同步（`delete_span` 移除）
- **测试**：`deploy/test_openai_contract.py`（对象标记 + 新字段集重打
  用例）、`test_gate_off.py`、`test_local_units.py`、`test_multi_instance.py`、
  `replay_openai.py`、`dataset_openai/`（标记重打为对象形态）
- **文档**：`docs/cache-delete-api.md`（契约 v2）、`README.md`、
  `docs/讲解/逐行14/16/17/18/19`（受影响章节 + 版本注记）
- **破坏性影响**：旧客户端（裸常量标记 / `cache_edit_id` / 退役字段）
  必须迁移——带旧标记的请求会得到显式 400（附新契约指引）；仅带旧顶层
  字段的请求不再分流（按上游未知字段行为处理）。手术核心改动后需重跑
  契约冒烟 + A/B 回放验证。
