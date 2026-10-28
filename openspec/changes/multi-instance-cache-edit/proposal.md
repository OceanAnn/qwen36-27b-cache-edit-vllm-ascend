# 提案：multi-instance-cache-edit

## Why

cache-edit 的删除状态（已删集合、会话链账本）目前保存在**单个实例本地**（内存 registry + WAL 落盘），而生产网关会把同一会话路由到多个 **KV cache 不共享**的 vLLM 实例（尽力亲和，不保证稳定）。请求一旦漂移到其他实例：已删内容**复活进 prompt**（模型看到本应作废的数据，答案质量静默 bug）、删除轮预校验 404 整请求被拒、WAL 无法跨实例。需要把删除**正确性**从单实例本地状态中解耦，同时保住先答后删（TTFT 零损）与 KV 手术的缓存收益。

## What Changes

- **BREAKING** 删除指令从顶层 `cache_edits` 数组改为**在位标记** `cache_control: "delete"`，三种挂法（消息级 tool 消息 / 块级 text part / 消息级字符串简写）；设一次、**永久携带、值永不变**（裸常量，接口治理锁定）；除已批的 cache_control 外**接口零新增字段**
- **BREAKING** `text_id` 退役；`tool_call_id` 保留（OpenAI 协议必填）但不再用于删除寻址，仅在回执中作身份标识
- **BREAKING** `summary` 字段与服务端墓碑模板（三层防幻觉包装）退役——摘要由 Agent 自撰为**普通消息**随上下文重发，服务端零支持
- 新增**跨实例共享删除账本**：每会话"已删位置集合"，键为结构坐标（消息下标[.块下标]）；**只增日志、永不覆写**；仅 fresh 执行的请求在响应前写透；本地记录没有的标记才读；TTL 滑动续期；不可达时降级本地内存账（missing 当 fresh，一轮自愈）
- 新增实例**本地记录**（= 本地链反映的删除状态）与**三态标记分类**：fresh（∉账本 → 先答后删）/ carried-locally-missing（∈账本∉本地 → prefill 前追平）/ carried-local（∈本地 → 物化剥离）
- 新增**追平机制**：请求回到带旧链的实例时，prefill 前对旧链手术剔除别处执行的删除，使 prefill 命中压缩前缀（替代秒级全量重算）；三守卫——追平坐标用同步前本地态物化定位、术前重渲染逐 token 比对旧链、一切失败退全量 prefill；追平执行旧删除不写账本
- **BREAKING** 退役清单：WAL（共享账本接管持久化）、subst 表、tombstone 模板与开关（`CACHE_EDIT_TOMBSTONE*`）、defer/pending/flush（懒删除）、occurrence 消歧与自动标签注册机器、404/409 删除错误码整类、顶层扩展字段 `cache_edits`/`window_blocks`/`tombstone`/`defer`
- 保持不变：**先答后删**（fresh 删除轮全前缀命中、手术在响应路径、TTFT 零损）、**引擎侧五文件零改动**（kv_cache_editor / core / core_client / cache_edit_ops / worker，手术复用同一 UTILITY 通道）、internal-only 门禁（`CACHE_EDIT_API`）、全量重发（含已删段原文 + 标记，客户端不修剪）
- `cache_labels` 显式标签旧路径保留现状（不再参与删除）；`cache_edit_id`/`session_id` 会话标识保留

## Capabilities

### New Capabilities

- `inplace-delete-marks`: 在位删除标记的 wire 契约——三种挂载形态、永久携带、全量重发规则、物化剥离（保留消息壳）、先答后删时序（fresh 本轮渲染、术后手术）、回执语义（`cache_deleted_input_tokens` 仅计本轮 fresh）
- `shared-deletion-ledger`: 跨实例共享删除账本——结构坐标键、只增日志语义（写权限跟执行走不跟最近响应走）、响应前写透、按需读、TTL 滑动续期、降级阶梯（账本不可达→本地内存账）、本地记录不变式（链 == 本地记录，sync 在追平之后）
- `cache-catchup-surgery`: 追平手术——三态分类、prefill 前对本地旧链手术、坐标守卫（同步前本地态物化）、重渲染比对守卫（append-only 验证）、失败退全量 prefill（优化非正确性）、追平不写账本

### Modified Capabilities

（仓库尚无既有 specs——本 change 为首个，全部为新增能力）

## Impact

- **代码**（全在 API 层，引擎侧零改动）：
  - `overlay/vllm/vllm/entrypoints/openai/cache_edit/flow.py`——主改：标记解析/三态分类、共享账本客户端、追平管线、fresh 手术
  - `cache_edit/state.py`——registry 降级改造：链跨请求内存保留（追平原料）、本地记录、WAL/subst/pending 退役
  - `cache_edit/materialize.py`——寻址层改造：按 cache_control 标记剥离（替代 subst 按 tool_use_id）、text_id 合成退役、span 由装配偏移直接得出
  - `cache_edit/api.py`——health/refs 端点调整（模板字段退役、实例局部视图标注）
  - `chat_completion/protocol.py`——扩展字段退役（cache_edits/window_blocks/tombstone/defer）
  - `chat_completion/api_router.py`——分流判据改为 cache_control 标记/cache_edit_id
- **部署**：需要共享账本后端（Redis 类或网关持有）；`run_vllm_serve.sh` 的 WAL 清理步骤（`CACHE_EDIT_FRESH`）废弃；多实例部署要求账本网络可达
- **测试**：`deploy/test_openai_contract.py` 全面重写（in-place 口径）+ 新增**双进程 + 共享账本**的多实例用例（sid 轮换法失效——账本按会话共享）；`tools/convert_dataset_openai.py` 与回放工具改携带标记
- **文档**：`docs/cache-delete-api.md` 契约重写、`DEPLOY.md`、`README.md`、`docs/讲解/` 补充、overlay-026 同步、`diffs/` 重导出
- **客户端（Agent 侧）**：改用在位标记；摘要自撰为普通消息；不再发送 text_id / cache_edits / summary
