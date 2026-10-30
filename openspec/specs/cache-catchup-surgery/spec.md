# cache-catchup-surgery Specification

## Purpose
TBD - created by archiving change multi-instance-cache-edit. Update Purpose after archive.
## Requirements
### Requirement: 三态分类
每个带 `cache_control: {"type": "delete"}` 标记的块 SHALL 按以下三态分类处理：**fresh**（∉ 共享账本：当轮渲染进 prompt，生成后从当前链手术剔除）；**carried-locally-missing**（∈ 账本、∉ 本地记录：prefill 前对本地旧链追平手术）；**carried-local**（∈ 账本、∈ 本地：物化剥离，无额外动作）。

#### Scenario: 三态并存
- **WHEN** 一轮请求同时携带三种状态的标记
- **THEN** carried 两态在物化中剥离（其中 missing 者术前完成追平），fresh 渲染进本轮 prompt 并在生成后删除

### Requirement: 追平手术时序与通道
请求到达带有本地旧链的实例且存在追平候选时，系统 SHALL 在 prefill 之前对旧链执行追平手术（剔除 missing span、行级搬移对齐 KV、压缩链），使随后 prefill 的有效 prompt 命中压缩链前缀、仅计算新增后缀。追平手术 MUST 复用现有 UTILITY 通道与 `delete_spans` 手术机器（引擎侧零改动）。

#### Scenario: 回旧实例追平
- **WHEN** 会话回到带旧链的实例，且别处执行过该实例未同步的删除（用户四轮推演：旧链 ACD、missing={A}）
- **THEN** prefill 前旧链被压缩（ACD → CD），有效 prompt CDEF 命中 CD 前缀、仅计算新增后缀 EF

### Requirement: 坐标同源守卫
追平手术的 span 坐标 MUST 通过"以**同步前本地态**物化当前消息"定位——append-only 下该物化结果的前缀恰为旧链，装配偏移即旧链坐标系中的有效坐标（共享态渲染中追平目标不存在，无从表达）。与账本的同步 MUST 在追平之后执行；本次物化 MUST 同时供重渲染比对守卫使用（一次计算两用）。

#### Scenario: 坐标定位
- **WHEN** 需要追平位置 p 的删除
- **THEN** span 从"同步前本地态物化"的装配偏移得出，在旧链坐标系中有效；账本同步未提前发生

### Requirement: 重渲染比对守卫
追平手术前系统 MUST 将"本地态物化 + tokenize"的结果与旧链逐 token 比对；比对不一致（历史被改写/压缩，append-only 前提被破坏）时 MUST 放弃追平并退全量 prefill——防止坐标错位导致剔除错误内容（链损坏）。

#### Scenario: 历史改写放弃追平
- **WHEN** 客户端改写过历史，本地态物化前缀与旧链不一致
- **THEN** 跳过追平、按共享态物化全量 prefill，请求正确完成，链不受损

### Requirement: 失败退全量
追平的一切失败路径（旧链被缓存 LRU 逐出、重渲染比对不过、账本不可达）MUST 退化为普通全量 prefill。追平是性能优化，系统正确性 MUST NOT 依赖追平成功；失败模式 MUST 限于"慢"而非"错"。

#### Scenario: 旧链被逐出
- **WHEN** 旧链块已被缓存逐出（手术报 fully evicted 类失败）
- **THEN** 跳过追平，按共享态物化全量 prefill，请求正常完成

### Requirement: 追平的回执与账本边界
追平轮 MUST NOT 向共享账本写入（追平执行的是已记录的旧删除）；追平删除量 MUST NOT 计入 `cache_deleted_input_tokens`（该指标仅计本轮 fresh）；追平活动 SHALL 记入日志（含位置与压缩统计）供排障。

#### Scenario: 追平轮回执为 0
- **WHEN** 本轮仅发生追平手术
- **THEN** 账本无写入，`cache_deleted_input_tokens` 等于 0，日志含追平记录

### Requirement: 手术机器收敛为纯删除语义
引擎手术协议 SHALL 收敛为多段纯删除 op `delete_spans`：`delete_span` 单段 op MUST 从 op 分发中移除；`skip_blocks`（W 窗口）与 `markers`（墓碑替换）参数 MUST 从协议与实现中移除；洞块（`hole_blocks`）与 mini-prefill 补洞机器 MUST 一并移除（纯删除语义下永不触发）；手术回执 MUST NOT 含 `hole_blocks`、`marker_tokens`、`blocks_skipped` 字段；纯删除路径的行为 MUST 与移除前的实现（`markers=None`、`skip_blocks=0` 所走路径）逐项等价。

#### Scenario: delete_span op 不复存在
- **WHEN** UTILITY 通道发送 `{"op": "delete_span", ...}`
- **THEN** 引擎返回 unknown op 错误

#### Scenario: 纯删除等价
- **WHEN** 同一 `(ids, spans)` 分别经移除前后的 delete_spans 机器手术
- **THEN** 压缩链 `compact_ids`、注入块数与哈希注册逐项一致

#### Scenario: 回执字段收敛
- **WHEN** delete_spans 手术成功返回
- **THEN** 回执不含 `hole_blocks`、`marker_tokens`、`blocks_skipped`

