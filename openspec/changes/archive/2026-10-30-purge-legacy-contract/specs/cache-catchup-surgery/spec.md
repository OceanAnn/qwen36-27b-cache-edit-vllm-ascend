# cache-catchup-surgery Delta

## MODIFIED Requirements

### Requirement: 追平手术时序与通道
请求到达带有本地旧链的实例且存在追平候选时，系统 SHALL 在 prefill 之前对旧链执行追平手术（剔除 missing span、行级搬移对齐 KV、压缩链），使随后 prefill 的有效 prompt 命中压缩链前缀、仅计算新增后缀。追平手术 MUST 复用现有 UTILITY 通道与 `delete_spans` 手术机器（引擎侧零改动）。

#### Scenario: 回旧实例追平
- **WHEN** 会话回到带旧链的实例，且别处执行过该实例未同步的删除（用户四轮推演：旧链 ACD、missing={A}）
- **THEN** prefill 前旧链被压缩（ACD → CD），有效 prompt CDEF 命中 CD 前缀、仅计算新增后缀 EF

## ADDED Requirements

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
