# shared-deletion-ledger Specification

## Purpose
TBD - created by archiving change multi-instance-cache-edit. Update Purpose after archive.
## Requirements
### Requirement: 账本数据模型与只增语义
共享账本 SHALL 按会话存储"已删位置集合"，条目键为结构坐标（相对原始请求消息列表的消息下标[.块下标]）。集合 MUST 只增不删；任何实例在任何时刻 MUST NOT 以本地视角整体覆写会话条目。

#### Scenario: fresh 执行追加
- **WHEN** 实例执行 fresh 删除（结构位置 p）
- **THEN** 账本该会话集合追加 p（幂等），既有条目保持不变

#### Scenario: 不以本地视角覆写
- **WHEN** 实例 A 响应某会话请求，但其本地记录不含其他实例已执行的条目
- **THEN** A 不写账本（写仅发生于 fresh 执行时的追加），既有条目不被抹除

### Requirement: 写权限与写透时机
仅执行 fresh 删除的请求 SHALL 在手术完成后、响应返回前，将其执行的位置追加写透到账本（写权限跟"执行"走，不跟"最近响应"走）。普通轮与追平轮 MUST NOT 写账本——追平执行的是旧删除，账本已有记录。

#### Scenario: 删除轮写透
- **WHEN** fresh 删除手术完成
- **THEN** 账本条目在响应发送给客户端之前落账，任意实例的后续请求可读到

#### Scenario: 追平轮不写
- **WHEN** 本轮仅发生追平手术（missing 全为别处已执行的旧删除）
- **THEN** 账本无任何写入

### Requirement: 本地记录与按需读
每实例 SHALL 维护会话的本地记录 = 本地链当前反映的删除状态（自执行 + 从账本同步学来的条目）。carried-local 判定（标记位置 ∈ 本地记录）MUST 本地自证、零账本读（executed 集合只增，本地条目必为全局真）；本地记录没有的标记为候选，MUST 查账本一次完成分类。

#### Scenario: 普通轮零账本读
- **WHEN** 请求的全部标记均为 carried-local（∈ 本地记录）
- **THEN** 本轮不发生任何账本读，直接物化剥离

#### Scenario: 候选查账本分类
- **WHEN** 存在本地记录没有的标记
- **THEN** 查账本一次：∈ 账本 → carried-locally-missing（追平候选）；∉ 账本 → fresh

### Requirement: 链 == 本地记录不变式
实例的会话链与其本地记录 MUST 保持一致（链反映的删除状态 == 本地记录）。与共享账本的同步（local := shared）MUST 在追平手术之后执行；追平失败退全量 prefill 的路径下，同步在全量 prefill 完成后执行（prefill 的有效 prompt 本就按共享态剥离）。

#### Scenario: 追平后同步
- **WHEN** 追平手术成功完成
- **THEN** local := shared，链与本地记录一致

#### Scenario: 追平失败路径的同步
- **WHEN** 追平失败退全量 prefill
- **THEN** prefill 完成后 local := shared，不变式同样成立

### Requirement: TTL 滑动续期
账本会话条目的 TTL SHALL 在每次读写时滑动刷新；活跃会话 MUST NOT 中途过期——过期会使全部标记被判 fresh、已删内容同轮复活并可能使 prompt 撞 max_model_len 上限。死会话清理由 TTL 过期或离线 GC 承担。

#### Scenario: 活跃会话不过期
- **WHEN** 会话持续有请求（候选轮读账本或 fresh 轮写账本）
- **THEN** TTL 持续刷新，条目不因固定窗口而过期

### Requirement: 降级阶梯与自愈
账本不可达时系统 MUST NOT 硬失败：退化为本地内存账（主场实例判定保持正确）；本地记录也没有的候选 MUST 按 fresh 处理（本轮渲染 + 幂等重删），账本恢复后行为自动收敛。此类复活 MUST 有界（至多一轮）且回执可见。

#### Scenario: 账本不可达降级
- **WHEN** 账本读失败且本地记录无该标记
- **THEN** 按 fresh 处理：本轮渲染、术后重删；请求正常回答（非 5xx）

#### Scenario: 恢复后收敛
- **WHEN** 账本恢复后同会话的下一轮请求
- **THEN** 分类恢复正常（该标记 ∈ 账本 → carried），无持续复活

### Requirement: 漏带标记告警
实例 SHALL 在检测到"本地记录/账本中某位置已删、但当前请求该位置无 `cache_control` 标记"时输出 warning 日志（客户端漏带标记的排障信号）；MUST NOT 因此拒绝请求或中断处理。

#### Scenario: 漏带标记告警
- **WHEN** 本地记录含位置 p 已删，而当前请求消息 p 未携带标记
- **THEN** 记录 warning 日志，请求照常处理

### Requirement: 多实例正确性零依赖路由
任一实例处理任一轮请求 MUST 产生正确的删除语义：冷实例的删除轮 SHALL 在本请求链上执行 fresh 手术并写透账本；冷实例的普通轮 SHALL 按账本物化剥离；任何路由情况下已删内容 MUST NOT 持续出现在有效上下文中。

#### Scenario: 删除轮漂移到冷实例
- **WHEN** 删除轮路由到从未服务过该会话的实例
- **THEN** 该实例物化（carried 剥离、fresh 渲染）、冷 prefill、术后 fresh 手术、写透账本，全程无 404/409

#### Scenario: 删除后漂移零复活
- **WHEN** 删除在实例 B 执行后，下一轮路由回本地无该记录的实例 A
- **THEN** A 查账本发现已执行 → carried-locally-missing → 追平（或失败退全量），有效 prompt 不含该段，零复活

