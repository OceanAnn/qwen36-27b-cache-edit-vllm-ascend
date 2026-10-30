# 缓存删除接口（在位标记版 · 契约 v2 purge-legacy-contract）

> **请求**：现有 OpenAI 请求基础上，删除指令 = 消息上的在位标记
> `cache_control: {"type": "delete"}`（**唯一合法形态：对象、type
> 必须 = "delete"、额外键忽略；设一次、永久携带**）；
> 顶层仅 1 个扩展字段 `session_id`
> **响应**：`usage.prompt_tokens_details` 内 1 个回执字段
> `cache_deleted_input_tokens`（仅计本轮 fresh 删除），同级兼容顶层字段；
> 另有调试性 `cache_marks`（三态分类回执）
> **消息格式**：tool 结果零改动 + 加标记；文本段在 user parts 上加标记
> **多实例**：网关任意路由正确——共享删除账本 + 追平手术，零路由约束
>
> **契约 v2（本版）**：历史扩展字段
> （`cache_labels`/`cache_edits`/`cache_edit_id`/`window_blocks`/
> `tombstone`/`defer`）与 `text_id` 寻址、`/v1/cache_edits` 端点桩
> （410）整体退役——**携带旧字段不再分流、不再报错**（实测
> pydantic `extra='allow'`：验证通过、语义忽略、不构成托管信号）；
> 引擎侧墓碑/洞块补洞/W 窗口机器一并移除（纯删除语义）。

---

## 0. 开放范围与总开关（internal-only）

**本接口仅用于内部调试与通信，暂不开放给外部部署。**

全部扩展面（消息 `cache_control` 标记、请求字段 `session_id`，
以及运维/调试端点 `/v1/cache/*`）统一受服务端总开关
`CACHE_EDIT_API` 门禁，**默认关闭**：

| 部署形态 | CACHE_EDIT_API | 行为 |
|---|---|---|
| 内部（调试/通信） | `1`（`deploy/run_vllm_serve.sh` 内部部署默认置 1） | 完整契约（本文档全部行为） |
| 外部/未知 | 未设置或非 `1` | 携带标记/扩展字段的请求 **400 显式拒绝**（错误信息附开启指引，流式/非流式一致）；`/v1/cache/*` 端点不挂载（404）；普通请求 100% 原生路径，与上游 vLLM 行为一致 |

> 设计要点：关闭态**不静默忽略**——客户端误以为会话/删除已生效是
> 最危险状态，宁可显式 400。负向验收：`deploy/test_gate_off.py`。

---

## 1. 在位标记（唯一删除指令）

删除指令不再经由任何顶层字段——**直接写在要删的消息/块上**，
随每轮全量重发携带。三种合法挂法：

```jsonc
{
  "model": "qwen36-27b",
  "session_id": "sess-001",
  "messages": [
    {"role": "user", "content": "查询终端状态"},

    // 挂法一【消息级 · tool 消息】：整条 tool 结果是一个可删段
    {"role": "assistant", "content": null, "tool_calls": [
      {"id": "call_001", "type": "function",
       "function": {"name": "query", "arguments": "{...}"}}]},
    {"role": "tool", "tool_call_id": "call_001", "content": "<工具结果全文>",
     "cache_control": {"type": "delete"}},

    // 挂法二【块级 · user text part】：只删被标记的 part
    {"role": "user", "content": [
      {"type": "text", "text": "<这段文本以后可能要删>",
       "cache_control": {"type": "delete"}},
      {"type": "text", "text": "数据入库。"}
    ]},

    // 挂法三【消息级简写 · 字符串 content】：整条消息是一个可删段
    {"role": "user", "content": "<临时备忘全文>",
     "cache_control": {"type": "delete"}}
  ],
  "max_tokens": 512,
  "temperature": 0
}
```

### 标记纪律（契约核心，违反即语义破坏）

1. **值是严格对象**：`{"type": "delete"}`——`type` 字段必须等于
   `"delete"`，**额外键忽略**（控制对象可携带元数据）；其余一切取值
   （裸常量 `"delete"`（契约 v1 形态）、`"deleted"`、`"pending"`、
   `"delete@42"`、`{"type": "ephemeral"}`…）→ **400**。没有轮次戳、
   没有状态机、没有待定/已删之分——**设一次，永久携带，值永不变**。
2. **全量重发，永不修剪**：客户端每轮把全部历史（**含已删内容原文**）
   原样重发，标记随行。**漏带标记 = 已删内容复活**（服务端按"无标记=
   未删"处理）；反过来多带无害（幂等）。
3. 摘要不再是服务端功能：agent 把摘要作为**普通消息**随行即可
   （`tombstone`/`summary` 字段已退役）。

### 为什么不能客户端自己剪？

- **消息壳前缀对齐**：直接删消息会让后续轮的模板渲染（`<|im_start|>`
  壳序列）与服务端链分叉 → 前缀命中崩到全量重算，删除的收益归零；
- **先答后删需要原文在场**：删除轮的回答必须基于完整上下文（TTFT
  与不删完全一致），内容必须随请求到达；
- **多实例真相统一**：标记在请求里 = 任何实例都能就地重建删除状态
  （共享账本只存"哪些位置删过"），客户端修剪后各实例无法对账。

---

## 2. 执行时序（先答后删，下一轮生效）

标记的消息**本轮照常参与生成**——本轮回答基于当前上下文（含将被删
内容），**首字/增量时延与不带标记的请求完全一致**；删除手术在生成
完成后、响应返回前执行（引擎主循环内串行，毫秒级），**压缩自下一轮
生效**（服务端物化自动剥离，prompt_tokens 相应下降）。

服务端对每个标记做**三态分类**（响应 `cache_marks` 可见）：

| 态 | 判定 | 本轮行为 |
|---|---|---|
| **fresh** | 本实例未执行过、共享账本也无记录 | 全文渲染 → 生成 → **术后手术** → 写透账本 → 回计 `cache_deleted_input_tokens` |
| **carried-local** | 本实例本地记录已含（自己删过） | 物化剥离（压缩已生效），零手术零回计 |
| **carried-missing** | 本地没有、**共享账本有**（别的实例删过） | 物化剥离 + prefill 前**追平手术**（旧链剔除同段，恢复命中） |

幂等与自愈：重复重发 carried 标记不复活不重复计费；账本不可达时
候选标记按 fresh 降级处理（渲染一轮 + 幂等重删），账本恢复后自然
收敛——**删除指令天然幂等，重复执行的唯一代价是一次冗余手术**。

重算摊销口径：删除点**之前**的块保持命中；删除点**之后**的链段由
下一轮 prefill 一次性重算后恢复命中（行级注入止于源链完整块前缀）。
删除的本质收益 = KV 显存释放 + 上下文窗口缩短 + 后续轮次命中恢复。

---

## 3. 响应（回执字段）

```jsonc
{
  "choices": [...],
  "usage": {
    "prompt_tokens": 2465,
    "completion_tokens": 18,
    "total_tokens": 2483,
    "cached_tokens": 2440,
    "prompt_tokens_details": {
      "cached_tokens": 2440,
      "cache_deleted_input_tokens": 1988   // 本轮 fresh 删除的 token 总数
    },
    "cache_deleted_input_tokens": 1988,    // 兼容顶层（== 嵌套值）
    "deleted": [                          // fresh 删除明细（调试性）
      {"ref": "call_001", "tokens": 1900, "surgery_ms": 12.4,
       "blocks_injected": 8}
    ],
    "edit_errors": []                     // 运行期失败（200 + 回执，不 5xx）
  },
  "cache_marks": {                        // 三态分类回执（调试性）
    "fresh": ["3"],                       // 按消息结构位置
    "carried_local": ["3"],               // （"<msg_idx>"[."." part])
    "caught_up": []
  }
}
```

- `ref`：tool 块 = `tool_call_id`，文本块 = 结构位置；
- carried 轮回执恒为 0（剥离不计删除）；
- **删除量正确性**：`tokens`（逐段）与 `cache_deleted_input_tokens`
  （总量）= 被删段的真实 token 数（段文本在渲染文本中的 token 跨度）；
  冒烟 S2b 与回放逐轮以容器内 tokenizer 独立编码对账（容差 ±2/段，
  吸收 span 边界 BPE 合并差）；
- 流式：同字段随 usage 尾帧。

---

## 4. 错误契约（404/409 已消失）

删除指令内联于消息后，**ID 不存在/重复删除不再可能**——没有独立的
删除 API，就没有删除专属错误码：

| 情形 | 行为 |
|---|---|
| 标记消息位置在上下文中逐字渲染（永远成立——消息就是客户端发的） | 正常执行 |
| 同一标记重复携带（幂等重发） | carried 分类，正常 200 |
| 非法 `cache_control` 值 / 非法挂法（assistant 消息、非 text part…、契约 v1 裸常量） | **400**（生成前） |
| 旧扩展字段（`cache_edits` / `text_id` / `tombstone` / `defer` / `window_blocks` / `cache_edit_id` / `cache_labels`） | **不再识别、不再分流**：验证通过、语义忽略（干净切换；不带 `session_id`/标记 → 原生路径 200，带 `session_id` → 托管路径正常服务） |
| 运行期失败（追平守卫不过 / 手术异常 / 账本不可达） | **降级不报错**：全量重算保证正确性，warning 日志 |
| 生成期失败 | 与原生一致 |

多实例下"漂移到冷实例删除"也不再是错误：分类器查共享账本即可分辨
fresh/carried——**任何实例、任何路由，同一请求同一行为**。

---

## 5. 多实例部署（共享删除账本）

网关把同会话请求路由到不同实例（KV 不共享）时，删除状态由**共享账本**
承载：每会话一个"已执行删除位置"集合，**只增日志、永不覆写**；执行
fresh 删除的实例在响应前写透，普通轮/追平轮零写。

| 组件 | 职责 |
|---|---|
| 共享账本 | 跨实例删除真相（`CACHE_EDIT_LEDGER_BACKEND`） |
| 实例本地记录 | 本实例链反映的删除位置（追平原料 + carried-local 零读自证） |
| 追平手术 | 冷/滞后实例在 prefill 前从旧链剔除别处执行的删除，恢复前缀命中（三重守卫：结构坐标同源、逐 token 重渲染比对、失败退全量） |

**部署要求**：多实例必须配置共享后端（`http` mini 服务或 `redis`），
否则各实例账本隔离——退化为"每实例独立重删一次"（仍正确，仅多一次
冗余手术 + 一次重算）。单实例默认 `memory` 即最优。

```bash
# 双实例（deploy/run_dual_instance.sh 摘要）
export CACHE_EDIT_LEDGER_BACKEND=http
export CACHE_EDIT_LEDGER_URL=http://<ledger-host>:8930
python deploy/ledger_server.py --port 8930   # 或生产用 redis
vllm serve ... # 实例 A（HTTP 负载均衡后多实例同理）
vllm serve ... # 实例 B
```

TTL 滑动续期（活跃会话永不过期；默认 7 天）；账本只存位置键
（`"<msg_idx>"` 或 `"<msg_idx>.<part_idx>"`，相对客户端原始消息列表
——append-only 全量重发下跨轮、跨实例稳定）。

---

## 6. 规则汇总

1. `session_id`：唯一顶层扩展字段（会话唯一标识，同会话恒定不变）；
   旧会话字段 `cache_edit_id`/`cache_labels` 已退役——携带被忽略；
2. messages 每轮**原样全量重发**（含已删内容 + 标记）——
   **漏带标记 = 已删内容复活**（warning 日志可查）；
3. `cache_control` 值恒为对象 `{"type": "delete"}`（额外键忽略，
   契约 v1 裸常量 `"delete"` 显式 400）；assistant 消息不可挂；
   list-content 的 user 消息须用块级挂法；
4. **先答后删**：标记内容本轮参与生成，删除术后执行、下一轮生效；
5. `cache_deleted_input_tokens` 仅计 fresh 删除（carried 剥离不计）；
6. 摘要 = 普通 agent 消息（服务端模板功能已退役）；
7. 运行期失败一律降级保证正确性（全量重算），不产生删除错误码；
8. 会话链与 KV 同生命周期（重启即冷，正确性无损——删除状态在共享
   账本 + 下轮全量重发里）；实例注册表 LRU（默认 64 会话）。
