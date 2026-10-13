# 简洁设计文档：Cache Edit 插件（功能 / 实现逻辑 / Agent 侧输入）

> 面向快速了解本功能的读者。深度技术细节（数学推导、张量布局、验证方法学）
> 见 [DESIGN.md](DESIGN.md)；逐字段接口见 [API-REFERENCE.md](API-REFERENCE.md)；
> 接入操作见 [AGENT-INTEGRATION.md](AGENT-INTEGRATION.md)。

## 1. 一句话定位

对 vLLM-Ascend 上的 Qwen3.6-27B **前缀缓存链**做**打标段（tool_result）的原地删除**：
上下文真缩短、KV 窗口真释放、后缀零重算——并通过**墓碑 + 摘要**机制防止
删除后模型产生数据残影幻觉。

## 2. 解决什么问题

agent 长会话中，历史 tool_result（查询结果、日志、用户数据）会一直占据
上下文和 KV 缓存。业务上需要：

| 需求 | 传统做法 | 本插件 |
|---|---|---|
| 隐私/合规：删掉已用完的敏感数据 | 客户端修剪历史重发 → 全量重算（TTFT 秒级） | **原地手术**，后缀 KV 零重算 |
| 上下文瘦身：释放 KV 显存 | 滑窗截断（丢最近上下文） | 精确删指定段，保留其余全部 |
| 删除后防幻觉：模型不再"记得"被删数据 | 提示词压制（实测无效，GDN 状态残影会泄漏数值） | **墓碑替换** + **摘要提供合法出处** |

## 3. 功能怎么开发的（阶段历程）

| 阶段 | 交付 | 关键结论 |
|---|---|---|
| ① 基础删除手术 | δ-rotation 位置校准 + 行级 KV 搬移 + GDN 状态复用（AMORTIZE 语义） | 后缀零重算，argmax 一致率 97.5%（残影语义），W 窗口可恢复 100% |
| ② 墓碑替换 | 删除语义推广为原位替换（tombstone 标记 token） | 防数据缺失时模型"脑补"；token 边界安全规则（标记必须尾 `\n`） |
| ③ 摘要墓碑 | 方式 A（摘要嵌墓碑）→ 方式 B（摘要独立尾段，现行方案） | 实测证明"摘要即天花板"：回答内容完全跟随摘要、零编造；B 命中更高 |
| ④ 生产加固 | 会话键控注册表 + WAL、懒删除、免空闲手术、多段合并、混合模型 mamba 门控修复 | 并发安全、重启可恢复 |
| ⑤ 健壮性修复 | 消息边界空白对齐、occurrence v2（渲染全文出现序）、前缀嵌套数据支持 | 真实生产数据（重复段 ×10、前缀嵌套）全场景 96-99% 命中 |

## 4. 实现逻辑（五步流程 = 三大机制）

```
① 打标        agent 正常 chat，附 cache_labels（段全文 + occurrence）
   ↓ 插件：渲染 prompt → 搜索定位 → 记账 {ref: token区间(A,B)}
② 删除        agent 下一轮 chat 附 cache_edits 指令块（可带 tombstone/defer）
   ↓ 插件：原子占用 ref → 引擎侧手术
③ 手术        压缩链 C' = ids[:A] + [墓碑marker] + ids[B:]
   full-attn 层：行级拷贝 + K 的 δ-rotation 位置校准（后缀零重算）
   GDN 层：最深状态快照整槽复用；mamba 快照注册（混合模型命中门控）
   新块注册哈希 → 释放为可逐出缓存态
④ 重发        agent 下一轮全量重发 messages：
   被删段位置 = 回执 tombstone_text 逐字；末条 user 消息尾部追加摘要段
⑤ 命中        重发 prompt 与压缩链逐 token 对齐 → 前缀全命中，
   只有新问题+摘要是新 token
```

五步背后是三大机制（详细推导见 [DESIGN-DETAILED.md](DESIGN-DETAILED.md) §2）：

| 机制 | 对应步骤 | 一句话 |
|---|---|---|
| **定位机制** | ①② | 内容寻址：渲染文本里看不到 tool_use_id，客户端用 occurrence（全文出现序）告诉服务端"我是第几次出现"，注册时一次定位成 token 区间入账本，删除时消费账本 |
| **修改机制** | ③ | 原地手术：构造压缩流（删除/墓碑替换），物理搬移 KV（K 的 δ-rotation 位置校准、GDN 快照复用），新块注册块哈希——产出是普通缓存块，引擎无感知 |
| **命中机制** | ④⑤ | 块哈希链（1536 token/块，链式哈希顺序敏感）+ mamba 状态门控：重发与链**逐 token 对齐**则全命中；任何 1 token 分叉 → 该块起哈希全变 → 命中清零——全部客户端契约的最终目的就是对齐 |

## 5. 架构（三层）

```
协议层  cache_edit_plugin/serving.py —— OpenAI 兼容 + 扩展字段
        （chat 中间件解析 cache_labels/cache_edits——编辑唯一入口内联）
账本层  session_state.py —— {session_id → 链[{ids, labels:{ref:(A,B)}}]}
        每会话链 LRU-4；WAL 持久化，API 重启可恢复
引擎层  surgery_planner.py + worker_ops.py —— EngineCore 内原地手术
        （块哈希寻址 1536 token/块；4 rank 张量手术）
```

引擎（vLLM-Ascend 前缀缓存）本身零修改，只感知普通块哈希——手术对引擎不可见。

## 6. Agent 侧需要提供的输入（核心）

### 6.1 打标（每个带 tool_result 的轮次）

chat 请求附 `cache_labels`：

```json
{
  "session_id": "sess-1",
  "cache_labels": [
    {"cache_reference": "<tool_use_id>",
     "content": "<该 tool_result 渲染后全文>",
     "occurrence": 1}
  ]
}
```

两条硬性规则（违反会导致删除 404 或缓存命中崩 0，均有实测教训）：

1. **content 与渲染文本逐字一致**：消息首段去头部空白、末段去尾部空白
   （chat template 会 strip 整条消息 content 的首尾空白）
2. **occurrence = 渲染全文出现序**：该段自身位置之前，其全文在最终
   prompt 里的出现次数 + 1——**嵌在其他段内的出现也要计数**（生产数据
   存在前缀嵌套：截断/回显类场景）

### 6.2 删除（内联，chat body 的 cache_edits 指令块——编辑唯一入口）

```jsonc
POST /v1/chat/completions
{
  "session_id": "sess-1",
  "messages": [ ...删除/替换后形态（墓碑时 marker 已预置）... ],
  "cache_edits": [
    {"type": "delete", "cache_reference": "<tid>", "summary": "≤500字要点"},
    {"type": "flush"}                       // 可选：结算懒删除 pending
  ],
  "tombstone": true                         // 可选：墓碑替换（推荐 true）
  "defer": false                            // 可选：懒删除（入队，回执 deferred[]）
}
```

回执在 `usage.deleted[]`（每段 tokens/surgery_ms/tombstone_text 等）；
defer 入队时 `usage.deferred[]`。独立编辑端点已移除（410 过渡桩）。

### 6.3 删除后的重发契约

- 被删段位置 = `tombstone_text` **逐字**回填（不能自己改写）
- 段全删的消息保留**空壳**（content=""）
- 其余消息原样，保持与压缩链逐 token 对齐

### 6.4 摘要（方式 B，实测推荐）

- **预生成**：应用层（agent）为每个将来可能删除的 tool_result 生成要点
  （≤100 字：结论数字 + 关键属性 + 时间范围），删除前就绪
- **删除后第一次重发时**，把摘要作为独立段落追加在末条 user 消息尾部
  （新增 token 区，不碰链内对齐；三层语义头：摘要=合法出处 / 边界=明细
  不可用 / 出口=需要时重调用）
- 之后摘要随会话历史自然重发，无需重复添加

## 7. 关键设计决策

| 决策 | 理由 |
|---|---|
| 无状态协议（客户端每轮发全量 messages） | 与 OpenAI 语义一致，客户端无缓存状态，故障恢复简单 |
| 内容寻址 + occurrence 消歧 | 服务端不感知 agent 内部结构；"id→位置"映射只在客户端手里 |
| 删除 = 原地手术而非失效重算 | KV 是真实资源；后缀零重算保住 TTFT |
| GDN 状态不校准（残影语义） | 递推状态无位置编码、衰减半群无逆元；残影随衰减消退，实测影响可控，且墓碑+摘要从语义层根治 |
| 墓碑替换而非纯删除 | 纯删除（B 臂）下 GDN 残影仍会泄漏高重复数值（实测 109 条失败记录被"回忆"出来），prompt 压制无效；墓碑给模型明确的"数据不可用"信号 |
| 摘要独立于墓碑（方式 B） | 摘要在新 token 区：不碰链内 marker（命中高 1 个点）、可随时修订、应用层可控 |
| 块哈希注册 + 释放为可逐出 | 手术结果参与引擎正常逐出/复用，无需独立管理 |

## 8. 实测数据摘要（910B×4，真实生产轨迹）

| 臂 | 含义 | 命中率 | 防幻觉 |
|---|---|---|---|
| A 原生 | 不删除 | 96-99% | —（数据仍在） |
| B 纯删除 | 手术删除，重发修剪 | **98.9-99.9%** | ✗ 残影泄漏数值、编造细节 |
| BS 摘要墓碑 | 墓碑 + 尾部摘要 | **96.3-96.8%** | ✓ 全部引用摘要真值，零编造 |

删除成本：~0.3-2s/段（纯数据搬运，无前向 FLOPs，不与在线推理争算力）；
删除后 TTFT 与原生持平（0.5-1.2s vs 全量重算 10s+）。

## 9. 已知边界

1. **同 tool_use_id 多个块**：只有第一处可删（打标去重），其余副本留在
   链上 → 数据侧应保证 tid 唯一（tools_prefix_check.py 可检出）
2. **前缀嵌套内容**：occurrence v2 已支持，但客户端必须实现 6.1 规则 2
3. **手术源块被 LRU 逐出**：安全降级为部分重算（不报错）
4. **text-only**：vision token 的 mRoPE 平移不均匀，不支持
5. **命中被 mamba 状态门控**：任何 1 token 中部分叉都会使分叉点之后命中
   清零（混合模型固有）——重发对齐是命中的生命线

---

相关文档：[DESIGN.md](DESIGN.md)（深度设计）· [DESIGN-DETAILED.md](DESIGN-DETAILED.md)
（详细设计 + 真实场景用例）· [AGENT-INTEGRATION.md](AGENT-INTEGRATION.md)（集成指南）
· [API-REFERENCE.md](API-REFERENCE.md)（接口速查）
