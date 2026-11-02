# 手工验证 cache-edit（流式）：curl 四步 + KV block 观测

> **契约 v2（purge-legacy-contract）**：body 已升级——会话字段用
> `session_id`；删除标记为对象 `cache_control: {"type": "delete"}`
> （裸常量 `"delete"` 为 v1 形态，现行服务会 400）。流程、数据规模与
> 预期数字与旧版完全一致（渲染字节不变）。
>
> 前置：服务已就绪（`curl http://<host>:8915/v1/cache/edit/health` 返回
> `{"ok":true,...}`）。以下命令在**容器内**执行（body 文件路径直接可用）；
> 在自己电脑上执行则先 `ssh -p 10007 -L 8915:localhost:8915 root@121.37.53.41`
> 建隧道，并把本目录 4 个 json + `sse_usage.py` 拷到本地。
>
> body 全部带 `stream:true` + `stream_options:{"include_usage":true}`。
> 要测非流式：删掉 body 里这两个字段即可（usage 数字完全相同，实测一致）。
>
> 观测脚本 `sse_usage.py`：管道在 curl 后面，原样流式打印内容增量，
> 尾帧到了打印 `usage:` 观测行（prompt/cached/deleted/marks）。

## 流式响应长什么样（先建立预期）

SSE 帧序 = **role 首帧 → 若干 content 增量帧 → finish 帧 → usage 尾帧
→ `data: [DONE]`**。两件事值得知道：

- **先答后删在流式下的形态**：fresh 手术夹在 finish 帧与 usage 尾帧
  之间——内容全部送达之后、usage 出来之前执行，客户端观感无感；
- usage 尾帧**无条件发送**（`include_usage:true` 只是 OpenAI 协议声明，
  服务端不依赖它也发）。观测数字都在这一帧里：`prompt_tokens` /
  `cached_tokens` / `prompt_tokens_details.cache_deleted_input_tokens` /
  `cache_marks`。

## 第 0 步：清零 + 基线

```bash
curl -s -X POST http://localhost:8915/v1/cache/reset
# 看引擎池基线（此时 sessions 应为空、hash_map≈0）：
curl -s http://localhost:8915/v1/cache/inspect
```

**看什么**：`sessions` 里没有 `manual-edit-demo-s`；`engine.hash_map_size`
很小、`engine.free_blocks` 是池总量（这就是"干净池"）。

## 第 1 步：T0 注册轮（链入缓存）

```bash
curl -sN http://localhost:8915/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d @/workspace/invasive-cache-edit/deploy/edit_bodies/t0_register.json \
| python3 /workspace/invasive-cache-edit/deploy/edit_bodies/sse_usage.py
```

**响应预期**：增量文本流出后 `prompt = 7026  cached = 0  deleted 0
marks 全空`

```bash
curl -s http://localhost:8915/v1/cache/inspect \
| python3 -c "import json,sys; d=json.load(sys.stdin); \
s=d['sessions'].get('manual-edit-demo-s',{}); \
print('chain_tokens:',s.get('chain_tokens'), \
' engine_cached_blocks:',s.get('engine_cached_blocks'), \
' block_ids:',s.get('chain_block_ids')); \
print('engine hash_map:',d['engine']['hash_map_size'], \
' free:',d['engine']['free_blocks'])"
```

**引擎预期（edit 前）**：`chain_tokens = 7026`、`engine_cached_blocks = 4`
（4 个完整块）、`block_ids` 是 **4 个物理块号**（TP=4 单实例实测
[1,5,9,13]，块号随环境/历史变化）——记下这串数字。

## 第 2 步：T1 删除轮（核心观测）

```bash
curl -sN http://localhost:8915/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d @/workspace/invasive-cache-edit/deploy/edit_bodies/t1_delete.json \
| python3 /workspace/invasive-cache-edit/deploy/edit_bodies/sse_usage.py
```

**响应预期（删除发生的证据）**：
```
prompt = 7032        ← 本轮仍含被删内容（先答后删；流式下手术在
                        finish 帧与 usage 尾帧之间执行）
cached = 6144        ← 删除指令不破坏已有缓存（= T0 链 4 完整块×1536）
deleted = 4440       ← 本轮 fresh 删除的 token 数
marks.fresh = ["3"]  ← 位置键 3（tool 消息下标）被判 fresh
```

```bash
curl -s http://localhost:8915/v1/cache/inspect （同上解析）
```

**引擎预期（删除的物理证据）**：
```
chain_tokens: 7026 → 2592       ← 链内容缩小 ≈ 删除量（7026−4440=2586，
                                  壳开销 +6）
engine_cached_blocks: 4 → 1     ← 该会话占用的完整块变少
block_ids: 4 个块号 → 1 个新块号 ← 新块号 = 手术注入的紧凑链块
engine hash_map: 16 → 20        ← 紧凑块已注册（下轮命中的来源）
free_blocks: 1574 不变          ← 旧链块转可逐出条目等 LRU 回收（正常；
                                  池总量 TP=4 单实例 1574 / 双实例 TP=2 506）
```

**这一步就是"是否真的删除了"的判定**：链 token 数下降 ≈ deleted、
占用块数 4→1、块号列表换新。

## 第 3 步：T2 下一轮（删除生效）

```bash
curl -sN ... -d @/workspace/invasive-cache-edit/deploy/edit_bodies/t2_next.json （同 sse_usage.py 管道）
```

**响应预期（删除下一轮生效；数字 = 2026-10-29 实测，TP=4 单实例与
双实例 A 两拓扑一致）**：
```
prompt = 2594        ← 比T1掉了≈4400（被删内容从上下文消失）
deleted = 0          ← carried 轮不重复计费
marks.carried_local = ["3"]
cached = 1536        ← 删除轮注入的紧凑块【立即命中】（本 demo 链短，
                        紧凑链唯一的完整块当轮就注入了）
```
> 尾部 ~1070 token（2606−1536）是**不足一块的部分块**——vLLM 只给
> 完整块建哈希，任何 prompt 的尾块都永远现算，与删除无关。注：qwen3_xml
> 壳（`<tool_response>`）较 hermes 多 ~12 token，故 t2/t3 prompt = 2606；
> 手术对 compact 链做重 tokenize 已修 shell 边界 BPE 合并（'\n'+'\n'→'\n\n'），
> 否则 T2 首块会全量重算（历史 cached=0 现象）。本 demo 链短，直接顶格命中。

inspect（T3 后看也一样）：`chain_tokens = 2594`、
`engine_cached_blocks = 1`、`block_ids` **与 T1 注入的紧凑块同号**
（实测 37；T2 命中的物理来源，稳态）。

## 第 4 步：T3 重发（命中保持——"删除后还能命中"的判定）

```bash
curl -sN ... -d @/workspace/invasive-cache-edit/deploy/edit_bodies/t3_resend.json （同 sse_usage.py 管道）
```

**响应预期（与 T2 完全相同——幂等重发，命中保持）**：
```
prompt = 2594        ← 不变（已删内容不复活）
cached = 1536        ← 命中保持！1536 = 压缩链(2594 tok)的全部完整块
```

## 判定汇总（两个问题各自的答案；实测行 = 2026-10-31 qwen3_xml 方言，TP=4 单实例）

| 问题 | 判定 | 实测数据 |
|---|---|---|
| **真的删除了吗** | T1 后 inspect：链 token 降 ≈ deleted；块数 4→1；块号换新 | T1 deleted=4440 ↔ chain 7026→2592，blocks 4→1 |
| **删除后还能命中吗** | T2/T3 的 cached = 1536（= 紧凑链唯一完整块），且 prompt 不回涨 | T1 cached=6144 → T2 cached=1536（紧凑块立即命中）→ T3 保持 |

（自动化校验：`bash deploy/verify_edit_bodies.sh` 跑同一序列（独立
scratch sid，不占用你的 `manual-edit-demo-s`）并打印上述全部数字，
末尾自动 reset。

⚠ **勿与手工观测并发跑**：scratch sid 只隔离账本/注册表，**引擎
prefix cache 是全局共享的**——脚本开头/结尾的两次 `/v1/cache/reset`
会把所有会话（含你手工跑的）的缓存块一起清掉。2026-10-30 的实测
事故即此：手工 t1 删除轮之后并发跑了一次校验脚本，其结尾 reset 清
掉了手术刚注入的紧凑块，导致下一轮手工 t1 `cached=0` 全量重算
（回执 marks 全空 + prompt 掉到压缩后长度——那是"账本还在、引擎
已冷"的 catchup 形态，不是删除失效）。）

## 两个"不变"不是 bug

- `free_blocks` 不涨：旧链块转**可逐出缓存条目**（evictable），等 LRU
  回收——删除的显存收益 = 会话稳态占用变小 + 旧块可回收；
- npu-smi HBM 不动：KV 池启动时按 `--gpu-memory-utilization` **整池
  预分配**，块级占用不反映到 HBM——观测层要选 block pool（本手册的
  inspect），不是 npu-smi。

## 重跑

`POST /v1/cache/reset` 只清本实例引擎缓存 + 注册表，**共享账本不动**
（删除真相在账本——这是多实例正确性设计）。所以同一个 sid 整序列
重跑时，账本记得 "3" 已删，T1 会显示 `caught_up`（追平路径，物理上
同样删，但 usage 口径与上表不同）。要原样复现上表数字：

1. `curl -s -X POST http://localhost:8915/v1/cache/reset`；
2. 把 4 个 json 里的 `session_id` 换成新值（如 `manual-edit-demo-s2`），
   或改 `make_edit_bodies.py` 的 `SID` 后重新生成；
3. 从第 1 步重来。

> 顺带一提：看到 T1 显示 `caught_up` 本身就是一个合法观测——那就是
> 多实例/跨轮幂等删除的分类学（账本说别处删过 → 追平补做）。
