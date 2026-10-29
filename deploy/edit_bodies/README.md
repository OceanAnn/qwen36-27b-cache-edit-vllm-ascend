# 手工验证 cache-edit：curl 四步 + KV block 观测

> 前置：服务已就绪（`curl http://<host>:8915/v1/cache/edit/health` 返回
> `{"ok":true,...}`）。以下命令在**容器内**执行（body 文件路径直接可用）；
> 在自己电脑上执行则先 `ssh -p 10007 -L 8915:localhost:8915 root@121.37.53.41`
> 建隧道，并把本目录 4 个 json 拷到本地。
>
> 回复是固定文本（"已总结。"）——观测 KV/block 不需要真实生成内容。

## 第 0 步：清零 + 基线

```bash
curl -s -X POST http://localhost:8915/v1/cache/reset
# 看引擎池基线（此时 sessions 应为空、hash_map≈0）：
curl -s http://localhost:8915/v1/cache/inspect
```

**看什么**：`sessions` 里没有 `manual-edit-demo`；`engine.hash_map_size`
很小、`engine.free_blocks` 是池总量（这就是"干净池"）。

## 第 1 步：T0 注册轮（链入缓存）

```bash
curl -s http://localhost:8915/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d @/workspace/invasive-cache-edit/deploy/edit_bodies/t0_register.json \
| python3 -c "import json,sys; r=json.load(sys.stdin); u=r['usage']; \
print('prompt:',u['prompt_tokens'],' cached:',u['cached_tokens'], \
' deleted:',u['prompt_tokens_details']['cache_deleted_input_tokens'], \
' marks:',r.get('cache_marks'))"
```

**响应预期**：`prompt ≈ 7000+  cached ≈ 0  deleted 0  marks 全空`

```bash
curl -s http://localhost:8915/v1/cache/inspect \
| python3 -c "import json,sys; d=json.load(sys.stdin); \
s=d['sessions'].get('manual-edit-demo',{}); \
print('chain_tokens:',s.get('chain_tokens'), \
' engine_cached_blocks:',s.get('engine_cached_blocks'), \
' block_ids:',s.get('chain_block_ids')); \
print('engine hash_map:',d['engine']['hash_map_size'], \
' free:',d['engine']['free_blocks'])"
```

**引擎预期（edit 前）**：`chain_tokens ≈ 7000`、`engine_cached_blocks = 4`
（4 个完整块）、`block_ids` 是 **4 个物理块号**——记下这串数字。

## 第 2 步：T1 删除轮（核心观测）

```bash
curl -s http://localhost:8915/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d @/workspace/invasive-cache-edit/deploy/edit_bodies/t1_delete.json \
| python3 -c "（同上的一行解析）"
```

**响应预期（删除发生的证据）**：
```
prompt ≈ 7000+      ← 本轮仍含被删内容（先答后删）
cached ≈ 6000+      ← 删除指令不破坏已有缓存（仍命中 T0 的链）
deleted ≈ 4400      ← 本轮 fresh 删除的 token 数
marks.fresh = ["3"] ← 位置键 3（tool 消息下标）被判 fresh
```

```bash
curl -s http://localhost:8915/v1/cache/inspect （同上解析）
```

**引擎预期（删除的物理证据）**：
```
chain_tokens: 7000+ → ≈2600     ← 链内容缩小 ≈ 删除量
engine_cached_blocks: 4 → 1     ← 该会话占用的完整块变少
block_ids: 4 个块号 → 1 个新块号 ← 新块号 = 手术注入的紧凑链块
engine hash_map: +若干            ← 紧凑块已注册（下轮命中的来源）
free_blocks: 基本不变             ← 旧链块转可逐出条目等 LRU 回收（正常）
```

**这一步就是"是否真的删除了"的判定**：链 token 数下降 ≈ deleted、
占用块数 4→1、块号列表换新。

## 第 3 步：T2 下一轮（删除生效 + 一次性摊销）

```bash
curl -s ... -d @/workspace/invasive-cache-edit/deploy/edit_bodies/t2_next.json （同上解析）
```

**响应预期（删除下一轮生效）**：
```
prompt ≈ 2600        ← 比T1掉了≈4400（被删内容从上下文消失）
deleted = 0          ← carried 轮不重复计费
marks.carried_local = ["3"]
cached 低（0~1536）  ← 紧凑链首次 prefill：一次性摊销重算，不是 bug
```
inspect：`chain_tokens ≈ 2600`、`engine_cached_blocks = 1`（稳态）。

## 第 4 步：T3 重发（命中恢复——"删除后还能命中"的判定）

```bash
curl -s ... -d @/workspace/invasive-cache-edit/deploy/edit_bodies/t3_resend.json （同上解析）
```

**响应预期（命中的物理来源 = 第 2 步注册的紧凑块）**：
```
prompt ≈ 2600        ← 不变（已删内容不复活）
cached ≈ 1536        ← 命中恢复！1536 = 压缩链(2600 tok)的全部完整块
```

## 判定汇总（两个问题各自的答案）

| 问题 | 判定 | 数据 |
|---|---|---|
| **真的删除了吗** | T1 后 inspect：链 token 降 ≈ deleted；块数 4→1；块号换新 | T1 deleted≈4400 ↔ chain 7000→2600 |
| **删除后还能命中吗** | T3 的 cached ≈ 1536（= 紧凑链完整块数），且 prompt 不回涨 | T2 cached 低 → T3 cached 1536 |

## 两个"不变"不是 bug

- `free_blocks` 不涨：旧链块转**可逐出缓存条目**（evictable），等 LRU
  回收——删除的显存收益 = 会话稳态占用变小 + 旧块可回收；
- npu-smi HBM 不动：KV 池启动时按 `--gpu-memory-utilization` **整池
  预分配**，块级占用不反映到 HBM——观测层要选 block pool（本手册的
  inspect），不是 npu-smi。

## 重跑

```bash
curl -s -X POST http://localhost:8915/v1/cache/reset   # 然后从第 1 步重来
```
（reset 只清本实例引擎缓存 + 注册表，不影响其它会话/账本。）
