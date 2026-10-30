# 第 2 讲：session_state.py —— 会话账本（链注册表 + WAL 持久化）

> 对应文件：`cache_edit_plugin/session_state.py`（339 行）
> 前置知识：第 1 讲（"链"的概念）
> 本讲地位：**数据模型是理解一切的钥匙**。删除指令只是一个字符串 ID，服务端靠这本账本把 ID 翻译成 token 流上的坐标。

---

## 2.1 这个文件解决什么问题（动机）

### 无状态协议 vs 有状态删除

第 1 讲说过，serving 的设计是"无状态：客户端每次发全量 messages"。请求里发来的删除指令长这样：

```json
{"cache_edits": [{"type": "delete", "cache_reference": "toolu_xxx"}]}
```

`toolu_xxx` 只是个字符串 ID。服务端要做手术，必须回答：**"toolu_xxx 在上一轮 token 流的哪个位置（第几个 token 到第几个 token）？"**

答案必须在服务端记住：上一轮请求的完整 token 流（`ids`）+ 每个标签的坐标（`labels`）。这就是**链（chain）**。

### 账本要管的四件事

1. **链**：每轮打标请求注册一条（token 流 + 标签坐标），删除手术的靶子
2. **已删记录**：删过的 ref 不能再删（409），要记下来
3. **懒删除队列**（pending）：攒着还没执行的删除
4. **托管替换表**（subst）：已删 ref 在"托管模式"下如何被替换（第 3 讲联动）

外加一条工程要求：**API 进程重启后账本不能丢**——否则所有 ref 坐标失效、已删判定失效。所以要 WAL 持久化。

---

## 2.2 数据模型总览（文档字符串 5-17 行）

整个文件的核心就是这一个嵌套字典：

```python
{
  session_id: {
    "chains": [                                  # 该会话的链列表（最多 4 条，LRU）
      {
        "ids": [151644, 872, ...],               # 完整 token id 流
        "labels": {"toolu_x": (A, B), ...},      # ref → span 坐标（token 偏移）
        "ts": 1729500000.123                     # 注册时刻
      },
      ...
    ],
    "deleted": {"toolu_y": 1729500100.0},        # 已删 ref → 删除时刻（只管 409 判定）
    "pending": [                                 # 懒删除队列
      {"ref": "toolu_z", "chain_ts": ..., "A": 30, "B": 40},
      ...
    ],
    "subst": {                                   # 托管替换表（server-managed-context）
      "toolu_z": {"mode": "tombstone", "tombstone_text": "[tool_result toolu_z 已删除...]\n"}
    },
    "ts": 1729500000.0                           # 会话最后活跃时刻（会话级 LRU 用）
  }
}
```

**为什么链最多留 4 条**（`CACHE_EDIT_MAX_CHAINS`）？每轮打标请求 append 一条新链；还在使用的 ref 每轮都会重新打标（在新链上重新出现）。留多条是为了容忍客户端某几轮没打标——旧 ref 在旧链上仍能找到。4 条 + 每链存全量 ids，内存可控（注释：单链 32K token ≈ 218KB，32 会话峰值 ~7MB）。

**deleted 与 subst 的生命周期不同**（docstring 14-17 行，容易忽略的细节）：

| | 生命周期 | 原因 |
|---|---|---|
| `deleted` | 24h TTL（`CACHE_EDIT_REF_TTL`） | 只用于 409 判定，过期后重复删除报"not tracked"（404），无害 |
| `subst` | **随会话存活**，不随 TTL 过期 | 若 TTL 过期替换突然停止，托管客户端会看到"被删内容复活"（物化不再替换）——**语义撕裂**，不可接受 |

---

## 2.3 配置常量（33-36 行）

```python
_MAX_SESSIONS = int(os.environ.get("CACHE_EDIT_MAX_SESSIONS", "32"))    # 会话级 LRU 容量
_MAX_CHAINS   = int(os.environ.get("CACHE_EDIT_MAX_CHAINS", "4"))      # 每会话链数上限
_REF_TTL      = float(os.environ.get("CACHE_EDIT_REF_TTL", "86400.0")) # 24 小时
_STATE_DIR    = os.environ.get("CACHE_EDIT_STATE_DIR", "/tmp/cache_edit_state")
```

两级 LRU：**会话级**（最多 32 个会话，淘汰最久不活跃的）→ **链级**（每会话最多 4 条链，淘汰最老的）。内存上界的保证。

---

## 2.4 shift_span —— 坐标平移的几何学（39-53 行）

**这是全文件最核心的纯函数**，serving.py 里有一个必须逐位同构的孪生实现（`_shift_span`，双实现红线，单测对拍守护）。

```python
def shift_span(a, b, edits):
    """删除/替换 edits 后 span (a,b) 的新坐标（替换感知）。"""
    eds = [(ed[0], ed[1], ed[2] if len(ed) > 2 else 0) for ed in edits]
    for A, B, L in eds:
        if a < B and b > A:
            return None
    shift = sum((B - A) - L for A, B, L in eds if B <= a)
    return (a - shift, b - shift)
```

### 问题场景

链上除了被删段，还有**幸存标签**（其他 tool_result 的 span）。手术删掉一段后，链变了（`ids` 换成压缩流），幸存标签的坐标必须跟着平移，否则下一轮删除会找错位置。

### 三种情形（画图）

原始流 10 个 token，删除区间 `(A,B) = (2,5)`，纯删除（L=0）：

```
位置:  0  1 [2  3  4] 5  6  7  8  9
              └─删除─┘
```

| 标签 span | 判定 | 结果 | 解释 |
|---|---|---|---|
| `(7,9)` | a=7 ≥ B=5，在删除段右侧 | → `(4,6)` | 左移净平移 3 |
| `(3,4)` | 完全落在删除段内 | → `None`（作废） | 内容已删，标签无意义 |
| `(1,3)` | 跨删除边界 | → `None`（作废） | 部分内容被删，span 不再完整 |
| `(0,2)` | b=2 不满足 `b > A`（2 > 2 为 False） | → `(0,2)` 不动 | 恰好在删除段左侧，贴边不算重叠 |

重叠判定 `a < B and b > A` 是区间相交的标准开区间公式。

### 净平移：删除与插入的抵消

墓碑模式下删除 `(A,B)` 的同时会在原位**插入** L 个 marker token（墓碑文本）。幸存内容的实际左移量是：

```
净平移 = (B - A) - L     # 删了多少，减去插了多少
```

例：删 (2,5) 删掉 3 个 token，插入 2 个墓碑 token → 净平移 = 1 → 幸存标签 (7,9) → (6,8)。

### 兼容旧格式

`ed[2] if len(ed) > 2 else 0`：老版本的 edits 是二元组 `(A,B)`，视为 L=0（纯删除）。一行代码完成向后兼容。

---

## 2.5 WAL 持久化机制（63-122 行）

### WAL 是什么

Write-Ahead Log（预写日志）：**每次数据变更，先把变更写到磁盘文件，再改内存**。这里用的是最简单的形式——JSONL 追加文件，一行一个 JSON 事件：

```json
{"op": "snapshot", "session": "s1", "chains": [...全量...], "deleted": {...}, "pending": [...], "subst": {...}, "ts": ...}
{"op": "evict", "session": "s2", "ts": ...}
```

只有两种事件：`snapshot`（某会话的全量快照，**覆盖**旧状态）和 `evict`（某会话被淘汰）。

### _append（64-71 行）：降级哲学

```python
def _append(self, event):
    try:
        os.makedirs(_STATE_DIR, exist_ok=True)
        with self._lock:
            with open(self._wal_path, "a") as f:
                f.write(json.dumps(event) + "\n")
    except Exception as e:  # 持久化失败降级为纯内存，不阻断请求
        print(f"[cache-edit] WAL append failed: {e}", flush=True)
```

- `"a"` 模式 = 追加写，永不改旧行
- `_lock` 只保护**文件写入**（防止两个线程交叉写半个 JSON）
- **失败只打印不抛异常**：磁盘满了服务照样跑（内存数据仍正确，代价只是重启丢账本）。这是全项目反复出现的哲学——**持久化是增强，不是依赖**

### _replay（73-101 行）：启动重建

```python
def _replay(self):
    if not os.path.exists(self._wal_path):
        return
    with open(self._wal_path) as f:
        for line in f:
            ...
            ev = json.loads(line)          # 坏行跳过（try/except continue）
            if op == "snapshot": self._sessions[sid] = {...ev 里的字段...}
            elif op == "evict":  self._sessions.pop(sid, None)
    self._enforce_cap(persist=False)       # 超容量淘汰，但不回写 WAL
```

三个细节：

1. **坏行免疫**：WAL 被截断/损坏的行直接跳过（WAL 尾部写一半崩溃是经典场景）
2. **旧格式兼容**：`ev.get("subst", {})`——旧版本快照没有 subst 键，重放为空表。升级不换文件
3. `_enforce_cap(persist=False)`：回放完如果超容量，淘汰最老会话但**不往 WAL 追加 evict 事件**——否则每次重启 WAL 又长一截，越滚越大

### _enforce_cap（103-109 行）：会话级 LRU

```python
while len(self._sessions) > _MAX_SESSIONS:
    oldest = min(self._sessions, key=lambda s: self._sessions[s]["ts"])
    self._sessions.pop(oldest, None)
    if persist:
        self._append({"op": "evict", "session": oldest, ...})
```

`min(..., key=ts)` 找最久不活跃的会话淘汰。淘汰 = 该会话的链/pending/subst 全部消失——后续对它的删除会报 "not tracked"（404），托管替换也会停止，**安全降级**。

### _persist（111-118 行）：全量快照

把该会话的 chains+deleted+pending+subst+ts 打成一行写进 WAL。**每次会话变更都调**（注册链/删除/入队/flush），所以 WAL 里同一会话会有很多行快照，最后一行是权威状态。回放时后面的覆盖前面的，天然正确。

为什么用全量快照而不是增量事件？实现极简（不用设计 diff 格式和合并逻辑），代价是 WAL 大一点（峰值 ~7MB，可接受）。

---

## 2.6 基础访问方法（124-147 行）

### _touch（125-134 行）：LRU 心跳

```python
def _touch(self, sid):
    s = self._sessions.get(sid)
    if s is None:
        s = {"chains": [], "deleted": {}, "pending": [], "subst": {}, "ts": time.time()}
        self._sessions[sid] = s
        self._enforce_cap()          # 新建也可能触发淘汰
    else:
        s["ts"] = time.time()        # 活跃 = 刷新 LRU 时钟
    return s
```

所有写操作的入口：会话不存在就**惰性创建**（不需要显式"开session"），存在就刷新时间戳。"被用到"本身就是活跃信号。

### register_chain（136-143 行）：每轮打标请求调一次

```python
def register_chain(self, sid, ids, labels):
    s = self._touch(sid)
    s["chains"].append({"ids": list(ids), "labels": dict(labels), "ts": time.time()})
    while len(s["chains"]) > _MAX_CHAINS:
        s["chains"].pop(0)           # 链级 LRU：淘汰最老的链
    self._persist(sid)
    return s
```

由 serving.py 在每次 chat 请求生成完成后调用（`_register_chain`）：注册"这条链 = 本轮的 token 流 + 本轮定位出的所有标签 span"。`list(ids)` / `dict(labels)` 做防御性拷贝——调用方后续改了原对象不影响账本。

---

## 2.7 claim_refs —— 原子占用，全文件最重要的函数（166-207 行）

### 先看读版本 resolve_refs（149-164 行）

```python
def resolve_refs(self, sid, refs):
    chains = self.chains(sid)
    out = {}
    for r in refs:
        found = None
        for ci in range(len(chains) - 1, -1, -1):        # 从最新链往旧链找
            span = chains[ci]["labels"].get(r)
            if span:
                found = (ci, span[0], span[1])
                break
        if not found:
            raise KeyError(r)
        out[r] = found
    if len({v[0] for v in out.values()}) > 1:
        raise ValueError("edits span multiple chains; ambiguous")
    return out
```

两个规则：
1. **最新优先**：`range(len-1, -1, -1)` 倒序遍历，同名标签在多条链上出现时取最新链的坐标
2. **跨链拒绝**：`{v[0] for v in out.values()}` 是这批 ref 所在链 idx 的集合，超过 1 说明要同时动两条链——一次手术只能作用于一条链（一个 token 流），拒绝

### claim_refs 完整逐段

```python
def claim_refs(self, sid, refs):
    s = self._sessions.get(sid)
    if s is None:
        raise KeyError(refs[0])
    out = {}       # ref -> (最新链 idx, A, B)
    removed = []   # [(ref, ci, span)] 全部被移除的标签（含旧链陈旧副本）

    def _rollback():
        for r2, ci2, span2 in removed:
            s["chains"][ci2]["labels"][r2] = span2
        for r2 in out:
            s["deleted"].pop(r2, None)
```

先准备回滚材料：`removed` 记录每一个被 pop 的标签及其原始位置，`out` 里的是已记入 deleted 的。

```python
    for r in refs:
        found = None
        for ci in range(len(s["chains"]) - 1, -1, -1):
            span = s["chains"][ci]["labels"].pop(r, None)   # 注意：pop，消费！
            if span is not None:
                removed.append((r, ci, span))
                if found is None:      # 最新的出现提供坐标
                    found = (ci, span[0], span[1])
        if found is None:
            _rollback()
            raise KeyError(r)
        s["deleted"][r] = time.time()
        out[r] = found
```

逐行解读：

- **`.pop(r, None)` 而不是 `.get(r)`**：这是 claim 和 resolve 的本质区别——**消费**。标签从所有链上摘掉
- **为什么从所有链摘**（陈旧副本问题，docstring 168-171 行）：每轮打标 chat 会在最新链重复注册仍在使用的 ref，旧链上的同名标签就成了坐标过期的"陈旧副本"。不清理的话，下次 claim 可能取到旧坐标 → 删错位置
- **`if found is None` 只记第一次遇到的**：倒序遍历，第一次遇到的就是最新链上的 → 坐标取最新，但旧链副本也一并进 `removed`（清理）
- **`s["deleted"][r] = now`**：记入已删集合（生命周期消费**前移到手术前**——与懒删除路径同语义）
- **批内原子**：第 3 个 ref 找不到时，`_rollback()` 恢复前面已 pop 的标签和已记的 deleted，再抛 KeyError。调用方收到的要么是"全部占用成功"，要么是"什么都没发生"

```python
    if len({v[0] for v in out.values()}) > 1:
        _rollback()
        raise ValueError("edits span multiple chains; ambiguous")
    self._persist(sid)
    return out
```

跨链检查同样带回滚。

### 原子性从哪来（docstring 172-177 行，设计的灵魂）

> 同步无 await：事件循环内天然原子，并发重复删除的后来者在此处即失败（409 already deleted），不会双双进入手术。

FastAPI 的 async 事件循环是**单线程**的。这个函数从头到尾没有 `await`，意味着它执行期间不可能有别的协程插进来。所以**两个并发的"删除同一个 ref"请求，先后到达这个函数，后到的一定发现标签已被 pop** → KeyError → 409。**不需要任何锁**。

（对比：`_apply_edits` 里 claim 之后有大量 await——ZMQ RPC 等——所以"占用"必须设计成在 await 之前的一个同步小函数完成。）

### 为什么叫"生命周期前移"

标签在 **claim 时**（手术前）就消费掉了。如果之后的手术 RPC 失败（链块被 LRU 逐出），ref 已经在 deleted 里——客户端收到 409 错误，重试会得到 "already deleted"，**不会出现"账本说还在、引擎说没了"的半删状态**。

---

## 2.8 其余读写方法速览

| 方法 | 行 | 一句话 |
|---|---|---|
| `update_chain_after_delete` | 209-217 | 手术后同步链（ids←compact，labels←平移后）；serving 内联路径直接原地改链，不走这个 |
| `mark_deleted` | 219-223 | 只记 deleted 不动标签（辅助路径） |
| `is_deleted` | 225-227 | 409 消息分支判定："already deleted?" 提示语用 |
| `record_substitution` | 230-242 | 删除消费成功后记录托管替换依据（mode + tombstone_text），defer 路径也记录（指令即删除） |
| `deleted_substitutions` | 244-250 | 物化时取替换表；会话 LRU 淘汰后返回空表（替换停止） |
| `_expire_deleted` | 252-259 | 惰性清理过期的 deleted 项（mark_deleted 时顺手触发） |
| `remove_label` | 261-266 | 从所有链删一个标签 |
| `list_refs` | 268-275 | registered + deleted 全集（`/v1/cache/inspect` 端点用） |
| `all_sessions` | 277-278 | 账本快照（inspect 用） |

---

## 2.9 懒删除队列（281-339 行）

### 设计动机

Agent 一轮可能删 10 个小段。如果每段立即做一次手术（ZMQ RPC + 4 rank 张量操作），开销大且无谓——10 段完全可以**合并成一次多段手术**。所以有 pending 队列：delete 指令先入队（回执 `deferred`），攒到阈值（`CACHE_EDIT_LAZY_DELETE` token 数）或收到显式 `{"type":"flush"}` 指令时才合并执行。

### enqueue_pending（281-286 行）

```python
def enqueue_pending(self, sid, items):
    s = self._touch(sid)
    s["pending"].extend(items)     # [{"ref", "chain_ts", "A", "B", 可选"marker"/"marker_tokens"}]
    self._persist(sid)
    return list(s["pending"])
```

**关键设计：坐标锁定入队时的链快照**。`chain_ts` 把 pending 项绑定到具体那条链——这是为下文的平移机制埋的锚。

### 队列的坐标失效问题与 shift_pending（315-339 行）

场景：pending 里攒着 toolu_b@(30,40)，此时客户端又发了一个**立即删除** toolu_a，落在**同一条链**上。手术把链压缩了——pending 里的 (30,40) 现在指向错误位置！

```python
def shift_pending(self, sid, chain_ts, edits):
    s = self._sessions.get(sid)
    if not s:
        return 0, 0
    kept, removed = [], 0
    for p in s["pending"]:
        if p.get("chain_ts") != chain_ts:   # 别的链上的 pending 不受影响
            kept.append(p)
            continue
        ns = shift_span(p["A"], p["B"], edits)   # 复用 2.4 节的几何函数
        if ns is None:
            removed += 1                    # 落入被删段 → 目标内容已随手术删除
        else:
            p["A"], p["B"] = ns
            kept.append(p)
    s["pending"] = kept
    if kept or removed:
        self._persist(sid)
    return len(kept), removed
```

serving.py 每次立即手术成功后都调这个函数平移队列。**注意 serving 的内联路径是原地改链（`ch["ids"] = compact`）且不改 `ch["ts"]`**——链的身份标识 ts 保持稳定，pending 才能通过 `chain_ts` 找回自己的链。这是两个文件之间一个隐形的契约。

### pop_pending 与 chain_by_ts（flush 用）

```python
def pop_pending(self, sid):
    out = s["pending"]
    s["pending"] = []          # 取出即清空（失败组由调用方决定丢弃）
    ...
```

flush 时 `pop_pending` 取出全部，按 `chain_ts` 分组（`chain_by_ts` 找回链），每组一次 `delete_spans` 合并手术——第 6 讲 `_flush_pending` 会看到完整流程。

---

## 2.10 一个完整时间线（把本讲全部串起来）

```
Round 1  chat(messages + labels: toolu_a, toolu_b)
  └─ serving 定位 span → register_chain("s1", ids, {"toolu_a":(10,20), "toolu_b":(50,60)})
     账本: chains=[链1], WAL 追加一行 snapshot

Round 2  chat(messages + cache_edits: delete toolu_a)   ← 立即删除
  ├─ claim_refs("s1", ["toolu_a"])
  │    → {toolu_a: (链1,10,20)}；链1.labels 只剩 toolu_b；deleted={toolu_a: now}
  ├─ [await] ZMQ 手术 RPC（删除 10 个 token）
  └─ serving 原地改链: 链1.ids = compact；toolu_b (50,60)→(40,50)（shift_span 平移）
     （没有 pending，shift_pending 空转）

Round 3  chat(... delete toolu_a)                        ← 重复删除
  └─ claim_refs KeyError → is_deleted=True → 409 "already deleted?"

Round 3' chat(... delete toolu_b, defer=true)            ← 懒删除
  ├─ claim_refs 正常（toolu_b 坐标 (40,50)）
  └─ enqueue_pending: [{ref:"toolu_b", chain_ts:链1.ts, A:40, B:50}]
     回执 deferred: [{toolu_b, tokens:10}]

Round 4  chat(... cache_edits: [{"type":"flush"}])       ← 结算
  └─ pop_pending → chain_by_ts 找到链1 → delete_spans([(40,50)]) 一次合并手术
```

---

## 2.11 本讲的设计模式总结

| 模式 | 体现 | 一句话 |
|---|---|---|
| 两级 LRU | 会话 32 / 链 4 | 内存上界，淘汰即安全降级（not tracked） |
| WAL 追加 + 全量快照 | _append/_persist | 实现极简，坏行免疫，旧格式兼容 |
| 持久化降级 | _append 的 try/except | 磁盘失败不阻断请求，内存仍正确 |
| 单线程原子 | claim_refs 无 await | 事件循环内同步代码天然互斥，免锁 |
| 批内原子 + 回滚 | claim_refs 的 _rollback | 要么全占用，要么全没发生 |
| 生命周期前移 | claim 在手术前消费标签 | 消灭"半删状态" |
| 坐标锁定 + 平移 | pending 的 chain_ts + shift_pending | 懒删除与立即删除共存于一条链 |
| 双实现红线 | shift_span ↔ serving._shift_span | 同构对拍单测守护，防漂移 |

---

## 下一讲预告

第 3 讲：`materialize.py`——"托管上下文"模式：客户端零契约（不发 cache_labels、不修剪历史），服务端如何把结构化消息（tool_result 块）序列化成文本、自动生成标签、并对已删段做块级替换。其中的 occurrence v2（出现计数消歧）和"空壳消息"是两个精妙的细节。
