# 逐行精讲 02：`session_state.py`（339 行）

> 配套概念版：第 2 讲。本文件是纯 Python 逻辑（不碰 vLLM 内部），是理解删除流程的数据基础。

## 0. 本文件全景

```
被调用关系：
  serving.py（大量调用）
    ├ _register_chain(sid, ids, labels) ─→ registry.register_chain()
    ├ _apply_edits ─→ registry.claim_refs() / chains() / persist() /
    │                 shift_pending() / enqueue_pending()
    ├ _flush_pending ─→ pop_pending() / chain_by_ts() / pending()
    ├ 托管物化 ─→ deleted_substitutions()
    ├ 删除回执分支 ─→ is_deleted()
    └ inspect/refs 端点 ─→ all_sessions() / list_refs()

  内部结构：
    SessionRegistry（唯一的类）
      ├ WAL 四件套：_append / _replay / _enforce_cap / _persist
      ├ 会话访问：_touch / register_chain / chains / all_sessions
      ├ 删除占用：resolve_refs（读版）/ claim_refs（写版）
      ├ 替换表：record_substitution / deleted_substitutions
      ├ 辅助：mark_deleted / is_deleted / _expire_deleted /
      │        remove_label / list_refs / update_chain_after_delete
      └ 延迟队列：enqueue_pending / pending / pending_tokens /
                 pop_pending / chain_by_ts / shift_pending

  实例化位置：serving.py 模块级
    _REGISTRY = SessionRegistry()   ← API 进程 import serving 时创建，
                                      构造函数里就触发 WAL 回放
```

**核心数据结构**（先背下来，后面每个方法都在操作它）：

```python
self._sessions = {
  "会话id": {
    "chains": [                              # 该会话的缓存链列表（最多 4 条）
      {"ids": [token...],                    #   一次请求的完整 token 流
       "labels": {"toolu_x": (A, B)},        #   引用ID → token区间
       "ts": 1729...},                       #   注册时刻（链的身份标识）
      ...],
    "deleted": {"toolu_y": 1729...},         # 已删引用 → 删除时刻
    "pending": [                             # 延迟删除队列
      {"ref", "chain_ts", "A", "B", ...}],
    "subst": {"toolu_z": {"mode":...,        # 托管替换表
               "tombstone_text": ...}},
    "ts": 1729...,                           # 会话最后活跃时刻（LRU 用）
  }
}
```

## 1. 模块级代码（28-36 行）

```python
28  import json      # WAL 行的序列化/反序列化
29  import os        # 读环境变量
30  import threading # Lock（保护 WAL 文件写入）
31  import time      # time.time() 打时间戳
33  _MAX_SESSIONS = int(os.environ.get("CACHE_EDIT_MAX_SESSIONS", "32"))
34  _MAX_CHAINS = int(os.environ.get("CACHE_EDIT_MAX_CHAINS", "4"))
35  _REF_TTL = float(os.environ.get("CACHE_EDIT_REF_TTL", "86400.0"))
36  _STATE_DIR = os.environ.get("CACHE_EDIT_STATE_DIR", "/tmp/cache_edit_state")
```

| 变量 | 类型 | 含义 | 谁用它 |
|---|---|---|---|
| `_MAX_SESSIONS` | int | 会话级 LRU 容量（默认 32） | `_enforce_cap` |
| `_MAX_CHAINS` | int | 每会话链数上限（默认 4） | `register_chain` |
| `_REF_TTL` | float | 已删引用保留秒数（默认 86400=24h） | `_expire_deleted` |
| `_STATE_DIR` | str | WAL 目录 | `_append`/`__init__` |

细节：`int(...)` / `float(...)` 直接包住 `os.environ.get`——**环境变量写错值（如 "abc"）会在 import 时就炸**，早炸比运行时炸好。

## 2. `shift_span(a, b, edits)`（39-53 行）——模块级纯函数

> **输入**：`a, b`——某个幸存标签的区间（token 偏移，b 不含）；`edits`——刚执行的编辑列表 `[(A, B, L), ...]`（A/B=被删区间，L=该处插入的 marker token 数，升序）
> **输出**：新坐标 `(a', b')`；或 `None`（该标签作废）
> **用途**：链被编辑压缩后，幸存标签坐标平移
> **调用方**：`shift_pending`（330 行）；serving.py 的 `_shift_span` 是它的同构孪生（对拍单测守护）

```python
48      eds = [(ed[0], ed[1], ed[2] if len(ed) > 2 else 0) for ed in edits]
```
| 变量 | 含义 |
|---|---|
| `eds` | 规整后的编辑列表——把老格式二元组 `(A,B)` 补成三元组 `(A,B,0)`，统一后面处理 |

`ed[2] if len(ed) > 2 else 0`：长度超过 2 就取第三元（marker 数），否则补 0（纯删除）。一行完成向后兼容。

```python
49      for A, B, L in eds:
50          if a < B and b > A:
51              return None
```
**重叠判定**（开区间相交标准公式）。四种情况：

```
原始流:  0  1 [2  3  4] 5  6  7  8  9     删除 (2,5)
标签 (7,9): a=7 ≥ B=5 → 不重叠 → 平移
标签 (3,4): 在删除段内部 → a=3<5 且 b=4>2 → None
标签 (1,3): 跨左边界     → a=1<5 且 b=3>2 → None
标签 (0,2): 贴左边界     → b=2>2 为 False → 不重叠 → 不动
```

```python
52      shift = sum((B - A) - L for A, B, L in eds if B <= a)
53      return (a - shift, b - shift)
```
| 变量 | 含义 |
|---|---|
| `shift` | **净位移** = 完全位于标签左边的编辑们各自贡献 `(删除量 − 插入量)` 的总和 |

- `if B <= a`：只有整段在标签**左边**的编辑才推动标签移动
- **数值走一遍**：删 (2,5)（3 个）+ 插 2 个 marker → 净位移 = 3−2 = 1 → 标签 (7,9) → (6,8)；纯删除时 L=0 → 净位移 = 3 → (4,6)

## 3. `class SessionRegistry` —— `__init__`（56-61 行）

> **输入**：无　**输出**：实例　**用途**：账本本体
> **调用方**：serving.py 模块级 `_REGISTRY = SessionRegistry()`（API 进程启动时创建，全局唯一）

```python
57      self._sessions = {}      # sid -> {chains, deleted, pending, ts}
58      self._lock = threading.Lock()
59      self._wal_path = os.path.join(_STATE_DIR, "wal.jsonl")
60      self._replay()
```

| 变量 | 含义 |
|---|---|
| `self._sessions` | 核心数据结构（见 0 节） |
| `self._lock` | **只保护 WAL 文件写入**——不是保护 _sessions（那是靠事件循环单线程原子的，见 claim_refs） |
| `self._wal_path` | WAL 文件完整路径，如 `/tmp/cache_edit_state/wal.jsonl` |

60 行：**构造即回放**——创建账本的同时把磁盘上历史 WAL 重放进来，进程重启状态就恢复了。

## 4. WAL 四件套

### `_append(event)`（64-71 行）

> **输入**：`event`——可 JSON 序列化的 dict　**输出**：无　**用途**：追加一行事件到 WAL
> **调用方**：`_enforce_cap`、`_persist`（其余全部写操作经 _persist 间接调它）

```python
65          try:
66              os.makedirs(_STATE_DIR, exist_ok=True)
67              with self._lock:
68                  with open(self._wal_path, "a") as f:
69                      f.write(json.dumps(event) + "\n")
70          except Exception as e:
71              print(f"[cache-edit] WAL append failed: {e}", flush=True)
```

- 66 行 `makedirs(..., exist_ok=True)`：目录不存在就建，已存在不报错
- 67-69：**锁内打开追加模式 "a"**——追加写永不改旧行；锁防止两个线程交错写出半行 JSON
- 70-71：**失败降级**——磁盘满/权限问题只打印，不抛。内存数据仍然正确，代价仅是重启丢账本。"持久化是增强不是依赖"

### `_replay()`（73-101 行）

> **输入**：无（读 self._wal_path）　**输出**：无（填充 self._sessions）　**用途**：启动时重建账本
> **调用方**：`__init__`（60 行，仅一次）

```python
74          if not os.path.exists(self._wal_path):
75              return
```
没有 WAL 文件（首次运行）→ 直接空账本。

```python
77          try:
78              with open(self._wal_path) as f:
79                  for line in f:
80                      line = line.strip()
81                      if not line:
82                          continue
83                      try:
84                          ev = json.loads(line)
85                      except Exception:
86                          continue
```

| 变量 | 含义 |
|---|---|
| `line` | WAL 的一行原始文本（strip 去掉行尾换行） |
| `ev` | 解析出的事件 dict |

- 83-86：**坏行免疫**。WAL 尾部写一半崩溃是经典场景——那一行 JSON 解析失败，跳过继续（两层 try：内层管单行，外层 99 行管整个文件）

```python
87                      op = ev.get("op")
88                      sid = ev.get("session")
89                      if op == "snapshot" and sid:
90                          self._sessions[sid] = {
91                              "chains": ev.get("chains", []),
92                              "deleted": ev.get("deleted", {}),
93                              "pending": ev.get("pending", []),
94                              "subst": ev.get("subst", {}),   # 旧格式无此键→空表
95                              "ts": ev.get("ts", time.time()),
96                          }
97                      elif op == "evict" and sid:
98                          self._sessions.pop(sid, None)
```

| 变量 | 含义 |
|---|---|
| `op` | 事件类型："snapshot"（全量覆盖）或 "evict"（淘汰） |
| `sid` | 事件所属会话 id |

- **snapshot = 覆盖写**：后一行快照直接顶掉旧状态——回放完，每个会话留下的是**最后一次快照**
- 94 行注释是**版本兼容**：老版本 WAL 没记 subst，`ev.get("subst", {})` 得空表
- 98 行 `pop(sid, None)`：会话不存在也不报错（可重放的幂等性）

```python
101          self._enforce_cap(persist=False)
```
回放后如果超容量（比如配置调小了），淘汰最老会话——但 **persist=False 不回写 evict 事件**，否则每次重启 WAL 膨胀一行。

### `_enforce_cap(persist=True)`（103-109 行）

> **输入**：`persist`——是否把淘汰写进 WAL　**输出**：无　**用途**：会话级 LRU 淘汰
> **调用方**：`_replay`（101 行）；`_touch`（131 行，新建会话后）

```python
104          while len(self._sessions) > _MAX_SESSIONS:
105              oldest = min(self._sessions, key=lambda s: self._sessions[s]["ts"])
106              self._sessions.pop(oldest, None)
107              if persist:
108                  self._append({"op": "evict", "session": oldest, ...})
```

| 变量 | 含义 |
|---|---|
| `oldest` | **ts 最老**的会话 id |

- `min(字典, key=...)`：对字典迭代得到的是键（sid），key 函数取它对应的 ts——一行找出最久不活跃的会话
- `while` 而不是 `if`：可能一次超好几个

### `_persist(sid)`（111-118 行）/ `persist(sid)`（120-122 行）

> **输入**：`sid`　**输出**：无　**用途**：把该会话当前全量状态写成一行 snapshot
> **调用方**：所有写操作末尾（register_chain / claim_refs / enqueue_pending / pop_pending / record_substitution / mark_deleted / update_chain_after_delete / shift_pending / serving 的 persist）

```python
112          s = self._sessions.get(sid)
113          if s is None:
114              return
115          self._append({"op": "snapshot", "session": sid,
116                        "chains": s["chains"], "deleted": s["deleted"],
117                        "pending": s["pending"], "subst": s.get("subst", {}),
118                        "ts": s["ts"]})
```
| 变量 | 含义 |
|---|---|
| `s` | 该会话的记录 dict（get 不存在返回 None → 113 行直接返回） |

`s.get("subst", {})` 又是兼容（早期会话记录没有 subst 键）。`persist()` 是给 serving 用的**公开别名**（serving 直接改链后会调它落盘）。

## 5. 会话访问方法

### `_touch(sid)`（125-134 行）——所有写操作的第一步

> **输入**：`sid`　**输出**：该会话的记录 dict `s`　**用途**：取会话，不存在就建；存在就刷新活跃时间
> **调用方**：register_chain / mark_deleted / record_substitution / enqueue_pending

```python
126          s = self._sessions.get(sid)
127          if s is None:
128              s = {"chains": [], "deleted": {}, "pending": [],
129                   "subst": {}, "ts": time.time()}
130              self._sessions[sid] = s
131              self._enforce_cap()
132          else:
133              s["ts"] = time.time()
134          return s
```
- 128-130：**惰性创建**——不需要"开会话"接口，第一次用到自动存在
- 131：新建可能挤爆容量 → 立刻淘汰检查
- 132-133：**LRU 心跳**——"被用到"本身就是活跃信号，刷新 ts（`_enforce_cap` 淘汰依据就是它）

### `register_chain(sid, ids, labels)`（136-143 行）

> **输入**：`sid`；`ids`——本轮请求的 token id 列表；`labels`——{ref: (A,B)} 字典
> **输出**：会话记录 `s`　**用途**：每个带标记的 chat 请求生成完成后登记链
> **调用方**：serving._register_chain（非流式 712 行；流式的 finally 816 行）

```python
137          s = self._touch(sid)
138          s["chains"].append({"ids": list(ids), "labels": dict(labels),
139                              "ts": time.time()})
140          while len(s["chains"]) > _MAX_CHAINS:
141              s["chains"].pop(0)
142          self._persist(sid)
143          return s
```
- 138 行 `list(ids)` / `dict(labels)`：**防御性拷贝**——调用方之后改原对象不影响账本
- 140-141：**链级 LRU**——`pop(0)` 挤掉最老的链
- 142：每次注册都落盘（WAL 里同会话会有很多行 snapshot，最后一行是权威）

### `chains(sid)`（145-147 行）

> **输入**：`sid`　**输出**：链列表（会话不存在 → 空列表）　**调用方**：serving._apply_edits / inspect 端点

```python
146          s = self._sessions.get(sid)
147          return s["chains"] if s else []
```
`s if s else []`：会话不存在给空列表而不是 None——调用方可以无脑迭代。

### `resolve_refs(sid, refs)`（149-164 行）——claim 的只读预演

> **输入**：`sid`；`refs`——引用 ID 列表　**输出**：`{ref: (链下标ci, A, B)}`；或抛 KeyError（不存在）/ ValueError（跨链）
> **用途**：纯读查询坐标（不消费标签）
> **调用方**：serving 里基本被 claim_refs 取代，保留作查询口

```python
154              for ci in range(len(chains) - 1, -1, -1):     # 倒序：最新优先
155                  span = chains[ci]["labels"].get(r)
156                  if span:
157                      found = (ci, span[0], span[1])
158                      break
```
| 变量 | 含义 |
|---|---|
| `ci` | 链下标（chain index）——0 是最老的，len-1 最新 |
| `span` | 该链上这个 ref 的 (A, B) |

`range(n-1, -1, -1)`：从最新往最老数。同名标签多链出现时**坐标取最新的**。

```python
162          if len({v[0] for v in out.values()}) > 1:
163              raise ValueError("edits span multiple chains; ambiguous")
```
`{v[0] for v in out.values()}`：所有引用所在链下标的**集合**——集合大小 >1 说明这批删除跨了多条链。一次手术只能作用于一条链（一个 token 流），拒绝。

## 6. `claim_refs(sid, refs)`（166-207 行）——全文件最重要

> **输入**：`sid`；`refs`——本批要删的引用列表
> **输出**：`{ref: (最新链ci, A, B)}`；失败抛 KeyError（某 ref 不存在，**先回滚**）/ ValueError（跨链，**先回滚**）
> **用途**：原子地"解析坐标 + 消费标签 + 记入已删"——并发重复删除互斥的关键
> **调用方**：serving._apply_edits（271 行）

```python
178          s = self._sessions.get(sid)
179          if s is None:
180              raise KeyError(refs[0])
181          out = {}       # ref -> (最新链 idx, A, B)
182          removed = []   # [(ref, ci, span)] 全部被移除的标签（含旧链陈旧副本）
```
| 变量 | 类型 | 含义 |
|---|---|---|
| `s` | dict | 会话记录 |
| `out` | dict | **成功占用的结果**（回滚时要清它的 deleted 记录） |
| `removed` | list | **回滚材料**——每个被摘掉的标签及原位置 |

```python
184          def _rollback():
185              for r2, ci2, span2 in removed:
186                  s["chains"][ci2]["labels"][r2] = span2
187              for r2 in out:
188                  s["deleted"].pop(r2, None)
```
**闭包**：`_rollback` 是定义在函数内部的函数，捕获外层的 `removed`/`out`/`s`。`r2/ci2/span2` 加 2 后缀是避免与外层循环变量名冲突。逻辑：把摘掉的标签**放回原位**、把已记的删除**撤销**。

```python
190          for r in refs:
191              found = None
192              for ci in range(len(s["chains"]) - 1, -1, -1):
193                  span = s["chains"][ci]["labels"].pop(r, None)
194                  if span is not None:
195                      removed.append((r, ci, span))
196                      if found is None:      # 最新的出现提供坐标
197                          found = (ci, span[0], span[1])
198              if found is None:
199                  _rollback()
200                  raise KeyError(r)
201              s["deleted"][r] = time.time()
202              out[r] = found
```
- 193 行 **`.pop(r, None)`（对比 resolve 的 `.get`）**：这是 claim 与 resolve 的本质区别——**取走并删除**。倒序遍历全部链：每条链上有这个标签都摘掉（**陈旧副本清理**：每轮打标会在最新链重复注册，旧链同名标签坐标已过期，留着必错）
- 196 行 `if found is None`：倒序第一次遇到 = 最新链 → 坐标取它；但旧链副本也进 `removed`（要清掉）
- 198-200：**批内原子**——第 N 个 ref 找不到时回滚前面全部动作再抛
- 201：记入已删集合（**生命周期前移**：手术还没做，ref 已经算删了——之后手术失败也不会有中间态）

```python
203          if len({v[0] for v in out.values()}) > 1:
204              _rollback()
205              raise ValueError("edits span multiple chains; ambiguous")
206          self._persist(sid)
207          return out
```
同 resolve 的跨链检查，但**带回滚**。206：成功路径落盘。

**为什么不需要锁**：这个函数从头到尾没有 `await`——FastAPI 事件循环单线程，执行期间不可能有别的协程插入。并发删同一 ref 的后到者必然发现标签已被 pop → KeyError → 409。

## 7. 其余读写方法速查（每行都有注释级说明）

| 方法 | 行 | 输入→输出 | 干什么 | 调用方 |
|---|---|---|---|---|
| `update_chain_after_delete` | 209-217 | sid, ci, compact_ids, labels_after → 无 | 手术后同步链（ids/labels/ts 全换）——**注意它改 ts**；serving 内联路径不走它（原地改链保 ts，见 shift_pending） | 旧路径/测试 |
| `mark_deleted` | 219-223 | sid, ref → 无 | 只记 deleted（顺手触发过期清理） | 辅助路径 |
| `is_deleted` | 225-227 | sid, ref → bool | 409 消息分支判定："already deleted?" 提示语 | serving 404/409 分支 |
| `record_substitution` | 230-242 | sid, ref, mode, tombstone_text → 无 | 写 subst 表；`setdefault("subst", {})[ref] = {...}`——键不存在先建空表再写 | serving._record_subst |
| `deleted_substitutions` | 244-250 | sid → dict | 读 subst 表（会话不存在给 `{}`）——托管物化的替换依据 | serving 1c 物化 |
| `_expire_deleted` | 252-259 | sid → 无 | 惰性清理：遍历 deleted，超 `_REF_TTL` 的删掉。`for ref in list(s["deleted"])`——**迭代副本**（边遍历边改原 dict 会 RuntimeError） | mark_deleted |
| `remove_label` | 261-266 | sid, ref → 无 | 从所有链摘一个标签（不动 deleted） | 旧路径 |
| `list_refs` | 268-275 | sid → {registered, deleted} | 引用全集；`registered.update(ch["labels"])` 把多条链的标签并起来（新链覆盖同名的） | inspect/refs 端点 |
| `all_sessions` | 277-278 | 无 → dict 浅拷贝 | 全部会话快照 | inspect 端点 |

## 8. 延迟删除队列五件套

### `enqueue_pending(sid, items)`（281-286 行）

> **输入**：`items`——`[{"ref","chain_ts","A","B",可选"marker"/"marker_tokens"}]`
> **输出**：入队后的整个队列（列表拷贝）　**调用方**：serving._apply_edits 的 defer 分支（295 行）

```python
283          s = self._touch(sid)
284          s["pending"].extend(items)
285          self._persist(sid)
286          return list(s["pending"])
```
`extend`：一批全追加。**关键设计**：入队项带 `chain_ts`（链的身份标识）——坐标锁定在"入队时那条链"上。

### `pending(sid)` / `pending_tokens(sid)`（288-294 行）

```python
289          return list(s["pending"]) if s else []
293          return sum(p["B"] - p["A"] for p in s["pending"]) if s else 0
```
- `pending`：队列拷贝（`list(...)` 防调用方改到账本内部）
- `pending_tokens`：生成器求和，每项的区间长度 B−A——**阈值判定**用（serving 312 行 `>= _LAZY_THRESHOLD`）

### `pop_pending(sid)`（296-304 行）

> **输出**：取出的全部项（队列清空）　**调用方**：serving._flush_pending（441 行）

```python
301          out = s["pending"]
302          s["pending"] = []
303          self._persist(sid)
304          return out
```
301-302：**先接管引用再换空表**——out 拿到的是原列表对象，_sessions 里换成新空表，两边互不影响。

### `chain_by_ts(sid, ts)`（306-313 行）

> **输入**：`ts`——链的时间戳　**输出**：那条链的 dict 或 None
> **用途**：pending 项凭 chain_ts 找回自己的链　**调用方**：serving._flush_pending（447 行）

```python
310          for ch in s["chains"]:
311              if ch.get("ts") == ts:
312                  return ch
```
线性扫。**为什么用 ts 找而不是下标**：链列表会被 LRU 挤动（pop(0)），下标会漂移；ts 是链的不变身份。

### `shift_pending(sid, chain_ts, edits)`（315-339 行）

> **输入**：`chain_ts`——刚被立即编辑的那条链；`edits`——刚执行的编辑列表
> **输出**：`(保留数, 移除数)`　**用途**：链压缩后平移同链 pending 的坐标
> **调用方**：serving 三条手术成功路径之后（354/408 行等）

```python
325          kept, removed = [], 0
326          for p in s["pending"]:
327              if p.get("chain_ts") != chain_ts:   # 别的链的不动
328                  kept.append(p)
329                  continue
330              ns = shift_span(p["A"], p["B"], edits)   # 复用第 2 节的几何
331              if ns is None:
332                  removed += 1                    # 落入被删段 → 目标已没了
333              else:
334                  p["A"], p["B"] = ns
335                  kept.append(p)
336          s["pending"] = kept
```
| 变量 | 含义 |
|---|---|
| `kept` | 幸存/无关的 pending 项 |
| `removed` | 被清除的计数（只计数，项直接丢） |
| `p` | 单个 pending 项 dict |
| `ns` | shift_span 算出的新坐标（None=作废） |

- 327 行：`p.get("chain_ts")`——**只有同链的才平移**
- 334 行：**原地改 p 的 A/B**——p 是 dict 引用，改了就生效（kept 里存的是同一对象）
- **隐形契约**：serving 内联手术路径原地改 `ch["ids"]` 但**从不改 `ch["ts"]`**——ts 稳定，pending 才能靠 327 行找回链。若走 `update_chain_after_delete`（会改 ts），pending 就成孤儿（flush 时报 "chain evicted"）
