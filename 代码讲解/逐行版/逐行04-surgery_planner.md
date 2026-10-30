# 逐行精讲 04：`surgery_planner.py`（342 行）

> 配套概念版：第 4 讲。本文件在 **EngineCore 子进程**跑（不在 API 进程！），是删除手术的大脑——不动张量，只产出"怎么动"的施工图。

## 0. 本文件全景

```
被调用关系（全部经 serving.py 的 ZMQ 命令通道触发）：
  serving._start_core_listener 里的 handle(msg)
    ├ op="delete_span"   → _delete_span_impl → planner().delete_span(...)
    ├ op="delete_spans"  → _delete_spans_impl → planner().delete_spans(...)
    ├ op="inspect"       → planner().block_ids_of(...)
    ├ op="uncache"       → planner().uncache(...)
    └ op="probe"         → planner() 构造时抓引擎内部对象

  planner() 是懒单例（双重检查锁），第一次手术命令时才构造。

  _do_surgery 的下游：
    self.mex.collective_rpc("cache_edit_surgery", ...) ─→ worker_ops 执行张量手术
```

**先记三个贯穿全文的名字**：
- `orig_ids`：原始 token 流（手术靶子，已完整入前缀缓存）
- `C`：压缩流（删除/替换后的新序列）
- `span (A, B)`：被删区间（原流坐标，A 含 B 不含）

## 1. `_compact_map(orig_len, edits)`（20-46 行）——坐标映射，全文件数学核心

> **输入**：`orig_len`——原流长度；`edits`——`[(A, B, marker_ids), ...]`（区间 + 该处插入的墓碑 token 序列）
> **输出**：`(src_of, delta_of)` 两个**等长列表**，下标 p = 压缩流 C' 的第 p 个位置
> **用途**：为压缩流每个位置算出"源在哪 + 要转多少度"
> **调用方**：`_do_surgery` 129 行

```python
29      edits = sorted((a, b, tuple(m or ())) for a, b, m in edits)
```
| 变量 | 含义 |
|---|---|
| `edits`（重赋值） | 排序+规整后的编辑：marker 统一成元组（None → 空元组），按 A 升序 |

`tuple(m or ())`：`m or ()`——m 为 None/空列表时取空元组（ falsy 短路），否则转元组。

```python
30      src_of, delta_of = [], []
31      i, cumdel, cumins = 0, 0, 0
```
| 变量 | 含义 | 初始 |
|---|---|---|
| `src_of` | 压缩流每个位置的**源位置**（marker 位 = None） | [] |
| `delta_of` | 每个位置的**净位移**（该行 K 要转的角度） | [] |
| `i` | 原流游标（当前扫到哪） | 0 |
| `cumdel` | 累计删除 token 数 | 0 |
| `cumins` | 累计插入 marker 数 | 0 |

```python
32      for A, B, marker in edits:
33          while i < A:                      # 保留区 [i, A)
34              src_of.append(i)
35              delta_of.append(cumdel - cumins)
36              i += 1
37          cumdel += B - i                   # [A, B) 全部删除
38          i = B
39          src_of.extend([None] * len(marker))   # marker 行
40          delta_of.extend([0] * len(marker))
41          cumins += len(marker)
42      while i < orig_len:                   # 尾部保留区
43          src_of.append(i)
44          delta_of.append(cumdel - cumins)
45          i += 1
46      return src_of, delta_of
```
三段式游走，**每个编辑点分三步**：

1. **保留区**（33-36）：游标 i 走到 A 之前，每个位置原样保留，delta = 当前累计的 `cumdel - cumins`（编辑点还没到，之前的编辑已经影响这些行？**不**——保留区在编辑点左侧，前面的编辑已发生，cumdel/cumins 已累计——所以多段编辑时中间保留区的 delta 是"到它为止"的累计值）
2. **删除+插入**（37-41）：`cumdel += B - i`（此时 i==A，删了 B−A 个）；游标**跳到 B**（被删区跳过）；marker 行的 src=None、delta=0（新内容不旋转）
3. 循环结束后**尾部保留区**（42-45）同 1

**数值走一遍**（原流 10 个 token，删 (3,6)，插 2 个 marker）：

```
原流:      t0 t1 t2 [t3 t4 t5] t6 t7 t8 t9
压缩流 C': t0 t1 t2  M  M  t6 t7 t8 t9     （9 个位置）
p:          0  1  2  3  4  5  6  7  8
src_of:     0  1  2  ∅  ∅  6  7  8  9
delta_of:   0  0  0  0  0  1  1  1  1     ← t6 从位置6挪到5，净移1
```
（cumdel=3，cumins=2 → 后缀行 delta=1。纯删除时 delta=B−A。）

## 2. `_build_compact(orig_ids, edits)`（49-57 行）

> **输入**：同上　**输出**：压缩流 C'（token id 列表）　**用途**：真的把序列拼出来
> **调用方**：`_do_surgery` 130 行（紧挨着 _compact_map，两者游走必须同步）

```python
51      out, pos = [], 0
52      for A, B, marker in edits:
53          out.extend(orig_ids[pos:A])
54          out.extend(marker or ())
55          pos = B
56      out.extend(orig_ids[pos:])
57      return out
```
| 变量 | 含义 |
|---|---|
| `out` | 压缩流（返回值 C） |
| `pos` | 原流游标（与 _compact_map 的 i 同步走） |

同样的三段式：保留区 extend → marker extend → 游标跳 B。131 行有 `assert len(C) == len(src_of)` 守护两个函数的同步性。

## 3. `class SurgeryPlanner.__init__(self, core)`（61-81 行）

> **输入**：`core`——EngineCore 实例（serving 侧钩子抓到的）　**输出**：实例
> **用途**：一次性抓全引擎内部对象 + 给缓存组分类
> **调用方**：serving._start_core_listener 的 `planner()`（懒单例，1213 行）

```python
62          FullAttentionSpec, MambaSpec = compat.get_kv_cache_specs()
64          self._mkkey = compat.get_block_hash_factory()
65          self.core = core
66          self.kcm = core.scheduler.kv_cache_manager
67          self.bp = self.kcm.block_pool
68          self.hasher = core.request_block_hasher
69          self.mex = core.model_executor
70          groups = self.kcm.kv_cache_config.kv_cache_groups
71          self.bs = groups[0].kv_cache_spec.block_size
```
| 属性 | 含义 |
|---|---|
| `self._mkkey` | 哈希键构造函数 `(内容哈希, 组id) → 键` |
| `self.kcm` | KV 缓存管理器（引擎的） |
| `self.bp` | **块池**——领块/还块/查缓存块的中央机构 |
| `self.hasher` | vLLM 块哈希计算函数（吃 compat 的垫片） |
| `self.mex` | 模型执行器——`collective_rpc` 的入口（通向 4 worker） |
| `self.bs` | 块大小（本环境 1536） |
| `groups` | 缓存组列表（引擎配置里的） |

```python
72          self.fa_group_id = None
73          self.fa_layers = []
74          self.mamba_groups = []   # [(group_id, [layer_idx...])]
75          for gid, g in enumerate(groups):
76              idxs = [int(n.split(".layers.")[1].split(".")[0])
77                      for n in g.layer_names]
78              if isinstance(g.kv_cache_spec, FullAttentionSpec):
79                  self.fa_group_id, self.fa_layers = gid, idxs
80              elif isinstance(g.kv_cache_spec, MambaSpec):
81                  self.mamba_groups.append((gid, idxs))
```
| 变量 | 含义 |
|---|---|
| `gid` / `g` | 组下标 / 组对象 |
| `idxs` | 这个组包含的**层号列表**（从层名字符串切出来的） |
| `self.fa_group_id` / `self.fa_layers` | 全注意力组的组号 / 层号表（如 [3,7,...,63]） |
| `self.mamba_groups` | GDN 组列表 [(组号, 层号表), ...]（有 3 个组） |

- 76 行字符串解剖：层名形如 `"model.layers.3.self_attn..."`——`split(".layers.")[1]` 得 `"3.self_attn..."`，`split(".")[0]` 得 `"3"`，`int()` 转数字
- 78-81：`isinstance` 分类——两类组走完全不同的手术路径（行级搬移 vs 整槽拷贝），**必须先分类**

## 4. 哈希辅助（84-89 行）

### `chain_hashes(token_ids)`（84-85 行）

> **输入**：任意 token 流　**输出**：块哈希列表（每块一个，链式）
> **用途**：算任意流的哈希链　**调用方**：_do_surgery 134-135 行 / block_ids_of / uncache

```python
85          return self.hasher(compat.make_hasher_shim(token_ids))
```
一行：垫片（第 1 册 B4 讲过）喂给 vLLM 的 hasher。

### `cached_block(h, gid)`（87-89 行）

> **输入**：`h`——单块哈希；`gid`——组号　**输出**：块对象或 None
> **用途**：问块池"这个哈希有缓存块吗"　**调用方**：源块定位/uncache/block_ids_of

```python
88          blk = self.bp.get_cached_block(h, [gid])
89          return blk[0] if blk else None
```
| 变量 | 含义 |
|---|---|
| `blk` | 块池返回的列表（可能空） |

`if blk else None`：空列表变 None，调用方统一判 None。

## 5. 两个入口（92-108 行）

```python
92      def delete_span(self, orig_ids, A, B, skip_blocks=0, marker_ids=None):
95          return self._do_surgery(orig_ids, [(A, B)], skip_blocks,
96                                  [marker_ids] if marker_ids is not None
97                                  else None)
```
单段入口：把 (A,B) + 可选 marker 包成列表转交核心。**调用方**：serving 的逐段路径（_delete_span_impl）。

```python
99      def delete_spans(self, orig_ids, spans, skip_blocks=0, markers=None):
107          return self._do_surgery(
108              orig_ids, [tuple(s) for s in spans], skip_blocks, markers)
```
多段入口：`tuple(s)` 把每个 span 规整成元组。**调用方**：合并路径 / flush（_delete_spans_impl）。多段合并的数学依据：旋转群可加 R(−Δ₁)·R(−Δ₂)=R(−ΣΔ)——一次手术删多段等价于逐段手术。

## 6. `_do_surgery(orig_ids, spans, skip_blocks, markers)`（110-305 行）——核心手术

> **输入**：`orig_ids`（须已完整入前缀缓存）；`spans`——`[(A,B),...]`；`skip_blocks`——W 窗口；`markers`——每段墓碑 token（None=纯删除）
> **输出**：回执 dict（含压缩流/深度/洞块等，serving 靠它更新账本）
> **调用方**：delete_span / delete_spans

### 6.1 校验与准备（119-136 行）

```python
119          bs = self.bs
120          spans = sorted(spans)
121          for A, B in spans:
122              assert 0 < A < B <= len(orig_ids), f"bad span {(A, B)}"
123          markers = list(markers) if markers else [None] * len(spans)
124          if len(markers) != len(spans):
125              raise ValueError("markers/spans length mismatch")
126          edits = []
127          for (A, B), m in sorted(zip(spans, markers), key=lambda p: p[0]):
128              edits.append((A, B, [int(x) for x in m] if m else []))
129          src_of, delta_of = _compact_map(len(orig_ids), edits)
130          C = _build_compact(orig_ids, edits)
131          assert len(C) == len(src_of)
132          deleted_tokens = sum(B - A for A, B, _ in edits)
133          marker_tokens = sum(len(mk) for _, _, mk in edits)
134          h_orig = self.chain_hashes(orig_ids)
135          h_C = self.chain_hashes(C)
136          F_orig, F_C = len(h_orig), len(h_C)
```
| 变量 | 含义 |
|---|---|
| `spans`（重排） | 按 A 升序（_compact_map 要求升序输入） |
| `markers`（规整） | 没传就补全 None；逐项转 int 列表 |
| `edits` | `[(A, B, [marker tokens]), ...]`——`sorted(zip(...), key=第0元)` 保证区间与 marker **配对不乱序**（span 排序后 zip 再排一次防错位） |
| `src_of` / `delta_of` / `C` | 第 1、2 节的产出 |
| `deleted_tokens` | 删除的 token 总数（回执字段） |
| `marker_tokens` | 插入的 marker 总数 |
| `h_orig` / `h_C` | 原链 / 压缩链的**哈希链** |
| `F_orig` / `F_C` | 两条链的整块数（F = full blocks） |

122 行 `assert`：区间合法性硬校验（A>0 防删到最前缀——前缀块是命中的根）。

### 6.2 洞块识别（138-147 行）

```python
138          def _blk_cached(j):
139              return self.bp.cached_block_hash_to_block.get_one_block(
140                  self._mkkey(h_C[j], self.fa_group_id)) is not None
143          hole_js = set()
144          for j in range(F_C):
145              lo, hi = j * bs, min((j + 1) * bs, len(C))
146              if any(src_of[p] is None for p in range(lo, hi)):
147                  hole_js.add(j)
```
| 变量 | 含义 |
|---|---|
| `_blk_cached(j)` | 内嵌函数：压缩链第 j 块**是否已在缓存**（幂等判断，多处用） |
| `hole_js` | **洞块**下标集合 |
| `j` / `lo` / `hi` | 块下标 / 块在 C 里的起止（末块不满） |

洞块 = 块内**含 marker token**（`src_of[p] is None`）的块——新内容无源可拷，只能 mini-prefill 补算（第 6 册会看到 serving 侧的 _fill_holes）。

### 6.3 源块定位（152-162 行）

```python
153          src_block_ids = []
154          avail = 0
155          for k in range(F_orig):
156              blk = self.cached_block(h_orig[k], self.fa_group_id)
157              if blk is None:
158                  break
159              src_block_ids.append(blk.block_id)
160              avail += 1
161          if avail == 0:
162              raise RuntimeError("original chain fully evicted; ...")
```
| 变量 | 含义 |
|---|---|
| `src_block_ids` | **链位置→物理块号**映射表（下标 k = 链上第 k 块，值 = 物理块号）——worker 侧翻译坐标全靠它 |
| `avail` | 原链**连续可用**的块数（LRU 逐出容忍度） |

沿原链哈希逐块查，**第一个缺失就停**。设计取舍：部分逐出**不报错**——注入深度自动受限（6.4 的 avail 检查）；全没了才 RuntimeError（serving 转 409）。

### 6.4 full-attn 注入循环（167-194 行）——行级拷贝计划

```python
167          copies, reg, new_blocks = [], [], []
168          injected_j = []
169          start_j = edits[0][0] // bs
170          for j in range(start_j + skip_blocks, F_C):
171              if _blk_cached(j):
172                  continue
173              if j in hole_js:
174                  continue
175              src_abs, dst_rows, deltas = [], [], []
176              ok = True
177              for p in range(j * bs, (j + 1) * bs):
178                  sp = src_of[p]
179                  if sp >= avail * bs:
180                      ok = False
181                      break
182                  src_abs.append(sp)
183                  dst_rows.append(p % bs)
184                  deltas.append(delta_of[p])
185              if not ok:
186                  break
187              blk = self.bp.get_new_blocks(1)[0]
188              copies.append({"dst_block": blk.block_id,
189                             "src_abs": src_abs, "dst_rows": dst_rows,
190                             "deltas": deltas})
191              new_blocks.append(blk)
192              reg.append((self._mkkey(h_C[j], self.fa_group_id), blk))
193              injected_j.append(j)
```
| 变量 | 含义 |
|---|---|
| `copies` | 施工图：每项一个新块的行级计划（发给 worker） |
| `reg` | 待注册对 `(键, 块对象)`——**手术成功后才写入**（防失败留半套账） |
| `new_blocks` | 本次分配的所有新块对象（手术完统一 free） |
| `injected_j` | 已注入的块下标（mamba 选挂靠块用） |
| `start_j` | 首个编辑点所在块——**它之前的块在压缩流里没变，不用注入** |
| `j` / `p` | 压缩链块下标 / 块内行号（绝对位置） |
| `src_abs` / `dst_rows` / `deltas` | 一行的三元组：源绝对位置 / 目标块内行号 / 旋转量 |
| `sp` | 该行的源位置（src_of 查表） |
| `ok` | 本块所有行是否都可溯源 |
| `blk` | 新分配的物理块 |

循环内五个决策逐行读：

- 170 `start_j + skip_blocks`：skip_blocks=W 窗口——跳过接缝后 W 个块让下轮重算
- 171-172：**幂等**——块已缓存（重复删除/LRU 残留）直接复用
- 173-174：洞块跳过（mini-prefill 管），但**继续评估更深块**（不是 break）
- 179 `sp >= avail * bs`：源行超出可用前缀 → 这块注入不了 → 186 `break`（深度到头）
- 187 `get_new_blocks(1)[0]`：从块池领一个新块（返回列表取第一个）

### 6.5 mamba 状态注入（196-235 行）——残影语义

```python
197          pending_holes = sorted(
198              j for j in hole_js
199              if j >= start_j + skip_blocks and not _blk_cached(j))
```
| 变量 | 含义 |
|---|---|
| `pending_holes` | 还没缓存的洞块（回执字段，serving 拿去 mini-prefill） |

```python
204          if injected_j:
205              j_deep = max(injected_j)
206          elif skip_blocks == 0 and F_C > 0:
209              j_deep = next((j for j in range(F_C - 1, -1, -1)
210                             if j not in hole_js), None)
211          else:
212              j_deep = None
213          mamba_specs = []
```
| 变量 | 含义 |
|---|---|
| `j_deep` | mamba 状态的**挂靠块**（状态按"链上某块的哈希"注册，引擎右到左搜索按块找状态） |
| `mamba_specs` | 每个组的注入规格 |

三选一：有注入块 → 最深注入块；纯前缀兜底 → 从深往浅找**第一个非洞块**（洞块的快照将由 mini-prefill 的请求结束自注册，预注册会同键冲突）；W 窗口 → None（重算时自动注册）。

```python
214          if j_deep is not None:
215              for gid, layer_idxs in self.mamba_groups:
216                  mkey = self._mkkey(h_C[j_deep], gid)
217                  if self.bp.cached_block_hash_to_block.get_one_block(mkey) is not None:
218                      continue
219                  src_blk = None
222                  for k in range(F_orig - 1, -1, -1):
223                      src_blk = self.cached_block(h_orig[k], gid)
224                      if src_blk is not None:
225                          break
226                  if src_blk is None:
227                      if copies:
228                          raise RuntimeError(f"mamba state block missing (g{gid})")
229                      continue
230                  dst = self.bp.get_new_blocks(1)[0]
231                  mamba_specs.append({"layer_indices": layer_idxs,
232                                      "src_slot": src_blk.block_id,
233                                      "dst_slot": dst.block_id})
234                  new_blocks.append(dst)
235                  reg.append((mkey, dst))
```
| 变量 | 含义 |
|---|---|
| `mkey` | 状态注册键（压缩链 j_deep 块哈希 + mamba 组号） |
| `src_blk` | 原链上最深可用的状态快照块（222-225 倒序找） |
| `dst` | 新状态槽 |
| `src_slot` / `dst_slot` | worker 侧的槽号（= block_id） |

- 217-218：状态已缓存 → 复用
- 227-229：有 full-attn 拷贝却没状态源 → 报错（状态缺了门控杀命中）；纯前缀兜底没源 → 静默放弃（降级不报错）
- **整槽拷贝 = 残影**：拷的是"看过全文（含被删段）"的状态——GDN 无位置概念无法旋转校正，语义对冲靠墓碑文本

### 6.6 全缓存短路（238-257 行）

```python
238          if not copies and not mamba_specs:
239              self.bp.free_blocks(new_blocks)
240              depth = self._chain_depth(h_C, F_C)
241              return { ... "blocks_injected": 0, "already_cached": not pending_holes, ... }
```
什么都没分配 = 压缩链已完整缓存（**幂等删除**）→ 239 行把（其实为空的）new_blocks 还掉，直接返回回执。零成本。

### 6.7 worker 手术 + 哈希注册（259-282 行）

```python
261          spec = {"delta": len(orig_ids) - len(C),
262                  "block_size": bs,
263                  "src_blocks": src_block_ids,
264                  "full_attn": {"layer_indices": self.fa_layers,
265                                "copies": copies},
266                  "mamba": {"groups": mamba_specs}}
267          results = self.mex.collective_rpc(
268              "cache_edit_surgery", args=(json.dumps(spec),))
269          verify = None
270          for r in (results if isinstance(results, list) else [results]):
271              d = json.loads(r)
272              if d.get("status") != "ok":
273                  raise RuntimeError(f"worker surgery failed: {r}")
274              verify = d.get("verify", verify)
```
| 变量 | 含义 |
|---|---|
| `spec` | 发给 4 个 worker 的施工图 JSON（delta 仅回执用；src_blocks=坐标翻译表） |
| `results` | 各 rank 的返回（列表或单个——`isinstance` 判断兼容两种） |
| `d` / `r` | 单个 rank 的返回原文 / 解析后的 dict |
| `verify` | worker 写回自检结果（serving 路径会丢弃） |

267 `collective_rpc`：vLLM 自带机制，广播到全部 worker 并收集返回。

```python
279          for key, blk in reg:
280              blk.block_hash = key
281              self.bp.cached_block_hash_to_block.insert(key, blk)
282          self.bp.free_blocks(new_blocks)
```
**手术成功后的三步收尾**：
- 280：写块哈希（write-once property，一次写入）
- 281：注册进全局哈希表——**从此压缩链可被前缀缓存找到了**
- 282：`free_blocks` 不是清数据！在块池语义里，free 一个已注册哈希的块 = 标记"已缓存、可被 LRU 逐出"，张量保留，交还引擎正常管理

### 6.8 深度对账与回执（284-305 行）

```python
288          depth = self._chain_depth(h_C, F_C)
290          return {
291              "cache_deleted_input_tokens": deleted_tokens,
292              "orig_len": len(orig_ids), "compact_len": len(C),
294              "src_blocks_available": avail,
295              "blocks_injected": len(copies),
296              "blocks_skipped": skip_blocks,
297              "mamba_groups_injected": len(mamba_specs),
298              "verify": verify,
299              "compact_ids": C,          # ★压缩流传回 API 侧更新账本
300              "spans": spans,
301              "compact_full_blocks": F_C,   # 压缩链应有块数
302              "cached_full_blocks": depth,  # 实际已缓存块数
303              "hole_blocks": pending_holes,
304              "marker_tokens": marker_tokens,
305          }
```
| 字段 | serving 拿它干什么 |
|---|---|
| `compact_ids` | 更新账本链的 ids（下一轮删除的坐标系） |
| `cached_full_blocks < compact_full_blocks` | 判断要不要尾块补算（repair_tail） |
| `hole_blocks` | 交给 `_fill_holes` 逐块 mini-prefill |
| 其余 | 组装 HTTP 回执 |

## 7. 三个辅助方法

### `_chain_depth(h_C, F_C)`（307-316 行）

> **输入**：压缩链哈希 / 块数　**输出**：int——前缀**实际**已缓存的整块数
> **调用方**：_do_surgery 240/288 行

```python
309          depth = 0
310          for j in range(F_C):
311              if self.bp.cached_block_hash_to_block.get_one_block(
312                      self._mkkey(h_C[j], self.fa_group_id)) is not None:
313                  depth += 1
314              else:
315                  break
316          return depth
```
| 变量 | 含义 |
|---|---|
| `depth` | 计数器——**遇第一个缺失即止**（洞块未补时深度止于洞） |

### `block_ids_of(token_ids)`（319-326 行）

> **输入**：token 流　**输出**：每块的物理块号列表（缺失位 None）　**调用方**：serving 的 inspect op

```python
321          hashes = self.chain_hashes(token_ids)
322          ids = []
323          for h in hashes:
324              blk = self.cached_block(h, self.fa_group_id)
325              ids.append(blk.block_id if blk else None)
326          return ids
```
链哈希 → 逐块查缓存 → 块号（None=不在缓存）。inspect 端点用它做账本↔引擎对账。

### `uncache(token_ids)`（328-342 行）

> **输入**：token 流　**输出**：弹掉的注册数　**用途**：把一个流注册的哈希全部摘除（块回普通 free 态，张量保留）　**调用方**：serving 的 uncache op（verify 端点 B 路径用）

```python
329          hashes = self.chain_hashes(token_ids)
330          gids = [self.fa_group_id] + [g for g, _ in self.mamba_groups]
331          n = 0
332          for gid in gids:
333              for h in hashes:
334                  blk = self.cached_block(h, gid)
335                  if blk is None:
336                      continue
337                  key = self._mkkey(h, gid)
338                  self.bp.cached_block_hash_to_block.pop(key, blk.block_id)
339                  blk.reset_hash()
340                  n += 1
341          return n
```
| 变量 | 含义 |
|---|---|
| `gids` | 全注意力组号 + 所有 mamba 组号（两类注册都摘） |
| `n` | 摘除计数 |

- 338 `pop(key, block_id)`：从哈希表弹掉这一条（第二个参数是弹指定块——同键多块时只弹这个）
- 339 `reset_hash()`：解除 write-once（compat 探测点 3 检查过的方法）——块变回普通空闲块，**张量内容还在**，只是不再被前缀缓存认领
