# 逐行精讲 06：`serving.py` 上半——API 进程侧（1-839 行）

> 配套概念版：第 6 讲。serving.py 共 1349 行，**一个文件两半**：上半在 API server 进程跑（本册），下半在 EngineCore 子进程跑（第 7 册）。
> 两半的分界：`register_serving()`（1344 行）分别调用 `patch_build_app()`（上半的入口）和 `patch_engine_core()`（下半的入口）。

## 0. 上半全景（谁调谁）

```
HTTP 请求 → 中间件 cache_edit_chat_mw（第 7 册 1036 行定义）
  └→ _chat_with_cache_edit(request, body)        ★558 行，七步流水线
       ├ 第1步 内联删除 → _apply_edits            ★234 行
       │    ├ _REGISTRY.claim_refs / enqueue_pending / shift_pending（第 2 册）
       │    ├ _tombstone_markers → _marker_for_context（墓碑生成两道修正）
       │    ├ _rpc_async({"op":"delete_span"/"delete_spans"}) ──ZMQ──→ EngineCore
       │    ├ _fill_holes → _mini_prefill（洞块补算）
       │    └ _flush_pending（flush 指令时）
       ├ 第1c步 托管物化 → materialize.is_managed / materialize / merge_labels（第 3 册）
       ├ 第2步 渲染 → _get_tokenizer + apply_chat_template
       ├ 第3步 span 定位 → _find_occurrence + _tok_idx（内嵌函数）
       ├ 第4步 生成 → _get_engine_client().generate / _stream_chat_response ★737
       └ 第5步 → _register_chain → _REGISTRY.register_chain（第 2 册）

支撑函数：_rpc/_rpc_async（ZMQ 客户端）、_get_bs、_record_subst、
         _read_cached、_err/_is_err
```

## 1. 配置层（49-83 行）

```python
49  _ENABLED = os.environ.get("CACHE_EDIT_PLUGIN") == "1"
50  _RPC_PORT = int(os.environ.get("CACHE_EDIT_RPC_PORT", "25890"))
51  _RPC_ADDR = f"tcp://127.0.0.1:{_RPC_PORT}"
52  _MERGE_SPANS = os.environ.get("CACHE_EDIT_MERGE_SPANS") == "1"
53  _IDLE_WAIT = os.environ.get("CACHE_EDIT_IDLE_WAIT") == "1"
58  _LAZY_THRESHOLD = int(os.environ.get("CACHE_EDIT_LAZY_DELETE", "0") or "0")
67  _TOMBSTONE_DEFAULT = os.environ.get("CACHE_EDIT_TOMBSTONE") == "1"
68  _TOMBSTONE_TEMPLATE = os.environ.get(
69      "CACHE_EDIT_TOMBSTONE_TEMPLATE",
70      "[tool_result {ref} 已删除，数据不可用]\n")
78  _TOMBSTONE_SUMMARY_TEMPLATE = os.environ.get(
79      "CACHE_EDIT_TOMBSTONE_SUMMARY_TEMPLATE",
80      "[tool_result {ref} 已删除 | 摘要: {summary}] 以上为该查询结果删除时"
81      "保留的要点；其余明细字段已不可用。如回答需要摘要之外的数据，请重新"
82      "调用上方对应的 tool_call 获取最新结果，不要凭印象推断。\n")
83  _SUMMARY_MAX = int(os.environ.get("CACHE_EDIT_SUMMARY_MAX", "500"))
```

| 变量 | 含义 | 谁读它 |
|---|---|---|
| `_RPC_PORT` / `_RPC_ADDR` | ZMQ 通道端口 / 完整地址 | `_rpc`（连接）、第 7 册 worker（bind）——**两半靠它对上** |
| `_MERGE_SPANS` | 多段删除合并为一次编辑 | `_apply_edits` 325 行 |
| `_IDLE_WAIT` | 手术调度回退"等空闲"（调试用） | 第 7 册 `_run_in_engine` |
| `_LAZY_THRESHOLD` | 延迟删除阈值（0=立即） | `_apply_edits` 311 行 |
| `_TOMBSTONE_DEFAULT` / `_TEMPLATE`×2 / `_SUMMARY_MAX` | 墓碑默认开关 / 两个模板 / 摘要上限 | `_tombstone_markers` |

三个易漏细节：
- 58 行 `int(... or "0")`：环境变量设成**空字符串**时 `int("")` 会炸，`or "0"` 把空串变 "0"——防御式默认
- 两个模板**必须以 `\n` 结尾**（62-66 行注释：无尾 `\n` 时 `"]"` 与后继首字符 BPE 合并成 `"]["` 单 token → 与手术拼接错位 → 替换链零命中）；也不能加首 `\n`（会与前段尾 `\n` 合并）
- 模板里 `{ref}` / `{summary}` 是**手工替换的占位符**（str.replace，不是 f-string）

## 2. API 进程全局状态（85-89 行）

```python
86  _TOKENIZER = None
87  _REGISTRY = SessionRegistry()
88  _BLOCK_SIZE = None
89  _APP_STATE = None
```
| 变量 | 含义 | 初始化时机 |
|---|---|---|
| `_TOKENIZER` | 分词器（懒加载缓存） | 首次 `_get_tokenizer()` |
| `_REGISTRY` | **会话账本**（第 2 册的类） | **import serving 时构造——构造函数里回放 WAL**，API 进程重启账本即恢复 |
| `_BLOCK_SIZE` | 块大小缓存 | 首次 `_get_bs()` 经 ZMQ 探测 |
| `_APP_STATE` | FastAPI app.state 的引用（找 engine client 用） | 中间件每次请求写入（1037-1038 行） |

## 3. `_get_tokenizer(model=None)`（92-109 行）

> **输入**：`model`——请求的 model 字段（仅作兜底）　**输出**：tokenizer 对象（全局缓存）
> **用途**：API 进程的分词器（渲染/编码/墓碑 token 化共用）
> **调用方**：_tombstone_markers / _marker_for_context / _chat_with_cache_edit 第 2 步 / verify 端点

```python
98      global _TOKENIZER
99      if _TOKENIZER is None:
100          name = model or os.environ.get("CACHE_EDIT_MODEL_PATH")
101          if _APP_STATE is not None:
102              try:
103                  args = _APP_STATE.args
104                  name = getattr(args, "tokenizer", None) or args.model
105              except Exception:
106                  pass
107          from transformers import AutoTokenizer
108          _TOKENIZER = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
109      return _TOKENIZER
```
| 变量 | 含义 |
|---|---|
| `name` | 模型/分词器路径——**三级来源**：请求 model 字段 → 环境变量 → app.state.args（引擎真实启动参数） |

- 92-97 行 docstring 警告：**不能用客户端传的 model**——那是 served name（如 "qwen36-27b"），离线环境会去 huggingface.co 探测然后失败
- 101-106：`_APP_STATE` 就绪后用**引擎自己的路径**覆盖（最权威）；try/except 防属性不存在
- 107 行延迟 import transformers

## 4. ZMQ 客户端（112-144 行）

### `_rpc(cmd, timeout=180.0)`（112-132 行）

> **输入**：`cmd`——命令 dict（如 `{"op":"delete_span","ids":...,"A":...}`）；`timeout` 秒
> **输出**：应答 dict（或抛 TimeoutError）
> **用途**：向 EngineCore 发一条命令、等应答
> **调用方**：`_rpc_async`（所有异步路径经它）

```python
115      import zmq
116      ctx = zmq.Context.instance()
117      sock = ctx.socket(zmq.DEALER)
118      sock.setsockopt(zmq.LINGER, 0)
119      sock.connect(_RPC_ADDR)
120      try:
121          sock.send_multipart([json.dumps(cmd).encode()])
122          poller = zmq.Poller()
123          poller.register(sock, zmq.POLLIN)
124          if poller.poll(int(timeout * 1000)):
125              parts = sock.recv_multipart()
126              for f in parts:
127                  if f.strip():
128                      return json.loads(f)
129              return {"status": "error", "error": "empty reply"}
130          raise TimeoutError(f"cache-edit core rpc timeout ({timeout}s)")
131      finally:
132          sock.close(0)
```
| 变量 | 含义 |
|---|---|
| `ctx` | ZMQ 上下文（`.instance()` 进程级单例） |
| `sock` | DEALER socket（请求端角色）——**每次调用新建**，并发调用互不串扰 |
| `poller` | 轮询器（带超时地等数据到达） |
| `parts` / `f` | 应答的多帧 / 单帧字节串 |

- 118 `LINGER=0`：close 时**立即丢弃未发数据**不等待——反正已拿到应答
- 124 `poll(int(timeout*1000))`：毫秒级超时等待；返回真值 = 有数据可读
- 130：超时**抛异常**（手术 180s 都没回 = 引擎侧出事了，不能装没事）
- 131-132 `finally`：无论如何都关 socket

### `_rpc_async`（135-136 行）/ `_get_bs`（139-144 行）

```python
135  async def _rpc_async(cmd, timeout=180.0):
136      return await asyncio.to_thread(_rpc, cmd, timeout)
```
**一行桥**：把同步阻塞的 `_rpc` 丢进线程池——事件循环不被卡住（第 2 册讲的"claim 之后随便 await"的落点）。

```python
140      global _BLOCK_SIZE
141      if _BLOCK_SIZE is None:
142          r = await _rpc_async({"op": "probe"}, timeout=300)
143          _BLOCK_SIZE = r.get("block_size", 1536)
144      return _BLOCK_SIZE
```
首次用时发 `probe` 命令问块大小（300s 超时——首次探测引擎可能还在加载），之后永久缓存。

## 5. 删除支撑函数（148-231 行）

### `_register_chain(sid, ids, labels)`（148-149 行）

两行：转发给 `_REGISTRY.register_chain`。**调用方**：_chat_with_cache_edit 712 行（非流式）、_stream_chat_response 的 finally 816 行。

### `_record_subst(sid, refs, tombstone, texts=None)`（153-166 行）

> **输入**：`sid`；`refs`——本批删除成功的引用；`tombstone`——是否墓碑模式；`texts`——{ref: 墓碑文本}
> **输出**：无（写账本 subst 表）　**用途**：删除成功后记录托管替换依据
> **调用方**：_apply_edits 三条路径 + _flush_pending

```python
161      t = texts or {}
162      for r in refs:
163          if tombstone and t.get(r):
164              _REGISTRY.record_substitution(sid, r, "tombstone", t[r])
165          else:
166              _REGISTRY.record_substitution(sid, r, "pure")
```
| 变量 | 含义 |
|---|---|
| `t` | 文本表（None → 空表） |

三分支：墓碑模式且有文本 → `mode="tombstone"`；否则（纯删除 / 墓碑被 W 窗口降级 / 无文本）→ `mode="pure"`。**只记成功删除的 ref**——失败的保持链上可见（与消费状态一致）。

### `_tombstone_markers(refs, summaries=None)`（169-192 行）

> **输入**：`refs`——引用列表；`summaries`——{ref: 摘要文本}
> **输出**：`{ref: (文本, token序列)}`——**双形态**（文本给回执/替换表，token 给手术）
> **用途**：模板实例化墓碑　**调用方**：_apply_edits 283 行

```python
179      tok = _get_tokenizer()
180      summ = summaries or {}
181      out = {}
182      for r in refs:
183          s = summ.get(r)
184          if s:
185              text = _TOMBSTONE_SUMMARY_TEMPLATE.replace(
186                  "{ref}", str(r)).replace("{summary}", str(s).strip())
187          else:
188              text = _TOMBSTONE_TEMPLATE.replace("{ref}", str(r))
189          if not text.endswith("\n"):
190              text += "\n"
191          out[r] = (text, tok.encode(text, add_special_tokens=False))
192      return out
```
| 变量 | 含义 |
|---|---|
| `summ` | 摘要表 |
| `out` | 返回的双形态字典 |
| `s` | 该 ref 的摘要（None=没给） |
| `text` | 实例化后的墓碑文本 |

- 184-188：**有摘要用三层模板**（合法出处+边界+重调用出口），没有用普通模板；`str(r)` 防 ref 不是字符串
- 189-190：尾 `\n` 硬约束的**兜底补齐**（自定义模板忘了写也补上）
- 191：`tok.encode(text, add_special_tokens=False)`——token 序列随 op 发给 EngineCore 做替换手术；**文本和 token 出自同一字符串** = 回执口径与链上注入天然一致（单一事实源）

### `_marker_for_context(mark_pair, chain_ids, end)`（195-216 行）

> **输入**：`mark_pair`——`(文本, token)` 二元组（_tombstone_markers 的产出）；`chain_ids`——链的 token 流；`end`——被删 span 的终点
> **输出**：修正后的 `(文本, token)`　**用途**：**消息末段语境修正**（墓碑第二道修正）
> **调用方**：_apply_edits 332/387 行、_flush_pending 460 行

```python
195  _IM_END_ID = None       # 模块级缓存：<|im_end|> 的 token id
206      global _IM_END_ID
207      text, ids = mark_pair
208      if _IM_END_ID is None:
209          _IM_END_ID = _get_tokenizer().encode(
210              "<|im_end|>", add_special_tokens=False)[-1]
211      at_end = (end >= len(chain_ids)
212                or chain_ids[end] == _IM_END_ID)
213      if at_end and text != text.rstrip():
214          text = text.rstrip()
215          ids = _get_tokenizer().encode(text, add_special_tokens=False)
216      return text, ids
```
| 变量 | 含义 |
|---|---|
| `text` / `ids` | 解包的墓碑文本与 token |
| `_IM_END_ID` | 消息结束符的 token id（encode 结果取 `[-1]`——万一编码成多 token 取最后一个） |
| `at_end` | **末段判定**：span 终点已到链尾，或紧跟 <|im_end|> |

**修正在防什么**：chat template 会 strip 消息 content 尾部空白——若被删段是消息末段，链上（手术注入）有墓碑的尾 `\n` 而客户端重发渲染出来没有 → **差 1 token 分叉**。所以末段语境把墓碑的尾 `\n` 去掉（213-215），非末段原样返回。**回执里给的是修正后文本**——客户端拿到的永远是"与链对齐"的版本。

### `_fill_holes(compact, hole_blocks)`（219-231 行）

> **输入**：`compact`——压缩流；`hole_blocks`——洞块下标列表（回执字段）
> **输出**：无　**用途**：墓碑洞块逐块 mini-prefill 补算
> **调用方**：_apply_edits 355/409 行、_flush_pending 486 行

```python
225      if not compact or not hole_blocks:
226          return
227      bs = await _get_bs()
228      for j in sorted(hole_blocks):
229          end = min((j + 1) * bs, len(compact))
230          if end > 0:
231              await _mini_prefill(compact[:end])
```
| 变量 | 含义 |
|---|---|
| `j` | 洞块下标 |
| `end` | 该洞块的**右边界**（块尾 or 流尾） |
| `compact[:end]` | 压缩流前缀（到洞块边界为止） |

**为什么逐块、升序**：每次 mini-prefill 的终点 = 引擎注册 mamba 快照的位置——前一个洞块算完、快照落好，后一个洞块的 prefill 能命中之前的全部内容、只算增量（W 窗口补算的同构复用）。

## 6. `_apply_edits(edits, sid, window_blocks, repair_tail, defer, tombstone)`（234-430 行）★

> **输入**：`edits`——指令列表；`sid`；`window_blocks`——W 窗口；`repair_tail`；`defer`；`tombstone`
> **输出**：`{"deleted":[...], "deferred":[...], "errors":[...]}`；失败抛 LookupError（404/409）/ ValueError（400）/ RuntimeError（409）
> **用途**：删除编排——三条路径（defer 入队 / 合并手术 / 逐段右到左）
> **调用方**：_chat_with_cache_edit 592 行

### 6.1 校验（250-279 行）

```python
250      for e in edits:
251          if e.get("type") != "delete":
252              raise ValueError(f"unsupported edit type {e.get('type')!r}")
253          if not e.get("cache_reference"):
254              raise ValueError("edit needs cache_reference")
255      refs = [e["cache_reference"] for e in edits]
256      if len(set(refs)) != len(refs):
257          raise ValueError("duplicate cache_reference in edits")
259      summaries = {e["cache_reference"]: e["summary"]
260                   for e in edits if e.get("summary") is not None}
262      for r, s in summaries.items():
263          if not isinstance(s, str) or not s.strip():
264              raise ValueError(f"summary for {r!r} must be non-empty str")
265          if len(s) > _SUMMARY_MAX:
266              raise ValueError(f"summary for {r!r} exceeds {_SUMMARY_MAX} ...")
270      try:
271          resolved = _REGISTRY.claim_refs(sid, refs)
272      except KeyError as e:
273          missing = e.args[0]
274          raise LookupError(
275              f"cache_reference {missing!r} not tracked"
276              + (" (already deleted?)" if _REGISTRY.is_deleted(sid, missing)
277                 else ""))
278      except ValueError as e:
279          raise ValueError(str(e))
```
| 变量 | 含义 |
|---|---|
| `e` | 单条指令 |
| `refs` | 引用 ID 列表 |
| `summaries` | {ref: 摘要}（字典推导式，只收有 summary 的） |
| `resolved` | claim 的产出 `{ref: (链ci, A, B)}`（第 2 册 6 节） |
| `missing` | KeyError 里带的那个找不到的 ref |

- 256-257：批内重复引用拒绝（`set` 去重后长度变短 = 有重复）
- 271：**原子占用**（事件循环内同步，天然互斥）
- 273-277：错误翻译——KeyError 转 LookupError 并**区分提示语**（已删过 → "already deleted?"，配合上层映射 409；没见过 → 404）

```python
281      if tombstone and window_blocks != 0:
282          tombstone = False
283      markers = _tombstone_markers(refs, summaries) if tombstone else {}
285      chains = _REGISTRY.chains(sid)
286      ci = next(iter(resolved.values()))[0]
287      chain_ids = chains[ci]["ids"]
```
| 变量 | 含义 |
|---|---|
| `markers` | 墓碑双形态字典（非墓碑模式 = 空表） |
| `chains` / `ci` / `chain_ids` | 账本链列表 / 目标链下标 / 目标链 token 流 |

- 281-282：W 窗口优先，墓碑降级（组合留作后续）
- 286：`next(iter(dict.values()))`——取字典**第一个值**；claim 已保证全部同链，任取一个的 ci 就是目标链

### 6.2 路径 A：defer 入队（289-321 行）

```python
293      if defer and window_blocks == 0:
294          ch = chains[ci]
295          _REGISTRY.enqueue_pending(sid, [
296              {"ref": r, "chain_ts": ch["ts"],
297               "A": resolved[r][1], "B": resolved[r][2],
298               **({"marker": markers[r][0],
299                   "marker_tokens": len(markers[r][1])}
300                  if tombstone else {})}
301              for r in refs])
302          _REGISTRY.persist(sid)
306          _record_subst(sid, refs, tombstone,
307                        {r: markers[r][0] for r in refs} if tombstone else None)
311          if _LAZY_THRESHOLD > 0 \
312                  and _REGISTRY.pending_tokens(sid) >= _LAZY_THRESHOLD:
313              deleted, errors = await _flush_pending(sid)
314              return {"deleted": deleted, "deferred": [], "errors": errors}
315          return {"deleted": [],
316                  "deferred": [{"cache_reference": r,
317                                "tokens": resolved[r][2] - resolved[r][1],
318                                **({"tombstone_text": markers[r][0]}
319                                   if tombstone else {})}
320                               for r in refs],
321                  "errors": []}
```
| 变量 | 含义 |
|---|---|
| `ch` | 目标链 dict（取 ts 当身份标识） |

- 295-301：入队项带 **chain_ts + 坐标 + 墓碑文本**（`**{...}` 条件展开——墓碑模式才带 marker 字段；`markers[r][0]` 是文本、`[1]` 是 token 列表所以取 len）
- 306-307：**指令即删除**——defer 期间托管替换立即生效
- 311-313：**阈值自动结算仅在配置了阈值时**（>0）——显式 defer=true 在默认配置（0）下必须纯入队，否则 `1600>=0` 恒真、defer 退化成立即结算（git 修过的 bug）
- 315-321：deferred 回执逐条列 tokens

### 6.3 路径 B：合并手术（325-379 行）

```python
325      if _MERGE_SPANS and window_blocks == 0 and len(refs) > 1:
326          pairs = sorted((resolved[r][1], resolved[r][2], r) for r in refs)
327          spans = [(a, b) for a, b, _ in pairs]
328          marks = []
329          adj_texts = {}
330          for a, b, r in pairs:
331              if tombstone:
332                  mt, mk = _marker_for_context(markers[r], chain_ids, b)
333                  adj_texts[r] = mt
334                  marks.append(mk)
335              else:
336                  marks.append(None)
337          rec = await _rpc_async({"op": "delete_spans", "ids": chain_ids,
338                                  "spans": spans, "skip_blocks": 0,
339                                  **({"markers": marks} if tombstone else {})})
340          if rec.get("status") != "ok":
341              raise RuntimeError(f"surgery failed: {rec.get('error')}")
342          compact = rec.get("compact_ids") or []
343          shift_edits = [(a, b, len(m) if m else 0)
344                         for (a, b), m in zip(spans, marks)]
345          ch = chains[ci]
346          if compact:
347              ch["ids"] = list(compact)
348              for ref2, (a2, b2) in list(ch["labels"].items()):
349                  s = _shift_span(a2, b2, shift_edits)
350                  if s is None:
351                      ch["labels"].pop(ref2, None)
352                  else:
353                      ch["labels"][ref2] = s
354              _REGISTRY.shift_pending(sid, ch["ts"], shift_edits)
355          await _fill_holes(compact, rec.get("hole_blocks"))
356          if (repair_tail and window_blocks == 0 and compact
357                  and rec.get("cached_full_blocks", 0)
358                  < rec.get("compact_full_blocks", 0)):
359              await _mini_prefill(compact)
360          deleted = []
363          marks_len = {r2: len(mk) if mk else 0
364                       for (_, _, r2), mk in zip(pairs, marks)}
366          _record_subst(sid, refs, tombstone, adj_texts if tombstone else None)
367          for r in refs:
368              _, A, B = resolved[r]
369              deleted.append({"cache_reference": r, "tokens": B - A,
370                              "surgery_ms": rec.get("surgery_ms", 0.0), ...})
378          _REGISTRY.persist(sid)
379          return {"deleted": deleted, "deferred": [], "errors": []}
```
| 变量 | 含义 |
|---|---|
| `pairs` | `(A, B, ref)` 三元组按 A 升序——**排序保证与 marks 对齐** |
| `spans` / `marks` | 区间列表 / 逐段墓碑 token |
| `adj_texts` | 语境修正后的墓碑文本（替换表用） |
| `mt` / `mk` | 修正后文本 / token |
| `rec` | ZMQ 回执（第 4 册 6.8 节的字段） |
| `compact` | 压缩流 |
| `shift_edits` | `[(A, B, marker数), ...]`——平移用的编辑列表 |
| `ref2` / `a2` / `b2` / `s` | 遍历幸存标签：标签名 / 原坐标 / 平移后坐标（None=作废） |
| `marks_len` | {ref: marker token 数}——**zip(pairs, marks) 对齐**取（362 行注释：此前误引用未定义的 m，该组合首次触发即 500 的 bug 修复处） |

- 348-353：**原地更新账本链**——ids 换压缩流、幸存标签经 `_shift_span` 平移、作废的摘掉；**注意不改 ts**（pending 靠 ts 找回链，第 2 册 8 节的隐形契约）
- 356-359：注入深度不足时尾块补算（repair_tail——独立端点时代的老路径）

### 6.4 路径 C：逐段右到左（381-430 行，默认路径）

```python
381      deleted = []
382      for r in sorted(refs, key=lambda x: -resolved[x][1]):   # 右到左
383          _, A, B = resolved[r]
384          mk = None
385          mt = None
386          if tombstone:
387              mt, mk = _marker_for_context(markers[r], chain_ids, B)
388          rec = await _rpc_async({"op": "delete_span", "ids": chain_ids,
389                                  "A": A, "B": B, "skip_blocks": window_blocks,
390                                  **({"marker": mk} if mk else {})})
391          if rec.get("status") != "ok":
392              raise RuntimeError(f"surgery failed: {rec.get('error')}")
393          compact = rec.get("compact_ids") or []
394          skipped = rec.get("blocks_skipped", 0)
395          L = len(mk) if mk else 0
398          ch = chains[ci]
399          if compact:
400              ch["ids"] = list(compact)
401              for ref2, (a2, b2) in list(ch["labels"].items()):
402                  if a2 >= B:
403                      ch["labels"][ref2] = (a2 - (B - A - L),
404                                              b2 - (B - A - L))
405                  elif b2 > A:
406                      ch["labels"].pop(ref2, None)
407              chain_ids = ch["ids"]
408              _REGISTRY.shift_pending(sid, ch["ts"], [(A, B, L)])
409          await _fill_holes(compact, rec.get("hole_blocks"))
410          if window_blocks > 0 and skipped > 0 and compact:
411              bs = await _get_bs()
412              end = min((A // bs + window_blocks) * bs, len(compact))
413              if end > 0:
414                  await _mini_prefill(compact[:end])
415          elif (repair_tail and window_blocks == 0 and compact ...):
418              await _mini_prefill(chain_ids)
419          deleted.append({"cache_reference": r, "tokens": B - A, ...,
423                          **({"tombstone_text": mt, "marker_tokens": L}
424                             if tombstone else {})})
427          _record_subst(sid, [r], tombstone and bool(mt), {r: mt} if mt else None)
429      _REGISTRY.persist(sid)
430      return {"deleted": deleted, "deferred": [], "errors": []}
```
| 变量 | 含义 |
|---|---|
| `mk` / `mt` / `L` | 本段墓碑 token / 修正文本 / marker 长度（无墓碑时 L=0） |
| `skipped` | 回执的跳过块数 |
| `end` | W 窗口补算的右边界 |

- 382 `key=lambda x: -resolved[x][1]`：**按 A 降序**——先删右边的段，左边的坐标不受影响（反之每删一段全要平移）
- 402-406：幸存标签的**手写平移**（单段展开版）：`a2 >= B`（在删除段右侧）→ 左移净量 `B−A−L`；`b2 > A`（与删除段重叠）→ 摘掉——与 `_shift_span` 同公式
- 407 `chain_ids = ch["ids"]`：**下一轮循环用新链**——删完第一段后链已变短
- 410-414：W 窗口内跳过的块**立即** mini-prefill（`end = (A//bs + W)*bs` = 窗口右边界）
- 427：逐段记录替换依据（`tombstone and bool(mt)`——被 W 降级时记 pure）

## 7. `_flush_pending(sid)`（433-504 行）

> **输入**：`sid`　**输出**：`(deleted列表, errors列表)`　**用途**：结算延迟队列（尽力而为）
> **调用方**：_apply_edits 313 行（阈值）、_chat_with_cache_edit 610 行（flush 指令）

```python
441      pend = _REGISTRY.pop_pending(sid)
442      deleted, errors = [], []
443      groups = {}
444      for p in pend:
445          groups.setdefault(p["chain_ts"], []).append(p)
446      for cts, items in groups.items():
447          ch = _REGISTRY.chain_by_ts(sid, cts)
448          if ch is None:
449              for p in items:
450                  errors.append({"cache_reference": p["ref"],
451                                 "error": "chain evicted from registry"})
452              continue
453          pairs = sorted(items, key=lambda p: (p["A"], p["B"]))
454          spans = [(p["A"], p["B"]) for p in pairs]
455          has_marker = any(p.get("marker") for p in pairs)
456          tok = _get_tokenizer() if has_marker else None
457          marks = []
458          for p, (a, b) in zip(pairs, spans):
459              if p.get("marker"):
460                  _, mk = _marker_for_context(
461                      (p["marker"], tok.encode(p["marker"],
462                                               add_special_tokens=False)),
463                      ch["ids"], b)
464                  marks.append(mk)
465              else:
466                  marks.append(None)
467          try:
468              rec = await _rpc_async({"op": "delete_spans", "ids": ch["ids"],
469                                      "spans": spans, "skip_blocks": 0, ...})
470              if rec.get("status") != "ok":
471                  raise RuntimeError(rec.get("error"))
472              compact = rec.get("compact_ids") or []
475              shift_edits = [(p["A"], p["B"], len(m) if m else 0)
476                             for p, m in zip(pairs, marks)]
477              if compact:
478                  ch["ids"] = list(compact)
479                  for ref2, (a2, b2) in list(ch["labels"].items()):
480                      s = _shift_span(a2, b2, shift_edits)
481                      ...
486              await _fill_holes(compact, rec.get("hole_blocks"))
487              if (compact and rec.get("cached_full_blocks", 0)
488                      < rec.get("compact_full_blocks", 0)):
489                  await _mini_prefill(compact)
490              for p in pairs:
491                  deleted.append({"cache_reference": p["ref"], ...})
499          except Exception as e:
500              for p in items:
501                  errors.append({"cache_reference": p["ref"],
502                                 "error": repr(e)})
503      _REGISTRY.persist(sid)
504      return deleted, errors
```
| 变量 | 含义 |
|---|---|
| `pend` | 取出的全部队列项（队列已清空） |
| `groups` | **按 chain_ts 分组**——不同链的删除不能混在一场手术 |
| `cts` / `items` | 组键（链 ts）/ 该组的项 |
| `ch` | 凭 ts 找回的链（None=链已淘汰 → 451 安全跳过） |
| `has_marker` | 有任何墓碑项吗（决定要不要加载 tokenizer） |
| `p` | 单个 pending 项 |

- 458-466：**重建墓碑 token**——入队时只存了文本（`marker` 字段），flush 时重新 encode + 语境修正（此刻的链状态才是修正依据）
- 467-499：每组一场合并手术，结构与 6.3 相同；**整个组 try/except**——失败组计 errors 丢弃，HTTP 仍 200（错误对调用方透明）

## 8. `_mini_prefill(ids)`（507-513 行）与 `_get_engine_client(request)`（516-528 行）

```python
507  async def _mini_prefill(ids):
508      from vllm import SamplingParams
509      eng = _get_engine_client()
510      async for _ in eng.generate({"prompt_token_ids": list(ids)},
511                                  SamplingParams(temperature=0, max_tokens=1),
512                                  f"ce-mini-{uuid.uuid4().hex[:8]}"):
513          pass
```
**借道正常推理做精确计算**：token 流喂引擎、只生成 1 个 token——沿途全部块的 KV 被引擎**顺带算出并注册**（含 mamba 快照在请求结束时落地）。`uuid` 请求 id 防碰撞。**调用方**：_fill_holes / W 窗口补算 / repair_tail / verify 端点。

```python
516  def _get_engine_client(request=None):
517      state = request.app.state if request is not None else _APP_STATE
520      c = getattr(state, "engine_client", None)
521      if c is not None:
522          return c
523      for name in ("openai_serving_chat", "openai_serving_completion",
524                   "anthropic_serving_messages"):
525          c = getattr(getattr(state, name, None), "engine_client", None)
526          if c is not None:
527              return c
528      raise RuntimeError("engine client not reachable from app.state")
```
**四级找引擎客户端**：request 带 state 就用；否则模块级 _APP_STATE（中间件存过）；state 上直接有 `engine_client` 最好；没有就翻三个 serving 对象的属性。vLLM 版本差异下引擎客户端挂的位置不同——全试一遍。**调用方**：_mini_prefill / _chat_with_cache_edit / verify 端点。

## 9. 定位孪生（532-555 行）

### `_find_occurrence(text, content, n)`（532-539 行）

> **输入**：`text` 渲染全文；`content` 标签内容；`n` 出现序号（1-based）
> **输出**：第 n 次出现的起始下标；不足返回 -1
> **调用方**：_chat_with_cache_edit 675/681 行

```python
533      pos = -1
534      for _ in range(n):
535          pos = text.find(content, pos + 1)
536          if pos < 0:
537              return -1
538      return pos
```
| 变量 | 含义 |
|---|---|
| `pos` | find 游标——**`pos+1` 步进保证含重叠出现**（与 materialize 的 occurrence v2 计数同构——双实现红线） |

### `_shift_span(a, b, edits)`（542-555 行）

session_state.shift_span 的**逐位同构孪生**（两份实现由对拍单测守护）。为什么两份：session_state 是纯逻辑模块（测试直接用），serving 是 asyncio 环境——但语义必须完全一致。

## 10. `_chat_with_cache_edit(request, body)`（558-734 行）★七步流水线

> **输入**：`request`——HTTP 请求（FastAPI Request）；`body`——解析后的 JSON dict
> **输出**：响应 dict（非流式）/ StreamingResponse（流式）/ `_err(...)` 错误 dict
> **调用方**：中间件 cache_edit_chat_mw（第 7 册 1061 行）

### 第 0 步：解析扩展字段（565-585 行）

```python
565      labels = body.get("cache_labels") or []
566      edits = body.get("cache_edits") or []
567      window = int(body.get("window_blocks") or 0)
568      sid = body.get("session_id") or "default"
569      model = body.get("model") or "default"
570      tombstone = bool(body.get("tombstone"))
573      d_flag = body.get("defer")
574      if d_flag is None:
575          defer = _LAZY_THRESHOLD > 0 and window == 0
576      else:
577          defer = bool(d_flag) and window == 0
580      del_edits = [e for e in edits if e.get("type") != "flush"]
581      flush_req = any(e.get("type") == "flush" for e in edits)
583      mt = body.get("max_tokens")
584      max_tokens = int(mt) if mt else None
585      temperature = float(body.get("temperature", 0.0))
```
| 变量 | 含义 |
|---|---|
| `labels` / `edits` / `window` / `sid` | 显式标签 / 指令 / W 窗口 / 会话 id |
| `tombstone` / `defer` | 墓碑开关 / 延迟开关（573-577 三态：没传→跟随服务配置；传了→请求覆盖；W 窗口恒立即） |
| `del_edits` / `flush_req` | **指令分流**：delete 类 / 是否有 flush（flush 单独处理且在 delete 之后） |
| `max_tokens` / `temperature` | 生成参数（未传 max_tokens = None = 不限制） |

### 第 1 步：内联删除（589-604 行）

```python
589      deleted, deferred, flushed, edit_errors = [], [], [], []
590      if del_edits:
591          try:
592              rec = await _apply_edits(del_edits, sid, window,
593                                       tombstone=tombstone, defer=defer)
594              deleted = rec["deleted"]
595              deferred = rec.get("deferred") or []
596              edit_errors += rec.get("errors") or []
597          except LookupError as e:
598              msg = str(e)
599              return _err(409 if "already deleted" in msg else 404, msg)
600          except ValueError as e:
601              return _err(400, str(e))
602          except RuntimeError as e:
603              return _err(409, str(e))
```
异常→HTTP 映射：LookupError 且消息含 "already deleted" → **409**；否则 404；ValueError → 400；RuntimeError（手术失败/缓存淘汰）→ **409**（冲突态不是内部错误）。

### 第 1b 步：flush（608-613 行）

```python
608      if flush_req:
609          try:
610              flushed, ferrs = await _flush_pending(sid)
611              edit_errors += ferrs
612          except Exception as e:
613              edit_errors.append({"error": repr(e)})
```
**尽力而为**：失败只进 edit_errors，HTTP 不变（后续仍 200）。

### 第 1c 步：托管物化（620-630 行）

```python
620      msgs_eff = body.get("messages") or []
621      if materialize.is_managed(msgs_eff):
622          try:
623              msgs_eff, auto_labels = materialize.materialize(
624                  msgs_eff, tools=body.get("tools"),
625                  substitutions=_REGISTRY.deleted_substitutions(sid))
626          except ValueError as e:
627              return _err(400, str(e))
630          labels = materialize.merge_labels(auto_labels, labels)
```
| 变量 | 含义 |
|---|---|
| `msgs_eff` | **有效消息**——物化前的原始块数组 / 物化后的字符串消息（同名重赋值） |
| `auto_labels` | 服务端自动标签 |

**在删除之后执行**——本请求刚删的 ref 即刻在 subst 表里 → 物化马上替换（与旧契约"删除后修剪重发"逐字同构）。

### 第 2 步：渲染（634-643 行）

```python
634      tok = _get_tokenizer(model)
636      ctk = body.get("chat_template_kwargs") or {}
637      text = tok.apply_chat_template(msgs_eff,
638                                     tokenize=False,
639                                     add_generation_prompt=True,
640                                     **ctk)
643      ids = tok.encode(text, add_special_tokens=False)
```
| 变量 | 含义 |
|---|---|
| `ctk` | 模板参数透传（如 enable_thinking） |
| `text` | 渲染出的完整提示文本 |
| `ids` | **token 流**（链的本体） |

### 第 3 步：span 定位（650-688 行）——TTFT 优化所在

```python
650      _tok_starts = None
652      def _tok_idx(char_pos):
655          nonlocal _tok_starts
656          if _tok_starts is None:
657              try:
658                  enc = tok(text, add_special_tokens=False,
659                            return_offsets_mapping=True)
660                  _tok_starts = [o[0] for o in enc["offset_mapping"]]
661              except Exception:
662                  _tok_starts = False
663          if _tok_starts is False:
664              return len(tok.encode(text[:char_pos],
665                                      add_special_tokens=False))
666          import bisect
667          return bisect.bisect_left(_tok_starts, char_pos)
669      spans = {}
670      for lb in labels:
671          ref, content = lb.get("cache_reference"), lb.get("content")
672          if not ref or content is None:
673              return _err(400, "cache_label needs cache_reference and content")
674          occurrence = int(lb.get("occurrence") or 1)
675          pos = _find_occurrence(text, content, occurrence)
676          if pos < 0:
679              stripped = content.rstrip()
680              if stripped and stripped != content:
681                  pos = _find_occurrence(text, stripped, occurrence)
682                  if pos >= 0:
683                      content = stripped
684          if pos < 0:
685              return _err(400, f"label {ref!r} content not found verbatim ...")
688          spans[ref] = (_tok_idx(pos), _tok_idx(pos + len(content)))
```
| 变量 | 含义 |
|---|---|
| `_tok_starts` | **闭包缓存**：全文一次编码的每个 token 起始字符位（`None`=没算过；`False`=tokenizer 不支持 offsets→降级） |
| `_tok_idx` | 内嵌函数：字符位置 → token 偏移。bisect 版 O(logN)；降级版逐次前缀编码 O(N) |
| `spans` | {ref: (token起点, token终点)}——**登记账本的最终坐标** |
| `lb` / `ref` / `content` / `occurrence` | 单条标签 / 引用 / 段文本 / 出现序号 |
| `pos` | 字符位置 |
| `stripped` | rstrip 后的内容（**模板 strip 兜底**：末段标签的尾 `\n` 不在渲染文本里，降级再找一次） |

性能注释（646-649 行）：旧法逐标签两次前缀编码，23K token×5 标签曾耗 ~300ms；新法全文一次 + 二分。

### 第 4 步：生成（691-708 行）

```python
691      from vllm import SamplingParams
692      eng = _get_engine_client(request)
693      rid = f"chatce-{uuid.uuid4().hex[:12]}"
694      sampling = SamplingParams(temperature=temperature, max_tokens=max_tokens)
696      if body.get("stream"):
697          return _stream_chat_response(eng, rid, ids, spans, sid, model,
698                                       sampling, deleted, deferred, flushed,
699                                       edit_errors)
701      out_text, cached, n_gen = "", 0, 0
702      async for out in eng.generate(
703              {"prompt_token_ids": ids}, sampling, rid):
704          if out.outputs:
705              out_text = out.outputs[0].text
706              n_gen = len(out.outputs[0].token_ids)
707          cached = max(cached, _read_cached(out))
```
| 变量 | 含义 |
|---|---|
| `rid` / `sampling` | 请求 id / 采样参数 |
| `out` | 每个生成步的输出块（`async for` 消费流） |
| `out_text` / `n_gen` / `cached` | 累积文本 / 生成 token 数 / 命中数（`max` 取全程最大——vLLM 分段上报） |

### 第 5 步：注册链 + 响应（711-734 行）

```python
712      _register_chain(sid, ids, spans)
713      return {
714          "id": rid, "object": "chat.completion", ...
717          "choices": [{"index": 0, "finish_reason": "stop",
718                       "message": {"role": "assistant", "content": out_text}}],
718          "usage": {"prompt_tokens": len(ids), ...
721                    "cached_tokens": cached,
722                    "recomputed_tokens": len(ids) - cached,
723                    "cache_deleted_input_tokens": sum(d["tokens"] for d in deleted),
725                    "deleted": deleted, "deferred": deferred, ...
732                    "edit_errors": edit_errors},
733          "cache_labels_registered": list(spans.keys()),
734      }
```
标准 OpenAI 形状 + usage 扩展字段（你上一轮问过的那些）。`cache_labels_registered = list(spans.keys())`——本轮登记的可删引用。

## 11. `_stream_chat_response(...)`（737-819 行）★流式

> **输入**：eng/rid/ids/spans/sid/model/sampling + 四个回执列表　**输出**：StreamingResponse
> **调用方**：_chat_with_cache_edit 697 行

```python
751      deferred, flushed = deferred or [], flushed or []
752      edit_errors = edit_errors or []
754      async def gen():
755          base = {"id": rid, "object": "chat.completion.chunk",
756                  "created": int(time.time()), "model": model}
757          out_text, cached, n_gen, finish = "", 0, 0, None
759          def sse(obj):
760              return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"
763          yield sse({**base, "choices": [{"index": 0,
764                     "delta": {"role": "assistant", "content": ""},
765                     "finish_reason": None}]})
766          try:
767              async for out in eng.generate({"prompt_token_ids": ids},
768                                            sampling, rid):
769                  cached = max(cached, _read_cached(out))
770                  if not out.outputs:
771                      continue
772                  o = out.outputs[0]
773                  n_gen = len(o.token_ids)
774                  if o.text.startswith(out_text):
775                      delta = o.text[len(out_text):]
776                  else:
777                      delta = o.text
778                  out_text = o.text
779                  if delta:
780                      yield sse({**base, "choices": [{"index": 0,
781                                 "delta": {"content": delta}, ...}]})
784                  if o.finish_reason:
785                      finish = o.finish_reason
786                      break
787              if finish is None:
788                  finish = "stop"
790              yield sse({**base, "choices": [{"index": 0, "delta": {},
791                         "finish_reason": finish}]})
793              yield sse({**base, "choices": [], "usage": { ...全部扩展字段... }})
810              yield "data: [DONE]\n\n"
811          except Exception as e:
812              print(f"[cache-edit-serve] stream {rid} aborted: {e!r}", flush=True)
815          finally:
816              _register_chain(sid, ids, spans)
818      return StreamingResponse(gen(), media_type="text/event-stream",
819                               headers={"Cache-Control": "no-cache"})
```
| 变量 | 含义 |
|---|---|
| `gen()` | **异步生成器**——SSE 帧的产源（StreamingResponse 逐帧消费它） |
| `base` | 每帧共有的头部字段 |
| `sse(obj)` | 内嵌函数：dict → SSE 帧文本（`data: {json}\n\n`） |
| `o` | 当前输出块 |
| `delta` | **增量 = 累积文本的尾部差分**（vLLM 的 `o.text` 是累积的；774 `startswith` 判断正常增长，异常收缩则 777 全量重发） |
| `finish` | 结束原因 |

四个关键行为：
1. **首帧** role delta（OpenAI 惯例，763-765）
2. **usage 尾帧始终下发**（793，choices=[] + 全部扩展字段）——cache-edit 客户端靠命中数调度，比 OpenAI 的 include_usage 更宽松
3. **异常：不发 [DONE] 直接断流**（811-812）——客户端以流异常终止感知错误
4. **链注册放 finally**（815-816）——客户端提前断开也保留账本（后续删除按"链块缺失"安全降级 409）——**账本健壮性优先于请求完整性**

## 12. 三个小工具（822-839 行）

```python
822  def _read_cached(out):
824      v = getattr(out, "num_cached_tokens", None)
825      if v:
826          return int(v)
827      m = getattr(out, "metrics", None)
828      v = getattr(m, "num_cached_tokens", None)
829      return int(v) if v else 0
```
读 RequestOutput 的命中数：直接属性优先，metrics 兜底（vLLM 版本差异）。

```python
832  def _err(code, msg):
833      return {"error": {"message": msg, "type": "cache_edit_error",
834                      "code": code},
835              "status_code": code}
838  def _is_err(x):
839      return isinstance(x, dict) and "status_code" in x
```
`_err` 造**带状态码的错误 dict**（不是直接抛）；`_is_err` 判断"这个返回值是不是错误"——中间件靠它决定回 4xx 还是 200（第 7 册 1065-1067 行）。
