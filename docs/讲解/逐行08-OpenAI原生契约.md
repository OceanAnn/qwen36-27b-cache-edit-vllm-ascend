# 逐行精讲 08：OpenAI 原生契约与先答后删

> ⚠ **契约已演进（multi-instance-cache-edit）**：`cache_edits` / `text_id` /
> `summary`、404/409、注册表式 ref 解析均已退役——现行删除指令 = 消息上的
> `cache_control: "delete"` 在位标记（三挂法），现行管线 = 三态分类 +
> 共享账本 + 追平手术。**现行架构逐行讲解见第 10 讲**；本讲中
> **仍然准确**的部分：归一化层（normalize_openai 全部翻译规则，零改动
> 服役）、渲染字节对齐论证、先答后删时序。以下为历史版本内容。

> 配套概念版：第 8 讲。本次改动跨 3 个源文件 + 2 个测试文件，全部属于
> "cache-edit-openai-native" 特性。
> 头号约束依然没变：**物化产出的文本必须和缓存链逐字节一致**——本讲的
> 归一化层为此选择了"先转内部形态、再走既有机器"的路线，而不是另起炉灶。

## 0. 本次改动全景

```
改动文件（3 个源文件 + 2 个测试；侵入式栈内完整仓库路径）：
  vllm/entrypoints/openai/cache_edit/materialize.py   +135 行  归一化层
  vllm/entrypoints/openai/cache_edit/flow.py          ~150 行  时序层
  vllm/entrypoints/openai/chat_completion/protocol.py +5 行    请求模型
  test_materialize_openai.py（本地）                   新增     归一化对拍单测（11 项）
  test_openai_contract.py（容器内跑）                   新增     端到端冒烟（27 项）

路径换算：容器内 = /vllm-workspace/vllm/ + 上述路径；本仓库 clone =
overlay/vllm/ + 上述路径（详见逐行09 §0.0）。插件侧孪生 =
api-optimize/cache_edit_plugin/materialize.py——§1 的行号引用插件版
（与侵入版逐字节一致），§2 的行号引用侵入版 flow.py。

调用关系（一图看懂数据流）：
  POST /v1/chat/completions
    └ api_router → is_cache_edit_request(request)         ← ① 分流判据
        └ handle_chat(serving_chat, request)
            ├ ② sid = cache_edit_id or session_id         ← 会话键
            ├ ③ 删除指令预校验（只读）                      ← 404/409 快速失败
            ├ ④ materialize.is_managed → normalize_openai ← 归一化（本讲 §1）
            │    └ 内部块形态 → 序列化 + 自动标签（第 3 讲的原机器，零改动）
            ├ ⑤ 渲染 prompt → 标签 span 定位
            ├ ⑥ eng.generate(...)                          ← 先答！
            ├ ⑦ _register_chain(sid, ids, spans)           ← 注册当前链
            ├ ⑧ _apply_edits(...)                          ← 后删！手术在此
            └ ⑨ usage.prompt_tokens_details.cache_deleted_input_tokens
```

一句话总结时序变化：**老代码在 ④ 之前做手术（先删后答），新代码把手术
挪到 ⑥ 之后的 ⑧（先答后删）**。物化、渲染、生成、注册的代码一行没动。

---

## 1. materialize.py：OpenAI 归一化层（111-290 行）

### 1.1 `is_managed` 的扩展（69-87 行）

```python
79      for m in messages or []:
80          if not isinstance(m, dict):
81              continue
82          if isinstance(m.get("content"), list):
83              return True
84          if (m.get("role") == "tool" or m.get("tool_calls")
85                  or m.get("text_id") is not None):
86              return True
87      return False
```

| 变量 | 含义 |
|---|---|
| `m` | 单条消息 dict |
| `content` | 消息内容——str / 块数组 / None（assistant 纯工具调用） |

- 82-83 行是**原有的判定**：content 是块数组 → 托管管线（第 3 讲讲过的
  "jinja 没法直接渲染块数组"问题）。
- 84-86 行是**本次新增的三个信号**：
  - `role == "tool"`：OpenAI 的工具结果消息。它必须走托管管线，因为
    删除它的唯一途径是物化时把 `tool_call_id` 注册成段 ID；
  - `tool_calls`：assistant 的工具调用列表。带了它的消息必须经物化
    才能获得与生产轨迹一致的 hermes 渲染；
  - `text_id is not None`：消息级简写形态（见 1.5）。
- **设计要点**：纯字符串聊天（既无 tool 也无 text_id）依然返回 False →
  走 inline-only 旧路径，**原生流量零影响**——这就是冒烟 S0 验证的东西。

### 1.2 `is_openai_native`（111-126 行）——归一化的触发器

```python
115     for m in messages or []:
116         if not isinstance(m, dict):
117             continue
118         if (m.get("role") == "tool" or m.get("tool_calls")
119                 or m.get("text_id") is not None):
120             return True
121         c = m.get("content")
122         if isinstance(c, list) and any(
123                 isinstance(b, dict) and b.get("text_id") is not None
124                 for b in c):
125             return True
126     return False
```

- 和 `is_managed` 看似重复，**职责不同**：`is_managed` 在 flow.py 里决定
  "走不走托管管线"（管线路由）；`is_openai_native` 在 materialize **内部**
  决定"要不要做形态转换"（转换触发）。前者宽松（块数组就算托管），后者
  只认 OpenAI 专有信号。
- 121-125 行是踩坑后补的：**块级 text_id 藏在 parts 数组里面**——
  `{"type":"text","text_id":"note_01",...}` 的消息本身没有 text_id 字段，
  不扫 parts 就会漏判 → 归一化不触发 → text_id 被旧循环当普通 text 块
  丢掉（渲染正常但**没打标**，删不掉）。这是 11 项单测里 3 个 FAIL
  教会我的。

### 1.3 `_tc_input`（129-137 行）——参数容错解析

```python
132     if isinstance(raw, str):
133         try:
134             return json.loads(raw)
135         except Exception:
136             return raw
137     return raw
```

- OpenAI 协议里 `tool_calls[].function.arguments` 是 **JSON 字符串**
  （`"{\"k\":\"vip\"}"`），而内部 tool_use 块的 `input` 是 **dict**。
  这里做 str→dict 的解析。
- 135-136 行解析失败**保留原值**：和第 3 讲 `_serialize_assistant` 的
  宽容语义逐字一致——那边 `json.loads` 失败也是把原值塞进
  `{"name":..., "arguments": raw}`。**两个入口必须同样宽容**，否则同一
  个畸形调用从两种客户端形态进来会渲染出不同的文本 → 字节对齐破。
- 137 行：本来就是 dict（有些客户端直接发对象）→ 原样通过。

### 1.4 `normalize_tools`（140-153 行）——工具 schema 还原

```python
144     for t in tools or []:
145         if (isinstance(t, dict) and t.get("type") == "function"
146                 and isinstance(t.get("function"), dict)):
147             fn = t["function"]
148             out.append({"name": fn.get("name"),
149                         "description": fn.get("description", ""),
150                         "input_schema": fn.get("parameters", {})})
151         else:
152             out.append(t)
153     return out
```

- OpenAI 的工具 schema 长这样：
  `{"type":"function","function":{"name","description","parameters"}}`；
  Claude 的长这样：`{"name","description","input_schema"}`。
- 145-150 行做形状转换 + **字段名映射**（parameters→input_schema）。
- 为什么要转？——tools 会被 `_tools_text` 烘焙进 system 消息文本
  （第 3 讲 60-61 行）。**烘焙文本是 token 的一部分**：如果 OpenAI 形态
  直接 json.dumps，和 Claude 形态的烘焙文本就是两个字符串 → 同一工具集
  两种客户端形态产生不同 prompt → 缓存链分叉。转换后两边产出**逐字节
  相同**的烘焙文本（单测 test_tools_parity 守护）。
- 151-152 行：非 OpenAI 形态（已经是 Claude 形态）原样通过——幂等。

### 1.5 `normalize_openai`（156-269 行）——主转换器

> **输入**：OpenAI 原生 messages 列表
> **输出**：内部块形态 messages 列表（同 content 同字节数，非信号消息原样）
> **核心思想**：不做新机器，只做**形态翻译**——翻译完交给第 3 讲的既有
> 物化机器，序列化/替换/occurrence 语义零改动。

```python
171     if not is_openai_native(messages):
172         return messages
```

- 幂等闸门：无 OpenAI 信号 → 原样返回。Anthropic 块形态、纯字符串
  都从这直接出去（保证老客户端零影响）。

```python
173     out = []
174     pending = []      # 连续 role:"tool" → 合并进后续 user 消息
```

- `pending` 是整个函数最有意思的状态：**连续的 role:"tool" 消息要攒起来
  合并进下一条 user 消息**。为什么？生产轨迹的 Anthropic 形态里，工具
  结果和新问题是**同一条 user 消息**里的两个块（`[tool_result, text]`），
  渲染成一个 `<|im_start|>user...<|im_end|>` 信封。OpenAI 把它们拆成了
  两条消息（tool 一条、user 一条）。不合并 → 两个信封 → **token 序列
  和老形态不一致** → 对拍基线断裂。合并规则 = "把拆开的拼回去"。

```python
176     def _tool_blocks():
177         return [{"type": "tool_result",
178                  "tool_use_id": t.get("tool_call_id"),
179                  "content": t.get("content") or ""}
180                 for t in pending]
```

- 攒着的 tool 消息 → 合成 tool_result 块。**注意 178 行的字段映射**：
  OpenAI 的 `tool_call_id` → 内部的 `tool_use_id`。`or ""` 防 None
  content（157 行 docstring：序列化时 `""` 也安全）。

**分支一：role == "tool"（186-190 行）**

```python
186         if role == "tool":
187             if not m.get("tool_call_id"):
188                 raise ValueError("role:tool message missing tool_call_id")
189             pending.append(m)
190             continue
```

- 187-188：没有 tool_call_id 的 tool 消息**立刻 400**（ValueError 会被
  flow 捕获转 400）。不静默丢弃——丢了这条消息，渲染文本少一段，
  客户端还以为删除能用。
- 189：不产出，只进 pending，等下一条消息决定它的归宿。

**分支二：assistant + tool_calls（191-212 行）**

```python
192             blocks = []
193             c = m.get("content")
194             if isinstance(c, str) and c:
195                 blocks.append({"type": "text", "text": c})
196             elif isinstance(c, list):
197                 blocks += [{"type": "text", "text": b.get("text", "")}
198                            for b in c
199                            if isinstance(b, dict)
200                            and b.get("type") == "text"]
201             for tc in m["tool_calls"]:
202                 if not isinstance(tc, dict) or not tc.get("id"):
203                     raise ValueError("tool_calls entry missing id")
204                 fn = tc.get("function") or {}
205                 blocks.append({"type": "tool_use", "id": tc["id"],
206                                "name": fn.get("name"),
207                                "input": _tc_input(fn.get("arguments"))})
```

- 194-200：assistant 的 content 有三种形态——非空字符串（→ 一个 text
  块）、块数组（→ 取 text 块）、None/""（纯工具调用轮，→ 不加 text
  块）。**text 块在前**，和 Anthropic 形态 `[text, tool_use]` 的块序
  一致。
- 201-203：tool_calls 逐个转 tool_use 块。**id 缺失 → 400**：没有 id
  就没法按 ID 删除，宁可不收。
- 204-207：`function` 字段拆包；`input` 走 1.3 的容错解析。

```python
208             if pending:      # 后继为 assistant：tool 消息独立成 user 消息
209                 out.append({"role": "user", "content": _tool_blocks()})
210                 pending = []
211             out.append({"role": "assistant", "content": blocks})
```

- 208-210：**如果 tool 消息后面直接跟 assistant**（模型看完结果直接回
  答，中间没有用户新消息），攒的 tool 块独立成一条 user 消息——这正是
  Anthropic 轨迹里的形态（user[tool_result] → assistant）。

**分支三：role == "user"（213-262 行）——最复杂的一段**

```python
214             mtid = m.get("text_id")
215             c = m.get("content")
```

- 先取两个东西：消息级 text_id（mtid）和 content。

**分支 3a：消息级简写（216-227 行）**

```python
216             if mtid is not None:
217                 if not isinstance(c, str):
218                     raise ValueError(
219                         "message-level text_id requires string content")
220                 if not isinstance(mtid, str) or not mtid:
221                     raise ValueError("text_id must be a non-empty string")
222                 blocks = (_tool_blocks() if pending else []) + \
223                     [{"type": "tool_result", "tool_use_id": mtid,
224                       "content": c}]
225                 pending = []
226                 out.append({"role": "user", "content": blocks})
227                 continue
```

- 217-221：两种非法形态报 400（parts 数组配消息级 text_id / 空 ID）。
- 222-224：**这是整个 text_id 设计的核心一招**——整条消息的文本直接
  **合成为一个 tool_result 块**（`tool_use_id = text_id`）。
  为什么合成 tool_result 而不是给 text 块加打标逻辑？因为 tool_result
  已经有全套机器：物化打标（164 行 segs 带 tid）、替换表按 ID 查、
  occurrence 计算、空壳保留、手术坐标……text_id 借用 tool_result 的
  躯壳 = **零新增机器**，两种 ID 体系（tool_call_id / text_id）在物化层
  之后完全同构。
- 222 行 `(_tool_blocks() if pending else []) +`：前面攒的 tool 块
  **拼在同一条消息里、排在前面**——还是那个"合并还原"规则。

**分支 3b：块级 text_id（228-251 行）**

```python
228             has_tid_part = isinstance(c, list) and any(
229                 isinstance(b, dict) and b.get("text_id") is not None
230                 for b in c)
231             if has_tid_part:
232                 blocks = _tool_blocks() if pending else []
233                 pending = []
234                 for b in c:
235                     if not isinstance(b, dict) or b.get("type") != "text":
236                         raise ValueError(
237                             "unsupported content part in user message "
238                             "(text only)")
239                     tid = b.get("text_id")
240                     if tid is not None:
241                         if not isinstance(tid, str) or not tid:
242                             raise ValueError(
243                                 "text_id must be a non-empty string")
244                         blocks.append({"type": "tool_result",
245                                        "tool_use_id": tid,
246                                        "content": b.get("text", "")})
247                     else:
248                         blocks.append({"type": "text",
249                                        "text": b.get("text", "")})
```

- 228-230：先扫一遍 parts 里**有没有** text_id——有才重建（没有的
  parts 消息走 261 行原样透传，避免无谓重建丢字段）。
- 235-238：user 的 parts 只认 text（图片等非文本 part 在托管路径就是
  400——和第 3 讲 `_check_blocks` 的哲学一致：静默丢弃不可接受）。
- 239-249：**逐 part 判定**：带 text_id 的 part → 合成 tool_result 块
  （244-246，同 3a 的设计）；不带的 → 普通 text 块。一条消息里混合
  "可删段 + 普通段"就这么支持。

**分支 3c：普通 user 消息 + 前面攒了 tool 块（252-260 行）**

```python
252             if pending:
253                 blocks = _tool_blocks()
254                 pending = []
255                 if isinstance(c, str):
256                     blocks.append({"type": "text", "text": c})
257                 elif isinstance(c, list):
258                     blocks += [b for b in c if isinstance(b, dict)]
259                 out.append({"role": "user", "content": blocks})
260                 continue
```

- 没有任何 text_id 信号，但前面有 tool 消息：把 tool 块 + 本消息内容
  （字符串→text 块；parts→原块）合成**一条** user 消息——"合并还原"
  规则的兜底分支。

```python
261             out.append(m)      # 无信号、无 pending：原样透传
```

- 纯字符串 user（或无 text_id 的 parts）不动它——走第 3 讲原有的
  字符串路径（`content + "\n"`），保持老行为逐字节不变。

**收尾（263-269 行）**

```python
263         if pending:          # system 等其他角色：先冲刷 tool 消息
264             out.append({"role": "user", "content": _tool_blocks()})
265             pending = []
266         out.append(m)
267     if pending:
268         out.append({"role": "user", "content": _tool_blocks()})
269     return out
```

- 263-266：system 等其他角色出现时先冲刷 pending（消息序列里混 system
  的防御分支）；267-268：消息列表以 tool 消息结尾（防御性——正常
  OpenAI 序列不会这样）也要冲出来，否则 tool 消息静默丢失。

### 1.6 `materialize` 入口的两行改动（288-290 行）

```python
288     msgs = normalize_openai(
289         [m for m in (messages or []) if isinstance(m, dict)])
290     tools = normalize_tools(tools)
```

- 288-289：原代码是 `msgs = [m for m in ...]`（只过滤非 dict）。现在
  过滤完直接过归一化——**调用方（flow.py）一行都不用改**就自动获得了
  OpenAI 支持。
- 290：tools 转换。整个归一化层对上层完全透明。

---

## 2. flow.py：先答后删的时序重排

> flow.py 是插件 serving.py 的侵入式孪生（第 6 讲概念版讲的"总装车间"
> 在侵入式栈里的对应物）。老结构：① 手术 → ② 物化 → ③ 渲染 →
> ④ 生成 → ⑤ 注册。新结构：① 预校验 → ② 物化 → ③ 渲染 →
> ④ 生成 → ⑤ 注册 → ⑥ 手术 → ⑦ 回执。

### 2.1 `is_cache_edit_request`（443-448 行）

```python
445     return any(getattr(request, f, None)
446                for f in ("cache_labels", "cache_edits", "session_id",
447                          "cache_edit_id"))
```

- 446-447：分流判据加上 `cache_edit_id`。不加的话，**只带 cache_edit_id
  的正常轮（OpenAI 契约的最小请求）根本进不了这个 handler**——请求会
  走原生 vLLM 路径，物化不发生，text_id/tool_call_id 永远不会被注册。

### 2.2 会话键解析（468 行）

```python
468     sid = request.cache_edit_id or request.session_id or "default"
```

- 一行完成字段更名：`cache_edit_id` 优先，老 `session_id` 继续有效
  （旧客户端/老测试零迁移），都没有用 "default"（单会话缺省）。

### 2.3 预校验块（494-527 行）——老"1) 内联删除"的替代

```python
494     # 1) 删除指令预校验（只读，快速失败——不耗 token）。手术本体移至生成
495     #    完成后执行（先答后删契约：...）。校验口径与
496     #    _apply_edits 一致（类型/引用/批内重复/summary/追踪态）。
498     if del_edits:
499         for e in del_edits:
500             bad = e.get("type") if isinstance(e, dict) else e
501             if not isinstance(e, dict) or e.get("type") != "delete":
502                 return _err(400, f"unsupported edit type {bad!r}")
503             if not e.get("cache_reference"):
504                 return _err(400, "edit needs cache_reference")
```

- 500-502：type 不是 "delete" → 400。`bad` 的三目写法是为了 e 不是
  dict 时也能打印出有用的错误（`e.get` 会炸）。
- 503-504：没有 cache_reference → 400。

```python
505             s = e.get("summary")
506             if s is not None:
507                 if not isinstance(s, str) or not s.strip():
508                     return _err(400, ...)
511                 if len(s) > _SUMMARY_MAX:
512                     return _err(400, ...)
```

- 505-514：summary 的两个校验（非空字符串 / ≤500 字）。**必须搬到这里
  提前做**：老代码这些校验在手术时（生成前）做；现在手术在生成后，如果
  参数错误到那时才发现，回答已经生成完了却只能给 400——客户端白等。
  预校验 = "把所有能提前发现的错误都提前"。

```python
515         refs = [e["cache_reference"] for e in del_edits]
516         if len(set(refs)) != len(refs):
517             return _err(400, "duplicate cache_reference in edits")
518         try:
519             _REGISTRY.resolve_refs(sid, refs)
520         except KeyError as e2:
521             missing = e2.args[0]
522             gone = _REGISTRY.is_deleted(sid, missing)
523             return _err(409 if gone else 404,
524                         f"cache_reference {missing!r} not tracked"
525                         + (" (already deleted?)" if gone else ""))
526         except ValueError as e2:
527             return _err(400, str(e2))
```

- 515-517：批内重复 ref → 400（同一批删两次同一个 ID 是协议错误）。
- 519：**只读解析**。`resolve_refs` 是账本的只读查询（第 2 讲 149-164
  行：遍历会话各链的 labels，找每个 ref 的最新坐标）——**它不改任何
  状态**，这就是"预校验"和"真删除"能分离的关键。对比：真正删除用的
  `claim_refs`（166 行起）会原子地摘标签 + 记 deleted——那个必须留在
  手术时做。
- 520-525：ref 找不到 → **404（从未注册）或 409（已删过）**——区分
  依据是账本的 deleted 表（`is_deleted`）。冒烟 S4/S5 验证的就是这两行。
- 526-527：refs 跨多条链 → 400（账本语义歧义，见第 2 讲 resolve_refs
  的 162-163 行）。

### 2.4 生成 → 注册 → 手术（600-664 行，非流式路径）

```python
600     if request.stream:
601         return _stream_chat_response(eng, rid, ids, spans, sid, model,
602                                      sampling, del_edits, window, tombstone,
603                                      defer, flush_req)
```

- 600-603：流式分支的**参数变化**最能说明问题——老代码传的是已经算好的
  `deleted, deferred, flushed, edit_errors`（手术结果的回执）；新代码传
  `del_edits, window, tombstone, defer, flush_req`（**手术的原料**）——
  因为此刻手术还没发生，手术要在流结束之后做（见 2.5）。

```python
605     out_text, cached, n_gen = "", 0, 0
606     async for out in eng.generate(           # ← 生成（先答）。此段零改动
...
617     _register_chain(sid, ids, spans)
```

- 617：**注册当前链**。注意顺序：**先注册、后手术**。为什么必须这样？
  删除的 claim 语义是"从所有链上摘掉这个 ref 的标签，取最新链的坐标"。
  先注册 → 当前请求的链是最新链 → claim 拿到的坐标就是**本轮 prompt 里
  的坐标** → 手术在本轮链上执行、后续标签平移，账本自洽。如果先手术
  后注册：claim 会拿到老链的坐标，而本轮注册又把已删 ref 的标签带回来
  （本轮 prompt 还含被删内容）→ 下一轮"复活"。

```python
620     # 6) 先答后删：生成完成后执行手术（预校验已过的运行期失败 → 回执 200）
621     deleted, deferred, flushed, edit_errors = [], [], [], []
622     if del_edits:
623         try:
624             rec = await _apply_edits(eng, del_edits, sid, window,
625                                      tombstone=tombstone, defer=defer)
...
628         except Exception as e:   # 生成后失败不得 5xx（契约：运行期失败→回执 200）
629             edit_errors.append({"error": str(e)})
```

- 624：手术本体——**和老代码一模一样的 `_apply_edits` 调用**，只是位置
  从"生成前"挪到了"生成后"。手术内部（claim → 压缩 → 注入 → 哈希注册
  → 记账）一行没改。
- 628：`except Exception`——踩坑点。首版写的是 `except (LookupError,
  ValueError, RuntimeError)`，实测引擎侧的 UTILITY 失败会以**裸
  Exception** 形式抛出（core.py:1480 的 failure_message 包装）→ 穿透
  捕获层 → 整个请求 500，回答都拿不到。生成已经完成的情况下**任何
  手术失败都不该把响应搞成 5xx**——错误进 edit_errors、HTTP 200，
  这就是接口文档"运行期失败计入回执"的语义。

### 2.5 回执嵌套（636-664 行）

```python
636     del_tok = sum(d["tokens"] for d in deleted)
...
646     # 契约字段（docs/cache-delete-api.md）：嵌套于
647     # prompt_tokens_details（OpenAI/vLLM 官方既有结构）；
648     # 顶层 cache_deleted_input_tokens 为兼容旧测试保留
650                   "prompt_tokens_details": {
651                       "cached_tokens": cached,
652                       "cache_deleted_input_tokens": del_tok},
653                   "cache_deleted_input_tokens": del_tok,
```

- 636：回执数字 = 各段删除 token 数之和。
- 650-652：**契约位置**——挂在 `prompt_tokens_details` 里。为什么选这：
  它是 OpenAI 官方 usage 的既有子对象（vLLM 0.25 的 `engine/protocol.py`
  115 行原生就有这个字段，`cached_tokens` 住里面）——挂进去 = "扩展官方
  既有结构"，而不是新增顶层键，评审面上改动最小。
- 653：顶层同名键**并存**——给现有测试工具留的兼容通道（冒烟 S2 同时
  校验两处相等）。将来要收窄成纯契约，删这行即可。
- 另一个隐蔽的好处：这个响应 dict 是 flow **手工构造**的（不走 pydantic
  的 UsageInfo 校验），所以嵌套字段不需要改任何 protocol 模型就能出现在
  响应里——**零协议层改动**。

### 2.6 `_stream_chat_response`（674-780 行）——流式版重排

```python
674 def _stream_chat_response(eng, rid, ids, spans, sid, model, sampling,
675                           del_edits=None, window=0, tombstone=False,
676                           defer=False, flush_req=False):
```

- 签名变化（原料而非成品，同 2.4 的 600-603 行）。

```python
700         out_text, cached, n_gen, finish = "", 0, 0, None
701         registered = False
```

- 701：**registered 标志位**——流式路径特有问题的解法。生成可能中途
  异常（客户端断开、引擎错误），此时 finally 兜底要注册账本（客户端
  断开也保留打标，下轮删除可用——老代码的语义），但**正常完成的路径
  上已经注册过了**，finally 再注册会重复。标志位保证"恰好一次"。

```python
723             _register_chain(sid, ids, spans)
724             registered = True
725             deleted, deferred, flushed, edit_errors = [], [], [], []
726             if del_edits:
727                 try:
728                     rec = await _apply_edits(...)
...
745             del_tok = sum(d["tokens"] for d in deleted)
746             # 终帧：finish_reason
747             yield sse({...finish...})
748             # usage 尾帧（始终下发；契约字段嵌套 + 兼容字段并存）
749             yield sse({**base, "choices": [], "usage": {
750                 ...
757                 "prompt_tokens_details": {
758                     "cached_tokens": cached,
759                     "cache_deleted_input_tokens": del_tok},
```

- 723-728：**注册 → 手术**（和非流式 617→620 同一个顺序，原因同 2.4）。
- 745-759：手术完成**之后**才 yield usage 尾帧——回执数字此刻才可知。
  注意对时延的影响方式：内容 chunk（增量）早就流完了，手术的 10-130ms
  只推迟 finish/usage 两帧——**首字和增量时延零影响**，这就是"先答后删"
  在流式下的实现方式。内容帧 → [手术] → finish 帧 → usage 帧 → [DONE]。
- 一个失败的坑：手术抛异常时（737 行 except Exception）不能不发
  [DONE]（客户端会把整轮当失败），所以异常路径也继续走到 usage 尾帧
  （edit_errors 携带原因）。

```python
775         finally:
776             if not registered:
777                 _register_chain(sid, ids, spans)
```

- 775-777：异常/断开兜底——只注册、不手术（整轮没完成，agent 会重发
  含 cache_edits 的请求，删除语义下轮补上）。

---

## 3. protocol.py：`cache_edit_id` 字段（274-283 行区域）

```python
279     session_id: str | None = None
280     # cache_edit_id：session_id 的契约名（OpenAI 最小改动接口）——
281     # 会话唯一标识，两者并存（cache_edit_id 优先），旧客户端零迁移。
282     cache_edit_id: str | None = None
```

- 就这 4 行：请求模型加一个可选字段。pydantic 校验层放行后，
  flow.py 445/468 行就能读到它。**上会评审的"请求新增 1 个顶层字段"
  在代码上就这么多。**

---

## 4. 测试体系：两个文件怎么分工

### test_materialize_openai.py（本地，11 项）

- **纯 Python 单测，不碰引擎**——测的是归一化层的**对拍等价性**：
  对同一内容，OpenAI 形态和内部块形态经 materialize 后产出必须**逐字节
  相同**（`test_parity_basic/subst_pure/subst_tombstone/multi_tool_merge/
  content_none/tools_parity` 六个对拍）。
- 三个 text_id 测试（block_level/message_level/subst）验证 1.5 节的
  合成 tool_result 设计。
- `test_errors`：5 种非法输入全部 ValueError（1.5 节标注的每个 raise）。
- `test_gates_and_idempotence`：纯字符串会话不进托管（老路径守护）+
  归一化幂等（跑两遍结果不变——171 行闸门的意义）。

### test_openai_contract.py（容器内，27 项）

- **端到端冒烟**，对着 8915 端口的真实服务发 HTTP 请求，每项对应本讲
  的一处代码：

| 冒烟项 | 验证的代码位置 |
|---|---|
| S0 纯 OpenAI 请求 200 | is_managed 返回 False → 走原生路径 |
| S1 自动注册 tool_call_id + note_01 | 1.5 归一化 + 1.6 入口 |
| S2 回答照常 + prompt 含被删内容 | 2.4 手术后移（生成时删除未生效） |
| S2 嵌套回执 | 2.5 的 650-652 |
| S3 压缩 + 一次性重算 + S3b 恢复命中 | 2.4 手术的摊销语义（见第 8 讲） |
| S4/S5 404/409 且无 choices | 2.3 的 519-525（生成前快速失败） |
| S6 消息级简写 | 1.5 分支 3a |
| S7 流式尾帧回执 | 2.6 的 745-759 |
| S8 幂等不复活 | 2.4 注册→手术顺序（617→620） |

---

## 5. 三个设计决策的"为什么"（面试级问题）

### Q1：为什么是"归一化"而不是直接渲染 OpenAI 消息？

直接渲染 = 让 vLLM 的 chat template 自己处理 tool_calls/role:tool →
产出**另一套 token 序列**（模板的 tool 信封 vs 我们的 hermes 烘焙文本）。
后果：① 和生产轨迹的缓存链对不上，对拍基线断裂；② 标签定位机制
（span 在渲染文本里逐字找）要针对模板输出重新实现。归一化 = 把
OpenAI 形态**翻译**成内部形态，第 3 讲的全部机器原样复用——两种
客户端形态、同一渲染、同一缓存链。代价只是 156-269 行的翻译器。

### Q2：为什么 text_id 要合成 tool_result 块？

见 1.5 分支 3a 的注解。一句话：tool_result 的躯壳里装着全套机器
（打标/替换/occurrence/空壳/手术坐标），text_id 借壳 = 零新增机器 =
零新增 bug 面。替代方案（给 text 块加打标分支）要在物化主循环、替换
逻辑、occurrence 三处各加一套 if——每处都是对拍基线的风险点。

### Q3：为什么必须"先注册后手术"？

见 2.4 的 617 行注解。顺序反了会出现"删除后标签复活"：先手术（claim
摘掉老链标签）→ 本轮注册又把带被删内容的 prompt 标签写回账本 → 下一轮
预校验 resolve_refs 又能找到这个 ref → 409 语义错乱。先注册 → claim
从最新链摘 → 手术平移其余标签 → 账本与压缩链同步。

---

## 附：调试中踩的三个坑（都进了代码注释/文档）

1. **块大小 1536**：Qwen3.6 是混合 Mamba 模型，align 模式块特大。
   测试数据不足 2 块 → 零命中 + 手术"fully evicted"假故障。冒烟数据
   现在按 ≥3 块构造（test_openai_contract.py 头部注释）。
2. **裸 Exception 穿透**：引擎 UTILITY 失败的异常类型不是 RuntimeError
   子类元组能覆盖的 → 生成后一律 `except Exception` → 回执 200。
3. **内容寻址污染**：块哈希只认内容不认会话——重跑测试用相同文本会
   互相命中，掩盖真问题。debug 脚本加随机 nonce（debug_af.py），
   冒烟的会话 ID 加 nonce。
