# 逐行精讲 03：`materialize.py`（214 行）

> 配套概念版：第 3 讲。本文件在 API 进程跑，纯文本处理，不碰引擎。
> 头号约束：产出的文本必须和"手术后的缓存链"**逐字节一致**——差 1 个 token 命中就归零。

## 0. 本文件全景

```
被调用关系：
  serving.py _chat_with_cache_edit（1c 物化步骤，621-630 行）
    ├ materialize.is_managed(messages)          ← 判别走不走托管管线
    ├ materialize.materialize(msgs, tools, substitutions)
    │     └ 内部调 _serialize_tool_result / _serialize_assistant /
    │            _tools_text / _check_blocks
    └ materialize.merge_labels(auto_labels, explicit_labels)

  另一个调用方（你测试体系里的"单一事实源"决策）：
  bench_lazy_delete.build_msgs（390 行）→ 也直接调 materialize()
    ——客户端与服务端共用同一个序列化实现，从结构上消灭双实现漂移
```

## 1. 序列化三件套

### `_serialize_tool_result(b)`（25-32 行）

> **输入**：`b`——一个 tool_result 块 dict，如 `{"type":"tool_result","tool_use_id":"x","content":...}`
> **输出**：str——这个块的内容文本
> **用途**：把三种可能的 content 归一成纯文本
> **调用方**：materialize 主循环 164 行

```python
26      c = b.get("content")
27      if isinstance(c, str):
28          return c
29      if isinstance(c, list):
30          return "".join(x.get("text", "") for x in c
31                         if x.get("type") == "text")
32      return json.dumps(c, ensure_ascii=False)
```
| 变量 | 含义 |
|---|---|
| `c` | 块的 content 字段——可能是 str / list / 其他任意 JSON |
| `x` | content 列表里的单个块 |

- `isinstance(c, str)`：字符串直接用
- `isinstance(c, list)`：块数组——**只拼 text 块**，非文本子块（图片）忽略；`"".join(...)` 空列表自然得 `""`
- 兜底 `json.dumps(c, ensure_ascii=False)`：其他类型（dict/number）转 JSON 文本。`ensure_ascii=False`：中文直接输出不转 \uXXXX（否则和测试侧序列化对不上）

### `_serialize_assistant(msg_or_blocks)`（35-57 行）

> **输入**：`msg_or_blocks`——assistant 消息 dict（取它的 content）或直接的块列表
> **输出**：str——这条消息的渲染文本
> **用途**：assistant 侧序列化（text + tool_call 标签）
> **调用方**：materialize 主循环 141-142 行；bench 侧同款

```python
37      blocks = (msg_or_blocks.get("content")
38                if isinstance(msg_or_blocks, dict) else msg_or_blocks) or []
39      if isinstance(blocks, str):
40          return blocks
```
| 变量 | 含义 |
|---|---|
| `blocks` | 统一成块列表（dict 取 content；直接就是列表用它；`or []` 把 None 也变空表） |

39-40：有些历史 assistant 消息 content 直接是字符串——原样返回。

```python
42      parts = []
43      for b in blocks:
44          t = b.get("type")
45          if t == "text":
46              parts.append(b.get("text", ""))
47          elif t == "tool_use":
48              raw = b.get("input")
49              try:
50                  args = json.loads(raw) if isinstance(raw, str) else raw
51              except Exception:
52                  args = raw
53              call = {"name": b.get("name"), "arguments": args}
54              parts.append(f"<tool_call>\n"
55                           f"{json.dumps(call, ensure_ascii=False)}\n"
56                           f"</tool_call>")
57      return "\n".join(p for p in parts if p)
```
| 变量 | 含义 |
|---|---|
| `parts` | 各块的渲染文本碎片 |
| `b` / `t` | 当前块 / 它的 type |
| `raw` | tool_use 的 input 原值（可能是 dict，也可能是 JSON 字符串） |
| `args` | 归一后的参数对象 |
| `call` | 组装成 `{"name":..., "arguments":...}` 的调用描述 |
| `p` | join 时的单个碎片 |

- 45-46：text 块直接收
- 47-56：**tool_use → Qwen 的 hermes 格式** `<tool_call>\n{json}\n</tool_call>`——这是模型 chat template 的既定格式，序列化必须逐字复刻（格式不对 = 和历史缓存分叉）
- 49-52：input 兼容两种形态——字符串就试着 `json.loads`（可能已是合法 JSON 文本），解析失败**原样用**（不丢数据）
- thinking 块**没有分支 = 跳过**（生产网关不回传 thinking 给下一轮，序列化必须同构）
- 57：`"\n".join(...)` 用**换行连接**碎片，`if p` 过滤空串

### `_tools_text(tools)`（60-61 行）

> **输入**：`tools`——body 里的工具 JSON schema 数组　**输出**：str
> **用途**：tools 烘焙成 system 文本（不让模板处理，保持与既有链位对齐）
> **调用方**：materialize 134-135 行

```python
61      return "# Tools (JSON schemas)\n" + json.dumps(tools, ensure_ascii=False)
```
固定头 + JSON 数组文本，一行。

## 2. 形态判别与防御（65-100 行）

### 模块级常量

```python
65  _KNOWN_USER_BLOCKS = ("text", "tool_result")
66  _KNOWN_ASST_BLOCKS = ("text", "tool_use", "thinking")
```
两份白名单——按角色区分 user/assistant 各自合法的块类型。

### `is_managed(messages)`（69-80 行）

> **输入**：`messages`——请求的 messages 字段　**输出**：bool
> **用途**：判别走托管管线还是旧的显式契约路径
> **调用方**：serving 621 行（`if materialize.is_managed(msgs_eff):`）

```python
77      for m in messages or []:
78          if isinstance(m, dict) and isinstance(m.get("content"), list):
79              return True
80      return False
```
| 变量 | 含义 |
|---|---|
| `m` | 单条消息 |

判定规则一句话：**任何一条消息的 content 是数组 → 托管**。`messages or []` 把 None 变空表。为什么块数组必须物化：原生 jinja 模板对块数组只能 `str(list)` 出垃圾文本。

### `_check_blocks(m)`（83-91 行）

> **输入**：`m`——一条块数组消息　**输出**：无（通过）/ 抛 ValueError（未知块）
> **用途**：白名单校验——**静默丢弃不可接受**
> **调用方**：materialize 148 行

```python
85      role = m.get("role")
86      known = _KNOWN_ASST_BLOCKS if role == "assistant" else _KNOWN_USER_BLOCKS
87      for b in m.get("content") or []:
88          if isinstance(b, dict) and b.get("type") not in known:
89              raise ValueError(
90                  f"unsupported block type {b.get('type')!r} in {role} "
91                  "message ...")
```
| 变量 | 含义 |
|---|---|
| `role` | 消息角色（选哪份白名单） |
| `known` | 该角色合法类型元组 |
| `b` | 单个块 |

`{b.get('type')!r}` 里的 `!r`：f-string 的 repr 转换——输出带引号（`'image'`），一眼看出是字符串值。这个 ValueError 会被 serving 626-628 行接住转成 HTTP 400。

### `merge_labels(auto_labels, explicit_labels)`（94-100 行）

> **输入**：两组标签列表（自动 + 显式）　**输出**：合并后的列表
> **用途**：显式覆盖同 ref 的自动标签；不在自动集的追加
> **调用方**：serving 630 行

```python
97      merged = {lb["cache_reference"]: lb for lb in (auto_labels or [])}
98      for lb in (explicit_labels or []):
99          merged[lb["cache_reference"]] = lb
100      return list(merged.values())
```
| 变量 | 含义 |
|---|---|
| `merged` | 以 cache_reference 为键的字典——**字典后面的覆盖前面的**，两行实现"显式优先" |

## 3. `materialize(messages, tools, substitutions)`（104-213 行）——主入口

> **输入**：
> - `messages`：chat 协议消息列表（首条可 system；user 块数组；assistant 块数组或字符串）
> - `tools`：body 的 tools（None 表示不带）
> - `substitutions`：`{ref: {"mode":"tombstone"|"pure", "tombstone_text":str}}`——已删引用的替换表（来自账本 subst，serving 625 行传入）
> **输出**：`(out_messages, labels)`——序列化后的消息列表 + 自动标签列表（标签与显式 cache_labels 同构）
> **调用方**：serving 623 行；bench_lazy_delete.build_msgs 407 行

### 3.1 准备（118-123 行）

```python
118      subst = substitutions or {}
119      msgs = [m for m in (messages or []) if isinstance(m, dict)]
120      out = []
121      seen_tid = set()
122      seg_marks = []     # (msg_idx, 段在消息 content 内偏移, txt, tid)
```
| 变量 | 类型 | 含义 |
|---|---|---|
| `subst` | dict | 替换表（None → 空表） |
| `msgs` | list | 只留 dict 形态的消息（过滤脏数据） |
| `out` | list | 输出消息列表（逐步填充） |
| `seen_tid` | set | 见过的 tool_use_id（**去重用**） |
| `seg_marks` | list | 可删除段的锚点四元组，第 7 步靠它生成标签 |

### 3.2 第一步：system 提取 + tools 烘焙（126-137 行）

```python
125      rest = msgs
126      sys_txt = None
127      if msgs and msgs[0].get("role") == "system":
128          c = msgs[0].get("content")
129          sys_txt = c if isinstance(c, str) else \
130              "\n".join(b.get("text", "") for b in c or []
131                        if isinstance(b, dict))
132          rest = msgs[1:]
133      if tools:
134          t = _tools_text(tools)
135          sys_txt = (sys_txt + "\n\n" + t) if sys_txt else t
136      if sys_txt is not None:
137          out.append({"role": "system", "content": sys_txt})
```
| 变量 | 含义 |
|---|---|
| `rest` | system 之后的消息（主循环处理它们） |
| `sys_txt` | system 文本（字符串 content 直取；块数组拼 text 块） |
| `c` | system 消息的 content |
| `t` | tools 文本（134 行，注意 `t` 在 145 行后另有含义——局部变量复用） |

133-135：**tools 追加到 system 尾部**（已有 system 就接 `\n\n`；没有就 tools 文本自己当 system）。

### 3.3 第二步：逐消息分类（139-147 行）

```python
139      for m in rest:
140          if m.get("role") == "assistant":
141              out.append({"role": "assistant",
142                          "content": _serialize_assistant(m)})
143              continue
144          c = m.get("content")
145          if isinstance(c, str):
146              out.append({"role": m.get("role") or "user", "content": c + "\n"})
147              continue
148          _check_blocks(m)
```
| 变量 | 含义 |
|---|---|
| `m` | 当前消息 |
| `c` | 当前消息 content |

- assistant → 序列化直通（3.1 节讲过的函数）
- **纯字符串 content → 原样 + 尾 `\n`**——与 bench 侧 build_msgs 约定逐字一致（模板会 strip 尾空白，所以渲染等价，但内部序列化约定统一）
- 块数组 → 先过白名单（148 行，图片块在这里 400）

### 3.4 第三步：段装配 + 块级替换（149-167 行）——核心

```python
149          segs, dropped_here = [], False
150          for b in c or []:
151              t = b.get("type")
152              if t == "tool_result":
153                  tid = b.get("tool_use_id")
154                  sub = subst.get(tid) if tid else None
155                  if sub is not None:
156                      dropped_here = True
157                      if sub.get("mode") == "tombstone" \
158                              and sub.get("tombstone_text"):
159                          segs.append([sub["tombstone_text"], None])
160                      continue
161                  segs.append([_serialize_tool_result(b) + "\n", tid])
162              elif t == "text":
163                  segs.append([b.get("text", "") + "\n", None])
```
| 变量 | 含义 |
|---|---|
| `segs` | 段列表，每段 `[文本, tool_use_id或None]`（**可变二元组用列表装**——后面要改段内文本） |
| `dropped_here` | 本消息**发生过删除**的标记（第 6 步空壳判定用） |
| `tid` | 这个 tool_result 块的引用 ID |
| `sub` | 替换表里这个 tid 的记录（None=没删过） |

分支逐个看：

- 152-161 **tool_result**：
  - 已删 + tombstone 模式（155-159）：**墓碑文本原位占位**。两个细节：① 段的 tid 是 `None`——它已删，不再可删/不再打标；② **不追加 `\n`**——被删 span 含原文本尾随 `\n`，手术替换链上墓碑文本（自带尾 `\n`）直连后续内容，这里必须同构
  - 已删 + pure 模式（156 + 160 的 continue）：**整块跳过**，只留 dropped_here 标记
  - 未删（161）：正常段 = `内容 + "\n"`，登记 tid
- 162-163 **text 块**：`文本 + "\n"`，tid=None（默认不可删）

### 3.5 第四步：首尾空白对齐（171-178 行）——差一个 token 的防线

```python
171          while segs and not segs[0][0].strip():
172              segs.pop(0)
173          if segs:
174              segs[0][0] = segs[0][0].lstrip()
175          while segs and not segs[-1][0].strip():
176              segs.pop()
177          if segs:
178              segs[-1][0] = segs[-1][0].rstrip()
```
- 171-172：从头部弹出"**纯空白段**"（`not txt.strip()` = 全是空白字符）
- 174：**首段 lstrip**（去前导空白）
- 175-178：尾部对称处理

**为什么**（血泪注释 167-170 行）：chat template 渲染时会 strip 整条消息 content 的首尾空白。若首段带前导 `\n` 注册标签，渲染文本里这个 `\n` 不存在 → **标签 span 提前一格** → 链与重发分叉 → mamba 门控放大成 0 命中。所以注册标签**前**把段修到与渲染文本逐字一致。

### 3.6 第五步：登记锚点 + seen_tid 去重（179-187 行）

```python
179          if segs:
180              off = 0
181              for txt, tid in segs:
182                  if tid and tid not in seen_tid:
183                      seen_tid.add(tid)
184                      seg_marks.append((len(out), off, txt, tid))
185                  off += len(txt)
186              out.append({"role": m.get("role") or "user",
187                          "content": "".join(txt for txt, _ in segs)})
```
| 变量 | 含义 |
|---|---|
| `off` | 段首在消息 content 内的**字符偏移**（逐段累加 len(txt)） |
| `txt` / `tid` | 解包出的段文本 / 段 ID（`_` = 忽略位） |
| `len(out)` | 消息在 out 列表里的下标（这条消息还没 append，所以恰好是它未来的位置） |

- 182-184：**同一 tool_use_id 只锚第一处**——重复 ID 的后续副本不可删（已知边界，tools_nest_dump 专门诊断）
- 184：四元组 `(消息下标, 消息内偏移, 段文本, tid)` 进锚点表
- 186-187：段拼成完整 content（`"".join`），消息进 out

### 3.7 第六步：空壳消息保留（188-192 行）

```python
188          elif dropped_here:
192              out.append({"role": m.get("role") or "user", "content": ""})
```
注意是 `elif`——**segs 非空走 179，segs 空且发生过删除才走这里**。整条消息的段全被删光时输出 content 为空串的消息占位：手术只删段文本不删 `<|im_start|>user...<|im_end|>` 壳，跳过消息会让序列分叉 → 命中崩到全重算（AMORTIZE：位置保留、内容删除）。

### 3.8 第七步：occurrence v2（194-213 行）——按渲染序计数

```python
197      SEP = "\x00"
198      full = SEP.join(m.get("content") or "" for m in out)
199      base, acc = [], 0
200      for m in out:
201          base.append(acc)
202          acc += len(m.get("content") or "") + len(SEP)
```
| 变量 | 含义 |
|---|---|
| `SEP` | `"\x00"`（NUL 字符）——标签文本里**不可能出现**，用它隔断跨消息匹配（等价于渲染文本里模板标记的隔断作用） |
| `full` | 全部消息 content 用 SEP 连接的全文 |
| `base` | 每条消息在 full 里的起始下标 |
| `acc` | 累加器（算 base 用） |

```python
203      labels = []
204      for mi, off, txt, tid in seg_marks:
205          own = base[mi] + off
206          cnt, p = 0, full.find(txt)
207          while 0 <= p < own:
208              cnt += 1
209              p = full.find(txt, p + 1)
210          lb = {"cache_reference": tid, "content": txt}
211          if cnt + 1 > 1:
212              lb["occurrence"] = cnt + 1
213          labels.append(lb)
214      return out, labels
```
| 变量 | 含义 |
|---|---|
| `mi` / `off` / `txt` / `tid` | 解包锚点四元组 |
| `own` | 本段在全文中的绝对起始位置（消息基址 + 消息内偏移） |
| `cnt` | **自己之前**该文本在全文的出现次数 |
| `p` | find 的游标（每次从 p+1 找——**含重叠出现**，与服务端 _find_occurrence 同步进） |
| `lb` | 一个标签 dict |

- 206-209 的循环：`full.find(txt)` 找第一次出现；`p+1` 步进保证重叠出现也数到（"aaaa" 里 "aa" 有 0/1/2 三处）；条件 `p < own` 只数**自己之前**的
- 211-212：`occurrence = cnt+1`（自己前面有 cnt 个，自己是第 cnt+1 个）；**只有 >1 才写字段**（默认 1 不写，省字节）
- 这套 v2 语义修复的是**前缀嵌套事故**：v1 按同内容标签计数，漏数嵌套出现 → 全部同内容标签锚点整体错位一位 → 删除全错靶 → 命中 0%

## 4. 全文件变量总表

| 变量 | 所在函数 | 一句话 |
|---|---|---|
| `b` / `c` / `x` | 序列化三件套 | 单个块 / content 字段 / content 子块 |
| `blocks` / `parts` / `raw` / `args` / `call` | _serialize_assistant | 块列表 / 文本碎片 / input 原值 / 归一参数 / 调用描述 |
| `known` / `role` | _check_blocks | 白名单 / 消息角色 |
| `merged` | merge_labels | ref→标签 的字典（后写覆盖=显式优先） |
| `subst` / `msgs` / `out` / `seen_tid` / `seg_marks` | materialize | 替换表 / 消息 / 输出 / ID去重 / 段锚点 |
| `rest` / `sys_txt` / `t` | 第一步 | 剩余消息 / system 文本 / tools 文本 |
| `segs` / `dropped_here` / `tid` / `sub` | 第三步 | 段列表 / 删除标记 / 引用ID / 替换记录 |
| `off` / `txt` | 第五步 | 段内偏移 / 段文本 |
| `SEP` / `full` / `base` / `acc` / `own` / `cnt` / `p` / `lb` | 第七步 | 分隔符 / 全文 / 消息基址表 / 累加器 / 自己的位置 / 前置出现数 / find游标 / 标签 |
