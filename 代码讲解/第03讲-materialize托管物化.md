# 第 3 讲：materialize.py —— 托管上下文物化层

> 对应文件：`cache_edit_plugin/materialize.py`（214 行）
> 前置知识：第 1 讲（链/命中机制）、第 2 讲（subst 替换表）
> 本讲地位：**"客户端零契约"模式的服务端实现**——把结构化 agent 消息变成可打标、可删除、可命中缓存的文本

---

## 3.1 这个文件解决什么问题：两种协议

### 旧契约（inline-only，第 6 讲详讲）

客户端要做一堆事：
- 自己把结构化消息**序列化**成模型能看的文本（tool_call 渲染等）
- 自己算 `cache_labels`（每段 content + occurrence 消歧）
- 删除后自己**修剪重发**（把被删段从 messages 里挖掉、按回执回填墓碑文本）

这是文档里说的"五规则契约"，客户端做错任何一条 → span 定位错 → 链与重发分叉 → 命中崩 0。

### 托管模式（server-managed-context，本文件）

客户端**零契约**：发自然的 OpenAI 风格结构化消息（user content = 块数组，含 `tool_result` 块；assistant 含 `tool_use` 块）+ 删除指令。**永远重发全量原始历史**，不做任何修剪。服务端包办：

1. **序列化**：结构化块 → 文本
2. **自动打标**：每个 tool_result 块自动生成标签（key 就是 `tool_use_id`）
3. **已删块替换**：查账本的 subst 表，把已删的 tool_result 块换成墓碑文本或整块移除

这个文件就是这三件事的实现。

## 3.2 头号大敌：字节对齐（docstring 9-11 行）

> 位对齐由 test_materialize_align.py 对拍守护（防双实现漂移——托管链与测试链必须**逐字节一致**，否则前缀命中崩 0）

回顾第 1 讲：块哈希链对内容**逐 token 敏感**，1 个 token 分叉 → 后面全部失效；mamba 门控还会放大（1 token 分叉 → 0% 命中）。所以这个文件里每一个看似奇怪的细节（尾随 `\n`、strip、空壳消息、`\x00` 分隔符）都是在捍卫同一件事：**物化出的文本必须和"手术后的链"逐字节对齐**。

读这个文件时，每看到一段"为什么要这样"的注释，答案几乎都是"否则差一个 token"。

---

## 3.3 序列化三件套（25-61 行）

### _serialize_tool_result（25-32 行）

```python
def _serialize_tool_result(b):
    c = b.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(x.get("text", "") for x in c if x.get("type") == "text")
    return json.dumps(c, ensure_ascii=False)
```

三种 content 形态归一为文本：字符串原样；块数组只取 text 块拼接（图片等非文本块忽略）；其他类型 JSON 序列化。纯适配代码。

### _serialize_assistant（35-57 行）

```python
    for b in blocks:
        t = b.get("type")
        if t == "text":
            parts.append(b.get("text", ""))
        elif t == "tool_use":
            raw = b.get("input")
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except Exception:
                args = raw
            call = {"name": b.get("name"), "arguments": args}
            parts.append(f"<tool_call>\n"
                         f"{json.dumps(call, ensure_ascii=False)}\n"
                         f"</tool_call>")
        # thinking 块：网关未回传给下一轮，跳过（与生产一致）
    return "\n".join(p for p in parts if p)
```

三个要点：

1. **tool_use → hermes 风格标签**：Qwen 的对话格式里工具调用渲染成 `<tool_call>\n{"name":..., "arguments":...}\n</tool_call>`——这不是插件发明的，是模型 chat template 的既定格式，序列化必须复刻它
2. **input 兼容两种形态**：字符串（可能已是 JSON）尝试解析，解析失败原样用；对象直接用
3. **thinking 块跳过**：生产网关不会把 thinking 回传给下一轮，所以历史里也不该有——与生产行为对齐（如果物化出 thinking 文本，链和真实网关行为就分叉了）

### _tools_text（60-61 行）

```python
def _tools_text(tools):
    return "# Tools (JSON schemas)\n" + json.dumps(tools, ensure_ascii=False)
```

把 `body.tools`（JSON schema 数组）**烘焙成 system 消息文本的一部分**。为什么不把 tools 交给 chat template 处理？注释说得清楚：与测试侧 system_text 拼装逐字一致、保持与既有链位对齐——工具文本是前缀的一部分，它在文本流里的位置直接决定块哈希，必须和历史行为完全一致。

---

## 3.4 形态判别与防御（65-91 行）

### is_managed（69-80 行）

```python
def is_managed(messages):
    for m in messages or []:
        if isinstance(m, dict) and isinstance(m.get("content"), list):
            return True
    return False
```

判别规则：**任一消息的 content 是数组 → 托管管线**。两个分支：

- 块数组形态**原生模板无法正确渲染**（jinja 会把 list 直接 `str()` 成垃圾文本）——必须先物化成字符串
- 纯字符串消息的请求走旧 inline 路径（显式 cache_labels 契约，行为不变）
- 纯 text 块数组也**安全落入**托管管线（等价纯字符串渲染，有单测对拍守护）

### _check_blocks（83-91 行）

```python
def _check_blocks(m):
    role = m.get("role")
    known = _KNOWN_ASST_BLOCKS if role == "assistant" else _KNOWN_USER_BLOCKS
    for b in m.get("content") or []:
        if isinstance(b, dict) and b.get("type") not in known:
            raise ValueError(
                f"unsupported block type {b.get('type')!r} in {role} "
                "message (managed path is text/tool_result/tool_use only)")
```

白名单：user 消息只认 `text`/`tool_result`，assistant 只认 `text`/`tool_use`/`thinking`。**未知类型（如 vision 图片块）明确抛错** → serving 层转 400。

这是"静默丢弃不可接受"原则：图片块如果被静默忽略，模型看到的文本和客户端以为的发出去的不一致——宁可报错让用户知道托管路径的边界（边界测试里有专门用例：vision block → 400）。

### merge_labels（94-100 行）

```python
def merge_labels(auto_labels, explicit_labels):
    merged = {lb["cache_reference"]: lb for lb in (auto_labels or [])}
    for lb in (explicit_labels or []):
        merged[lb["cache_reference"]] = lb
    return list(merged.values())
```

托管模式不排斥显式标签：**显式覆盖同 ref 的自动标签**，不在自动集的追加。用途：纯文本段没有 tool_use_id 结构，客户端仍可显式声明它的标签（测试用例：text-segment 显式标注与自动标签共存）。

---

## 3.5 materialize() 主流程逐段（104-213 行）

签名：`materialize(messages, tools=None, substitutions=None) → (out_messages, labels)`

### 第一步：system 消息 + tools 烘焙（126-137 行）

```python
    rest = msgs
    sys_txt = None
    if msgs and msgs[0].get("role") == "system":
        c = msgs[0].get("content")
        sys_txt = c if isinstance(c, str) else \
            "\n".join(b.get("text", "") for b in c or [] if isinstance(b, dict))
        rest = msgs[1:]
    if tools:
        t = _tools_text(tools)
        sys_txt = (sys_txt + "\n\n" + t) if sys_txt else t
    if sys_txt is not None:
        out.append({"role": "system", "content": sys_txt})
```

首条 system（字符串或块数组都可）提出来，tools 烘焙追加，作为第一条输出消息。`rest` 是剩余消息，进入主循环。

### 第二步：逐消息分类（139-147 行）

```python
    for m in rest:
        if m.get("role") == "assistant":
            out.append({"role": "assistant", "content": _serialize_assistant(m)})
            continue
        c = m.get("content")
        if isinstance(c, str):
            out.append({"role": m.get("role") or "user", "content": c + "\n"})
            continue
        _check_blocks(m)
```

assistant → 序列化直通；纯字符串 user → 原样 + 尾 `\n`（与测试侧 build_msgs 约定一致，模板 strip 后渲染等价）；块数组 → 先过白名单检查，然后进入段装配。

### 第三步：段装配 + 块级替换（149-167 行）——本文件的核心

每条 user 消息的 content 块数组被拆成**段（segment）**列表，每段 `[文本, tool_use_id]`：

```python
        segs, dropped_here = [], False
        for b in c or []:
            t = b.get("type")
            if t == "tool_result":
                tid = b.get("tool_use_id")
                sub = subst.get(tid) if tid else None
                if sub is not None:
                    # 已删段块级替换
                    dropped_here = True
                    if sub.get("mode") == "tombstone" \
                            and sub.get("tombstone_text"):
                        segs.append([sub["tombstone_text"], None])
                    continue
                segs.append([_serialize_tool_result(b) + "\n", tid])
            elif t == "text":
                segs.append([b.get("text", "") + "\n", None])
```

逐块处理规则：

| 块类型 | 状态 | 处理 |
|---|---|---|
| tool_result | 未删 | 序列化 + 尾 `\n`，登记 tid（可删、可打标） |
| tool_result | 已删，mode=tombstone | **替换**为墓碑文本原位占位（tid=None，不再打标） |
| tool_result | 已删，mode=pure | **跳过**（dropped_here=True，段消失） |
| text | — | 文本 + 尾 `\n`（tid=None，默认不打标） |

**三个关键细节**：

1. **替换按 tool_use_id 块级寻址，不做文本搜索**（docstring 13-14 行）：客户端历史内容可能漂移（改了几个字），文本搜索会失配；tool_use_id 是稳定键，免疫漂移
2. **墓碑段不追加 `\n`**（158-160 行注释）：被删 span 含原文本的尾随 `\n`（正常段是 `内容+\n`），替换链上墓碑文本直连后续内容——所以物化路径也必须让墓碑文本（自带尾 `\n`，回执模板保证）直连后续段，两边逐字对齐
3. **`dropped_here` 标记**：本消息发生过删除（pure 跳过），后面空壳保留逻辑要用

### 第四步：首尾空白对齐（171-178 行）——差一个 token 的教训

```python
        while segs and not segs[0][0].strip():
            segs.pop(0)
        if segs:
            segs[0][0] = segs[0][0].lstrip()
        while segs and not segs[-1][0].strip():
            segs.pop()
        if segs:
            segs[-1][0] = segs[-1][0].rstrip()
```

**为什么要 strip**（172-175 行注释是血泪教训）：chat template 渲染时会 strip 整条消息 content 的首尾空白。如果首段带着前导 `\n` 注册标签，渲染文本里这个 `\n` 不存在——标签 span 会**提前一格**：

```
链上（物化原文）:  ...user\n[tool_result文本]\n...
渲染文本（strip后): ...user\n[tool_result文本]...   ← 少了一个\n
标签定位按渲染文本算 → span 与链错位 1 token → 链与重发分叉 → mamba 门控放大为 0 命中
```

解法：注册标签**之前**先把首段 lstrip、末段 rstrip，让标签 content 与渲染文本逐字一致。纯空白段（只有 `\n` 的段）直接弹出。

### 第五步：登记标签锚点 + seen_tid 去重（179-187 行）

```python
        if segs:
            off = 0
            for txt, tid in segs:
                if tid and tid not in seen_tid:
                    seen_tid.add(tid)
                    seg_marks.append((len(out), off, txt, tid))
                off += len(txt)
            out.append({"role": m.get("role") or "user",
                        "content": "".join(txt for txt, _ in segs)})
```

- 段拼成消息 content（`"".join`），记录每个可删段在消息内的**字符偏移** `off` → `seg_marks`（消息索引、消息内偏移、段文本、tid）四元组
- **seen_tid 去重**：同一 tool_use_id 出现在多个块时只有**第一份**可删（第一份被删后，同文本的后续副本没有独立标签，会留在链上）——已知边界，诊断工具 `tools_nest_dump` 专门检测这种情况

### 第六步：空壳消息保留（188-192 行）——不能跳过空消息

```python
        elif dropped_here:
            # 消息壳保留：手术只删段文本，不删 <|im_start|>user…
            # <|im_end|> 壳。跳过空消息会使序列在此处分叉 → 命中崩到
            # 全重算水平（AMORTIZE 语义：位置保留、内容删除）
            out.append({"role": m.get("role") or "user", "content": ""})
```

场景：一条 user 消息只有一个 tool_result 块，pure 模式删除后段全没了。**不能把这条消息整个跳过**：

- 手术路径：只删段文本，`<|im_start|>user\n...<|im_end|>` 的消息壳还在链上
- 物化路径：如果跳过整条消息，序列从此处少一截 → **与手术链分叉 → 命中崩到全重算**

所以物化输出一条 content 为空串的消息，占住壳的位置。这就是 AMORTIZE 语义的"位置保留、内容删除"。

### 第七步：occurrence v2（194-213 行）——前缀嵌套事故的修复

```python
    SEP = "\x00"
    full = SEP.join(m.get("content") or "" for m in out)
    base, acc = [], 0
    for m in out:
        base.append(acc)
        acc += len(m.get("content") or "") + len(SEP)
    labels = []
    for mi, off, txt, tid in seg_marks:
        own = base[mi] + off
        cnt, p = 0, full.find(txt)
        while 0 <= p < own:
            cnt += 1
            p = full.find(txt, p + 1)
        lb = {"cache_reference": tid, "content": txt}
        if cnt + 1 > 1:
            lb["occurrence"] = cnt + 1
        labels.append(lb)
    return out, labels
```

**occurrence 是什么**：多个段的文本完全相同时（比如同一个工具返回了一模一样的结果），标签光靠 content 无法区分，要加"这是第几次出现"消歧。服务端删除时按 occurrence 找第 n 个出现的位置。

**v1 的坑**（git 历史 b17bb19，真实生产事故）：旧语义按"同内容标签计数"，没算**嵌套出现**——某个 tool_result 的文本内部完整包含了另一个 tool_result 的全文（数据被污染的案例）。旧算法把嵌套出现漏数了，所有同内容标签的锚点**整体提前一位** → 后续删除全删错位置 → 链与重发分叉 → B 臂 0% 命中。

**v2 语义**（195-196 行注释）：
1. 把所有消息 content 用 `\x00` 连接成全文（`\x00` 是标签文本里不可能出现的字符，等价于真实渲染文本里模板标记对消息的隔断——防止跨消息边界误匹配）
2. 对每个段，数**自己位置之前**全文中该文本的出现次数（`find(txt, p+1)` 步进，**含重叠出现**，与服务端 `_find_occurrence` 完全同构）
3. `occurrence = 计数 + 1`；只有 >1 才写入标签（默认 1 不写，省字节）

**为什么"含重叠"很重要**：文本 `"aaaa"` 里找 `"aa"`，位置 0/1/2 三处出现（步进 p+1 而不是 p+len）。服务端找出现用的是同样的步进，两边必须逐位同构——又是一条"双实现红线"。

### 返回值

`(out_messages, labels)`：out_messages 给 serving 去 apply_chat_template 渲染；labels 与显式 cache_labels 完全同构（ref/content/occurrence），后续走同一条 span 定位路径。

---

## 3.6 与 serving 的协作（serving.py 615-630 行）

```python
    msgs_eff = body.get("messages") or []
    if materialize.is_managed(msgs_eff):
        msgs_eff, auto_labels = materialize.materialize(
            msgs_eff, tools=body.get("tools"),
            substitutions=_REGISTRY.deleted_substitutions(sid))
        labels = materialize.merge_labels(auto_labels, labels)
```

三个时机要点：

1. **在删除指令之后**（1c 步骤）：本请求刚删除的 ref 即刻在 subst 表里 → 物化时马上替换——与旧契约"删除后修剪形态重发"逐字同构，只是修剪动作移到了服务端
2. **替换表来自账本**：`deleted_substitutions(sid)`（第 2 讲），会话 LRU 淘汰后返回空表 → 替换停止
3. **物化结果替换 messages 再渲染**：渲染用 `msgs_eff`（物化后的字符串消息），不再碰原始块数组

## 3.7 端到端全景：一次托管请求的生命周期

```
客户端发: messages=[system, user[text块], assistant[tool_use块], user[tool_result块]],
          tools=[...], cache_edits=[delete toolu_x], session_id="s1"
                    │
serving 中间件拦截（有 session_id → 进插件路径）
                    │
1)  _apply_edits: 删除 toolu_x → claim_refs → 手术 → 账本 subst[toolu_x]={mode,text}
                    │
1c) is_managed=True → materialize:
      toolu_x 块 → 替换为墓碑文本（或 pure 跳过）
      其余 tool_result 块 → 自动标签 {ref=tid, content=段文本, occurrence=?}
      tools → 烘焙进 system
                    │
2)  apply_chat_template(msgs_eff) → 渲染文本 → encode → token ids
                    │
3)  标签 span 定位（与显式标签同一条路）
                    │
4)  引擎生成（命中医学手术后的链）
                    │
5)  register_chain: 本轮 token 流 + 自动标签 → 账本（下轮删除的靶子）
```

---

## 3.8 本讲细节清单（每条都对应"差一个 token"事故）

| 细节 | 若违反的后果 |
|---|---|
| tool_use → `<tool_call>` 标签渲染 | 与模型模板格式分叉 |
| thinking 块跳过 | 与生产网关行为分叉 |
| tools 烘焙进 system | 与测试链位不对齐 |
| 正常段尾随 `\n` | 段边界 token 化不同 |
| 墓碑段**不**追加 `\n` | 与替换手术链分叉 |
| 首段 lstrip / 末段 rstrip | 标签 span 提前/错后一格 |
| 空壳消息保留 | 序列分叉 → 命中崩到全重算 |
| `\x00` 消息分隔 | 跨消息边界误匹配 |
| occurrence 含重叠步进 p+1 | 与服务端 _find_occurrence 不同构 → 锚点错位 |
| 未知块类型报 400 | 静默丢弃 → 客户端无感知的语义损失 |
| seen_tid 去重 | 重复 tid 的后续副本不可删（已知边界，有诊断工具） |

## 下一讲预告

第 4 讲：`surgery_planner.py`——手术规划器，整个插件的算法核心：压缩流怎么构造（`_compact_map` 的净平移数学）、行级拷贝计划怎么生成、洞块是什么、mamba 快照怎么选、以及哈希注册的 write-once 契约。
