# qwen3_xml 侵入式改动与使用说明（2026-10-31）

**侵入式改动只有两个文件**（`overlay/` 树；`overlay-026/` 为 0.26 版双树同步副本，内容逐字节一致）：

- **materialize.py（输入侧）**：客户端的历史消息怎么渲染进 prompt——整体从 hermes JSON 方言切换为 qwen3_xml 方言，与原生模板逐字节一致
- **flow.py（输出侧）**：模型的生成文本怎么解析回结构化 tool_calls——此前托管路径完全绕过 parser，本次按原生同款接入

十处改动索引：

| # | 文件 / 函数 | 改动 |
|---|---|---|
| 1 | materialize._fmt_arg | 新增：参数值口径 |
| 2 | materialize._serialize_assistant | 工具调用序列化 hermes JSON → XML 形态 |
| 3 | materialize._tools_text | tools 前言自造 → 原生模板复刻；normalize_tools 退役 |
| 4 | materialize.materialize | system 组装顺序翻转（前言在前） |
| 5 | materialize._emit_tool | 新增：tool 消息独立发射（替代 pending 合并机器） |
| 6 | materialize.materialize 主循环 | pending 机器整体退役 |
| 7 | flow 三个 helper | 新增：parser 构造与 wire 形态适配 |
| 8 | flow.handle_chat 非流式 | 生成后 parse → tool_calls 装配 |
| 9 | flow._stream_chat_response 签名 | 透传 tparser/request |
| 10 | flow 流式循环 | 增量 parse_delta + 闭包陷阱修复 |

每处改动按「修改前 / 修改后」成对展示；**修改点以行尾 `# ←` 标记**，新增能力（无修改前）单独注明。

## 一、materialize.py——输入侧：历史怎么渲染进 prompt

> **为什么改**：渲染方言决定模型看到什么、以及输出什么形态。qwen3_xml parser 的输入侧配套 = 历史里的工具调用/工具结果必须与原生模板渲染的字节完全一致，模型才会延续输出 XML 工具调用（否则被历史带偏回 JSON）。

### 改动 1：`_fmt_arg`（新增）——参数值怎么写成文本

**修改后**

```python
def _fmt_arg(v):
    """tool_call 参数值 → 模板口径：字符串原样、非字符串 tojson。"""
    if isinstance(v, str):
        return v
    return json.dumps(v, ensure_ascii=False)


```

字符串参数原样写；数字/布尔等非字符串写 JSON 字面量。对应模板对参数值的分派规则。

### 改动 2：`_serialize_assistant`——历史里工具调用的文本形态

**修改前**

```python
def _serialize_assistant(m):
    """OpenAI assistant 消息（content: str|None + tool_calls）→ 录制回复
    文本（hermes 风格 tool_call）。输出与契约 v1 的内部块形态路径逐字一致。"""
    c = m.get("content")
    if isinstance(c, str):
        parts = [c] if c else []
    elif isinstance(c, list):
        parts = [b.get("text", "") for b in c
                 if isinstance(b, dict) and b.get("type") == "text"]
    else:
        parts = []
    for tc in m.get("tool_calls") or []:
        if not isinstance(tc, dict) or not tc.get("id"):
            raise ValueError("tool_calls entry missing id")
        fn = tc.get("function") or {}
        call = {"name": fn.get("name"), "arguments": _tc_input(fn.get("arguments"))}
        parts.append(f"<tool_call>\n"
                     f"{json.dumps(call, ensure_ascii=False)}\n"
                     f"</tool_call>")
    return "\n".join(p for p in parts if p)


```

**修改后**

```python
def _serialize_assistant(m):
    """OpenAI assistant 消息（content: str|None + tool_calls）→ 录制回复
    文本（qwen3_xml 方言——chat_template.jinja L105-130 逐字节移植）。

    分隔规则：content 非空白 → 首块前置 \\n\\n；后续块间 \\n；参数值：
    字符串原样、非字符串 tojson（json.dumps 默认分隔符）；参数顺序 =
    JSON 对象序。（content 为 parts 数组时沿用 "\\n".join——见模块头
    已知差异注记。）"""
    c = m.get("content")
    if isinstance(c, str):
        text = c
    elif isinstance(c, list):
        text = "\n".join(b.get("text", "") for b in c
                         if isinstance(b, dict) and b.get("type") == "text")
    else:
        text = ""
    blocks = []
    for tc in m.get("tool_calls") or []:
        if not isinstance(tc, dict) or not tc.get("id"):
            raise ValueError("tool_calls entry missing id")
        fn = tc.get("function") or {}
        args = _tc_input(fn.get("arguments"))
        params = ""
        if isinstance(args, dict):
            for k, v in args.items():
                params += f"<parameter={k}>\n{_fmt_arg(v)}\n</parameter>\n"
        blocks.append(f"<tool_call>\n<function={fn.get('name')}>\n"
                      f"{params}</function>\n</tool_call>")
    if not blocks:
        return text
    joined = "\n".join(blocks)
    return (text + "\n\n" + joined) if text.strip() else joined


```

**同一工具调用（query，参数 k=vip、n=4）的渲染效果对比**：

```text
修改前：<tool_call>
{"name": "query", "arguments": {"k": "vip", "n": 4}}
</tool_call>

修改后：<tool_call>
<function=query>
<parameter=k>
vip
</parameter>
<parameter=n>
4
</parameter>
</function>
</tool_call>
```

修改前后都保持的规则：块间单个换行；有正文内容时首块前置空行。修改后新增：参数逐个写成参数开标签+键+换行+值+换行+参数闭标签；值口径由改动 1 提供。

### 改动 3：`_tools_text`——工具说明书怎么进 system

**修改前（自造标题 + 整包 JSON + normalize_tools 形态转换）**

```python
def _tools_text(tools):
    return "# Tools (JSON schemas)\n" + json.dumps(tools, ensure_ascii=False)


def normalize_tools(tools):
    """OpenAI function schema → 内部烘焙形态（渲染步骤，非输入契约；烘焙
    文本与生产轨迹逐字一致——契约 v2 起它只是渲染机器的一部分）。"""
    out = []
    for t in tools or []:
        if (isinstance(t, dict) and t.get("type") == "function"
                and isinstance(t.get("function"), dict)):
            fn = t["function"]
            out.append({"name": fn.get("name"),
                        "description": fn.get("description", ""),
                        "input_schema": fn.get("parameters", {})})
        else:
            out.append(t)
    return out


```

**修改后（原生前言复刻；常量 _TOOLS_PREAMBLE_TAIL 含教程尾段全文）**

```python
# 原生模板 tools preamble 尾段（chat_template.jinja 逐字节移植——
# qwen3_xml 方言的输出格式指示，与 parser 配套）
_TOOLS_PREAMBLE_TAIL = (
    "\n\nIf you choose to call a function ONLY reply in the following "
    "format with NO suffix:\n\n<tool_call>\n"
    "<function=example_function_name>\n"
    "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second "
    "parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n"
    "</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow "
    "the specified format: an inner <function=...></function> block must "
    "be nested within <tool_call></tool_call> XML tags\n- Required "
    "parameters MUST be specified\n- You may provide optional reasoning "
    "for your function call in natural language BEFORE the function call, "
    "but NOT after\n- If there is no function call available, answer the "
    "question like normal with your current knowledge and do not tell the "
    "user about function calls\n</IMPORTANT>")


def _tools_text(tools):
    """tools（OpenAI function schema 原生形态）→ 原生模板口径 preamble。"""
    body = "".join("\n" + json.dumps(t, ensure_ascii=False) for t in tools)
    return ("# Tools\n\nYou have access to the following functions:\n\n"
            "<tools>" + body + "\n</tools>" + _TOOLS_PREAMBLE_TAIL)


```

**效果对比（前 120 字符）**：

```text
修改前：# Tools (JSON schemas)
[{"type": "function", "function": {"name": "query", "description": "查询终端状态", "parameters": {"type
修改后：# Tools

You have access to the following functions:

<tools>
{"type": "function", "function": {"name": "query", "descri
```

修改后的前言 = 原生模板的标题头 + tools 区块 + 逐工具一行 JSON + **输出教程**（教模型输出 XML 工具调用——parser 认的就是这个形态）。normalize_tools（内部形态转换）随原生形态直接烘焙而退役删除。

### 改动 4：system 组装顺序——前言在前

**修改前**

```python
    tools = normalize_tools(tools)   # ← 内部形态转换（本次退役）
    out = []
    segments = []
    msgs = list(messages or [])

    # ---- system 消息 + tools 烘焙（与契约 v1 逐字一致）----
    rest = msgs
    sys_txt = None
    if msgs and isinstance(msgs[0], dict) and msgs[0].get("role") == "system":
        c = msgs[0].get("content")
        sys_txt = c if isinstance(c, str) else \
            "\n".join(b.get("text", "") for b in c or []
                      if isinstance(b, dict))
        rest = msgs[1:]
    if tools:
        t = _tools_text(tools)
        sys_txt = (sys_txt + "\n\n" + t) if sys_txt else t   # ← 文本在前、tools 附后
    if sys_txt is not None:
```

**修改后**

```python
    tools = list(tools or [])   # ← 仅浅拷贝（转换层退役）
    out = []
    segments = []
    msgs = list(messages or [])

    # ---- system 消息 + tools preamble（qwen3_xml：preamble 在前、
    #      system 文本在后——与原生模板 tools 分支逐字节一致）----
    rest = msgs
    sys_txt = None
    if msgs and isinstance(msgs[0], dict) and msgs[0].get("role") == "system":
        c = msgs[0].get("content")
        sys_txt = c if isinstance(c, str) else \
            "\n".join(b.get("text", "") for b in c or []
                      if isinstance(b, dict))
        rest = msgs[1:]
    if tools:
        t = _tools_text(tools)
        sys_txt = (t + "\n\n" + sys_txt) if sys_txt else t   # ← 前言在前、文本在后（顺序翻转）
    if sys_txt is not None:
```

顺序与原生模板的 tools 分支输出序一致——这是跨管线（托管/原生请求互相命中缓存）的必要条件。

### 改动 5：`_emit_tool`（新增）——tool 消息独立发射

**修改前（pending 收集，合并进后继 user 消息渲染）**

```python
    # pending：连续 tool 消息 → 并入后继 user 侧消息（渲染序 tool 结果在前）
    pending = []   # [(raw_msg_idx, tool_msg)]   # ← 收集容器（整体退役）

    def _tool_segs():
        """pending 里的 tool 消息 → 段列表 + 是否发生过剥离（保壳判定）。"""
        segs, dropped = [], False
        for i, t in pending:
            txt = _serialize_content(t.get("content")) + "\n"   # ← 带换行后缀（为并入 user 消息而设）
            if _mark_value(t) is not None:
                pos = str(i)
                if pos in strip:
                    dropped = True
                    continue
                segs.append([txt, pos, t.get("tool_call_id") or pos])
            else:
                segs.append([txt, None, None])
        return segs, dropped

    ...（略：_tool_segs 把 pending 里的 tool 变成段列表）
```

**修改后（独立 role:tool 消息；包装与连续合并交还模板）**

```python
    def _emit_tool(i, t):
        """tool 消息 → 独立 role:"tool"（模板负责环境标签包装并
        合并连续 tool 消息——qwen3_xml 方言）。

        段文本 = 内容 strip 后原样（模板对 tool content 亦做首尾
        trim），无 "\\n" 后缀——手术删 span 后剩空 wrapper 壳，与
        剥离渲染（content=""）逐字节对齐（保壳语义的 wrapper 版
        ——剥离≡手术红线）。"""
        txt = _serialize_content(t.get("content")).strip()   # ← strip 后原样，无换行后缀（模板对 tool content 亦做首尾 trim）
        pos = str(i)
        if _mark_value(t) is not None:
            if pos in strip:
                out.append({"role": "tool",
                            "tool_call_id": t.get("tool_call_id"),
                            "content": ""})   # ← 剥离保壳：空壳消息保留（= 手术后剩的形态）
                return
            segments.append({"pos": pos,
                             "ref": t.get("tool_call_id") or pos,
                             "mi": len(out), "off": 0, "text": txt})
        out.append({"role": "tool",
                    "tool_call_id": t.get("tool_call_id"),
                    "content": txt})

```

要点：段文本 = 内容 strip 后原样（**无换行后缀**）；剥离（carried）时 content 置空但消息壳保留——手术删段文本后剩下的正是这个空壳形态，两边逐字节对齐（剥离即手术红线）。

### 改动 6：主循环——pending 机器整体退役

**修改前**

```python
    for i, m in enumerate(rest, start=len(msgs) - len(rest)):
        # ↑ pos 键 = **原始消息列表**下标（与 scan_marks 同坐标系）——
        #   system 剥离后 enumerate 用 start 补回偏移
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "tool":
            if not m.get("tool_call_id"):
                raise ValueError("role:tool message missing tool_call_id")
            pending.append((i, m))   # ← 收集（退役）
            continue
        if role == "assistant":
            if pending:
                segs, dropped = _tool_segs()   # ← pending 并入点（整体退役）
                pending = []
                _emit_user(segs, dropped)
            out.append({"role": "assistant",
                        "content": _serialize_assistant(m)})
            continue
        # ---- user / system（非首条）/ 其他角色 ----
        mark = _mark_value(m)
        c = m.get("content")
        urole = role or "user"
        if isinstance(c, list):
            # parts 数组：一律走段机器（契约 v1 同款——无论有无 pending/标记）
            if mark is not None:
                raise ValueError(
                    "message-level cache_control requires string "
                    "content (mark individual parts for list content)")
            segs, dropped = _tool_segs()   # ← pending 并入点（整体退役）
            pending = []
            for j, b in enumerate(c):
                if not isinstance(b, dict) or b.get("type") != "text":
                    raise ValueError(
                        "unsupported content part in user message "
                        "(text only)")
                txt = b.get("text", "") + "\n"
                if _mark_value(b) is not None:
                    pos = f"{i}.{j}"
                    if pos in strip:
                        dropped = True
                        continue
                    segs.append([txt, pos, pos])
                else:
                    segs.append([txt, None, None])
            _emit_user(segs, dropped, urole)
            continue
        if mark is not None:
            # 消息级标记（字符串 content 简写）：整条消息为一个可删段
            if not isinstance(c, str):
                raise ValueError(
                    "message-level cache_control requires string "
                    "content (mark individual parts for list content)")
            segs, dropped = _tool_segs()   # ← pending 并入点（整体退役）
            pending = []
            pos = str(i)
            if pos in strip:
                _emit_user(segs, True, urole)   # carried：剥离（保壳）
            else:
                segs.append([c + "\n", pos, pos])
                _emit_user(segs, False, urole)
            continue
        if pending:
            # 无标记字符串/空 content + 有 tool 待并：并入段机器
            segs, dropped = _tool_segs()   # ← pending 并入点（整体退役）
            pending = []
            if isinstance(c, str):
                segs.append([c + "\n", None, None])
            _emit_user(segs, dropped, urole)
            continue
        if isinstance(c, str):
            # 纯字符串快路径（契约 v1 逐字一致：无对齐，原文 + "\n"）
            out.append({"role": urole, "content": c + "\n"})
            continue
        # content 为 None/其他且无 pending：消息不产出（契约 v1 同款）
    if pending:
        segs, dropped = _tool_segs()   # ← pending 并入点（整体退役）
        _emit_user(segs, dropped)

```

**修改后**

```python
    for i, m in enumerate(rest, start=len(msgs) - len(rest)):
        # ↑ pos 键 = **原始消息列表**下标（与 scan_marks 同坐标系）——
        #   system 剥离后 enumerate 用 start 补回偏移
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "tool":
            if not m.get("tool_call_id"):
                raise ValueError("role:tool message missing tool_call_id")
            _emit_tool(i, m)   # ← tool 消息即时发射
            continue
        if role == "assistant":
            out.append({"role": "assistant",   # ← flush 前置块已删
                        "content": _serialize_assistant(m)})
            continue
        # ---- user / system（非首条）/ 其他角色 ----
        mark = _mark_value(m)
        c = m.get("content")
        urole = role or "user"
        if isinstance(c, list):
            # parts 数组：一律走段机器（契约 v1 同款——无论有无标记）
            if mark is not None:
                raise ValueError(
                    "message-level cache_control requires string "
                    "content (mark individual parts for list content)")
            segs, dropped = [], False   # ← 不再吸收 pending
            for j, b in enumerate(c):
                if not isinstance(b, dict) or b.get("type") != "text":
                    raise ValueError(
                        "unsupported content part in user message "
                        "(text only)")
                txt = b.get("text", "") + "\n"
                if _mark_value(b) is not None:
                    pos = f"{i}.{j}"
                    if pos in strip:
                        dropped = True
                        continue
                    segs.append([txt, pos, pos])
                else:
                    segs.append([txt, None, None])
            _emit_user(segs, dropped, urole)
            continue
        if mark is not None:
            # 消息级标记（字符串 content 简写）：整条消息为一个可删段
            if not isinstance(c, str):
                raise ValueError(
                    "message-level cache_control requires string "
                    "content (mark individual parts for list content)")
            pos = str(i)
            if pos in strip:
                _emit_user([], True, urole)     # carried：剥离（保壳）
            else:
                _emit_user([[c + "\n", pos, pos]], False, urole)
            continue
        if isinstance(c, str):
            # 纯字符串快路径（契约 v1 逐字一致：无对齐，原文 + "\n"）
            out.append({"role": urole, "content": c + "\n"})
            continue
        # content 为 None/其他：消息不产出（契约 v1 同款）

```

净效果：消息序列与原生形态一一对应（system/user/assistant/tool 各自独立），旧实现里三处 pending 并入点与函数末尾的 flush 块全部删除——环境标签对包装、连续合并、thinking 格式全部交还模板处理。

## 二、flow.py——输出侧：模型输出怎么解析回 tool_calls

> **为什么改**：qwen3_xml 下模型输出的是 XML 工具调用文本；托管路径此前响应组装不经 parser——文本原样漏给客户端且 finish 恒 stop。按原生 serving 同款机器与门控接入后，客户端拿到结构化 tool_calls。

### 改动 7：三个 helper（新增）

**新增（无修改前）**

```python
# ---------------- 输出侧 tool parser（qwen3_xml 等方言） ----------------
def _tool_parser_ctx(serving_chat, request, tok, ctk):
    """构造输出侧 parser（与原生 chat serving 同款机器/门控）。

    未配置 parser / 不带 tools / tool_choice=none → None（原始文本路径）。
    parser.init 失败 → None + 日志（降级不报错）。
    """
    pc = getattr(serving_chat, "parser_cls", None)
    auto = getattr(serving_chat, "enable_auto_tools", False)
    if pc is None or not auto or not request.tools:
        return None
    if request.tool_choice == "none":
        return None
    try:
        return pc(tok, request.tools,
                  chat_template_kwargs=dict(ctk or {}),
                  model_config=getattr(serving_chat, "model_config", None))
    except Exception as e:
        _log(f"tool parser init failed ({e!r}); raw content path")
        return None


def _tool_calls_wire(calls):
    """parser.parse 的 ToolFunction 列表 → OpenAI wire 形态 tool_calls。"""
    out = []
    for tc in calls or []:
        fn = getattr(tc, "function", None) or tc
        out.append({
            "id": getattr(tc, "id", None)
                  or f"chatcmpl-tool-{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {"name": getattr(fn, "name", "") or "",
                         "arguments": getattr(fn, "arguments", "") or ""},
        })
    return out


def _dm_tool_calls_wire(tcs):
    """parse_delta 的 ChoiceDeltaToolCall 列表 → 可 JSON 化 dict 列表。"""
    out = []
    for tc in tcs or []:
        if hasattr(tc, "model_dump"):
            try:
                out.append(tc.model_dump(exclude_unset=True,
                                         exclude_none=True))
                continue
            except Exception:
                pass
        out.append(tc if isinstance(tc, dict) else dict(tc))
    return out


```

职责：parser 构造（三门控：未配 parser / 未带 tools / tool_choice=none → 不解析走原始文本）；非流式工具对象转 wire dict；流式增量对象转可序列化 dict。

### 改动 8：非流式——生成后 parse，响应装配 tool_calls

**修改前（content 恒原始文本、finish 恒 stop）**

```python
    out_text, cached, n_gen = "", 0, 0
    async for out in eng.generate({"prompt_token_ids": ids}, sampling, rid):
        if out.outputs:
            out_text = out.outputs[0].text
            n_gen = len(out.outputs[0].token_ids)
        cached = max(cached, _read_cached(out))

    del_tok = sum(d["tokens"] for d in deleted)
    return {
        "id": rid, "object": "chat.completion",
        "created": int(time.time()), "model": model,
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant",
                                 "content": out_text}}],
```

**修改后（tparser 构造 → 透传 → 生成捕获 gen_ids → parse → 装配）**

```python
    # ---- 输出侧 tool parser（qwen3_xml 等；与原生 chat serving 同款
    #      机器/门控——带 tools 且 serve 配了 parser 时解析 tool_calls）----
    tparser = _tool_parser_ctx(serving_chat, request, tok, ctk)   # ← 输出侧 parser 构造

    if request.stream:
        return _stream_chat_response(eng, rid, ids, fresh_spans, segments,
                                     sid, model, sampling, strip_all,
                                     sorted(fresh), carried_local, catchup,
                                     tparser, request)   # ← 透传给流式分支

    out_text, cached, n_gen, gen_ids = "", 0, 0, []
    async for out in eng.generate({"prompt_token_ids": ids}, sampling, rid):
        if out.outputs:
            out_text = out.outputs[0].text
            n_gen = len(out.outputs[0].token_ids)
            gen_ids = list(out.outputs[0].token_ids)   # ← 捕获生成 token ids
        cached = max(cached, _read_cached(out))

    tool_calls, content_out, finish = None, out_text, "stop"
    if tparser is not None:
        try:
            _reasoning, c_parsed, calls = tparser.parse(   # ← 与原生 serving 同参解析
                out_text, request,
                enable_auto_tools=getattr(serving_chat,
                                           "enable_auto_tools", False),
                model_output_token_ids=gen_ids)
            if calls:
                tool_calls = _tool_calls_wire(calls)
                content_out = c_parsed or ""
                finish = "tool_calls"   # ← 有工具调用 → finish 切换
        except Exception as e:
            _log(f"tool parse failed ({e!r}); raw content fallback")

    del_tok = sum(d["tokens"] for d in deleted)
    message = {"role": "assistant", "content": content_out}   # ← content = 解析余量
    if tool_calls:
        message["tool_calls"] = tool_calls   # ← 条件挂载 tool_calls
    return {
        "id": rid, "object": "chat.completion",
        "created": int(time.time()), "model": model,
        "choices": [{"index": 0, "finish_reason": finish,   # ← 三态（stop / tool_calls）
                     "message": message}],
```

要点：解析失败降级回原始文本（仅日志，不影响删除契约）；无工具调用时响应与从前逐字节相同。

### 改动 9：流式签名——透传 parser

**修改前**

```python
def _stream_chat_response(eng, rid, ids, fresh_spans, segments, sid, model,
                          sampling, strip_all, fresh, carried_local, catchup):
```

**修改后**

```python
def _stream_chat_response(eng, rid, ids, fresh_spans, segments, sid, model,
                          sampling, strip_all, fresh, carried_local, catchup,
                          tparser=None, request=None):
```

两个带默认值的新参数——不传时行为与从前完全一致。

### 改动 10：流式循环——增量解析 + 闭包陷阱修复

**修改前**

```python
            async for out in eng.generate({"prompt_token_ids": ids},
                                           sampling, rid):
                cached = max(cached, _read_cached(out))
                if not out.outputs:
                    continue
                o = out.outputs[0]
                n_gen = len(o.token_ids)
                if o.text.startswith(out_text):
                    delta = o.text[len(out_text):]
                else:
                    delta = o.text
                out_text = o.text
                if delta:   # ← 原始文本直出（无解析）
                    yield sse({**base, "choices": [{"index": 0,
                               "delta": {"content": delta},
                               "finish_reason": None}]})
                if o.finish_reason:
                    finish = o.finish_reason
                    break
            if finish is None:
                finish = "stop"
```

**修改后**

```python
            tp = tparser   # ← 闭包陷阱修复：局部快照（见下方要点 1）
            prev_ntok = 0   # ← token 指针初始化
            tools_seen = False
            async for out in eng.generate({"prompt_token_ids": ids},
                                           sampling, rid):
                cached = max(cached, _read_cached(out))
                if not out.outputs:
                    continue
                o = out.outputs[0]
                n_gen = len(o.token_ids)
                if o.text.startswith(out_text):
                    delta = o.text[len(out_text):]
                else:
                    delta = o.text
                dtok = list(o.token_ids)[prev_ntok:]   # ← token 增量切片（引擎输出为累计制）
                prev_ntok = len(o.token_ids)
                out_text = o.text
                if tp is not None:
                    # parse_delta 增量驱动：content 照常流出；工具调用
                    # 文本被抑制、以 delta.tool_calls 增量下发
                    dm = None
                    try:
                        dm = tp.parse_delta(   # ← 增量解析（与原生 streaming 同参）
                            delta_text=delta, delta_token_ids=dtok,
                            request=request, prompt_token_ids=list(ids),
                            finished=o.finish_reason is not None)
                    except Exception as e:
                        _log(f"parse_delta failed ({e!r}); raw stream")
                        tp = None   # ← 降级置局部快照（不碰外层变量——修复核心）
                    if dm is not None:
                        c = getattr(dm, "content", None)
                        if c:
                            yield sse({**base, "choices": [{"index": 0,
                                       "delta": {"content": c},
                                       "finish_reason": None}]})
                        tcs = getattr(dm, "tool_calls", None)
                        if tcs:
                            tools_seen = True   # ← 尾帧 finish 映射依据
                            yield sse({**base, "choices": [{"index": 0,
                                       "delta": {"tool_calls":   # ← 工具调用文本抑制 → 结构化增量下发
                                                 _dm_tool_calls_wire(tcs)},
                                       "finish_reason": None}]})
                    if o.finish_reason:
                        finish = o.finish_reason
                        break
                    continue
                if delta:   # ← 原始文本路径原样保留
                    yield sse({**base, "choices": [{"index": 0,
                               "delta": {"content": delta},
                               "finish_reason": None}]})
                if o.finish_reason:
                    finish = o.finish_reason
                    break
            if finish is None:
                finish = "stop"
            if tools_seen and finish == "stop":   # ← 尾帧映射 finish_reason = tool_calls
                finish = "tool_calls"
```

要点：

1. **闭包陷阱修复**：生成器内对 parser 有降级赋值（解析失败置空），Python 因此把它当生成器的局部变量——首轮读取即 UnboundLocalError，所有流式请求中途夭折（实测冒烟 3 项 + 并发 2 项连坐）。修复 = 进生成器先做局部快照 tp，此后只读写 tp。
2. **增量适配**：引擎输出在本流为累计制，token 增量靠指针切片；文本增量靠前缀差分（原有机制）。
3. **抑制与下发**：工具调用文本不再流出，改以增量帧下发结构化 tool_calls；流中出现过工具调用则尾帧 finish_reason 映射为 tool_calls。
4. 原始文本路径（不带 tools 的请求）逐字节保留。

## 三、实际使用相关

### 1. serve 启动：一个环境变量

**deploy/run_vllm_serve.sh（相关片段）**

```bash
# tool parser（可选）：QWEN36_TOOL_PARSER=qwen3_xml 时开自动工具调用
# 解析（输出侧 parser；对 cache-edit 输入侧物化无影响——见
# deploy/diag_tool_parser.py 的管线对照实验）
TOOL_FLAGS=""
if [ -n "${QWEN36_TOOL_PARSER:-}" ]; then
  TOOL_FLAGS="--enable-auto-tool-choice --tool-call-parser ${QWEN36_TOOL_PARSER}"
fi

nohup vllm serve "$MODEL" \
  --served-model-name qwen36-27b \
  --tensor-parallel-size "$TP" \
  --max-model-len "${QWEN36_MAX_LEN:-32768}" \

nohup vllm serve "$MODEL" \
  --served-model-name qwen36-27b \
  --tensor-parallel-size "$TP" \
  --max-model-len "${QWEN36_MAX_LEN:-32768}" \
  --gpu-memory-utilization 0.85 \
  --enable-prefix-caching \
  --trust-remote-code \
  $EAGER_FLAG \
  $DTYPE_FLAG \
  $QUANT_FLAG \
  $LM_ONLY_FLAG \
  $TOOL_FLAGS \
  --port "$PORT" \
  > /tmp/vllm_serve.log 2>&1 &

```

不设 `QWEN36_TOOL_PARSER` 时与从前完全相同（不开自动工具解析）。

### 2. 客户端请求与响应（改造前后对比）

请求不变——标准 OpenAI 形态带 tools，托管路径加 session_id：

**请求**

```json
{
  "model": "qwen36-27b",
  "session_id": "sess-001",
  "messages": [
    {
      "role": "system",
      "content": "你是运维助手"
    },
    {
      "role": "user",
      "content": "查询终端状态"
    }
  ],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "query",
        "description": "查询终端状态",
        "parameters": {
          "type": "object",
          "properties": {
            "k": {
              "type": "string"
            }
          }
        }
      }
    }
  ],
  "max_tokens": 256,
  "temperature": 0,
  "chat_template_kwargs": {
    "enable_thinking": false
  }
}
```

**修改前响应**——模型输出的工具调用文本原样漏出，客户端拿到的是一坨文本、finish 是 stop：

**修改前（content = 原始生成文本）**

```json
{
  "choices": [
    {
      "index": 0,
      "finish_reason": "stop",
      "message": {
        "role": "assistant",
        "content": "<tool_call>\n<function=query>\n<parameter=k>\nvip\n</parameter>\n<parameter=n>\n4\n</parameter>\n</function>\n</tool_call>"
      }
    }
  ]
}
```

**修改后响应**——同一段生成文本被 parser 解析回结构化 tool_calls：

**修改后**

```json
{
  "choices": [
    {
      "index": 0,
      "finish_reason": "tool_calls",
      "message": {
        "role": "assistant",
        "content": "",
        "tool_calls": [
          {
            "id": "chatcmpl-tool-xxxxxxxx",
            "type": "function",
            "function": {
              "name": "query",
              "arguments": "{\"k\": \"vip\", \"n\": 4}"
            }
          }
        ]
      }
    }
  ]
}
```


### 3. 第二轮：工具结果回传 + 在位删除（用法不变）

工具结果以 role:tool 消息回传；在位删除标记挂在 tool 消息上（与从前完全一致，方言迁移零影响）：

**第二轮请求（标记的 tool 结果将在答完本轮后被删除）**

```json
{
  "model": "qwen36-27b",
  "session_id": "sess-001",
  "messages": [
    {
      "role": "system",
      "content": "你是运维助手"
    },
    {
      "role": "user",
      "content": "查询终端状态"
    },
    {
      "role": "assistant",
      "content": null,
      "tool_calls": [
        {
          "id": "call_001",
          "type": "function",
          "function": {
            "name": "query",
            "arguments": "{\"k\": \"vip\"}"
          }
        }
      ]
    },
    {
      "role": "tool",
      "tool_call_id": "call_001",
      "content": "terminal row 000: online status ok, ...",
      "cache_control": {
        "type": "delete"
      }
    },
    {
      "role": "user",
      "content": "总结一下"
    }
  ],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "query",
        "description": "查询终端状态",
        "parameters": {
          "type": "object",
          "properties": {
            "k": {
              "type": "string"
            }
          }
        }
      }
    }
  ],
  "max_tokens": 256,
  "temperature": 0,
  "chat_template_kwargs": {
    "enable_thinking": false
  }
}
```

在位删除契约（标记形态、保壳语义、回执字段）全部不变——见 `docs/cache-delete-api.md`。

### 4. 流式响应（修改后新增能力）

工具调用以增量帧下发（文本照常流式；工具调用文本被抑制）：

```text
data: {"choices": [{"index": 0, "delta": {"tool_calls": [
         {"index": 0, "id": "chatcmpl-tool-xxxx", "type": "function",
         "function": {"name": "query"}}]}, "finish_reason": null}]}

data: {"choices": [{"index": 0, "delta": {"tool_calls": [
         {"index": 0, "function": {"arguments": "{\"k\": \"vip\"}"}}]},
        "finish_reason": null}]}

data: {"choices": [{"index": 0, "delta": {},
        "finish_reason": "tool_calls"}]}
```

### 5. 不带 tools 的请求

零变化——三门控挡在前面：不解析、原始文本路径逐字节保留（冒烟 46/46、并发 24/24 回归佐证）。

## 四、验证（10007 · 910B3 卡 0-3 · TP=4）

| 项 | 结果 |
|---|---|
| 托管线工具调用链路 | tool_calls 结构化 + finish=tool_calls（修改前 finish=stop + 原始文本） |
| 契约冒烟 / 并发压测 | 46/46、24/24（含流式） |
| 渲染逐字节对拍（对原生模板） | 本地 13/13 + CPU 双场景（压缩链与原生保壳渲染逐字节一致） |

---

*附：逐处语义标注见 `docs/讲解/qwen3_xml迁移逐行标注.md`；全部文件diff 原文见 `docs/讲解/qwen3_xml迁移代码对比.md`。本文由 `tools/gen_invasive_usage_doc.py` 生成（示例文本运行时取自新旧实现真实输出）。*