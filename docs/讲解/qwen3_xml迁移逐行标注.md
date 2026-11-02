# qwen3_xml 方言迁移逐行标注（commit 6ff2eb2，2026-10-31）

> 迁移目标：托管管线**输入侧渲染**与原生 chat_template.jinja 逐字节一致（qwen3_xml 方言），并把**输出侧 tool parser** 接入托管路径（此前托管响应恒为原始文本 + finish=stop，parser 完全旁路）。
> 权威规格：`deploy/qwen36_chat_template.jinja`（容器内模型模板的逐字节快照，base64 传输入库——显示链路会吞标签，肉眼对拍不可靠）。
> 本文档代码段由 `tools/gen_migration_doc.py` 从 git 基线与当前文件运行时提取；标注中的方言标签一律用占位词描述（开标签/闭标签），真实字节见代码段。

## 0. 改动总量

**生产逻辑核心 = 2 个文件 × 2 棵 overlay 树（内容逐字节一致）**：

- `materialize.py`：每树 181 行改动（输入侧渲染方言整体切换）
- `flow.py`：每树 127 行（overlay-026 计 132 为 diff 上下文差异）（输出侧 parser 接入）
- 两树合计 ≈ **616 行生产代码改动**

全提交 20 文件 +1260/-1167。构成：核心生产 616 + 新增对拍套件 224 + 模板快照 154 + legacy 对拍三件套退役删除 817 + 测试改造 209 + 文档与 patch 重导出其余。逐文件：

```
 DEPLOY.md                                          |   5 +-
 README.md                                          |  54 ++-
 deploy/diag_render_diff.py                         |  39 +-
 deploy/diag_tool_parser.py                         |  16 +-
 deploy/edit_bodies/README.md                       |  13 +-
 deploy/legacy_materialize_v1.py                    | 458 ---------------------
 deploy/materialize_corpus.py                       | 273 ------------
 deploy/qwen36_chat_template.jinja                  | 154 +++++++
 deploy/test_concurrency.py                         |  12 +-
 deploy/test_edit_blocks.py                         |  14 +-
 deploy/test_local_units.py                         |  89 ++--
 deploy/test_materialize_parity.py                  |  86 ----
 deploy/test_render_parity_local.py                 | 224 ++++++++++
 deploy/verify_plain_hit.py                         |  38 +-
 diffs/vllm-cache-edit.patch                        | 316 +++++++++-----
 ...\211\251\345\214\226\345\261\202materialize.md" |  15 +-
 .../vllm/entrypoints/openai/cache_edit/flow.py     | 127 +++++-
 .../entrypoints/openai/cache_edit/materialize.py   | 181 ++++----
 .../vllm/entrypoints/openai/cache_edit/flow.py     | 132 +++++-
 .../entrypoints/openai/cache_edit/materialize.py   | 181 ++++----
 20 files changed, 1260 insertions(+), 1167 deletions(-)
```

## 1. materialize.py——输入侧渲染整体切换（5 处）

### M1 模块 docstring（方言声明 + 已知差异清单）

声明口径合同：渲染机器与原生模板逐字节对齐（对拍验收指向 `deploy/test_render_parity_local.py` + `deploy/diag_render_diff.py`）；剥离语义升级为双口径保壳（user 消息保 role:user 空壳、tool 消息保 role:tool 空 wrapper 壳——剥离即手术红线的 wrapper 版）；尾部新增**已知差异**清单（user/assistant content parts 数组段间用换行拼接 vs 原生无分隔拼接——遗留内部口径，与 tool_calls/tools 无关，记录不修）。

### M2 `_fmt_arg`（新增）——参数值口径

**新代码**（左侧为文件行号）

```python
  67 | def _fmt_arg(v):
  68 |     """tool_call 参数值 → 模板口径：字符串原样、非字符串 tojson。"""
  69 |     if isinstance(v, str):
  70 |         return v
  71 |     return json.dumps(v, ensure_ascii=False)
  72 | 
  73 | 
```

| 代码（摘，运行时提取） | 说明 |
|---|---|
| `if isinstance(v, str):` | 字符串参数值**原样**返回（模板对字符串恒等的 string 分派） |
| `return json.dumps(v, ensure_ascii=False)` | 非字符串参数值 → tojson 口径（数字/布尔/嵌套结构出 JSON 字面量；默认分隔符，中文不转义）——与模板的 tojson 逐字节等价 |

### M3 `_serialize_assistant` 重写——工具调用 hermes JSON → XML 形态（模板 L105-130 逐字节移植）

**旧实现（hermes JSON 方言：单行 JSON 体）**（左侧为文件行号）

```python
  64 | def _serialize_assistant(m):
  65 |     """OpenAI assistant 消息（content: str|None + tool_calls）→ 录制回复
  66 |     文本（hermes 风格 tool_call）。输出与契约 v1 的内部块形态路径逐字一致。"""
  67 |     c = m.get("content")
  68 |     if isinstance(c, str):
  69 |         parts = [c] if c else []
  70 |     elif isinstance(c, list):
  71 |         parts = [b.get("text", "") for b in c
  72 |                  if isinstance(b, dict) and b.get("type") == "text"]
  73 |     else:
  74 |         parts = []
  75 |     for tc in m.get("tool_calls") or []:
  76 |         if not isinstance(tc, dict) or not tc.get("id"):
  77 |             raise ValueError("tool_calls entry missing id")
  78 |         fn = tc.get("function") or {}
  79 |         call = {"name": fn.get("name"), "arguments": _tc_input(fn.get("arguments"))}
  80 |         parts.append(f"<tool_call>\n"
  81 |                      f"{json.dumps(call, ensure_ascii=False)}\n"
  82 |                      f"</tool_call>")
  83 |     return "\n".join(p for p in parts if p)
  84 | 
  85 | 
```

**新实现（qwen3_xml 方言）**（左侧为文件行号）

```python
  74 | def _serialize_assistant(m):
  75 |     """OpenAI assistant 消息（content: str|None + tool_calls）→ 录制回复
  76 |     文本（qwen3_xml 方言——chat_template.jinja L105-130 逐字节移植）。
  77 | 
  78 |     分隔规则：content 非空白 → 首块前置 \\n\\n；后续块间 \\n；参数值：
  79 |     字符串原样、非字符串 tojson（json.dumps 默认分隔符）；参数顺序 =
  80 |     JSON 对象序。（content 为 parts 数组时沿用 "\\n".join——见模块头
  81 |     已知差异注记。）"""
  82 |     c = m.get("content")
  83 |     if isinstance(c, str):
  84 |         text = c
  85 |     elif isinstance(c, list):
  86 |         text = "\n".join(b.get("text", "") for b in c
  87 |                          if isinstance(b, dict) and b.get("type") == "text")
  88 |     else:
  89 |         text = ""
  90 |     blocks = []
  91 |     for tc in m.get("tool_calls") or []:
  92 |         if not isinstance(tc, dict) or not tc.get("id"):
  93 |             raise ValueError("tool_calls entry missing id")
  94 |         fn = tc.get("function") or {}
  95 |         args = _tc_input(fn.get("arguments"))
  96 |         params = ""
  97 |         if isinstance(args, dict):
  98 |             for k, v in args.items():
  99 |                 params += f"<parameter={k}>\n{_fmt_arg(v)}\n</parameter>\n"
 100 |         blocks.append(f"<tool_call>\n<function={fn.get('name')}>\n"
 101 |                       f"{params}</function>\n</tool_call>")
 102 |     if not blocks:
 103 |         return text
 104 |     joined = "\n".join(blocks)
 105 |     return (text + "\n\n" + joined) if text.strip() else joined
 106 | 
 107 | 
```

| 代码（摘，运行时提取） | 说明 |
|---|---|
| `text = c` | content 字符串独立成变量——旧实现把 content 与工具块混在同一 parts 列表统一换行连接；模板对两者连接规则不同，必须分离 |
| `blocks = []` | 工具调用块列表，与 text 分离——块间/首块前缀规则独立施加 |
| `args = _tc_input(fn.get("arguments"))` | arguments JSON 串转 dict（不变；模板遍历 dict 即 JSON 对象序，参数顺序保真） |
| `params += f"<parameter={k}>\n{_fmt_arg(v)}\n</parameter>\n"` | 参数块行 = 参数开标签 + 键 + 换行 + 值 + 换行 + 参数闭标签 + 换行（值口径由 M2 提供）——模板 L122-124 三段输出的逐字节等价 |
| `blocks.append(f"<tool_call>\n<function={fn.get('name')}>\n"` | 块骨架 = 工具调用开标签 + 换行 + 函数开标签 + 函数名 + 闭尖号 + 换行 + 参数串 + 函数闭标签 + 换行 + 工具调用闭标签（模板 L108-112 与 L129 的拼接等价） |
| `if not blocks:` | 无工具调用 → 纯 content（模板不进 tool_calls 分支） |
| `joined = "\n".join(blocks)` | 多块间单个换行 = 模板对非首块的前置换行（模板 L114-116） |
| `return (text + "\n\n" + joined) if text.strip() else joined` | 首块前缀规则：content 非空白 → 前置空行串（模板 L108 的 content|trim 为真分支）；空白或空 → 无前缀（模板 L111 else 分支）。注意条件是 strip 后真值，与模板语义一致 |

### M4 `_tools_text` 重写 + `_TOOLS_PREAMBLE_TAIL` 常量；`normalize_tools` 退役

**旧实现（自造标题 + 整包 JSON + 内部 schema 形态转换）**（左侧为文件行号）

```python
  86 | def _tools_text(tools):
  87 |     return "# Tools (JSON schemas)\n" + json.dumps(tools, ensure_ascii=False)
  88 | 
  89 | 
  90 | def normalize_tools(tools):
  91 |     """OpenAI function schema → 内部烘焙形态（渲染步骤，非输入契约；烘焙
  92 |     文本与生产轨迹逐字一致——契约 v2 起它只是渲染机器的一部分）。"""
  93 |     out = []
  94 |     for t in tools or []:
  95 |         if (isinstance(t, dict) and t.get("type") == "function"
  96 |                 and isinstance(t.get("function"), dict)):
  97 |             fn = t["function"]
  98 |             out.append({"name": fn.get("name"),
  99 |                         "description": fn.get("description", ""),
 100 |                         "input_schema": fn.get("parameters", {})})
 101 |         else:
 102 |             out.append(t)
 103 |     return out
 104 | 
 105 | 
```

**新实现（原生 preamble 复刻）**（左侧为文件行号）

```python
 108 | # 原生模板 tools preamble 尾段（chat_template.jinja 逐字节移植——
 109 | # qwen3_xml 方言的输出格式指示，与 parser 配套）
 110 | _TOOLS_PREAMBLE_TAIL = (
 111 |     "\n\nIf you choose to call a function ONLY reply in the following "
 112 |     "format with NO suffix:\n\n<tool_call>\n"
 113 |     "<function=example_function_name>\n"
 114 |     "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
 115 |     "<parameter=example_parameter_2>\nThis is the value for the second "
 116 |     "parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n"
 117 |     "</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow "
 118 |     "the specified format: an inner <function=...></function> block must "
 119 |     "be nested within <tool_call></tool_call> XML tags\n- Required "
 120 |     "parameters MUST be specified\n- You may provide optional reasoning "
 121 |     "for your function call in natural language BEFORE the function call, "
 122 |     "but NOT after\n- If there is no function call available, answer the "
 123 |     "question like normal with your current knowledge and do not tell the "
 124 |     "user about function calls\n</IMPORTANT>")
 125 | 
 126 | 
 127 | def _tools_text(tools):
 128 |     """tools（OpenAI function schema 原生形态）→ 原生模板口径 preamble。"""
 129 |     body = "".join("\n" + json.dumps(t, ensure_ascii=False) for t in tools)
 130 |     return ("# Tools\n\nYou have access to the following functions:\n\n"
 131 |             "<tools>" + body + "\n</tools>" + _TOOLS_PREAMBLE_TAIL)
 132 | 
 133 | 
```

| 代码（摘，运行时提取） | 说明 |
|---|---|
| `_TOOLS_PREAMBLE_TAIL = (` | 模块级常量：输出格式教程尾段全文（示例函数块 + IMPORTANT 提醒四条）——模板 tools 分支的逐字节拷贝。这是 qwen3_xml 的输出指示：模型靠它学会输出 XML 工具调用，输出侧 parser 才认得出 |
| `body = "".join("\n" + json.dumps(t, ensure_ascii=False) for t in tools)` | 逐工具一行 JSON：**保持 OpenAI function schema 原生形态**（不再 normalize 成内部 name/description/input_schema 形态）——与模板对 每个 tool 的 tojson 输出逐字节一致 |
| `return ("# Tools\n\nYou have access to the following functions:\n\n"` | preamble 三段式：标题头 + tools 区块开标签 + 逐工具 JSON + tools 区块闭标签 + 教程尾段。旧自造标题整体作废 |
| `def _tools_text(tools):` | 新签名只做纯渲染（无形态转换） |

> `normalize_tools` 整体删除（17 行）：内部 schema 形态转换是 hermes 时代产物——原生形态直接烘焙后，转换层失去存在意义。

### M5 `materialize()` 主体——system 组装顺序翻转 + tool 消息独立发射 + pending 机器退役

**旧实现（tools 附在 system 文本之后 + pending 收集合并机器）**（左侧为文件行号）

```python
 208 |     strip = strip_positions or set()
 209 |     tools = normalize_tools(tools)
 210 |     out = []
 211 |     segments = []
 212 |     msgs = list(messages or [])
 213 | 
 214 |     # ---- system 消息 + tools 烘焙（与契约 v1 逐字一致）----
 215 |     rest = msgs
 216 |     sys_txt = None
 217 |     if msgs and isinstance(msgs[0], dict) and msgs[0].get("role") == "system":
 218 |         c = msgs[0].get("content")
 219 |         sys_txt = c if isinstance(c, str) else \
 220 |             "\n".join(b.get("text", "") for b in c or []
 221 |                       if isinstance(b, dict))
 222 |         rest = msgs[1:]
 223 |     if tools:
 224 |         t = _tools_text(tools)
 225 |         sys_txt = (sys_txt + "\n\n" + t) if sys_txt else t
 226 |     if sys_txt is not None:
 227 |         out.append({"role": "system", "content": sys_txt})
 228 | 
 229 |     # pending：连续 tool 消息 → 并入后继 user 侧消息（渲染序 tool 结果在前）
 230 |     pending = []   # [(raw_msg_idx, tool_msg)]
 231 | 
 232 |     def _tool_segs():
 233 |         """pending 里的 tool 消息 → 段列表 + 是否发生过剥离（保壳判定）。"""
 234 |         segs, dropped = [], False
 235 |         for i, t in pending:
 236 |             txt = _serialize_content(t.get("content")) + "\n"
 237 |             if _mark_value(t) is not None:
 238 |                 pos = str(i)
 239 |                 if pos in strip:
 240 |                     dropped = True
 241 |                     continue
 242 |                 segs.append([txt, pos, t.get("tool_call_id") or pos])
 243 |             else:
 244 |                 segs.append([txt, None, None])
 245 |         return segs, dropped
 246 | 
```

**新实现（preamble 在前 + _emit_tool 独立发射器）**（左侧为文件行号）

```python
 236 |     strip = strip_positions or set()
 237 |     tools = list(tools or [])
 238 |     out = []
 239 |     segments = []
 240 |     msgs = list(messages or [])
 241 | 
 242 |     # ---- system 消息 + tools preamble（qwen3_xml：preamble 在前、
 243 |     #      system 文本在后——与原生模板 tools 分支逐字节一致）----
 244 |     rest = msgs
 245 |     sys_txt = None
 246 |     if msgs and isinstance(msgs[0], dict) and msgs[0].get("role") == "system":
 247 |         c = msgs[0].get("content")
 248 |         sys_txt = c if isinstance(c, str) else \
 249 |             "\n".join(b.get("text", "") for b in c or []
 250 |                       if isinstance(b, dict))
 251 |         rest = msgs[1:]
 252 |     if tools:
 253 |         t = _tools_text(tools)
 254 |         sys_txt = (t + "\n\n" + sys_txt) if sys_txt else t
 255 |     if sys_txt is not None:
 256 |         out.append({"role": "system", "content": sys_txt})
 257 | 
 258 |     def _emit_tool(i, t):
 259 |         """tool 消息 → 独立 role:"tool"（模板负责环境标签包装并
 260 |         合并连续 tool 消息——qwen3_xml 方言）。
 261 | 
 262 |         段文本 = 内容 strip 后原样（模板对 tool content 亦做首尾
 263 |         trim），无 "\\n" 后缀——手术删 span 后剩空 wrapper 壳，与
 264 |         剥离渲染（content=""）逐字节对齐（保壳语义的 wrapper 版
 265 |         ——剥离≡手术红线）。"""
 266 |         txt = _serialize_content(t.get("content")).strip()
 267 |         pos = str(i)
 268 |         if _mark_value(t) is not None:
 269 |             if pos in strip:
 270 |                 out.append({"role": "tool",
 271 |                             "tool_call_id": t.get("tool_call_id"),
 272 |                             "content": ""})
 273 |                 return
 274 |             segments.append({"pos": pos,
 275 |                              "ref": t.get("tool_call_id") or pos,
 276 |                              "mi": len(out), "off": 0, "text": txt})
 277 |         out.append({"role": "tool",
 278 |                     "tool_call_id": t.get("tool_call_id"),
 279 |                     "content": txt})
 280 | 
```

| 代码（摘，运行时提取） | 说明 |
|---|---|
| `tools = list(tools or [])` | 原为 normalize_tools 调用——M4 退役后仅浅拷贝保形 |
| `sys_txt = (t + "\n\n" + sys_txt) if sys_txt else t` | **顺序翻转**：preamble 在前、system 文本在后（旧实现相反）。原生模板 tools 分支的输出序即如此——这是跨管线命中的必要条件之一 |
| `def _emit_tool(i, t):` | tool 消息**独立发射器**（替代旧 pending 收集 + 并入后继 user 消息的机器）。模板对 role:tool 自带处理：user 信封 + 环境标签对包装 + 连续 tool 消息合并——托管层不再自造合并逻辑，交还模板 |
| `txt = _serialize_content(t.get("content")).strip()` | 段文本 = 内容 strip 后原样（模板对 tool content 同样做首尾 trim）；与旧实现的关键差异：**无换行后缀** |
| `"content": ""})` | 剥离（carried）→ 保壳：content 置空但消息与 wrapper 壳保留——手术删 span 后剩的正是这个空壳形态（剥离即手术红线的 wrapper 版） |
| `segments.append({"pos": pos,` | 段注册：mi 指向本条独立 tool 消息、off=0（段文本 = 整条 content）——occurrence 消歧机器沿用不变 |

**主循环：新（tool 即时发射）**（左侧为文件行号）

```python
 308 |     for i, m in enumerate(rest, start=len(msgs) - len(rest)):
 309 |         # ↑ pos 键 = **原始消息列表**下标（与 scan_marks 同坐标系）——
 310 |         #   system 剥离后 enumerate 用 start 补回偏移
 311 |         if not isinstance(m, dict):
 312 |             continue
 313 |         role = m.get("role")
 314 |         if role == "tool":
 315 |             if not m.get("tool_call_id"):
 316 |                 raise ValueError("role:tool message missing tool_call_id")
 317 |             _emit_tool(i, m)
 318 |             continue
 319 |         if role == "assistant":
 320 |             out.append({"role": "assistant",
 321 |                         "content": _serialize_assistant(m)})
 322 |             continue
 323 |         # ---- user / system（非首条）/ 其他角色 ----
 324 |         mark = _mark_value(m)
 325 |         c = m.get("content")
 326 |         urole = role or "user"
 327 |         if isinstance(c, list):
 328 |             # parts 数组：一律走段机器（契约 v1 同款——无论有无标记）
 329 |             if mark is not None:
 330 |                 raise ValueError(
 331 |                     "message-level cache_control requires string "
 332 |                     "content (mark individual parts for list content)")
 333 |             segs, dropped = [], False
 334 |             for j, b in enumerate(c):
 335 |                 if not isinstance(b, dict) or b.get("type") != "text":
 336 |                     raise ValueError(
 337 |                         "unsupported content part in user message "
 338 |                         "(text only)")
 339 |                 txt = b.get("text", "") + "\n"
 340 |                 if _mark_value(b) is not None:
 341 |                     pos = f"{i}.{j}"
 342 |                     if pos in strip:
 343 |                         dropped = True
 344 |                         continue
 345 |                     segs.append([txt, pos, pos])
 346 |                 else:
 347 |                     segs.append([txt, None, None])
 348 |             _emit_user(segs, dropped, urole)
 349 |             continue
 350 |         if mark is not None:
 351 |             # 消息级标记（字符串 content 简写）：整条消息为一个可删段
 352 |             if not isinstance(c, str):
 353 |                 raise ValueError(
 354 |                     "message-level cache_control requires string "
 355 |                     "content (mark individual parts for list content)")
 356 |             pos = str(i)
 357 |             if pos in strip:
 358 |                 _emit_user([], True, urole)     # carried：剥离（保壳）
 359 |             else:
 360 |                 _emit_user([[c + "\n", pos, pos]], False, urole)
 361 |             continue
 362 |         if isinstance(c, str):
 363 |             # 纯字符串快路径（契约 v1 逐字一致：无对齐，原文 + "\n"）
 364 |             out.append({"role": urole, "content": c + "\n"})
 365 |             continue
 366 |         # content 为 None/其他：消息不产出（契约 v1 同款）
 367 | 
```

**主循环：旧（pending 收集 + 三处并入点 + 末尾 flush）**（左侧为文件行号）

```python
 274 |     for i, m in enumerate(rest, start=len(msgs) - len(rest)):
 275 |         # ↑ pos 键 = **原始消息列表**下标（与 scan_marks 同坐标系）——
 276 |         #   system 剥离后 enumerate 用 start 补回偏移
 277 |         if not isinstance(m, dict):
 278 |             continue
 279 |         role = m.get("role")
 280 |         if role == "tool":
 281 |             if not m.get("tool_call_id"):
 282 |                 raise ValueError("role:tool message missing tool_call_id")
 283 |             pending.append((i, m))
 284 |             continue
 285 |         if role == "assistant":
 286 |             if pending:
 287 |                 segs, dropped = _tool_segs()
 288 |                 pending = []
 289 |                 _emit_user(segs, dropped)
 290 |             out.append({"role": "assistant",
 291 |                         "content": _serialize_assistant(m)})
 292 |             continue
 293 |         # ---- user / system（非首条）/ 其他角色 ----
 294 |         mark = _mark_value(m)
 295 |         c = m.get("content")
 296 |         urole = role or "user"
 297 |         if isinstance(c, list):
 298 |             # parts 数组：一律走段机器（契约 v1 同款——无论有无 pending/标记）
 299 |             if mark is not None:
 300 |                 raise ValueError(
 301 |                     "message-level cache_control requires string "
 302 |                     "content (mark individual parts for list content)")
 303 |             segs, dropped = _tool_segs()
 304 |             pending = []
 305 |             for j, b in enumerate(c):
 306 |                 if not isinstance(b, dict) or b.get("type") != "text":
 307 |                     raise ValueError(
 308 |                         "unsupported content part in user message "
 309 |                         "(text only)")
 310 |                 txt = b.get("text", "") + "\n"
 311 |                 if _mark_value(b) is not None:
 312 |                     pos = f"{i}.{j}"
 313 |                     if pos in strip:
 314 |                         dropped = True
 315 |                         continue
 316 |                     segs.append([txt, pos, pos])
 317 |                 else:
 318 |                     segs.append([txt, None, None])
 319 |             _emit_user(segs, dropped, urole)
 320 |             continue
 321 |         if mark is not None:
 322 |             # 消息级标记（字符串 content 简写）：整条消息为一个可删段
 323 |             if not isinstance(c, str):
 324 |                 raise ValueError(
 325 |                     "message-level cache_control requires string "
 326 |                     "content (mark individual parts for list content)")
 327 |             segs, dropped = _tool_segs()
 328 |             pending = []
 329 |             pos = str(i)
 330 |             if pos in strip:
 331 |                 _emit_user(segs, True, urole)   # carried：剥离（保壳）
 332 |             else:
 333 |                 segs.append([c + "\n", pos, pos])
 334 |                 _emit_user(segs, False, urole)
 335 |             continue
 336 |         if pending:
 337 |             # 无标记字符串/空 content + 有 tool 待并：并入段机器
 338 |             segs, dropped = _tool_segs()
 339 |             pending = []
 340 |             if isinstance(c, str):
 341 |                 segs.append([c + "\n", None, None])
 342 |             _emit_user(segs, dropped, urole)
 343 |             continue
 344 |         if isinstance(c, str):
 345 |             # 纯字符串快路径（契约 v1 逐字一致：无对齐，原文 + "\n"）
 346 |             out.append({"role": urole, "content": c + "\n"})
 347 |             continue
 348 |         # content 为 None/其他且无 pending：消息不产出（契约 v1 同款）
 349 |     if pending:
 350 |         segs, dropped = _tool_segs()
 351 |         _emit_user(segs, dropped)
 352 | 
```

| 代码（摘，运行时提取） | 说明 |
|---|---|
| `_emit_tool(i, m)` | tool 消息即时发射（原为 pending.append 收集、延后合并） |
| `out.append({"role": "assistant",` | assistant 分支去掉 pending flush 前置块（不再有合并副作用） |
| `segs, dropped = [], False` | parts 数组分支：原 pending 吸收点删除——parts 段机器只管自己的 parts |
| `_emit_user([], True, urole)     # carried：剥离（保壳）` | 消息级剥离：空段列表 + dropped 保壳（原携带 pending 段合并剥离） |
| `_emit_user([[c + "\n", pos, pos]], False, urole)` | 消息级保留：直接构造单段（不再先吸收 pending） |

> 旧实现另有 `if pending:` 字符串并入分支与函数末尾的 pending flush 块，本次整体删除（见上「主循环：旧」尾部）。

> M5 净效果：物化输出的消息序列与原生形态一一对应（system/user/assistant/tool 各自独立），所有包装（环境标签对、连续合并、thinking 格式）交还模板处理——托管层只保留**可删段**语义。这是本地对拍 13 项全绿的结构基础。

## 2. flow.py——输出侧 tool parser 接入（6 处）

> 背景：托管路径此前响应组装**完全不经 vLLM 输出 parser**——content 恒为原始生成文本、finish_reason 恒 stop；qwen3_xml 下模型输出的 XML 工具调用文本原样漏给客户端。本次按原生 serving 同款机器与门控接入。

### F1 三个 helper（全新增）

**新代码**（左侧为文件行号）

```python
 253 | # ---------------- 输出侧 tool parser（qwen3_xml 等方言） ----------------
 254 | def _tool_parser_ctx(serving_chat, request, tok, ctk):
 255 |     """构造输出侧 parser（与原生 chat serving 同款机器/门控）。
 256 | 
 257 |     未配置 parser / 不带 tools / tool_choice=none → None（原始文本路径）。
 258 |     parser.init 失败 → None + 日志（降级不报错）。
 259 |     """
 260 |     pc = getattr(serving_chat, "parser_cls", None)
 261 |     auto = getattr(serving_chat, "enable_auto_tools", False)
 262 |     if pc is None or not auto or not request.tools:
 263 |         return None
 264 |     if request.tool_choice == "none":
 265 |         return None
 266 |     try:
 267 |         return pc(tok, request.tools,
 268 |                   chat_template_kwargs=dict(ctk or {}),
 269 |                   model_config=getattr(serving_chat, "model_config", None))
 270 |     except Exception as e:
 271 |         _log(f"tool parser init failed ({e!r}); raw content path")
 272 |         return None
 273 | 
 274 | 
 275 | def _tool_calls_wire(calls):
 276 |     """parser.parse 的 ToolFunction 列表 → OpenAI wire 形态 tool_calls。"""
 277 |     out = []
 278 |     for tc in calls or []:
 279 |         fn = getattr(tc, "function", None) or tc
 280 |         out.append({
 281 |             "id": getattr(tc, "id", None)
 282 |                   or f"chatcmpl-tool-{uuid.uuid4().hex[:24]}",
 283 |             "type": "function",
 284 |             "function": {"name": getattr(fn, "name", "") or "",
 285 |                          "arguments": getattr(fn, "arguments", "") or ""},
 286 |         })
 287 |     return out
 288 | 
 289 | 
 290 | def _dm_tool_calls_wire(tcs):
 291 |     """parse_delta 的 ChoiceDeltaToolCall 列表 → 可 JSON 化 dict 列表。"""
 292 |     out = []
 293 |     for tc in tcs or []:
 294 |         if hasattr(tc, "model_dump"):
 295 |             try:
 296 |                 out.append(tc.model_dump(exclude_unset=True,
 297 |                                          exclude_none=True))
 298 |                 continue
 299 |             except Exception:
 300 |                 pass
 301 |         out.append(tc if isinstance(tc, dict) else dict(tc))
 302 |     return out
 303 | 
 304 | 
```

| 代码（摘，运行时提取） | 说明 |
|---|---|
| `pc = getattr(serving_chat, "parser_cls", None)` | parser 类取自 serving 实例（serve 以 QWEN36_TOOL_PARSER=qwen3_xml 启动时由原生 serving 构造） |
| `if pc is None or not auto or not request.tools:` | 三门控：未配 parser / 未开 enable_auto_tools / 请求不带 tools → 原始文本路径（与原生一致，不带 tools 的请求行为零变化） |
| `if request.tool_choice == "none":` | tool_choice=none 显式禁用 → 原始文本路径 |
| `return pc(tok, request.tools,` | parser 构造——与原生 serving 完全同参（tokenizer/tools/chat_template_kwargs/model_config） |
| `except Exception as e:` | 构造失败降级不报错（原始文本路径，仅日志） |
| `def _tool_calls_wire(calls):` | 非流式适配：parser 返回的工具对象列表 → OpenAI wire 形态 dict（id 缺失时自造） |
| `def _dm_tool_calls_wire(tcs):` | 流式适配：增量消息携带的工具对象（pydantic）→ 可 JSON 化 dict（model_dump 窄化） |

### F2 非流式：tparser 构造 + 流式分支透传

**新代码**（左侧为文件行号）

```python
 392 |     rid = f"chatce-{uuid.uuid4().hex[:12]}"
 393 |     sampling = SamplingParams(temperature=temperature, max_tokens=max_tokens)
 394 | 
 395 |     # ---- 输出侧 tool parser（qwen3_xml 等；与原生 chat serving 同款
 396 |     #      机器/门控——带 tools 且 serve 配了 parser 时解析 tool_calls）----
 397 |     tparser = _tool_parser_ctx(serving_chat, request, tok, ctk)
 398 | 
 399 |     if request.stream:
 400 |         return _stream_chat_response(eng, rid, ids, fresh_spans, segments,
 401 |                                      sid, model, sampling, strip_all,
 402 |                                      sorted(fresh), carried_local, catchup,
 403 |                                      tparser, request)
 404 | 
 405 |     out_text, cached, n_gen, gen_ids = "", 0, 0, []
 406 |     async for out in eng.generate({"prompt_token_ids": ids}, sampling, rid):
 407 |         if out.outputs:
 408 |             out_text = out.outputs[0].text
 409 |             n_gen = len(out.outputs[0].token_ids)
 410 |             gen_ids = list(out.outputs[0].token_ids)
 411 |         cached = max(cached, _read_cached(out))
 412 | 
 413 |     tool_calls, content_out, finish = None, out_text, "stop"
 414 |     if tparser is not None:
 415 |         try:
 416 |             _reasoning, c_parsed, calls = tparser.parse(
 417 |                 out_text, request,
 418 |                 enable_auto_tools=getattr(serving_chat,
 419 |                                            "enable_auto_tools", False),
 420 |                 model_output_token_ids=gen_ids)
 421 |             if calls:
 422 |                 tool_calls = _tool_calls_wire(calls)
 423 |                 content_out = c_parsed or ""
 424 |                 finish = "tool_calls"
 425 |         except Exception as e:
 426 |             _log(f"tool parse failed ({e!r}); raw content fallback")
 427 | 
```

**旧代码**（左侧为文件行号）

```python
 340 |     rid = f"chatce-{uuid.uuid4().hex[:12]}"
 341 |     sampling = SamplingParams(temperature=temperature, max_tokens=max_tokens)
 342 | 
 343 |     if request.stream:
 344 |         return _stream_chat_response(eng, rid, ids, fresh_spans, segments,
 345 |                                      sid, model, sampling, strip_all,
 346 |                                      sorted(fresh), carried_local, catchup)
 347 | 
 348 |     out_text, cached, n_gen = "", 0, 0
 349 |     async for out in eng.generate({"prompt_token_ids": ids}, sampling, rid):
 350 |         if out.outputs:
 351 |             out_text = out.outputs[0].text
 352 |             n_gen = len(out.outputs[0].token_ids)
 353 |         cached = max(cached, _read_cached(out))
 354 | 
```

| 代码（摘，运行时提取） | 说明 |
|---|---|
| `tparser = _tool_parser_ctx(serving_chat, request, tok, ctk)` | 分流前的统一构造点：非流式直接用，流式经参数透传（见 F5 签名） |
| `return _stream_chat_response(eng, rid, ids, fresh_spans, segments,` | 流式分支新增 tparser/request 两个透传参数 |
| `gen_ids = list(out.outputs[0].token_ids)` | 生成 token id 全量捕获——原生 parse 需要 model_output_token_ids |

### F3 非流式：parse + tool_calls 装配（生成完成后、手术前）

| 代码（摘，运行时提取） | 说明 |
|---|---|
| `tool_calls, content_out, finish = None, out_text, "stop"` | 三态初值：默认原始文本路径 |
| `_reasoning, c_parsed, calls = tparser.parse(` | 一次性解析——与原生 serving 逐参同款（三元组返回：reasoning/content/工具对象） |
| `if calls:` | 有工具调用 → wire 形态 + content 取解析余量 + finish_reason 切换为 tool_calls（OpenAI 语义） |
| `_log(f"tool parse failed ({e!r}); raw content fallback")` | 解析失败降级回原始文本（不报错、不影响删除契约——托管路径的自愈优先级始终高于工具解析） |

### F4 非流式：响应组装

**新代码**（左侧为文件行号）

```python
 437 |     del_tok = sum(d["tokens"] for d in deleted)
 438 |     message = {"role": "assistant", "content": content_out}
 439 |     if tool_calls:
 440 |         message["tool_calls"] = tool_calls
 441 |     return {
 442 |         "id": rid, "object": "chat.completion",
 443 |         "created": int(time.time()), "model": model,
 444 |         "choices": [{"index": 0, "finish_reason": finish,
 445 |                      "message": message}],
```

**旧代码**（左侧为文件行号）

```python
 364 |     del_tok = sum(d["tokens"] for d in deleted)
 365 |     return {
 366 |         "id": rid, "object": "chat.completion",
 367 |         "created": int(time.time()), "model": model,
 368 |         "choices": [{"index": 0, "finish_reason": "stop",
 369 |                      "message": {"role": "assistant",
 370 |                                  "content": out_text}}],
```

| 代码（摘，运行时提取） | 说明 |
|---|---|
| `message = {"role": "assistant", "content": content_out}` | content 从原始生成文本改为解析余量（无工具调用时二者相同） |
| `if tool_calls:` | 条件挂载 tool_calls 字段（无工具调用时字段不出现——与原生一致） |
| `"choices": [{"index": 0, "finish_reason": finish,` | 原硬编码 stop → 三态变量（stop / tool_calls） |

### F5 流式：签名扩位 + docstring 口径

**新代码（签名与 docstring）**（左侧为文件行号）

```python
 463 | def _stream_chat_response(eng, rid, ids, fresh_spans, segments, sid, model,
 464 |                           sampling, strip_all, fresh, carried_local, catchup,
 465 |                           tparser=None, request=None):
 466 |     """流式 chat.completion.chunk（SSE）——先答后删 + 追平/回执契约。
 467 | 
 468 |     进入本函数时分类/追平/有效 prompt 已完成；流中仅生成增量。正常完成
 469 |     后：fresh 手术 → 注册最终链 → 账本写透 → usage 尾帧 → [DONE]。
 470 |     客户端提前断开：finally 兜底注册（ids, strip_all）——fresh 未执行
 471 |     未记账，下轮按 fresh 重来（幂等）。
 472 | 
 473 |     尾帧 cache_marks 与非流式对齐：fresh / carried_local / caught_up
 474 |     三态齐全（catchup 轮不再显示为空 marks——2026-10-30 事故的
 475 |     可观测性修复）。
 476 | 
 477 |     输出侧 tool parser（qwen3_xml 等）：parse_delta 增量驱动（与原生
 478 |     同款）——content 照常流式，工具调用文本被抑制并以 delta.tool_calls
 479 |     增量下发；解析失败降级回原始文本流。
 480 |     """
```

| 代码（摘，运行时提取） | 说明 |
|---|---|
| `tparser=None, request=None):` | 两个默认参数——未迁移调用点行为不变（默认原始文本路径） |
| `输出侧 tool parser（qwen3_xml 等）：parse_delta 增量驱动（与原生` | docstring 口径合同：增量驱动、工具文本抑制、增量下发、失败降级 |

### F6 流式：gen() 内增量循环（含闭包陷阱修复）

**新代码**（左侧为文件行号）

```python
  84 |         try:
  85 |             enc = tok(text, add_special_tokens=False,
  86 |                       return_offsets_mapping=True)
  87 |             self._starts = [o[0] for o in enc["offset_mapping"]]
  88 |         except Exception:
  89 |             self._starts = False
  90 | 
  91 |     def __call__(self, char_pos):
  92 |         if self._starts is False:
  93 |             return len(self.tok.encode(self.text[:char_pos],
  94 |                                        add_special_tokens=False))
  95 |         import bisect
  96 |         return bisect.bisect_left(self._starts, char_pos)
  97 | 
  98 | 
  99 | def _locate_segments(segments, wanted, text, tok):
 100 |     """标记段（文档序）→ {pos: (tokA, tokB)}；找不到 → ValueError。
 101 | 
 102 |     定位口径与旧版 label 定位一致（occurrence 消歧 + 消息末段 rstrip
 103 |     降级），span 覆盖段文本（含内部尾随 \n；末段 rstrip 与模板 strip
 104 |     对齐——手术剔除后与下一轮物化剥离逐字节对齐）。
 105 |     """
 106 |     idx = _TokenIndexer(tok, text)
 107 |     want = set(wanted)
 108 |     out = {}
 109 |     for seg in segments:
 110 |         if seg["pos"] not in want:
 111 |             continue
 112 |         content = seg["text"]
 113 |         occurrence = int(seg.get("occurrence") or 1)
 114 |         pos = _find_occurrence(text, content, occurrence)
 115 |         if pos < 0:
 116 |             stripped = content.rstrip()
 117 |             if stripped and stripped != content:
 118 |                 pos = _find_occurrence(text, stripped, occurrence)
 119 |                 if pos >= 0:
 120 |                     content = stripped
 121 |         if pos < 0:
 122 |             raise ValueError(
 123 |                 f"marked content at position {seg['pos']} not found "
 124 |                 f"verbatim in rendered prompt")
 125 |         out[seg["pos"]] = (idx(pos), idx(pos + len(content)))
 126 |     missing = want - set(out)
 127 |     if missing:
 128 |         raise ValueError(f"marked positions not renderable: {sorted(missing)}")
 129 |     return out
 130 | 
 131 | 
 132 | # ---------------- 错误与分流 ----------------
 133 | def _err(code, msg):
 134 |     return {"error": {"message": msg, "type": "cache_edit_error",
 135 |                       "code": code},
 136 |             "status_code": code}
 137 | 
 138 | 
 139 | def is_cache_edit_request(request) -> bool:
 140 |     """分流判据（契约 v2）：顶层 session_id 存在，或消息携带 cache_control
 141 |     标记（任意取值——非法值也要分流进托管路径，在标记扫描处得到显式
 142 |     400，不得静默走原生）。无任何扩展 → 100% 原生路径。"""
 143 |     if request.session_id:
 144 |         return True
 145 |     try:
 146 |         msgs = [m if isinstance(m, dict) else dict(m)
 147 |                 for m in (request.messages or [])]
 148 |     except Exception:
 149 |         return False
 150 |     return materialize.has_marks(msgs)
 151 | 
 152 | 
 153 | def _tools_to_dicts(tools):
 154 |     """pydantic tools 参数 → dict 形态（物化层烘焙进 system 用）。"""
 155 |     if not tools:
 156 |         return tools
 157 |     return [t if isinstance(t, dict) else t.model_dump(exclude_none=True)
 158 |             for t in tools]
 159 | 
 160 | 
 161 | def _warn_dropped(sid, local, marks, n_msgs):
 162 |     """漏带标记告警：本地已删但请求未标记（客户端纪律排障信号）。"""
 163 |     for p in sorted(local):
 164 |         if p not in marks:
 165 |             try:
 166 |                 mi = int(p.split(".")[0])
 167 |             except ValueError:
 168 |                 continue
 169 |             if mi < n_msgs:
 170 |                 _log(f"WARNING session={sid}: position {p} deleted locally "
 171 |                      f"but unmarked in this request — deleted content may "
 172 |                      f"resurrect (client dropped the mark)")
 173 | 
 174 | 
 175 | # ---------------- 追平（prefill 前，作用于本地旧链）----------------
 176 | async def _catchup(eng, tok, sid, request, messages, chain, local,
 177 |                    carried_local, catchup):
 178 |     """追平手术：本地态物化定位 → 前缀比对守卫 → delete_spans。
 179 | 
 180 |     坐标同源守卫：span 在"同步前本地态"的物化里定位（append-only 下
 181 |     其前缀恰为旧链——共享态渲染里追平目标不存在，无从表达）。
 182 |     守卫不过 / 手术失败 → False（调用方退全量，注册表不动）。
 183 |     成功 → 注册表更新为（压缩链, local ∪ catchup），返回 True。
 184 |     """
 185 |     ctk = getattr(request, "chat_template_kwargs", None) or {}
 186 |     msgs_local, segs_local = materialize.materialize(
 187 |         messages, tools=_tools_to_dicts(request.tools),
 188 |         strip_positions=set(carried_local))
 189 |     text_local = tok.apply_chat_template(
 190 |         msgs_local, tokenize=False, add_generation_prompt=True, **ctk)
 191 |     T_local = tok.encode(text_local, add_special_tokens=False)
 192 |     # 生成提示后缀（Qwen3.6 恒带 <think> 脚手架——enable_thinking=False
 193 |     # 也只是空块）不能与后续历史轮的 assistant 渲染前缀对齐：链尾脚手架
 194 |     # 对上"历史里同一轮的 assistant 消息"必然分叉。守卫比较前从两侧
 195 |     # 剥掉等长后缀（当前 cTk 与链渲染时不同 → 长度不符 → 守卫自然拒绝）。
 196 |     text_nogen = tok.apply_chat_template(
 197 |         msgs_local, tokenize=False, add_generation_prompt=False, **ctk)
 198 |     n_gen = len(T_local) - len(
 199 |         tok.encode(text_nogen, add_special_tokens=False))
 200 |     hist_len = max(0, len(chain) - n_gen)
 201 |     if hist_len <= 0:
 202 |         _log(f"catchup guard: chain shorter than generation prompt "
 203 |               f"session={sid}; nothing to catch up -> full prefill")
 204 |         return False
 205 |     if list(T_local[:hist_len]) != list(chain[:hist_len]):
 206 |         _log(f"catchup guard: re-render mismatch session={sid} "
 207 |              f"(history rewritten?); skipping catchup -> full prefill")
 208 |         return False
 209 |     spans = _locate_segments(segs_local, catchup, text_local, tok)
 210 |     span_list = sorted(spans[p] for p in catchup)
 211 |     rec = await _rpc_async(eng, {"op": "delete_spans", "ids": list(chain),
 212 |                                  "spans": span_list})
 213 |     if rec.get("status") != "ok":
 214 |         raise RuntimeError(f"catchup surgery failed: {rec.get('error')}")
 215 |     compact = rec.get("compact_ids") or []
 216 |     _REGISTRY.record(sid, compact, set(local) | set(catchup))
 217 |     _log(f"catchup session={sid}: spans={sorted(catchup)} "
 218 |          f"chain {len(chain)} -> {len(compact)} tokens, "
 219 |          f"surgery {rec.get('surgery_ms', 0):.1f}ms")
 220 |     return True
 221 | 
 222 | 
 223 | # ---------------- fresh 手术（生成后，作用于当前请求链）----------------
 224 | async def _execute_fresh(eng, ids, fresh_spans, segments):
 225 |     """生成后执行 fresh 删除（先答后删的第二半）。
 226 | 
 227 |     返回 (deleted 回执, edit_errors, compact_ids 或 None)。
 228 |     运行期失败 → 回执 200 + edit_errors（契约不变）；记账由调用方
 229 |     无条件写透（claim 语义——手术失败时下轮追平自愈 KV）。
 230 |     """
 231 |     if not fresh_spans:
 232 |         return [], [], None
 233 |     refs = {s["pos"]: s["ref"] for s in segments}
 234 |     span_list = sorted(fresh_spans.values())
 235 |     try:
 236 |         rec = await _rpc_async(eng, {"op": "delete_spans", "ids": list(ids),
 237 |                                      "spans": span_list})
 238 |         if rec.get("status") != "ok":
 239 |             raise RuntimeError(f"surgery failed: {rec.get('error')}")
 240 |         compact = rec.get("compact_ids") or []
 241 |         deleted = [{"ref": refs.get(p, p),
 242 |                     "tokens": B - A,
 243 |                     "surgery_ms": rec.get("surgery_ms", 0.0),
 244 |                     "blocks_injected": rec.get("blocks_injected", 0)}
 245 |                    for p, (A, B) in sorted(fresh_spans.items())]
 246 |         return deleted, [], compact
 247 |     except Exception as e:
 248 |         _log(f"fresh surgery failed ({e!r}); ledger still records the "
 249 |              f"deletion (next-turn catchup heals the KV)")
 250 |         return [], [{"error": str(e)}], None
 251 | 
 252 | 
 253 | # ---------------- 输出侧 tool parser（qwen3_xml 等方言） ----------------
 254 | def _tool_parser_ctx(serving_chat, request, tok, ctk):
 255 |     """构造输出侧 parser（与原生 chat serving 同款机器/门控）。
 256 | 
 257 |     未配置 parser / 不带 tools / tool_choice=none → None（原始文本路径）。
 258 |     parser.init 失败 → None + 日志（降级不报错）。
 259 |     """
 260 |     pc = getattr(serving_chat, "parser_cls", None)
 261 |     auto = getattr(serving_chat, "enable_auto_tools", False)
 262 |     if pc is None or not auto or not request.tools:
 263 |         return None
 264 |     if request.tool_choice == "none":
 265 |         return None
 266 |     try:
 267 |         return pc(tok, request.tools,
 268 |                   chat_template_kwargs=dict(ctk or {}),
 269 |                   model_config=getattr(serving_chat, "model_config", None))
 270 |     except Exception as e:
 271 |         _log(f"tool parser init failed ({e!r}); raw content path")
 272 |         return None
 273 | 
 274 | 
 275 | def _tool_calls_wire(calls):
 276 |     """parser.parse 的 ToolFunction 列表 → OpenAI wire 形态 tool_calls。"""
 277 |     out = []
 278 |     for tc in calls or []:
 279 |         fn = getattr(tc, "function", None) or tc
 280 |         out.append({
 281 |             "id": getattr(tc, "id", None)
 282 |                   or f"chatcmpl-tool-{uuid.uuid4().hex[:24]}",
 283 |             "type": "function",
 284 |             "function": {"name": getattr(fn, "name", "") or "",
 285 |                          "arguments": getattr(fn, "arguments", "") or ""},
 286 |         })
 287 |     return out
 288 | 
 289 | 
 290 | def _dm_tool_calls_wire(tcs):
 291 |     """parse_delta 的 ChoiceDeltaToolCall 列表 → 可 JSON 化 dict 列表。"""
 292 |     out = []
 293 |     for tc in tcs or []:
 294 |         if hasattr(tc, "model_dump"):
 295 |             try:
 296 |                 out.append(tc.model_dump(exclude_unset=True,
 297 |                                          exclude_none=True))
 298 |                 continue
 299 |             except Exception:
 300 |                 pass
 301 |         out.append(tc if isinstance(tc, dict) else dict(tc))
 302 |     return out
 303 | 
 304 | 
 305 | # ---------------- chat 托管主入口 ----------------
 306 | async def handle_chat(serving_chat, request, raw_request=None):
 307 |     """带在位删除标记的 /v1/chat/completions 处理（先答后删 + 多实例）。
 308 | 
 309 |     返回：非流式 → 完整响应 dict；流式 → StreamingResponse（SSE）；
 310 |     错误 → _err dict（api_router 转 4xx）。
 311 |     """
 312 |     if not API_ENABLED:
 313 |         return _err(
 314 |             400,
 315 |             "cache-edit API is internal-only and disabled on this deployment "
 316 |             "(set CACHE_EDIT_API=1 to enable); the request carried cache-edit "
 317 |             "extension fields, so it is rejected explicitly instead of being "
 318 |             "silently ignored")
 319 | 
 320 |     eng = serving_chat.engine_client
 321 |     tok = _get_tokenizer(serving_chat)
 322 |     if tok is None:
 323 |         return _err(500, "tokenizer unavailable (cache_edit init failed)")
 324 | 
 325 |     sid = request.session_id or "default"
 326 |     model = request.model or "default"
 327 | 
 328 |     messages = [m if isinstance(m, dict) else dict(m)
 329 |                 for m in (request.messages or [])]
 330 |     body_max_tokens = (request.max_completion_tokens
 331 |                        if request.max_completion_tokens is not None
 332 |                        else request.max_tokens)
 333 |     max_tokens = int(body_max_tokens) if body_max_tokens else None
 334 |     temperature = float(request.temperature
 335 |                         if request.temperature is not None else 0.0)
 336 | 
 337 |     # ---- 1) 契约校验：标记扫描（非法值/挂法 400）----
 338 |     try:
 339 |         marks = materialize.scan_marks(messages)
 340 |     except ValueError as e:
 341 |         return _err(400, str(e))
 342 | 
 343 |     # ---- 2) 三态分类 ----
 344 |     chain, local = _REGISTRY.get(sid)
 345 |     carried_local = sorted(p for p in marks if p in local)
 346 |     candidates = sorted(p for p in marks if p not in local)
 347 |     catchup, fresh = [], []
 348 |     if candidates:
 349 |         shared = await _LEDGER.read(sid)     # None = 不可达（降级）
 350 |         if shared is None:
 351 |             _log(f"ledger unreachable; treating {len(candidates)} "
 352 |                  f"candidate mark(s) as fresh (degraded, self-healing)")
 353 |             fresh = candidates
 354 |         else:
 355 |             catchup = [p for p in candidates if p in shared]
 356 |             fresh = [p for p in candidates if p not in shared]
 357 |     _warn_dropped(sid, local, marks, len(messages))
 358 |     _log(f"session={sid}: marks={sorted(marks)} "
 359 |          f"carried_local={carried_local} catchup={catchup} fresh={fresh}")
 360 | 
 361 |     # ---- 3) 追平（prefill 前；仅当有本地旧链且存在 missing）----
 362 |     if catchup and chain:
 363 |         try:
 364 |             await _catchup(eng, tok, sid, request, messages, chain, local,
 365 |                            carried_local, catchup)
 366 |         except Exception as e:
 367 |             _log(f"catchup failed -> full prefill: {e!r}")
 368 | 
 369 |     # ---- 4) 有效 prompt（共享态物化：carried 剥离、fresh 保留渲染）----
 370 |     strip_all = set(carried_local) | set(catchup)
 371 |     ctk = getattr(request, "chat_template_kwargs", None) or {}
 372 |     if materialize.is_managed(messages):
 373 |         try:
 374 |             msgs_eff, segments = materialize.materialize(
 375 |                 messages, tools=_tools_to_dicts(request.tools),
 376 |                 strip_positions=strip_all)
 377 |         except ValueError as e:
 378 |             return _err(400, str(e))
 379 |         text = tok.apply_chat_template(
 380 |             msgs_eff, tokenize=False, add_generation_prompt=True, **ctk)
 381 |     else:
 382 |         segments = []
 383 |         text = tok.apply_chat_template(
 384 |             messages, tokenize=False, add_generation_prompt=True, **ctk)
 385 |     ids = tok.encode(text, add_special_tokens=False)
 386 |     try:
 387 |         fresh_spans = _locate_segments(segments, fresh, text, tok)
 388 |     except ValueError as e:
 389 |         return _err(400, str(e))
 390 | 
 391 |     # ---- 5/6) 生成（先答后删：fresh 内容在本轮上下文）----
 392 |     rid = f"chatce-{uuid.uuid4().hex[:12]}"
 393 |     sampling = SamplingParams(temperature=temperature, max_tokens=max_tokens)
 394 | 
 395 |     # ---- 输出侧 tool parser（qwen3_xml 等；与原生 chat serving 同款
 396 |     #      机器/门控——带 tools 且 serve 配了 parser 时解析 tool_calls）----
 397 |     tparser = _tool_parser_ctx(serving_chat, request, tok, ctk)
 398 | 
 399 |     if request.stream:
 400 |         return _stream_chat_response(eng, rid, ids, fresh_spans, segments,
 401 |                                      sid, model, sampling, strip_all,
 402 |                                      sorted(fresh), carried_local, catchup,
 403 |                                      tparser, request)
 404 | 
 405 |     out_text, cached, n_gen, gen_ids = "", 0, 0, []
 406 |     async for out in eng.generate({"prompt_token_ids": ids}, sampling, rid):
 407 |         if out.outputs:
 408 |             out_text = out.outputs[0].text
 409 |             n_gen = len(out.outputs[0].token_ids)
 410 |             gen_ids = list(out.outputs[0].token_ids)
 411 |         cached = max(cached, _read_cached(out))
 412 | 
 413 |     tool_calls, content_out, finish = None, out_text, "stop"
 414 |     if tparser is not None:
 415 |         try:
 416 |             _reasoning, c_parsed, calls = tparser.parse(
 417 |                 out_text, request,
 418 |                 enable_auto_tools=getattr(serving_chat,
 419 |                                            "enable_auto_tools", False),
 420 |                 model_output_token_ids=gen_ids)
 421 |             if calls:
 422 |                 tool_calls = _tool_calls_wire(calls)
 423 |                 content_out = c_parsed or ""
 424 |                 finish = "tool_calls"
 425 |         except Exception as e:
 426 |             _log(f"tool parse failed ({e!r}); raw content fallback")
 427 | 
 428 |     # ---- 7) 术后 fresh 手术 + 注册 + 账本写透 ----
 429 |     deleted, edit_errors, compact = await _execute_fresh(
 430 |         eng, ids, fresh_spans, segments)
 431 |     new_local = set(strip_all) | (set(fresh) if compact is not None else set())
 432 |     _REGISTRY.record(sid, compact if compact is not None else list(ids),
 433 |                      new_local)
 434 |     if fresh:
 435 |         await _LEDGER.append(sid, set(fresh))   # 响应前写透（claim 语义）
 436 | 
 437 |     del_tok = sum(d["tokens"] for d in deleted)
 438 |     message = {"role": "assistant", "content": content_out}
 439 |     if tool_calls:
 440 |         message["tool_calls"] = tool_calls
 441 |     return {
 442 |         "id": rid, "object": "chat.completion",
 443 |         "created": int(time.time()), "model": model,
 444 |         "choices": [{"index": 0, "finish_reason": finish,
 445 |                      "message": message}],
 446 |         "usage": {"prompt_tokens": len(ids),
 447 |                   "completion_tokens": n_gen,
 448 |                   "total_tokens": len(ids) + n_gen,
 449 |                   "cached_tokens": cached,
 450 |                   "recomputed_tokens": len(ids) - cached,
 451 |                   "prompt_tokens_details": {
 452 |                       "cached_tokens": cached,
 453 |                       "cache_deleted_input_tokens": del_tok},
 454 |                   "deleted": deleted,
 455 |                   "edit_errors": edit_errors},
 456 |         "cache_marks": {"fresh": sorted(fresh),
 457 |                         "carried_local": sorted(carried_local),
 458 |                         "caught_up": sorted(catchup)},
 459 |     }
 460 | 
 461 | 
 462 | # ---------------- 流式路径 ----------------
 463 | def _stream_chat_response(eng, rid, ids, fresh_spans, segments, sid, model,
 464 |                           sampling, strip_all, fresh, carried_local, catchup,
 465 |                           tparser=None, request=None):
 466 |     """流式 chat.completion.chunk（SSE）——先答后删 + 追平/回执契约。
 467 | 
 468 |     进入本函数时分类/追平/有效 prompt 已完成；流中仅生成增量。正常完成
 469 |     后：fresh 手术 → 注册最终链 → 账本写透 → usage 尾帧 → [DONE]。
 470 |     客户端提前断开：finally 兜底注册（ids, strip_all）——fresh 未执行
 471 |     未记账，下轮按 fresh 重来（幂等）。
 472 | 
 473 |     尾帧 cache_marks 与非流式对齐：fresh / carried_local / caught_up
 474 |     三态齐全（catchup 轮不再显示为空 marks——2026-10-30 事故的
 475 |     可观测性修复）。
 476 | 
 477 |     输出侧 tool parser（qwen3_xml 等）：parse_delta 增量驱动（与原生
 478 |     同款）——content 照常流式，工具调用文本被抑制并以 delta.tool_calls
 479 |     增量下发；解析失败降级回原始文本流。
 480 |     """
 481 |     from starlette.responses import StreamingResponse
 482 | 
 483 |     async def gen():
 484 |         base = {"id": rid, "object": "chat.completion.chunk",
 485 |                 "created": int(time.time()), "model": model}
 486 |         out_text, cached, n_gen, finish = "", 0, 0, None
 487 |         registered = False
 488 | 
 489 |         def sse(obj):
 490 |             return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"
 491 | 
 492 |         # 首帧：role delta（OpenAI 惯例）
 493 |         yield sse({**base, "choices": [{"index": 0,
 494 |                    "delta": {"role": "assistant", "content": ""},
 495 |                    "finish_reason": None}]})
 496 |         try:
 497 |             # 闭包陷阱规避：tparser 在本生成器内会被降级赋值（parse_delta
 498 |             # 失败 → None），先绑定局部快照——否则 Python 作用域把它当
 499 |             # gen() 局部变量，首轮读取即 UnboundLocalError（2026-10-31
 500 |             # 10007 实测事故：全部流式请求中途夭折）
 501 |             tp = tparser
 502 |             prev_ntok = 0
 503 |             tools_seen = False
 504 |             async for out in eng.generate({"prompt_token_ids": ids},
 505 |                                            sampling, rid):
 506 |                 cached = max(cached, _read_cached(out))
 507 |                 if not out.outputs:
 508 |                     continue
 509 |                 o = out.outputs[0]
 510 |                 n_gen = len(o.token_ids)
 511 |                 if o.text.startswith(out_text):
 512 |                     delta = o.text[len(out_text):]
 513 |                 else:
 514 |                     delta = o.text
 515 |                 dtok = list(o.token_ids)[prev_ntok:]
 516 |                 prev_ntok = len(o.token_ids)
 517 |                 out_text = o.text
 518 |                 if tp is not None:
 519 |                     # parse_delta 增量驱动：content 照常流出；工具调用
 520 |                     # 文本被抑制、以 delta.tool_calls 增量下发
 521 |                     dm = None
 522 |                     try:
 523 |                         dm = tp.parse_delta(
 524 |                             delta_text=delta, delta_token_ids=dtok,
 525 |                             request=request, prompt_token_ids=list(ids),
 526 |                             finished=o.finish_reason is not None)
 527 |                     except Exception as e:
 528 |                         _log(f"parse_delta failed ({e!r}); raw stream")
 529 |                         tp = None
 530 |                     if dm is not None:
 531 |                         c = getattr(dm, "content", None)
 532 |                         if c:
 533 |                             yield sse({**base, "choices": [{"index": 0,
 534 |                                        "delta": {"content": c},
 535 |                                        "finish_reason": None}]})
 536 |                         tcs = getattr(dm, "tool_calls", None)
 537 |                         if tcs:
 538 |                             tools_seen = True
 539 |                             yield sse({**base, "choices": [{"index": 0,
 540 |                                        "delta": {"tool_calls":
 541 |                                                  _dm_tool_calls_wire(tcs)},
 542 |                                        "finish_reason": None}]})
 543 |                     if o.finish_reason:
 544 |                         finish = o.finish_reason
 545 |                         break
 546 |                     continue
 547 |                 if delta:
 548 |                     yield sse({**base, "choices": [{"index": 0,
 549 |                                "delta": {"content": delta},
 550 |                                "finish_reason": None}]})
 551 |                 if o.finish_reason:
 552 |                     finish = o.finish_reason
 553 |                     break
 554 |             if finish is None:
 555 |                 finish = "stop"
 556 |             if tools_seen and finish == "stop":
 557 |                 finish = "tool_calls"
```

**旧代码**（左侧为文件行号）

```python
  84 |         try:
  85 |             enc = tok(text, add_special_tokens=False,
  86 |                       return_offsets_mapping=True)
  87 |             self._starts = [o[0] for o in enc["offset_mapping"]]
  88 |         except Exception:
  89 |             self._starts = False
  90 | 
  91 |     def __call__(self, char_pos):
  92 |         if self._starts is False:
  93 |             return len(self.tok.encode(self.text[:char_pos],
  94 |                                        add_special_tokens=False))
  95 |         import bisect
  96 |         return bisect.bisect_left(self._starts, char_pos)
  97 | 
  98 | 
  99 | def _locate_segments(segments, wanted, text, tok):
 100 |     """标记段（文档序）→ {pos: (tokA, tokB)}；找不到 → ValueError。
 101 | 
 102 |     定位口径与旧版 label 定位一致（occurrence 消歧 + 消息末段 rstrip
 103 |     降级），span 覆盖段文本（含内部尾随 \n；末段 rstrip 与模板 strip
 104 |     对齐——手术剔除后与下一轮物化剥离逐字节对齐）。
 105 |     """
 106 |     idx = _TokenIndexer(tok, text)
 107 |     want = set(wanted)
 108 |     out = {}
 109 |     for seg in segments:
 110 |         if seg["pos"] not in want:
 111 |             continue
 112 |         content = seg["text"]
 113 |         occurrence = int(seg.get("occurrence") or 1)
 114 |         pos = _find_occurrence(text, content, occurrence)
 115 |         if pos < 0:
 116 |             stripped = content.rstrip()
 117 |             if stripped and stripped != content:
 118 |                 pos = _find_occurrence(text, stripped, occurrence)
 119 |                 if pos >= 0:
 120 |                     content = stripped
 121 |         if pos < 0:
 122 |             raise ValueError(
 123 |                 f"marked content at position {seg['pos']} not found "
 124 |                 f"verbatim in rendered prompt")
 125 |         out[seg["pos"]] = (idx(pos), idx(pos + len(content)))
 126 |     missing = want - set(out)
 127 |     if missing:
 128 |         raise ValueError(f"marked positions not renderable: {sorted(missing)}")
 129 |     return out
 130 | 
 131 | 
 132 | # ---------------- 错误与分流 ----------------
 133 | def _err(code, msg):
 134 |     return {"error": {"message": msg, "type": "cache_edit_error",
 135 |                       "code": code},
 136 |             "status_code": code}
 137 | 
 138 | 
 139 | def is_cache_edit_request(request) -> bool:
 140 |     """分流判据（契约 v2）：顶层 session_id 存在，或消息携带 cache_control
 141 |     标记（任意取值——非法值也要分流进托管路径，在标记扫描处得到显式
 142 |     400，不得静默走原生）。无任何扩展 → 100% 原生路径。"""
 143 |     if request.session_id:
 144 |         return True
 145 |     try:
 146 |         msgs = [m if isinstance(m, dict) else dict(m)
 147 |                 for m in (request.messages or [])]
 148 |     except Exception:
 149 |         return False
 150 |     return materialize.has_marks(msgs)
 151 | 
 152 | 
 153 | def _tools_to_dicts(tools):
 154 |     """pydantic tools 参数 → dict 形态（物化层烘焙进 system 用）。"""
 155 |     if not tools:
 156 |         return tools
 157 |     return [t if isinstance(t, dict) else t.model_dump(exclude_none=True)
 158 |             for t in tools]
 159 | 
 160 | 
 161 | def _warn_dropped(sid, local, marks, n_msgs):
 162 |     """漏带标记告警：本地已删但请求未标记（客户端纪律排障信号）。"""
 163 |     for p in sorted(local):
 164 |         if p not in marks:
 165 |             try:
 166 |                 mi = int(p.split(".")[0])
 167 |             except ValueError:
 168 |                 continue
 169 |             if mi < n_msgs:
 170 |                 _log(f"WARNING session={sid}: position {p} deleted locally "
 171 |                      f"but unmarked in this request — deleted content may "
 172 |                      f"resurrect (client dropped the mark)")
 173 | 
 174 | 
 175 | # ---------------- 追平（prefill 前，作用于本地旧链）----------------
 176 | async def _catchup(eng, tok, sid, request, messages, chain, local,
 177 |                    carried_local, catchup):
 178 |     """追平手术：本地态物化定位 → 前缀比对守卫 → delete_spans。
 179 | 
 180 |     坐标同源守卫：span 在"同步前本地态"的物化里定位（append-only 下
 181 |     其前缀恰为旧链——共享态渲染里追平目标不存在，无从表达）。
 182 |     守卫不过 / 手术失败 → False（调用方退全量，注册表不动）。
 183 |     成功 → 注册表更新为（压缩链, local ∪ catchup），返回 True。
 184 |     """
 185 |     ctk = getattr(request, "chat_template_kwargs", None) or {}
 186 |     msgs_local, segs_local = materialize.materialize(
 187 |         messages, tools=_tools_to_dicts(request.tools),
 188 |         strip_positions=set(carried_local))
 189 |     text_local = tok.apply_chat_template(
 190 |         msgs_local, tokenize=False, add_generation_prompt=True, **ctk)
 191 |     T_local = tok.encode(text_local, add_special_tokens=False)
 192 |     # 生成提示后缀（Qwen3.6 恒带 <think> 脚手架——enable_thinking=False
 193 |     # 也只是空块）不能与后续历史轮的 assistant 渲染前缀对齐：链尾脚手架
 194 |     # 对上"历史里同一轮的 assistant 消息"必然分叉。守卫比较前从两侧
 195 |     # 剥掉等长后缀（当前 cTk 与链渲染时不同 → 长度不符 → 守卫自然拒绝）。
 196 |     text_nogen = tok.apply_chat_template(
 197 |         msgs_local, tokenize=False, add_generation_prompt=False, **ctk)
 198 |     n_gen = len(T_local) - len(
 199 |         tok.encode(text_nogen, add_special_tokens=False))
 200 |     hist_len = max(0, len(chain) - n_gen)
 201 |     if hist_len <= 0:
 202 |         _log(f"catchup guard: chain shorter than generation prompt "
 203 |               f"session={sid}; nothing to catch up -> full prefill")
 204 |         return False
 205 |     if list(T_local[:hist_len]) != list(chain[:hist_len]):
 206 |         _log(f"catchup guard: re-render mismatch session={sid} "
 207 |              f"(history rewritten?); skipping catchup -> full prefill")
 208 |         return False
 209 |     spans = _locate_segments(segs_local, catchup, text_local, tok)
 210 |     span_list = sorted(spans[p] for p in catchup)
 211 |     rec = await _rpc_async(eng, {"op": "delete_spans", "ids": list(chain),
 212 |                                  "spans": span_list})
 213 |     if rec.get("status") != "ok":
 214 |         raise RuntimeError(f"catchup surgery failed: {rec.get('error')}")
 215 |     compact = rec.get("compact_ids") or []
 216 |     _REGISTRY.record(sid, compact, set(local) | set(catchup))
 217 |     _log(f"catchup session={sid}: spans={sorted(catchup)} "
 218 |          f"chain {len(chain)} -> {len(compact)} tokens, "
 219 |          f"surgery {rec.get('surgery_ms', 0):.1f}ms")
 220 |     return True
 221 | 
 222 | 
 223 | # ---------------- fresh 手术（生成后，作用于当前请求链）----------------
 224 | async def _execute_fresh(eng, ids, fresh_spans, segments):
 225 |     """生成后执行 fresh 删除（先答后删的第二半）。
 226 | 
 227 |     返回 (deleted 回执, edit_errors, compact_ids 或 None)。
 228 |     运行期失败 → 回执 200 + edit_errors（契约不变）；记账由调用方
 229 |     无条件写透（claim 语义——手术失败时下轮追平自愈 KV）。
 230 |     """
 231 |     if not fresh_spans:
 232 |         return [], [], None
 233 |     refs = {s["pos"]: s["ref"] for s in segments}
 234 |     span_list = sorted(fresh_spans.values())
 235 |     try:
 236 |         rec = await _rpc_async(eng, {"op": "delete_spans", "ids": list(ids),
 237 |                                      "spans": span_list})
 238 |         if rec.get("status") != "ok":
 239 |             raise RuntimeError(f"surgery failed: {rec.get('error')}")
 240 |         compact = rec.get("compact_ids") or []
 241 |         deleted = [{"ref": refs.get(p, p),
 242 |                     "tokens": B - A,
 243 |                     "surgery_ms": rec.get("surgery_ms", 0.0),
 244 |                     "blocks_injected": rec.get("blocks_injected", 0)}
 245 |                    for p, (A, B) in sorted(fresh_spans.items())]
 246 |         return deleted, [], compact
 247 |     except Exception as e:
 248 |         _log(f"fresh surgery failed ({e!r}); ledger still records the "
 249 |              f"deletion (next-turn catchup heals the KV)")
 250 |         return [], [{"error": str(e)}], None
 251 | 
 252 | 
 253 | # ---------------- chat 托管主入口 ----------------
 254 | async def handle_chat(serving_chat, request, raw_request=None):
 255 |     """带在位删除标记的 /v1/chat/completions 处理（先答后删 + 多实例）。
 256 | 
 257 |     返回：非流式 → 完整响应 dict；流式 → StreamingResponse（SSE）；
 258 |     错误 → _err dict（api_router 转 4xx）。
 259 |     """
 260 |     if not API_ENABLED:
 261 |         return _err(
 262 |             400,
 263 |             "cache-edit API is internal-only and disabled on this deployment "
 264 |             "(set CACHE_EDIT_API=1 to enable); the request carried cache-edit "
 265 |             "extension fields, so it is rejected explicitly instead of being "
 266 |             "silently ignored")
 267 | 
 268 |     eng = serving_chat.engine_client
 269 |     tok = _get_tokenizer(serving_chat)
 270 |     if tok is None:
 271 |         return _err(500, "tokenizer unavailable (cache_edit init failed)")
 272 | 
 273 |     sid = request.session_id or "default"
 274 |     model = request.model or "default"
 275 | 
 276 |     messages = [m if isinstance(m, dict) else dict(m)
 277 |                 for m in (request.messages or [])]
 278 |     body_max_tokens = (request.max_completion_tokens
 279 |                        if request.max_completion_tokens is not None
 280 |                        else request.max_tokens)
 281 |     max_tokens = int(body_max_tokens) if body_max_tokens else None
 282 |     temperature = float(request.temperature
 283 |                         if request.temperature is not None else 0.0)
 284 | 
 285 |     # ---- 1) 契约校验：标记扫描（非法值/挂法 400）----
 286 |     try:
 287 |         marks = materialize.scan_marks(messages)
 288 |     except ValueError as e:
 289 |         return _err(400, str(e))
 290 | 
 291 |     # ---- 2) 三态分类 ----
 292 |     chain, local = _REGISTRY.get(sid)
 293 |     carried_local = sorted(p for p in marks if p in local)
 294 |     candidates = sorted(p for p in marks if p not in local)
 295 |     catchup, fresh = [], []
 296 |     if candidates:
 297 |         shared = await _LEDGER.read(sid)     # None = 不可达（降级）
 298 |         if shared is None:
 299 |             _log(f"ledger unreachable; treating {len(candidates)} "
 300 |                  f"candidate mark(s) as fresh (degraded, self-healing)")
 301 |             fresh = candidates
 302 |         else:
 303 |             catchup = [p for p in candidates if p in shared]
 304 |             fresh = [p for p in candidates if p not in shared]
 305 |     _warn_dropped(sid, local, marks, len(messages))
 306 |     _log(f"session={sid}: marks={sorted(marks)} "
 307 |          f"carried_local={carried_local} catchup={catchup} fresh={fresh}")
 308 | 
 309 |     # ---- 3) 追平（prefill 前；仅当有本地旧链且存在 missing）----
 310 |     if catchup and chain:
 311 |         try:
 312 |             await _catchup(eng, tok, sid, request, messages, chain, local,
 313 |                            carried_local, catchup)
 314 |         except Exception as e:
 315 |             _log(f"catchup failed -> full prefill: {e!r}")
 316 | 
 317 |     # ---- 4) 有效 prompt（共享态物化：carried 剥离、fresh 保留渲染）----
 318 |     strip_all = set(carried_local) | set(catchup)
 319 |     ctk = getattr(request, "chat_template_kwargs", None) or {}
 320 |     if materialize.is_managed(messages):
 321 |         try:
 322 |             msgs_eff, segments = materialize.materialize(
 323 |                 messages, tools=_tools_to_dicts(request.tools),
 324 |                 strip_positions=strip_all)
 325 |         except ValueError as e:
 326 |             return _err(400, str(e))
 327 |         text = tok.apply_chat_template(
 328 |             msgs_eff, tokenize=False, add_generation_prompt=True, **ctk)
 329 |     else:
 330 |         segments = []
 331 |         text = tok.apply_chat_template(
 332 |             messages, tokenize=False, add_generation_prompt=True, **ctk)
 333 |     ids = tok.encode(text, add_special_tokens=False)
 334 |     try:
 335 |         fresh_spans = _locate_segments(segments, fresh, text, tok)
 336 |     except ValueError as e:
 337 |         return _err(400, str(e))
 338 | 
 339 |     # ---- 5/6) 生成（先答后删：fresh 内容在本轮上下文）----
 340 |     rid = f"chatce-{uuid.uuid4().hex[:12]}"
 341 |     sampling = SamplingParams(temperature=temperature, max_tokens=max_tokens)
 342 | 
 343 |     if request.stream:
 344 |         return _stream_chat_response(eng, rid, ids, fresh_spans, segments,
 345 |                                      sid, model, sampling, strip_all,
 346 |                                      sorted(fresh), carried_local, catchup)
 347 | 
 348 |     out_text, cached, n_gen = "", 0, 0
 349 |     async for out in eng.generate({"prompt_token_ids": ids}, sampling, rid):
 350 |         if out.outputs:
 351 |             out_text = out.outputs[0].text
 352 |             n_gen = len(out.outputs[0].token_ids)
 353 |         cached = max(cached, _read_cached(out))
 354 | 
 355 |     # ---- 7) 术后 fresh 手术 + 注册 + 账本写透 ----
 356 |     deleted, edit_errors, compact = await _execute_fresh(
 357 |         eng, ids, fresh_spans, segments)
 358 |     new_local = set(strip_all) | (set(fresh) if compact is not None else set())
 359 |     _REGISTRY.record(sid, compact if compact is not None else list(ids),
 360 |                      new_local)
 361 |     if fresh:
 362 |         await _LEDGER.append(sid, set(fresh))   # 响应前写透（claim 语义）
 363 | 
 364 |     del_tok = sum(d["tokens"] for d in deleted)
 365 |     return {
 366 |         "id": rid, "object": "chat.completion",
 367 |         "created": int(time.time()), "model": model,
 368 |         "choices": [{"index": 0, "finish_reason": "stop",
 369 |                      "message": {"role": "assistant",
 370 |                                  "content": out_text}}],
 371 |         "usage": {"prompt_tokens": len(ids),
 372 |                   "completion_tokens": n_gen,
 373 |                   "total_tokens": len(ids) + n_gen,
 374 |                   "cached_tokens": cached,
 375 |                   "recomputed_tokens": len(ids) - cached,
 376 |                   "prompt_tokens_details": {
 377 |                       "cached_tokens": cached,
 378 |                       "cache_deleted_input_tokens": del_tok},
 379 |                   "deleted": deleted,
 380 |                   "edit_errors": edit_errors},
 381 |         "cache_marks": {"fresh": sorted(fresh),
 382 |                         "carried_local": sorted(carried_local),
 383 |                         "caught_up": sorted(catchup)},
 384 |     }
 385 | 
 386 | 
 387 | # ---------------- 流式路径 ----------------
 388 | def _stream_chat_response(eng, rid, ids, fresh_spans, segments, sid, model,
 389 |                           sampling, strip_all, fresh, carried_local, catchup):
 390 |     """流式 chat.completion.chunk（SSE）——先答后删 + 追平/回执契约。
 391 | 
 392 |     进入本函数时分类/追平/有效 prompt 已完成；流中仅生成增量。正常完成
 393 |     后：fresh 手术 → 注册最终链 → 账本写透 → usage 尾帧 → [DONE]。
 394 |     客户端提前断开：finally 兜底注册（ids, strip_all）——fresh 未执行
 395 |     未记账，下轮按 fresh 重来（幂等）。
 396 | 
 397 |     尾帧 cache_marks 与非流式对齐：fresh / carried_local / caught_up
 398 |     三态齐全（catchup 轮不再显示为空 marks——2026-10-30 事故的
 399 |     可观测性修复）。
 400 |     """
 401 |     from starlette.responses import StreamingResponse
 402 | 
 403 |     async def gen():
 404 |         base = {"id": rid, "object": "chat.completion.chunk",
 405 |                 "created": int(time.time()), "model": model}
 406 |         out_text, cached, n_gen, finish = "", 0, 0, None
 407 |         registered = False
 408 | 
 409 |         def sse(obj):
 410 |             return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"
 411 | 
 412 |         # 首帧：role delta（OpenAI 惯例）
 413 |         yield sse({**base, "choices": [{"index": 0,
 414 |                    "delta": {"role": "assistant", "content": ""},
 415 |                    "finish_reason": None}]})
 416 |         try:
 417 |             async for out in eng.generate({"prompt_token_ids": ids},
 418 |                                            sampling, rid):
 419 |                 cached = max(cached, _read_cached(out))
 420 |                 if not out.outputs:
 421 |                     continue
 422 |                 o = out.outputs[0]
 423 |                 n_gen = len(o.token_ids)
 424 |                 if o.text.startswith(out_text):
 425 |                     delta = o.text[len(out_text):]
 426 |                 else:
 427 |                     delta = o.text
 428 |                 out_text = o.text
 429 |                 if delta:
 430 |                     yield sse({**base, "choices": [{"index": 0,
 431 |                                "delta": {"content": delta},
 432 |                                "finish_reason": None}]})
 433 |                 if o.finish_reason:
 434 |                     finish = o.finish_reason
 435 |                     break
 436 |             if finish is None:
 437 |                 finish = "stop"
```

| 代码（摘，运行时提取） | 说明 |
|---|---|
| `tp = tparser` | **闭包陷阱修复（实测抓出的真 bug）**：gen() 内对 tparser 有降级赋值（parse_delta 失败置 None），Python 因此把它当 gen() 局部变量——首轮读取即 UnboundLocalError，全部流式请求中途夭折（S7/C5/C7 共 8 项连坐）。进生成器先做局部快照，此后只读写 tp |
| `prev_ntok = 0` | token 指针初始化：引擎输出在本流为累计制，增量靠切片 |
| `dtok = list(o.token_ids)[prev_ntok:]` | 累计 token id → 增量切片（原生引擎流本身是增量制无需此步——这是托管流的适配差） |
| `dm = tp.parse_delta(` | 增量解析——与原生 streaming 逐参同款；返回增量消息或 None（None = 缓冲中或控制 token，不发帧） |
| `tp = None` | 解析失败 → 降级原始文本流（注意置的是局部快照 tp，不再碰外层变量——这正是本修复的核心） |
| `if c:` | content 照常流出（解析余量） |
| `if tcs:` | 工具调用文本被抑制，改以 delta.tool_calls 增量下发；tools_seen 标记用于尾帧 finish 映射 |
| `if o.finish_reason:` | tparser 分支的完成出口（与原始路径同构——两分支各有一份） |
| `continue` | tparser 分支专属：本轮增量已被 parser 消费，不得再落原始路径（否则文本双发） |
| `if tools_seen and finish == "stop":` | OpenAI 语义：流中出现过工具调用 → 尾帧 finish_reason 映射为 tool_calls |

> 原始文本路径（tp 为 None）逐字节保留原实现——不带 tools 的请求行为零变化（回归佐证：冒烟 46/46、并发 24/24 全绿）。

## 3. 测试/工具侧改动（deploy/）

| 文件 | 改动 | 要点 |
|---|---|---|
| `test_render_parity_local.py` | 新增 +224 | 对**原生模板**逐字节对拍（本地 jinja 复刻 transformers 环境），13 项场景：完整链/压缩保壳/剥离即手术/无 system+tools/双工具调用+连续 tool/双 tool 剥离其一/user 消息与块级保壳/真实语料 t1（完整 31071 字符逐字节一致） |
| `qwen36_chat_template.jinja` | 新增 +154 | 模板权威快照入库（base64 传输校验）——对拍的地面真值 |
| `test_materialize_parity.py` / `legacy_materialize_v1.py` / `materialize_corpus.py` | 退役删除 -817 | hermes 时代对**旧实现**的对拍三件套——对旧实现拍失去意义，对原生模板拍接棒 |
| `test_local_units.py` | 89 | 旧对拍节替换为 qwen3_xml 结构钉死节（38 项全绿） |
| `diag_render_diff.py` | 39 | 验收口径升级：原生侧保壳变体（保留空 content 的 tool 消息）必须逐字节一致；整删变体降级为参考（分叉于空壳所在块）；加机器可读 PASS/FAIL 行 |
| `verify_plain_hit.py` | 38 | 场景 1 双口径：保壳（主验收——渲染逐字节一致 12952 chars）+ 整删（参考，分叉 @char208） |
| `diag_tool_parser.py` | 16 | docstring 更新 + 托管线机器可读验收行 |
| `test_concurrency.py` / `test_edit_blocks.py` / `edit_bodies/README.md` | 39 | 数字校准（见下表）+ edit_blocks 顺手 v2 化（退役字段改 session_id、裸常量标记改对象形态） |

语料渲染数字校准（XML 方言整体比 hermes 多 12~22 token）：

| 量 | 旧（hermes） | 新（qwen3_xml） |
|---|---|---|
| t0 注册轮完整链 | 7014 | 7026 |
| t1 删除轮完整链 | 7020 | 7032 |
| t1 压缩链（手术后） | 2580 | 2592 |
| t2/t3 完整链 | — | 7046 |
| t2/t3 压缩链 | 2584 | 2606 |

文档侧：README Phase 10 条目（+54）、DEPLOY.md 本地套件指引（+5）、逐行 16 讲解方言注记（+15）、`diffs/vllm-cache-edit.patch` 重导出（-106/+2075）。

## 4. 验证结果（10007 · 910B3 卡 0-3 · TP=4 · QWEN36_TOOL_PARSER=qwen3_xml）

| 验证项 | 结果 |
|---|---|
| diag_tool_parser 托管线 | tool_calls=YES finish=tool_calls → **PASS**（迁移前：finish=stop + 原始 JSON 文本，parser 认不出） |
| 契约冒烟 | **46/46**（含 S2b 删除量对账 4439） |
| verify_plain_hit | 场景 1 保壳渲染逐字节一致 12952 chars（迁移前 hermes 方言 0 块可命中 → 跨管线命中性兑现）；场景 2 hash_map 差分铁证命中 |
| 并发压测 | **24/24**（含流式 C5/C7——闭包修复后回归） |
| test_edit_blocks | **5/5**（v2 化后） |
| 本地单测 | local_units 38/38 + render_parity_local 13/13 |
| CPU diag（20002/10007 双机一致） | 压缩链与原生保壳渲染逐字节一致（语料 7032/2592） |

## 5. 已知差异与边界（记录不修）

1. user/assistant content parts 数组段间用换行拼接 vs 原生模板无分隔拼接（遗留内部口径，不涉及 tool_calls/tools；多 part 消息跨管线命中会差首条 part 之后的内容）
2. 对话以 tool 消息结尾时，尾随 assistant 消息的 thinking 格式跨轮翻转（模板 last_query_index 逻辑，预存在）——追平守卫逐 token 重渲染比对会安全降级为全量 prefill，正确性无损
3. api-optimize 插件（另仓库）的 materialize 拷贝仍是 hermes 方言，如需迁移另立任务

---

*生成：tools/gen_migration_doc.py（代码段与代码摘均从 git 基线 6ea8a51 与当前文件运行时提取；EXTRACT-FAIL/LOOKUP-FAIL 自检零出现为通过）*