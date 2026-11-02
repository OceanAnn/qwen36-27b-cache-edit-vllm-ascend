# qwen3_xml 迁移代码对比（6ea8a51 → 6ff2eb2，2026-10-31）

> 全部【修改类】文件的完整前后对比（unified diff）。逐行语义标注见配套文档 `docs/讲解/qwen3_xml迁移逐行标注.md`；本文件只放对比原文，按文件分节。
> 复现：`git diff 6ea8a51..6ff2eb2 -- <file>`。
> 方言标签字节以 diff 原文为准（本类标签在部分显示链路会被吞或误解析，肉眼对拍不可靠——权威快照 `deploy/qwen36_chat_template.jinja`）。

## 0. 全量改动汇总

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

三类改动：

| 类别 | 文件 | 说明 |
|---|---|---|
| 修改（下文全对比） | 核心生产 2 + 测试/工具 7 + 文档 3 + patch 1 | 见 §1-§9 与汇总（文档与 patch 为说明性改动，不展开） |
| 新增 | `deploy/test_render_parity_local.py`（+224，对原生模板逐字节对拍 13 项）、`deploy/qwen36_chat_template.jinja`（+154，模板权威快照） | 仓库内即全文 |
| 退役删除 | `deploy/legacy_materialize_v1.py`（-458）、`deploy/materialize_corpus.py`（-273）、`deploy/test_materialize_parity.py`（-86） | hermes 时代对旧实现的对拍三件套；git 历史 `6ea8a51` 可查全文 |

## 1. `overlay/vllm/vllm/entrypoints/openai/cache_edit/materialize.py`

核心①：输入侧渲染方言整体切换（hermes JSON → qwen3_xml）。五处：模块 docstring 方言声明；_fmt_arg 新增（参数值口径）；_serialize_assistant 重写（XML 工具调用形态）；_tools_text 重写 + _TOOLS_PREAMBLE_TAIL 常量、normalize_tools 退役；materialize() 主体（system 组装顺序翻转 + _emit_tool 独立发射 + pending 机器退役）。

> overlay-026/ 同名文件内容逐字节一致（双树同步），diff 不重复给出。

```diff
diff --git a/overlay/vllm/vllm/entrypoints/openai/cache_edit/materialize.py b/overlay/vllm/vllm/entrypoints/openai/cache_edit/materialize.py
index 0ba184c..83f454d 100644
--- a/overlay/vllm/vllm/entrypoints/openai/cache_edit/materialize.py
+++ b/overlay/vllm/vllm/entrypoints/openai/cache_edit/materialize.py
@@ -1,5 +1,5 @@
 # SPDX-License-Identifier: Apache-2.0
-"""服务端托管上下文物化（契约 v2：purge-legacy-contract）。
+"""服务端托管上下文物化（契约 v2：purge-legacy-contract；qwen3_xml 方言）。
 
 在位删除标记 cache_control: {"type":"delete"}（唯一合法形态；客户端设
 一次、永久携带于每轮全量重发——值永不变）：
@@ -8,18 +8,19 @@
   - 块级：user content parts 中的 text part（仅该 part 可删）
 
 输入契约：**纯 OpenAI Chat Completions 形态**（契约 v2）——本模块不再
-接受任何 Claude 形态内容（tool_use/tool_result/thinking 块、text_id
-寻址）；托管路径遇到非 text 的 content part → ValueError（flow 转 400）。
+接受任何 Claude 形态内容；托管路径遇到非 text 的 content part →
+ValueError（flow 转 400）。
 
 物化职责：
-  - OpenAI 归一化（连续 tool 消息并入后继 user 消息、assistant
-    tool_calls → hermes 工具调用文本）——渲染机器与契约 v1 逐字一致
-    （前缀对齐红线：剥离字节不得漂移，新旧实现对拍见
-    deploy/test_materialize_parity.py）；
+  - OpenAI 归一化 + qwen3_xml 方言渲染（2026-10-31 起与原生
+    chat_template.jinja 逐字节对齐：assistant tool_calls XML 形态、
+    tool 消息独立 <tool_response> 包装、tools preamble 复刻——
+    qwen3_xml tool_parser 配套；对拍验收 deploy/diag_render_diff.py）；
   - 标记 = 唯一可删段（tool 消息 / 被标记的 text part / 被标记的字符串
     user 消息）；
-  - strip_positions（carried 标记集合）→ 物化时剥离；整消息全删时保留
-    空壳占位（手术保留壳语义的物化对偶）；
+  - strip_positions（carried 标记集合）→ 物化时剥离：user 消息保留
+    空壳、tool 消息保留空 <tool_response> 壳（手术保留壳语义的物化对偶
+    ——剥离≡手术红线）；
   - 未剥离的标记段 → segments（消息内偏移 + 文档序 + occurrence 内部
     消歧），供 flow 按文档序在渲染文本中定位手术 span。
 
@@ -27,10 +28,12 @@
 "<raw_msg_idx>.<part_idx>"（块级），相对客户端原始请求消息列表——
 append-only 全量重发下跨轮、跨实例稳定。
 
-内部渲染细节（非输入契约）：tools 烘焙沿用历史 schema 形状转换
-（normalize_tools），保证烘焙字节与生产轨迹逐字一致。
+已知差异（与原生模板的残余不对齐，均不涉及 tool_calls/tools）：
+  - user content parts 数组的段间拼接用 "\n"（原生为无分隔拼接）；
+  - assistant content parts 数组的拼接同上。
 """
 
+
 import json
 
 
@@ -61,46 +64,71 @@ def _tc_input(raw):
     return raw
 
 
+def _fmt_arg(v):
+    """tool_call 参数值 → 模板口径：字符串原样、非字符串 tojson。"""
+    if isinstance(v, str):
+        return v
+    return json.dumps(v, ensure_ascii=False)
+
+
 def _serialize_assistant(m):
     """OpenAI assistant 消息（content: str|None + tool_calls）→ 录制回复
-    文本（hermes 风格 tool_call）。输出与契约 v1 的内部块形态路径逐字一致。"""
+    文本（qwen3_xml 方言——chat_template.jinja L105-130 逐字节移植）。
+
+    分隔规则：content 非空白 → 首块前置 \\n\\n；后续块间 \\n；参数值：
+    字符串原样、非字符串 tojson（json.dumps 默认分隔符）；参数顺序 =
+    JSON 对象序。（content 为 parts 数组时沿用 "\\n".join——见模块头
+    已知差异注记。）"""
     c = m.get("content")
     if isinstance(c, str):
-        parts = [c] if c else []
+        text = c
     elif isinstance(c, list):
-        parts = [b.get("text", "") for b in c
-                 if isinstance(b, dict) and b.get("type") == "text"]
+        text = "\n".join(b.get("text", "") for b in c
+                         if isinstance(b, dict) and b.get("type") == "text")
     else:
-        parts = []
+        text = ""
+    blocks = []
     for tc in m.get("tool_calls") or []:
         if not isinstance(tc, dict) or not tc.get("id"):
             raise ValueError("tool_calls entry missing id")
         fn = tc.get("function") or {}
-        call = {"name": fn.get("name"), "arguments": _tc_input(fn.get("arguments"))}
-        parts.append(f"<tool_call>\n"
-                     f"{json.dumps(call, ensure_ascii=False)}\n"
-                     f"</tool_call>")
-    return "\n".join(p for p in parts if p)
+        args = _tc_input(fn.get("arguments"))
+        params = ""
+        if isinstance(args, dict):
+            for k, v in args.items():
+                params += f"<parameter={k}>\n{_fmt_arg(v)}\n</parameter>\n"
+        blocks.append(f"<tool_call>\n<function={fn.get('name')}>\n"
+                      f"{params}</function>\n</tool_call>")
+    if not blocks:
+        return text
+    joined = "\n".join(blocks)
+    return (text + "\n\n" + joined) if text.strip() else joined
+
+
+# 原生模板 tools preamble 尾段（chat_template.jinja 逐字节移植——
+# qwen3_xml 方言的输出格式指示，与 parser 配套）
+_TOOLS_PREAMBLE_TAIL = (
+    "\n\nIf you choose to call a function ONLY reply in the following "
+    "format with NO suffix:\n\n<tool_call>\n"
+    "<function=example_function_name>\n"
+    "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
+    "<parameter=example_parameter_2>\nThis is the value for the second "
+    "parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n"
+    "</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow "
+    "the specified format: an inner <function=...></function> block must "
+    "be nested within <tool_call></tool_call> XML tags\n- Required "
+    "parameters MUST be specified\n- You may provide optional reasoning "
+    "for your function call in natural language BEFORE the function call, "
+    "but NOT after\n- If there is no function call available, answer the "
+    "question like normal with your current knowledge and do not tell the "
+    "user about function calls\n</IMPORTANT>")
 
 
 def _tools_text(tools):
-    return "# Tools (JSON schemas)\n" + json.dumps(tools, ensure_ascii=False)
-
-
-def normalize_tools(tools):
-    """OpenAI function schema → 内部烘焙形态（渲染步骤，非输入契约；烘焙
-    文本与生产轨迹逐字一致——契约 v2 起它只是渲染机器的一部分）。"""
-    out = []
-    for t in tools or []:
-        if (isinstance(t, dict) and t.get("type") == "function"
-                and isinstance(t.get("function"), dict)):
-            fn = t["function"]
-            out.append({"name": fn.get("name"),
-                        "description": fn.get("description", ""),
-                        "input_schema": fn.get("parameters", {})})
-        else:
-            out.append(t)
-    return out
+    """tools（OpenAI function schema 原生形态）→ 原生模板口径 preamble。"""
+    body = "".join("\n" + json.dumps(t, ensure_ascii=False) for t in tools)
+    return ("# Tools\n\nYou have access to the following functions:\n\n"
+            "<tools>" + body + "\n</tools>" + _TOOLS_PREAMBLE_TAIL)
 
 
 # ---------------- 在位标记扫描（raw 消息层）----------------
@@ -206,12 +234,13 @@ def materialize(messages, tools=None, strip_positions=None):
        "text": 段文本（首尾空白对齐后）, "occurrence": 内部消歧序号}
     """
     strip = strip_positions or set()
-    tools = normalize_tools(tools)
+    tools = list(tools or [])
     out = []
     segments = []
     msgs = list(messages or [])
 
-    # ---- system 消息 + tools 烘焙（与契约 v1 逐字一致）----
+    # ---- system 消息 + tools preamble（qwen3_xml：preamble 在前、
+    #      system 文本在后——与原生模板 tools 分支逐字节一致）----
     rest = msgs
     sys_txt = None
     if msgs and isinstance(msgs[0], dict) and msgs[0].get("role") == "system":
@@ -222,27 +251,32 @@ def materialize(messages, tools=None, strip_positions=None):
         rest = msgs[1:]
     if tools:
         t = _tools_text(tools)
-        sys_txt = (sys_txt + "\n\n" + t) if sys_txt else t
+        sys_txt = (t + "\n\n" + sys_txt) if sys_txt else t
     if sys_txt is not None:
         out.append({"role": "system", "content": sys_txt})
 
-    # pending：连续 tool 消息 → 并入后继 user 侧消息（渲染序 tool 结果在前）
-    pending = []   # [(raw_msg_idx, tool_msg)]
-
-    def _tool_segs():
-        """pending 里的 tool 消息 → 段列表 + 是否发生过剥离（保壳判定）。"""
-        segs, dropped = [], False
-        for i, t in pending:
-            txt = _serialize_content(t.get("content")) + "\n"
-            if _mark_value(t) is not None:
-                pos = str(i)
-                if pos in strip:
-                    dropped = True
-                    continue
-                segs.append([txt, pos, t.get("tool_call_id") or pos])
-            else:
-                segs.append([txt, None, None])
-        return segs, dropped
+    def _emit_tool(i, t):
+        """tool 消息 → 独立 role:"tool"（模板负责环境标签包装并
+        合并连续 tool 消息——qwen3_xml 方言）。
+
+        段文本 = 内容 strip 后原样（模板对 tool content 亦做首尾
+        trim），无 "\\n" 后缀——手术删 span 后剩空 wrapper 壳，与
+        剥离渲染（content=""）逐字节对齐（保壳语义的 wrapper 版
+        ——剥离≡手术红线）。"""
+        txt = _serialize_content(t.get("content")).strip()
+        pos = str(i)
+        if _mark_value(t) is not None:
+            if pos in strip:
+                out.append({"role": "tool",
+                            "tool_call_id": t.get("tool_call_id"),
+                            "content": ""})
+                return
+            segments.append({"pos": pos,
+                             "ref": t.get("tool_call_id") or pos,
+                             "mi": len(out), "off": 0, "text": txt})
+        out.append({"role": "tool",
+                    "tool_call_id": t.get("tool_call_id"),
+                    "content": txt})
 
     def _emit_user(segs, dropped, role="user"):
         """段列表 → 消息：首尾空白对齐 + 段注册 + 输出（或空壳）。"""
@@ -280,13 +314,9 @@ def materialize(messages, tools=None, strip_positions=None):
         if role == "tool":
             if not m.get("tool_call_id"):
                 raise ValueError("role:tool message missing tool_call_id")
-            pending.append((i, m))
+            _emit_tool(i, m)
             continue
         if role == "assistant":
-            if pending:
-                segs, dropped = _tool_segs()
-                pending = []
-                _emit_user(segs, dropped)
             out.append({"role": "assistant",
                         "content": _serialize_assistant(m)})
             continue
@@ -295,13 +325,12 @@ def materialize(messages, tools=None, strip_positions=None):
         c = m.get("content")
         urole = role or "user"
         if isinstance(c, list):
-            # parts 数组：一律走段机器（契约 v1 同款——无论有无 pending/标记）
+            # parts 数组：一律走段机器（契约 v1 同款——无论有无标记）
             if mark is not None:
                 raise ValueError(
                     "message-level cache_control requires string "
                     "content (mark individual parts for list content)")
-            segs, dropped = _tool_segs()
-            pending = []
+            segs, dropped = [], False
             for j, b in enumerate(c):
                 if not isinstance(b, dict) or b.get("type") != "text":
                     raise ValueError(
@@ -324,31 +353,17 @@ def materialize(messages, tools=None, strip_positions=None):
                 raise ValueError(
                     "message-level cache_control requires string "
                     "content (mark individual parts for list content)")
-            segs, dropped = _tool_segs()
-            pending = []
             pos = str(i)
             if pos in strip:
-                _emit_user(segs, True, urole)   # carried：剥离（保壳）
+                _emit_user([], True, urole)     # carried：剥离（保壳）
             else:
-                segs.append([c + "\n", pos, pos])
-                _emit_user(segs, False, urole)
-            continue
-        if pending:
-            # 无标记字符串/空 content + 有 tool 待并：并入段机器
-            segs, dropped = _tool_segs()
-            pending = []
-            if isinstance(c, str):
-                segs.append([c + "\n", None, None])
-            _emit_user(segs, dropped, urole)
+                _emit_user([[c + "\n", pos, pos]], False, urole)
             continue
         if isinstance(c, str):
             # 纯字符串快路径（契约 v1 逐字一致：无对齐，原文 + "\n"）
             out.append({"role": urole, "content": c + "\n"})
             continue
-        # content 为 None/其他且无 pending：消息不产出（契约 v1 同款）
-    if pending:
-        segs, dropped = _tool_segs()
-        _emit_user(segs, dropped)
+        # content 为 None/其他：消息不产出（契约 v1 同款）
 
     # ---- occurrence 内部消歧：按全文实际出现序（文档序定位所需，
     #      不进 wire format；与契约 v1 同口径）----
```

## 2. `overlay/vllm/vllm/entrypoints/openai/cache_edit/flow.py`

核心②：输出侧 tool parser 接入托管路径。六处：F1 三 helper（_tool_parser_ctx / _tool_calls_wire / _dm_tool_calls_wire）；F2 tparser 构造 + 流式透传；F3 非流式 parse + tool_calls 装配；F4 响应 message/finish_reason 组装；F5 流式签名扩位；F6 流式增量 parse_delta 循环（含闭包陷阱修复 tp = tparser）。

> overlay-026/ 同名文件内容逐字节一致（双树同步），diff 不重复给出。

```diff
diff --git a/overlay/vllm/vllm/entrypoints/openai/cache_edit/flow.py b/overlay/vllm/vllm/entrypoints/openai/cache_edit/flow.py
index 75c64e4..d0acdf1 100644
--- a/overlay/vllm/vllm/entrypoints/openai/cache_edit/flow.py
+++ b/overlay/vllm/vllm/entrypoints/openai/cache_edit/flow.py
@@ -250,6 +250,58 @@ async def _execute_fresh(eng, ids, fresh_spans, segments):
         return [], [{"error": str(e)}], None
 
 
+# ---------------- 输出侧 tool parser（qwen3_xml 等方言） ----------------
+def _tool_parser_ctx(serving_chat, request, tok, ctk):
+    """构造输出侧 parser（与原生 chat serving 同款机器/门控）。
+
+    未配置 parser / 不带 tools / tool_choice=none → None（原始文本路径）。
+    parser.init 失败 → None + 日志（降级不报错）。
+    """
+    pc = getattr(serving_chat, "parser_cls", None)
+    auto = getattr(serving_chat, "enable_auto_tools", False)
+    if pc is None or not auto or not request.tools:
+        return None
+    if request.tool_choice == "none":
+        return None
+    try:
+        return pc(tok, request.tools,
+                  chat_template_kwargs=dict(ctk or {}),
+                  model_config=getattr(serving_chat, "model_config", None))
+    except Exception as e:
+        _log(f"tool parser init failed ({e!r}); raw content path")
+        return None
+
+
+def _tool_calls_wire(calls):
+    """parser.parse 的 ToolFunction 列表 → OpenAI wire 形态 tool_calls。"""
+    out = []
+    for tc in calls or []:
+        fn = getattr(tc, "function", None) or tc
+        out.append({
+            "id": getattr(tc, "id", None)
+                  or f"chatcmpl-tool-{uuid.uuid4().hex[:24]}",
+            "type": "function",
+            "function": {"name": getattr(fn, "name", "") or "",
+                         "arguments": getattr(fn, "arguments", "") or ""},
+        })
+    return out
+
+
+def _dm_tool_calls_wire(tcs):
+    """parse_delta 的 ChoiceDeltaToolCall 列表 → 可 JSON 化 dict 列表。"""
+    out = []
+    for tc in tcs or []:
+        if hasattr(tc, "model_dump"):
+            try:
+                out.append(tc.model_dump(exclude_unset=True,
+                                         exclude_none=True))
+                continue
+            except Exception:
+                pass
+        out.append(tc if isinstance(tc, dict) else dict(tc))
+    return out
+
+
 # ---------------- chat 托管主入口 ----------------
 async def handle_chat(serving_chat, request, raw_request=None):
     """带在位删除标记的 /v1/chat/completions 处理（先答后删 + 多实例）。
@@ -340,18 +392,39 @@ async def handle_chat(serving_chat, request, raw_request=None):
     rid = f"chatce-{uuid.uuid4().hex[:12]}"
     sampling = SamplingParams(temperature=temperature, max_tokens=max_tokens)
 
+    # ---- 输出侧 tool parser（qwen3_xml 等；与原生 chat serving 同款
+    #      机器/门控——带 tools 且 serve 配了 parser 时解析 tool_calls）----
+    tparser = _tool_parser_ctx(serving_chat, request, tok, ctk)
+
     if request.stream:
         return _stream_chat_response(eng, rid, ids, fresh_spans, segments,
                                      sid, model, sampling, strip_all,
-                                     sorted(fresh), carried_local, catchup)
+                                     sorted(fresh), carried_local, catchup,
+                                     tparser, request)
 
-    out_text, cached, n_gen = "", 0, 0
+    out_text, cached, n_gen, gen_ids = "", 0, 0, []
     async for out in eng.generate({"prompt_token_ids": ids}, sampling, rid):
         if out.outputs:
             out_text = out.outputs[0].text
             n_gen = len(out.outputs[0].token_ids)
+            gen_ids = list(out.outputs[0].token_ids)
         cached = max(cached, _read_cached(out))
 
+    tool_calls, content_out, finish = None, out_text, "stop"
+    if tparser is not None:
+        try:
+            _reasoning, c_parsed, calls = tparser.parse(
+                out_text, request,
+                enable_auto_tools=getattr(serving_chat,
+                                           "enable_auto_tools", False),
+                model_output_token_ids=gen_ids)
+            if calls:
+                tool_calls = _tool_calls_wire(calls)
+                content_out = c_parsed or ""
+                finish = "tool_calls"
+        except Exception as e:
+            _log(f"tool parse failed ({e!r}); raw content fallback")
+
     # ---- 7) 术后 fresh 手术 + 注册 + 账本写透 ----
     deleted, edit_errors, compact = await _execute_fresh(
         eng, ids, fresh_spans, segments)
@@ -362,12 +435,14 @@ async def handle_chat(serving_chat, request, raw_request=None):
         await _LEDGER.append(sid, set(fresh))   # 响应前写透（claim 语义）
 
     del_tok = sum(d["tokens"] for d in deleted)
+    message = {"role": "assistant", "content": content_out}
+    if tool_calls:
+        message["tool_calls"] = tool_calls
     return {
         "id": rid, "object": "chat.completion",
         "created": int(time.time()), "model": model,
-        "choices": [{"index": 0, "finish_reason": "stop",
-                     "message": {"role": "assistant",
-                                 "content": out_text}}],
+        "choices": [{"index": 0, "finish_reason": finish,
+                     "message": message}],
         "usage": {"prompt_tokens": len(ids),
                   "completion_tokens": n_gen,
                   "total_tokens": len(ids) + n_gen,
@@ -386,7 +461,8 @@ async def handle_chat(serving_chat, request, raw_request=None):
 
 # ---------------- 流式路径 ----------------
 def _stream_chat_response(eng, rid, ids, fresh_spans, segments, sid, model,
-                          sampling, strip_all, fresh, carried_local, catchup):
+                          sampling, strip_all, fresh, carried_local, catchup,
+                          tparser=None, request=None):
     """流式 chat.completion.chunk（SSE）——先答后删 + 追平/回执契约。
 
     进入本函数时分类/追平/有效 prompt 已完成；流中仅生成增量。正常完成
@@ -397,6 +473,10 @@ def _stream_chat_response(eng, rid, ids, fresh_spans, segments, sid, model,
     尾帧 cache_marks 与非流式对齐：fresh / carried_local / caught_up
     三态齐全（catchup 轮不再显示为空 marks——2026-10-30 事故的
     可观测性修复）。
+
+    输出侧 tool parser（qwen3_xml 等）：parse_delta 增量驱动（与原生
+    同款）——content 照常流式，工具调用文本被抑制并以 delta.tool_calls
+    增量下发；解析失败降级回原始文本流。
     """
     from starlette.responses import StreamingResponse
 
@@ -414,6 +494,13 @@ def _stream_chat_response(eng, rid, ids, fresh_spans, segments, sid, model,
                    "delta": {"role": "assistant", "content": ""},
                    "finish_reason": None}]})
         try:
+            # 闭包陷阱规避：tparser 在本生成器内会被降级赋值（parse_delta
+            # 失败 → None），先绑定局部快照——否则 Python 作用域把它当
+            # gen() 局部变量，首轮读取即 UnboundLocalError（2026-10-31
+            # 10007 实测事故：全部流式请求中途夭折）
+            tp = tparser
+            prev_ntok = 0
+            tools_seen = False
             async for out in eng.generate({"prompt_token_ids": ids},
                                            sampling, rid):
                 cached = max(cached, _read_cached(out))
@@ -425,7 +512,38 @@ def _stream_chat_response(eng, rid, ids, fresh_spans, segments, sid, model,
                     delta = o.text[len(out_text):]
                 else:
                     delta = o.text
+                dtok = list(o.token_ids)[prev_ntok:]
+                prev_ntok = len(o.token_ids)
                 out_text = o.text
+                if tp is not None:
+                    # parse_delta 增量驱动：content 照常流出；工具调用
+                    # 文本被抑制、以 delta.tool_calls 增量下发
+                    dm = None
+                    try:
+                        dm = tp.parse_delta(
+                            delta_text=delta, delta_token_ids=dtok,
+                            request=request, prompt_token_ids=list(ids),
+                            finished=o.finish_reason is not None)
+                    except Exception as e:
+                        _log(f"parse_delta failed ({e!r}); raw stream")
+                        tp = None
+                    if dm is not None:
+                        c = getattr(dm, "content", None)
+                        if c:
+                            yield sse({**base, "choices": [{"index": 0,
+                                       "delta": {"content": c},
+                                       "finish_reason": None}]})
+                        tcs = getattr(dm, "tool_calls", None)
+                        if tcs:
+                            tools_seen = True
+                            yield sse({**base, "choices": [{"index": 0,
+                                       "delta": {"tool_calls":
+                                                 _dm_tool_calls_wire(tcs)},
+                                       "finish_reason": None}]})
+                    if o.finish_reason:
+                        finish = o.finish_reason
+                        break
+                    continue
                 if delta:
                     yield sse({**base, "choices": [{"index": 0,
                                "delta": {"content": delta},
@@ -435,6 +553,8 @@ def _stream_chat_response(eng, rid, ids, fresh_spans, segments, sid, model,
                     break
             if finish is None:
                 finish = "stop"
+            if tools_seen and finish == "stop":
+                finish = "tool_calls"
             # 先答后删：正常完成后执行 fresh 手术（回执进 usage 尾帧）
             deleted, edit_errors, compact = await _execute_fresh(
                 eng, ids, fresh_spans, segments)
```

## 3. `deploy/test_local_units.py`

本地单测：旧「新旧对拍」节（对 legacy hermes 实现）替换为「qwen3_xml 方言结构钉死」节；头部覆盖清单同步。38 项全绿。

```diff
diff --git a/deploy/test_local_units.py b/deploy/test_local_units.py
index f964d3d..30ac3bf 100644
--- a/deploy/test_local_units.py
+++ b/deploy/test_local_units.py
@@ -8,9 +8,12 @@
   materialize.materialize    标记剥离 + 空壳保留 / 渲染字节不变式
                               （标记不改变渲染；剥离 = 段文本精确移除）
                               / 段定位产出（pos/ref/occurrence 文档序）
-  materialize 新旧对拍       materialize_corpus 语料经契约 v1 参照
-                              （legacy_materialize_v1，裸常量）与 v2 实现
-                              （对象形态）双算，渲染与段注册逐项相等
+                              / qwen3_xml 方言（tool 消息独立 role:"tool"、
+                              内容 strip、工具调用 XML 序列化）
+  渲染逐字节对拍             （qwen3_xml 验收）→ deploy/
+                              test_render_parity_local.py（对着
+                              qwen36_chat_template.jinja 快照；旧版
+                              legacy hermes 对拍已随方言迁移退役）
   ledger（memory 后端）     只增/幂等并集 / 按需读 / TTL 清扫
   state.SessionRegistry      record/get 原子性 / LRU 上限
 
@@ -190,35 +193,59 @@ check("同内容重复：occurrence 1/2 消歧",
       sorted(s["occurrence"] for s in segs_dup) == [1, 2],
       [(s["pos"], s["occurrence"]) for s in segs_dup])
 
-# ---------------- materialize 新旧对拍（契约 v1 裸常量 vs v2 对象形态）----------------
-print("== materialize 新旧对拍（渲染字节 + 段注册逐项相等）==")
+# ---------------- materialize：qwen3_xml 方言（结构钉死） ----------------
+print("== materialize（qwen3_xml 方言：tool 独立消息 + XML 工具调用）==")
 
-legacy = load_path("legacy_materialize_v1",
-                   os.path.join(HERE, "legacy_materialize_v1.py"))
-corpus = load_path("materialize_corpus",
-                   os.path.join(HERE, "materialize_corpus.py"))
-for case in corpus.CASES:
-    msgs_old, tools, strip = corpus.concretize(case, "delete")
-    msgs_new, _, _ = corpus.concretize(case, {"type": "delete"})
-    try:
-        out_old, segs_old = legacy.materialize(
-            msgs_old, tools=tools, strip_positions=strip)
-        old_err = None
-    except Exception as e:
-        out_old, segs_old, old_err = None, None, repr(e)
-    try:
-        out_new, segs_new = mat.materialize(
-            msgs_new, tools=tools, strip_positions=strip)
-        new_err = None
-    except Exception as e:
-        out_new, segs_new, new_err = None, None, repr(e)
-    if old_err or new_err:
-        check(f"对拍 {case['name']}（异常口径一致）",
-              (old_err is None) == (new_err is None),
-              f"old={old_err} new={new_err}")
-        continue
-    check(f"对拍 {case['name']}", out_new == out_old and segs_new == segs_old,
-          f"out diff={out_new != out_old}, segs diff={segs_new != segs_old}")
+xml_msgs = [
+    {"role": "system", "content": "sys"},
+    {"role": "user", "content": "Q"},
+    {"role": "assistant", "content": None, "tool_calls": [
+        {"id": "c1", "type": "function",
+         "function": {"name": "query",
+                      "arguments": '{"k": "v", "n": 4}'}}]},
+    {"role": "tool", "tool_call_id": "c1", "content": "B"},
+    {"role": "user", "content": "总结"},
+]
+XML_TOOLS = [{"type": "function", "function": {
+    "name": "query", "description": "查询",
+    "parameters": {"type": "object",
+                   "properties": {"k": {"type": "string"}}}}}]
+out_x, segs_x = mat.materialize(xml_msgs, tools=XML_TOOLS)
+sys_x = out_x[0]
+check("system 组装：tools preamble 在前、文本在后",
+      sys_x["content"].startswith("# Tools")
+      and sys_x["content"].endswith("\n\nsys")
+      and '{"type": "function"' in sys_x["content"]
+      and '"查询"' in sys_x["content"], sys_x["content"][:60])
+asst_x = next(m for m in out_x if m["role"] == "assistant")
+check("assistant tool_calls → XML（参数字符串原样、非字符串 tojson）",
+      asst_x["content"].startswith("<")
+      and "<function=query>" in asst_x["content"]
+      and "<parameter=k>\nv\n</parameter>" in asst_x["content"]
+      and "<parameter=n>\n4\n</parameter>" in asst_x["content"],
+      asst_x["content"])
+tool_x = [m for m in out_x if m["role"] == "tool"]
+check("tool 消息独立 role:tool + tool_call_id 透传",
+      len(tool_x) == 1 and tool_x[0]["tool_call_id"] == "c1",
+      [m.get("role") for m in out_x])
+no_sys, _ = mat.materialize(xml_msgs[1:], tools=XML_TOOLS)
+check("无 system 文本：preamble 独立成块",
+      no_sys[0]["role"] == "system" and no_sys[0]["content"].startswith(
+          "# Tools") and no_sys[0]["content"].endswith("</IMPORTANT>"),
+      no_sys[0]["content"][:40])
+sp_x, _ = mat.materialize([
+    {"role": "user", "content": "Q"},
+    {"role": "assistant", "content": None, "tool_calls": [
+        {"id": "c1", "type": "function",
+         "function": {"name": "query", "arguments": "{}"}}]},
+    {"role": "tool", "tool_call_id": "c1", "content": "  R  ",
+     "cache_control": MARK}],
+    strip_positions={"2"})
+ts_x = [m for m in sp_x if m["role"] == "tool"]
+check("tool 内容 strip（段可定位）+ 剥离保壳",
+      ts_x and ts_x[0]["content"] == ""
+      and any(isinstance(m.get("content"), str) and "R" not in m["content"]
+              for m in sp_x if m["role"] == "tool"), "")
 
 # ---------------- ledger（memory 后端）----------------
 print("== ledger memory 后端（只增/幂等/读/TTL）==")
```

## 4. `deploy/diag_render_diff.py`

CPU 逐字节验收：原生侧改为保壳变体（保留空 content 的 tool 消息，必须逐字节一致）+ 整删变体（参考，分叉于空壳所在块）+ 机器可读 PASS/FAIL 行。

```diff
diff --git a/deploy/diag_render_diff.py b/deploy/diag_render_diff.py
index 7db01fa..a39b36a 100644
--- a/deploy/diag_render_diff.py
+++ b/deploy/diag_render_diff.py
@@ -77,12 +77,23 @@ def main():
     text_comp = tok.apply_chat_template(eff_comp, **kw)
     ids_comp = enc(text_comp)
 
-    # [3] 原生模板（同逻辑 ACD：去掉 B 消息）
-    plain_msgs = [m for i, m in enumerate(SMALL) if i != TOOL_MSG_IDX]
+    # [3] 原生模板（同逻辑 ACD：B 保壳——保留空 content 的 tool 消息；
+    #     手术后的 KV 链与普通请求渲染必须逐字节一致——qwen3_xml 验收）
+    plain_msgs = [dict(m) for m in SMALL]
+    plain_msgs[TOOL_MSG_IDX] = {
+        "role": "tool", "tool_call_id": SMALL[TOOL_MSG_IDX]["tool_call_id"],
+        "content": ""}
     text_native = tok.apply_chat_template(
         norm_for_template(plain_msgs), tools=TOOLS, **kw)
     ids_native = enc(text_native)
 
+    # [3b] 原生模板（B 整条丢弃——客户端若直接删消息会渲染成什么样；
+    #      与压缩链差一个空壳块，仅参考）
+    plain_drop = [m for i, m in enumerate(SMALL) if i != TOOL_MSG_IDX]
+    text_drop = tok.apply_chat_template(
+        norm_for_template(plain_drop), tools=TOOLS, **kw)
+    ids_drop = enc(text_drop)
+
     # B 段独立编码（被删内容的 token）
     b_text = SMALL[TOOL_MSG_IDX]["content"]
     ids_b = enc(b_text)
@@ -116,10 +127,11 @@ def main():
           f"中间被移除 {len(ids_full) - len(ids_comp)} tok ≈ B 段"
           f"（{len(ids_b)}）——删除保真：仅 B 的内容消失，其余逐字节不动")
 
-    # 对照 2：[2] vs [3]
+    # 对照 2：[2] vs [3] —— 压缩链与原生渲染逐 token 分歧在哪（跨管线命中性）。
+    # 验收口径：保壳语义下 [2] ≡ [3]（逐字节一致）；[3b] 整条丢弃仅参考。
     print()
     print("=" * 70)
-    print("对照 2：[2] 压缩链 vs [3] 原生渲染 —— 跨管线命中性")
+    print("对照 2：[2] 压缩链 vs [3] 原生渲染（B 保壳）—— 跨管线命中性")
     n2 = min(len(ids_comp), len(ids_native))
     d = next((i for i in range(n2) if ids_comp[i] != ids_native[i]), n2)
     print(f"  共同前缀：{d} token；分歧点后首个 8 token 对照：")
@@ -128,8 +140,12 @@ def main():
     for i in range(max(0, d - 2), min(n2, d + 8)):
         same = "✓" if i < d else ("✗" if i == d else "")
         print(f"  {i:>4}  {t_c[i]:<26}  {t_n[i]:<26}  {same}")
-    print(f"  共同前缀 {d} token {'<' if d < 1536 else '≥'} 1 块（1536）"
-          f" → 可命中完整块数 = {d // 1536}")
+    ok = (ids_comp == ids_native)
+    print(f"  验收：压缩链 ≡ 原生保壳渲染 → "
+          f"{'PASS（逐字节一致）' if ok else 'FAIL（见上方分歧点）'}")
+    nd = min(len(ids_comp), len(ids_drop))
+    dd = next((i for i in range(nd) if ids_comp[i] != ids_drop[i]), nd)
+    print(f"  参考：[3b] B 整条丢弃 → 共同前缀 {dd} token（差一个空壳）")
 
     # ---------------- 真实语料（数字版） ----------------
     print()
@@ -146,16 +162,23 @@ def main():
         t1["messages"], tools=None, strip_positions={"3"})
     t_c2 = tok.apply_chat_template(eff_c, **kw)
     i_c2 = enc(t_c2)
-    msgs_plain = [m for i, m in enumerate(t1["messages"]) if i != 3]
-    t_n2 = tok.apply_chat_template(norm_for_template(msgs_plain), **kw)
+    # 原生·保壳（空 content 的 tool 消息——验收必须与压缩链逐字节一致）
+    msgs_shell = [dict(m) for m in t1["messages"]]
+    msgs_shell[3] = {"role": "tool",
+                     "tool_call_id": t1["messages"][3]["tool_call_id"],
+                     "content": ""}
+    t_n2 = tok.apply_chat_template(norm_for_template(msgs_shell), **kw)
     i_n2 = enc(t_n2)
     n3 = min(len(i_c2), len(i_n2))
     d3 = next((i for i in range(n3) if i_c2[i] != i_n2[i]), n3)
     print(f"  物化·完整 ABCD : {len(i_f)} tokens")
     print(f"  物化·压缩链 ACD: {len(i_c2)} tokens（删除 {len(i_f)-len(i_c2)}）")
     print(f"  原生·渲染 ACD  : {len(i_n2)} tokens")
+    ok3 = (i_c2 == i_n2)
     print(f"  [2]vs[3] 共同前缀 {d3} token → 可命中完整块 {d3 // 1536}"
           f"（{d3 % 1536} token 不足一块）")
+    print(f"  验收：压缩链 ≡ 原生保壳渲染 → "
+          f"{'PASS（逐字节一致）' if ok3 else 'FAIL'}")
 
 
 if __name__ == "__main__":
```

## 5. `deploy/verify_plain_hit.py`

跨管线命中验证：场景 1 双口径——保壳（主验收）+ 整删（参考）；docstring 同步迁移后语义。

```diff
diff --git a/deploy/verify_plain_hit.py b/deploy/verify_plain_hit.py
index 911a8f1..68e99f5 100644
--- a/deploy/verify_plain_hit.py
+++ b/deploy/verify_plain_hit.py
@@ -11,11 +11,12 @@
   KV 前缀缓存按内容寻址、与请求形态无关——命中的唯一条件是：
   普通请求的原生模板渲染字节 == 托管压缩链字节。两个场景：
 
-  场景 1（tool 形态，edit_bodies 语料）：B 是 tool 结果。实测分叉——
-    vLLM 原生模板把 assistant tool_calls 渲染为 XML 形态
-    （<function=query><parameter=k>…），托管物化层渲染为 hermes JSON
-    形态（{"name": …, "arguments": …}）→ token 流自 tool_call 处分叉，
-    共同前缀 < 1 块 → 0 命中。该分歧与删除无关（不删也一样）。
+  场景 1（tool 形态，edit_bodies 语料）：B 是 tool 结果。qwen3_xml 方言
+    （2026-10-31 迁移）起托管物化与原生模板逐字节一致：
+    - 普通请求保留空 content 的 tool 消息（保壳——与手术后链同构）→
+      渲染逐字节一致 → 命中压缩链全部完整块；
+    - 普通请求整条丢弃 B 消息 → 差一个空 wrapper 壳 → 分叉于壳所在块
+      （参考口径，不作为验收）。
 
   场景 2（纯文本形态，无 tool_calls）：B 是 user 消息 content parts 中
     的一个 text part（块级标记）。托管剥离该 part 后消息内容 = 其余
@@ -141,19 +142,34 @@ def scene1_tool(tok):
     print(f"      回执（嵌套）= {ptd.get('cache_deleted_input_tokens')} "
           f"顶层 = {u.get('cache_deleted_input_tokens')}（应为 None）")
 
-    plain_msgs = [m for i, m in enumerate(t1b["messages"]) if i != 3]
-    plain = {"model": MODEL, "messages": plain_msgs,
+    # 保壳口径（主验收）：普通请求保留空 content 的 tool 消息——
+    # 与手术后链同构，渲染应逐字节一致
+    shell_msgs = [dict(m) for m in t1b["messages"]]
+    shell_msgs[3] = {"role": "tool",
+                     "tool_call_id": t1b["messages"][3]["tool_call_id"],
+                     "content": ""}
+    plain = {"model": MODEL, "messages": shell_msgs,
              "max_tokens": 8, "temperature": 0,
              "chat_template_kwargs": {"enable_thinking": False}}
     st, r = chat(plain)
-    mrep("1c 普通 ACD 第1次", st, r)
+    mrep("1c 普通 ACD·保壳 第1次", st, r)
     st, r = chat(plain)
-    mrep("1c 普通 ACD 第2次", st, r)
+    mrep("1c 普通 ACD·保壳 第2次", st, r)
     print("      （原生 usage 不报 cached_tokens——命中性见下方对账）")
 
-    tn, tm = render_pair(tok, plain_msgs, t1b["messages"], {"3"})
+    tn, tm = render_pair(tok, shell_msgs, t1b["messages"], {"3"})
     print(f"      原生 {len(tn)} chars vs 托管压缩链 {len(tm)} chars")
-    diff_report("tool 形态", tn, tm)
+    diff_report("tool 形态·保壳", tn, tm)
+
+    # 参考口径：整条丢弃 B（客户端直接删消息）→ 差一个空 wrapper 壳
+    drop_msgs = [m for i, m in enumerate(t1b["messages"]) if i != 3]
+    plain_d = {"model": MODEL, "messages": drop_msgs,
+               "max_tokens": 8, "temperature": 0,
+               "chat_template_kwargs": {"enable_thinking": False}}
+    st, r = chat(plain_d)
+    mrep("1d 普通 ACD·整删（参考）", st, r)
+    tn2, tm2 = render_pair(tok, drop_msgs, t1b["messages"], {"3"})
+    diff_report("tool 形态·整删（参考，分叉于空壳所在块）", tn2, tm2)
 
 
 def scene2_plain_parts(tok):
```

## 6. `deploy/diag_tool_parser.py`

双管线工具调用链路对照：docstring 更新（托管线此前不经 parser 的描述已过时）+ 托管线机器可读验收行。

```diff
diff --git a/deploy/diag_tool_parser.py b/deploy/diag_tool_parser.py
index 6dd9be6..9a34c53 100644
--- a/deploy/diag_tool_parser.py
+++ b/deploy/diag_tool_parser.py
@@ -4,13 +4,13 @@
 QWEN36_TOOL_PARSER=qwen3_xml 启动）。
 
 对照问题：tool_parser 只在【输出侧】解析模型生成的文本；物化只在
-【输入侧】渲染历史。开了 qwen3_xml 后——
+【输入侧】渲染历史。qwen3_xml 迁移（2026-10-31）后两条管线同方言：
   ① 原生管线（无 session_id）：历史被模板渲染成 XML 方言 + tools
      区块自带 XML 输出教程 → 模型输出 XML → parser 解析成功？
-  ② 托管管线（带 session_id）：历史被物化渲染成 hermes JSON 方言 +
-     tools 烘焙无格式指示 → 模型输出什么形态？响应里有没有 tool_calls？
-     （注：托管路径的响应组装不经过 vLLM 的输出 parser——content 恒为
-      原始生成文本，finish_reason 恒为 stop。）
+  ② 托管管线（带 session_id）：历史被物化渲染成同一 XML 方言（与
+     模板逐字节一致，见 deploy/test_render_parity_local.py）→ 模型
+     输出 XML → 输出侧 parser（flow.py 接入）解析出 tool_calls、
+     finish_reason="tool_calls"？
 
 用法（容器内，serve 已就绪）：
   python3 diag_tool_parser.py [--base-url http://localhost:8915]
@@ -81,6 +81,12 @@ def main():
     print("== ② 托管管线（session_id=xml-managed）× qwen3_xml ==")
     r = post(dict(base, session_id="xml-managed"))
     show("托管", r)
+    _ch = (r.get("choices") or [{}])[0]
+    _tc = ((_ch.get("message") or {}).get("tool_calls")) or []
+    print(f"  托管线验收：tool_calls={'YES' if _tc else 'NO'} "
+          f"finish={_ch.get('finish_reason')} → "
+          f"{'PASS' if _tc and _ch.get('finish_reason') == 'tool_calls'
+            else 'FAIL'}\n")
 
     print("== ②b 托管管线重发（第二轮，历史同上） ==")
     show("托管2", post(dict(base, session_id="xml-managed")))
```

## 7. `deploy/test_concurrency.py`

并发压测数字校准：C2 chain=7026（旧 7014）；C3/C4 压缩链 2606（旧 2580，±16 容差不变）。

```diff
diff --git a/deploy/test_concurrency.py b/deploy/test_concurrency.py
index e574391..2bd747d 100644
--- a/deploy/test_concurrency.py
+++ b/deploy/test_concurrency.py
@@ -200,8 +200,8 @@ def c2_same_session_reads():
           str([x[0] if x else "?" for x in rs]))
     st, insp = call("/v1/cache/inspect", timeout=30)
     s = (insp.get("sessions") or {}).get(sid) or {}
-    check("C2 注册表一致（chain=7014）",
-          s.get("chain_tokens") == 7014, str(s)[:160])
+    check("C2 注册表一致（chain=7026）",
+          s.get("chain_tokens") == 7026, str(s)[:160])
 
 
 def c3_concurrent_deletes():
@@ -231,8 +231,8 @@ def c3_concurrent_deletes():
           all(not errs(x[1]) for x in rs if x and x[0] == 200))
     rs2 = run_parallel([lambda s=s: dele(s) for s in sids])
     pts = [ptok(x[1]) for x in rs2 if x and x[0] == 200]
-    check("C3 下轮全 200 且压缩（prompt ≈ 2580，不复活）",
-          len(pts) == 4 and all(abs(p - 2580) <= 16 for p in pts), str(pts))
+    check("C3 下轮全 200 且压缩（prompt ≈ 2606，不复活）",
+          len(pts) == 4 and all(abs(p - 2606) <= 16 for p in pts), str(pts))
 
 
 def c4_same_ref_concurrent():
@@ -253,8 +253,8 @@ def c4_same_ref_concurrent():
     check("C4 无 edit_errors",
           all(not errs(x[1]) for x in rs if x and x[0] == 200))
     st, r = chat(b)
-    check("C4 收尾不复活（prompt ≈ 2580）",
-          st == 200 and abs(ptok(r) - 2580) <= 16, f"prompt={ptok(r)}")
+    check("C4 收尾不复活（prompt ≈ 2606）",
+          st == 200 and abs(ptok(r) - 2606) <= 16, f"prompt={ptok(r)}")
 
 
 def c5_longgen_vs_delete():
```

## 8. `deploy/test_edit_blocks.py`

块级物理证据测试：v2 化（退役字段 cache_edit_id → session_id ×3、裸常量标记 → 对象形态）+ 预期数字校准（7026/2592）。

```diff
diff --git a/deploy/test_edit_blocks.py b/deploy/test_edit_blocks.py
index a19672b..d93796e 100644
--- a/deploy/test_edit_blocks.py
+++ b/deploy/test_edit_blocks.py
@@ -8,8 +8,8 @@
   engine.free_blocks                   FA 池空闲块队列长度
 
 预期：
-  edit 前（注册轮后）：链 7014 tok ≈ 4.6 块 → 引擎缓存 4 完整块
-  edit 后（删除轮后）：链 ≈2590 tok ≈ 1.7 块 → 引擎缓存 1 完整块
+  edit 前（注册轮后）：链 7026 tok ≈ 4.6 块 → 引擎缓存 4 完整块
+  edit 后（删除轮后）：链 ≈2592 tok ≈ 1.7 块 → 引擎缓存 1 完整块
   （旧链 4 块转为可逐出缓存条目，等 LRU 回收——free_blocks 短期不涨、
    npu-smi HBM 不动是正常现象：KV 池启动时已整池预分配）
 
@@ -106,15 +106,15 @@ def main():
     before = snap(base, "reset 后·干净池")
 
     print("== T0 注册轮（无标记，链入缓存）==")
-    chat(base, {"model": MODEL, "cache_edit_id": SID, "messages": msgs,
+    chat(base, {"model": MODEL, "session_id": SID, "messages": msgs,
                 "max_tokens": 8, "temperature": 0})
     t0 = snap(base, "edit 前")
 
-    print("== T1 删除轮（消息[3] 打 cache_control:\"delete\"）==")
+    print("== T1 删除轮（消息[3] 打 cache_control 对象标记）==")
     m1 = [dict(m) for m in msgs]
-    m1[3]["cache_control"] = "delete"
+    m1[3]["cache_control"] = {"type": "delete"}
     m1.append({"role": "user", "content": "总结一下"})
-    r1 = chat(base, {"model": MODEL, "cache_edit_id": SID, "messages": m1,
+    r1 = chat(base, {"model": MODEL, "session_id": SID, "messages": m1,
                      "max_tokens": 8, "temperature": 0})
     d1 = r1["usage"]["prompt_tokens_details"]["cache_deleted_input_tokens"]
     t1 = snap(base, "edit 后（手术后）")
@@ -123,7 +123,7 @@ def main():
     ans1 = r1["choices"][0]["message"]["content"]
     m2 = m1 + [{"role": "assistant", "content": ans1},
                {"role": "user", "content": "还有什么"}]
-    chat(base, {"model": MODEL, "cache_edit_id": SID, "messages": m2,
+    chat(base, {"model": MODEL, "session_id": SID, "messages": m2,
                 "max_tokens": 8, "temperature": 0})
     t2 = snap(base, "T2 后·稳态")
 
```

## 9. `deploy/edit_bodies/README.md`

手工演示操作手册数字校准：t0 7026 / t1 7032 / 压缩链 7026→2592（壳开销 +6）/ 判定汇总表更新为 qwen3_xml 实测行。

```diff
diff --git a/deploy/edit_bodies/README.md b/deploy/edit_bodies/README.md
index e72b688..3bb0a66 100644
--- a/deploy/edit_bodies/README.md
+++ b/deploy/edit_bodies/README.md
@@ -48,7 +48,7 @@ curl -sN http://localhost:8915/v1/chat/completions \
 | python3 /workspace/invasive-cache-edit/deploy/edit_bodies/sse_usage.py
 ```
 
-**响应预期**：增量文本流出后 `prompt = 7014  cached = 0  deleted 0
+**响应预期**：增量文本流出后 `prompt = 7026  cached = 0  deleted 0
 marks 全空`
 
 ```bash
@@ -62,7 +62,7 @@ print('engine hash_map:',d['engine']['hash_map_size'], \
 ' free:',d['engine']['free_blocks'])"
 ```
 
-**引擎预期（edit 前）**：`chain_tokens = 7014`、`engine_cached_blocks = 4`
+**引擎预期（edit 前）**：`chain_tokens = 7026`、`engine_cached_blocks = 4`
 （4 个完整块）、`block_ids` 是 **4 个物理块号**（TP=4 单实例实测
 [1,5,9,13]，块号随环境/历史变化）——记下这串数字。
 
@@ -77,7 +77,7 @@ curl -sN http://localhost:8915/v1/chat/completions \
 
 **响应预期（删除发生的证据）**：
 ```
-prompt = 7020        ← 本轮仍含被删内容（先答后删；流式下手术在
+prompt = 7032        ← 本轮仍含被删内容（先答后删；流式下手术在
                         finish 帧与 usage 尾帧之间执行）
 cached = 6144        ← 删除指令不破坏已有缓存（= T0 链 4 完整块×1536）
 deleted = 4440       ← 本轮 fresh 删除的 token 数
@@ -90,7 +90,8 @@ curl -s http://localhost:8915/v1/cache/inspect （同上解析）
 
 **引擎预期（删除的物理证据）**：
 ```
-chain_tokens: 7014 → 2580       ← 链内容缩小 ≈ 删除量（7014−4440≈2574）
+chain_tokens: 7026 → 2592       ← 链内容缩小 ≈ 删除量（7026−4440=2586，
+                                  壳开销 +6）
 engine_cached_blocks: 4 → 1     ← 该会话占用的完整块变少
 block_ids: 4 个块号 → 1 个新块号 ← 新块号 = 手术注入的紧凑链块
 engine hash_map: 16 → 20        ← 紧凑块已注册（下轮命中的来源）
@@ -137,11 +138,11 @@ prompt = 2594        ← 不变（已删内容不复活）
 cached = 1536        ← 命中保持！1536 = 压缩链(2594 tok)的全部完整块
 ```
 
-## 判定汇总（两个问题各自的答案；实测行 = 2026-10-29 双实例 A + TP=4 单实例两拓扑验证）
+## 判定汇总（两个问题各自的答案；实测行 = 2026-10-31 qwen3_xml 方言，TP=4 单实例）
 
 | 问题 | 判定 | 实测数据 |
 |---|---|---|
-| **真的删除了吗** | T1 后 inspect：链 token 降 ≈ deleted；块数 4→1；块号换新 | T1 deleted=4440 ↔ chain 7014→2580，blocks 4→1 |
+| **真的删除了吗** | T1 后 inspect：链 token 降 ≈ deleted；块数 4→1；块号换新 | T1 deleted=4440 ↔ chain 7026→2592，blocks 4→1 |
 | **删除后还能命中吗** | T2/T3 的 cached = 1536（= 紧凑链唯一完整块），且 prompt 不回涨 | T1 cached=6144 → T2 cached=1536（紧凑块立即命中）→ T3 保持 |
 
 （自动化校验：`bash deploy/verify_edit_bodies.sh` 跑同一序列（独立
```

---

*生成：tools/gen_migration_diff_doc.py（diff 全文运行时取自 git 6ea8a51..6ff2eb2；EXTRACT-FAIL 零出现为通过）*