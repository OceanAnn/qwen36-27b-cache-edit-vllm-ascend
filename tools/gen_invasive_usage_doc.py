# -*- coding: utf-8 -*-
"""生成《qwen3_xml 侵入式改动与使用说明》。

只覆盖：overlay 树两个侵入式文件的改动（修改前/修改后成对展示）+
实际使用相关（serve 启动、请求/响应前后对比、流式、在位删除）。
所有含方言标签字节的代码/示例文本运行时从 git 基线、当前文件或旧模块
执行结果提取——本脚本源码零标签字面量。
"""
import subprocess

OLD_C = "6ea8a51"
MAT = "overlay/vllm/vllm/entrypoints/openai/cache_edit/materialize.py"
FLOW = "overlay/vllm/vllm/entrypoints/openai/cache_edit/flow.py"
SERVE = "deploy/run_vllm_serve.sh"


def git(*args):
    r = subprocess.run(["git", *args], capture_output=True, text=True,
                       encoding="utf-8")
    return r.stdout


def cur(path):
    return open(path, encoding="utf-8").read().splitlines()


def old(path):
    return git("show", f"{OLD_C}:{path}").splitlines()


def between(lines, start, end):
    a = next(i for i, l in enumerate(lines) if start in l)
    b = next(i for i in range(a + 1, len(lines)) if end in lines[i])
    return [lines[i] for i in range(a, b)]


def window(lines, start, n):
    a = next(i for i, l in enumerate(lines) if start in l)
    return lines[a:a + n]


def py(code, title=""):
    head = f"**{title}**\n\n" if title else ""
    return f"{head}```python\n" + "\n".join(code) + "\n```\n"


def pya(code, anns, title="", ann_all=()):
    """带行内改动点标记的代码块：anns = [(无标签子串, 注记)]——首个命中行
    追加「# ← 注记」；ann_all 同构但标注全部命中行（多处同型改动）。"""
    lines = [l.rstrip() for l in code]
    for key, note in anns:
        for i, l in enumerate(lines):
            if key in l and "←" not in l:
                lines[i] = f"{l}   # ← {note}"
                break
    for key, note in ann_all:
        lines = [f"{l}   # ← {note}" if key in l and "←" not in l else l
                 for l in lines]
    return py(lines, title)


def sh(code, title=""):
    head = f"**{title}**\n\n" if title else ""
    return f"{head}```bash\n" + "\n".join(code) + "\n```\n"


def js(obj, title=""):
    import json
    head = f"**{title}**\n\n" if title else ""
    return f"{head}```json\n" + json.dumps(obj, ensure_ascii=False, indent=2) \
        + "\n```\n"


# ---- 旧/新 materialize 模块（运行时执行旧源码，用于生成示例文本） ----
import json  # noqa: E402

old_ns = {"__name__": "mat_old"}
exec(git("show", f"{OLD_C}:{MAT}"), old_ns)
new_ns = {"__name__": "mat_new"}
exec(open(MAT, encoding="utf-8").read(), new_ns)

SAMPLE_TC = {"id": "call_001", "type": "function",
             "function": {"name": "query",
                          "arguments": "{\"k\": \"vip\", \"n\": 4}"}}
SAMPLE_MSG = {"role": "assistant", "content": None, "tool_calls": [SAMPLE_TC]}
old_render = old_ns["_serialize_assistant"](SAMPLE_MSG)
new_render = new_ns["_serialize_assistant"](SAMPLE_MSG)

TOOLS = [{"type": "function", "function": {
    "name": "query", "description": "查询终端状态",
    "parameters": {"type": "object",
                   "properties": {"k": {"type": "string"}}}}}]
old_preamble = old_ns["_tools_text"](TOOLS)
new_preamble = new_ns["_tools_text"](TOOLS)

mn, mo = cur(MAT), old(MAT)
fn, fo = cur(FLOW), old(FLOW)
sv = cur(SERVE)

doc = []
A = doc.append

A("# qwen3_xml 侵入式改动与使用说明（2026-10-31）")
A("")
A("**侵入式改动只有两个文件**（`overlay/` 树；`overlay-026/` 为 0.26 版"
  "双树同步副本，内容逐字节一致）：")
A("")
A("- **materialize.py（输入侧）**：客户端的历史消息怎么渲染进 prompt——"
  "整体从 hermes JSON 方言切换为 qwen3_xml 方言，与原生模板逐字节一致")
A("- **flow.py（输出侧）**：模型的生成文本怎么解析回结构化 tool_calls——"
  "此前托管路径完全绕过 parser，本次按原生同款接入")
A("")
A("十处改动索引：")
A("")
A("| # | 文件 / 函数 | 改动 |")
A("|---|---|---|")
A("| 1 | materialize._fmt_arg | 新增：参数值口径 |")
A("| 2 | materialize._serialize_assistant | 工具调用序列化 hermes JSON → "
  "XML 形态 |")
A("| 3 | materialize._tools_text | tools 前言自造 → 原生模板复刻；"
  "normalize_tools 退役 |")
A("| 4 | materialize.materialize | system 组装顺序翻转（前言在前） |")
A("| 5 | materialize._emit_tool | 新增：tool 消息独立发射（替代 pending "
  "合并机器） |")
A("| 6 | materialize.materialize 主循环 | pending 机器整体退役 |")
A("| 7 | flow 三个 helper | 新增：parser 构造与 wire 形态适配 |")
A("| 8 | flow.handle_chat 非流式 | 生成后 parse → tool_calls 装配 |")
A("| 9 | flow._stream_chat_response 签名 | 透传 tparser/request |")
A("| 10 | flow 流式循环 | 增量 parse_delta + 闭包陷阱修复 |")
A("")
A("每处改动按「修改前 / 修改后」成对展示；**修改点以行尾 `# ←` 标记**，"
  "新增能力（无修改前）单独注明。")
A("")

# ================= materialize.py =================
A("## 一、materialize.py——输入侧：历史怎么渲染进 prompt")
A("")
A("> **为什么改**：渲染方言决定模型看到什么、以及输出什么形态。qwen3_xml "
  "parser 的输入侧配套 = 历史里的工具调用/工具结果必须与原生模板渲染的"
  "字节完全一致，模型才会延续输出 XML 工具调用（否则被历史带偏回 JSON）。")
A("")
A("### 改动 1：`_fmt_arg`（新增）——参数值怎么写成文本")
A("")
A(py(between(mn, "def _fmt_arg", "def _serialize_assistant"), "修改后"))
A("字符串参数原样写；数字/布尔等非字符串写 JSON 字面量。对应模板对参数值"
  "的分派规则。")
A("")
A("### 改动 2：`_serialize_assistant`——历史里工具调用的文本形态")
A("")
A(py(between(mo, "def _serialize_assistant", "def _tools_text"), "修改前"))
A(py(between(mn, "def _serialize_assistant",
             "# 原生模板 tools preamble 尾段"), "修改后"))
A("**同一工具调用（query，参数 k=vip、n=4）的渲染效果对比**：")
A("")
A("```text")
A("修改前：" + old_render)
A("")
A("修改后：" + new_render)
A("```")
A("")
A("修改前后都保持的规则：块间单个换行；有正文内容时首块前置空行。修改"
  "后新增：参数逐个写成参数开标签+键+换行+值+换行+参数闭标签；值口径由"
  "改动 1 提供。")
A("")
A("### 改动 3：`_tools_text`——工具说明书怎么进 system")
A("")
A(py(between(mo, "def _tools_text", "# ---------------- 在位标记扫描"),
    "修改前（自造标题 + 整包 JSON + normalize_tools 形态转换）"))
A(py(between(mn, "# 原生模板 tools preamble 尾段",
             "# ---------------- 在位标记扫描"),
    "修改后（原生前言复刻；常量 _TOOLS_PREAMBLE_TAIL 含教程尾段全文）"))
A("**效果对比（前 120 字符）**：")
A("")
A("```text")
A("修改前：" + old_preamble[:120])
A("修改后：" + new_preamble[:120])
A("```")
A("")
A("修改后的前言 = 原生模板的标题头 + tools 区块 + 逐工具一行 JSON + "
  "**输出教程**（教模型输出 XML 工具调用——parser 认的就是这个形态）。"
  "normalize_tools（内部形态转换）随原生形态直接烘焙而退役删除。")
A("")
A("### 改动 4：system 组装顺序——前言在前")
A("")
A(pya(between(mo, "    tools = normalize_tools(tools)",
             "    if sys_txt is not None:")
    + ["    if sys_txt is not None:"],
    [("tools = normalize_tools(tools)", "内部形态转换（本次退役）"),
     ("sys_txt = (sys_txt + ", "文本在前、tools 附后")],
    "修改前"))
A(pya(between(mn, "    tools = list(tools or [])",
             "    if sys_txt is not None:")
    + ["    if sys_txt is not None:"],
    [("tools = list(tools or [])", "仅浅拷贝（转换层退役）"),
     ("sys_txt = (t + ", "前言在前、文本在后（顺序翻转）")],
    "修改后"))
A("顺序与原生模板的 tools 分支输出序一致——这是跨管线（托管/原生请求互"
  "相命中缓存）的必要条件。")
A("")
A("### 改动 5：`_emit_tool`（新增）——tool 消息独立发射")
A("")
A(pya(window(mo, "    # pending：连续 tool 消息", 18)
    + ["    ...（略：_tool_segs 把 pending 里的 tool 变成段列表）"],
    [("pending = []", "收集容器（整体退役）"),
     ("txt = _serialize_content", "带换行后缀（为并入 user 消息而设）")],
    "修改前（pending 收集，合并进后继 user 消息渲染）"))
A(pya(between(mn, "    def _emit_tool(i, t):", "    def _emit_user"),
    [("txt = _serialize_content(t.get(\"content\")).strip()",
      "strip 后原样，无换行后缀（模板对 tool content 亦做首尾 trim）"),
     ('"content": ""', "剥离保壳：空壳消息保留（= 手术后剩的形态）")],
    "修改后（独立 role:tool 消息；包装与连续合并交还模板）"))
A("要点：段文本 = 内容 strip 后原样（**无换行后缀**）；剥离（carried）时 "
  "content 置空但消息壳保留——手术删段文本后剩下的正是这个空壳形态，"
  "两边逐字节对齐（剥离即手术红线）。")
A("")
A("### 改动 6：主循环——pending 机器整体退役")
A("")
A(pya(between(mo, "    for i, m in enumerate(rest",
             "    # ---- occurrence 内部消歧"),
    [("pending.append((i, m))", "收集（退役）")],
    "修改前",
    ann_all=[("_tool_segs()", "pending 并入点（整体退役）")]))
A(pya(between(mn, "    for i, m in enumerate(rest",
             "    # ---- occurrence 内部消歧"),
    [("_emit_tool(i, m)", "tool 消息即时发射"),
     ("segs, dropped = [], False", "不再吸收 pending"),
     ("out.append({\"role\": \"assistant\",", "flush 前置块已删")],
    "修改后"))
A("净效果：消息序列与原生形态一一对应（system/user/assistant/tool 各自"
  "独立），旧实现里三处 pending 并入点与函数末尾的 flush 块全部删除——"
  "环境标签对包装、连续合并、thinking 格式全部交还模板处理。")
A("")

# ================= flow.py =================
A("## 二、flow.py——输出侧：模型输出怎么解析回 tool_calls")
A("")
A("> **为什么改**：qwen3_xml 下模型输出的是 XML 工具调用文本；托管路径"
  "此前响应组装不经 parser——文本原样漏给客户端且 finish 恒 stop。按原生 "
  "serving 同款机器与门控接入后，客户端拿到结构化 tool_calls。")
A("")
A("### 改动 7：三个 helper（新增）")
A("")
A(py(between(fn, "# ---------------- 输出侧 tool parser",
             "# ---------------- chat 托管主入口"),
    "新增（无修改前）"))
A("职责：parser 构造（三门控：未配 parser / 未带 tools / tool_choice="
  "none → 不解析走原始文本）；非流式工具对象转 wire dict；流式增量对象转"
  "可序列化 dict。")
A("")
A("### 改动 8：非流式——生成后 parse，响应装配 tool_calls")
A("")
A(py(between(fo, "    out_text, cached, n_gen = ", "    # ---- 7) 术后")
    + between(fo, "    del_tok = sum", "        \"usage\": {"),
    "修改前（content 恒原始文本、finish 恒 stop）"))
A(pya(between(fn, "    # ---- 输出侧 tool parser（qwen3_xml 等",
             "    # ---- 7) 术后")
    + between(fn, "    del_tok = sum", "        \"usage\": {"),
    [("tparser = _tool_parser_ctx", "输出侧 parser 构造"),
     ("tparser, request)", "透传给流式分支"),
     ("gen_ids = list(out.outputs[0].token_ids)", "捕获生成 token ids"),
     ("tparser.parse(", "与原生 serving 同参解析"),
     ('finish = "tool_calls"', "有工具调用 → finish 切换"),
     ("message = {\"role\": \"assistant\", \"content\": content_out}",
      "content = 解析余量"),
     ("message[\"tool_calls\"] = tool_calls", "条件挂载 tool_calls"),
     ('"finish_reason": finish,', "三态（stop / tool_calls）")],
    "修改后（tparser 构造 → 透传 → 生成捕获 gen_ids → parse → 装配）"))
A("要点：解析失败降级回原始文本（仅日志，不影响删除契约）；无工具调用时"
  "响应与从前逐字节相同。")
A("")
A("### 改动 9：流式签名——透传 parser")
A("")
A(py(["def _stream_chat_response(eng, rid, ids, fresh_spans, segments, sid, "
     "model,",
     "                          sampling, strip_all, fresh, carried_local, "
     "catchup):"], "修改前"))
A(py(between(fn, "def _stream_chat_response",
             "    \"\"\"流式 chat.completion.chunk"), "修改后"))
A("两个带默认值的新参数——不传时行为与从前完全一致。")
A("")
A("### 改动 10：流式循环——增量解析 + 闭包陷阱修复")
A("")
A(pya(between(fo, "            async for out in eng.generate",
             "            # 先答后删：正常完成后执行"),
    [("if delta:", "原始文本直出（无解析）")],
    "修改前"))
A(pya(between(fn, "            tp = tparser",
             "            # 先答后删：正常完成后执行"),
    [("tp = tparser", "闭包陷阱修复：局部快照（见下方要点 1）"),
     ("prev_ntok = 0", "token 指针初始化"),
     ("dtok = list(o.token_ids)[prev_ntok:]",
      "token 增量切片（引擎输出为累计制）"),
     ("dm = tp.parse_delta(", "增量解析（与原生 streaming 同参）"),
     ("tp = None", "降级置局部快照（不碰外层变量——修复核心）"),
     ('"delta": {"tool_calls":', "工具调用文本抑制 → 结构化增量下发"),
     ("tools_seen = True", "尾帧 finish 映射依据"),
     ("if delta:", "原始文本路径原样保留"),
     ('if tools_seen and finish == "stop":',
      "尾帧映射 finish_reason = tool_calls")],
    "修改后"))
A("要点：")
A("")
A("1. **闭包陷阱修复**：生成器内对 parser 有降级赋值（解析失败置空），"
  "Python 因此把它当生成器的局部变量——首轮读取即 UnboundLocalError，"
  "所有流式请求中途夭折（实测冒烟 3 项 + 并发 2 项连坐）。修复 = 进生成器"
  "先做局部快照 tp，此后只读写 tp。")
A("2. **增量适配**：引擎输出在本流为累计制，token 增量靠指针切片；文本"
  "增量靠前缀差分（原有机制）。")
A("3. **抑制与下发**：工具调用文本不再流出，改以增量帧下发结构化 "
  "tool_calls；流中出现过工具调用则尾帧 finish_reason 映射为 tool_calls。")
A("4. 原始文本路径（不带 tools 的请求）逐字节保留。")
A("")

# ================= 实际使用 =================
A("## 三、实际使用相关")
A("")
A("### 1. serve 启动：一个环境变量")
A("")
A(sh(window(sv, "# tool parser（可选）", 12) + [""] +
    window(sv, "nohup vllm serve", 15),
    "deploy/run_vllm_serve.sh（相关片段）"))
A("不设 `QWEN36_TOOL_PARSER` 时与从前完全相同（不开自动工具解析）。")
A("")
A("### 2. 客户端请求与响应（改造前后对比）")
A("")
A("请求不变——标准 OpenAI 形态带 tools，托管路径加 session_id：")
A("")
A(js({
    "model": "qwen36-27b",
    "session_id": "sess-001",
    "messages": [
        {"role": "system", "content": "你是运维助手"},
        {"role": "user", "content": "查询终端状态"},
    ],
    "tools": TOOLS,
    "max_tokens": 256,
    "temperature": 0,
    "chat_template_kwargs": {"enable_thinking": False},
}, "请求"))
A("**修改前响应**——模型输出的工具调用文本原样漏出，客户端拿到的是"
  "一坨文本、finish 是 stop：")
A("")
A(js({
    "choices": [{"index": 0, "finish_reason": "stop",
                 "message": {"role": "assistant",
                             "content": new_render}}],
}, "修改前（content = 原始生成文本）"))
A("**修改后响应**——同一段生成文本被 parser 解析回结构化 tool_calls：")
A("")
A(js({
    "choices": [{"index": 0, "finish_reason": "tool_calls",
                 "message": {"role": "assistant", "content": "",
                             "tool_calls": [{
                                 "id": "chatcmpl-tool-xxxxxxxx",
                                 "type": "function",
                                 "function": {"name": "query",
                                              "arguments":
                                              "{\"k\": \"vip\", "
                                              "\"n\": 4}"}}]}}],
}, "修改后"))
A("")
A("### 3. 第二轮：工具结果回传 + 在位删除（用法不变）")
A("")
A("工具结果以 role:tool 消息回传；在位删除标记挂在 tool 消息上（与从前"
  "完全一致，方言迁移零影响）：")
A("")
A(js({
    "model": "qwen36-27b",
    "session_id": "sess-001",
    "messages": [
        {"role": "system", "content": "你是运维助手"},
        {"role": "user", "content": "查询终端状态"},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "call_001", "type": "function",
                         "function": {"name": "query",
                                      "arguments": "{\"k\": \"vip\"}"}}]},
        {"role": "tool", "tool_call_id": "call_001",
         "content": "terminal row 000: online status ok, ...",
         "cache_control": {"type": "delete"}},
        {"role": "user", "content": "总结一下"},
    ],
    "tools": TOOLS,
    "max_tokens": 256,
    "temperature": 0,
    "chat_template_kwargs": {"enable_thinking": False},
}, "第二轮请求（标记的 tool 结果将在答完本轮后被删除）"))
A("在位删除契约（标记形态、保壳语义、回执字段）全部不变——见 "
  "`docs/cache-delete-api.md`。")
A("")
A("### 4. 流式响应（修改后新增能力）")
A("")
A("工具调用以增量帧下发（文本照常流式；工具调用文本被抑制）：")
A("")
A("```text")
A('data: {"choices": [{"index": 0, "delta": {"tool_calls": [')
A('         {"index": 0, "id": "chatcmpl-tool-xxxx", "type": "function",')
A('         "function": {"name": "query"}}]}, "finish_reason": null}]}')
A("")
A('data: {"choices": [{"index": 0, "delta": {"tool_calls": [')
A('         {"index": 0, "function": {"arguments": "{\\"k\\": \\"vip\\"}"}}]},')
A('        "finish_reason": null}]}')
A("")
A('data: {"choices": [{"index": 0, "delta": {},')
A('        "finish_reason": "tool_calls"}]}')
A("```")
A("")
A("### 5. 不带 tools 的请求")
A("")
A("零变化——三门控挡在前面：不解析、原始文本路径逐字节保留（冒烟 46/46、"
  "并发 24/24 回归佐证）。")
A("")
A("## 四、验证（10007 · 910B3 卡 0-3 · TP=4）")
A("")
A("| 项 | 结果 |")
A("|---|---|")
A("| 托管线工具调用链路 | tool_calls 结构化 + finish=tool_calls（修改前 "
  "finish=stop + 原始文本） |")
A("| 契约冒烟 / 并发压测 | 46/46、24/24（含流式） |")
A("| 渲染逐字节对拍（对原生模板） | 本地 13/13 + CPU 双场景（压缩链与原生"
  "保壳渲染逐字节一致） |")
A("")
A("---")
A("")
A("*附：逐处语义标注见 `docs/讲解/qwen3_xml迁移逐行标注.md`；全部文件"
  "diff 原文见 `docs/讲解/qwen3_xml迁移代码对比.md`。本文由 "
  "`tools/gen_invasive_usage_doc.py` 生成（示例文本运行时取自新旧实现"
  "真实输出）。*")

out = "\n".join(doc)
path_out = "docs/qwen3_xml侵入式改动与使用说明.md"
open(path_out, "w", encoding="utf-8", newline="\n").write(out)
print(f"written: {path_out} ({len(out.splitlines())} lines)")
print(f"old_render head: {old_render[:24]!r}")
print(f"new_render head: {new_render[:24]!r}")
print(f"preamble new head ok: {new_preamble.startswith(chr(35) + ' Tools')}")
