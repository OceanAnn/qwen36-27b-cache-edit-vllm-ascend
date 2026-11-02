# -*- coding: utf-8 -*-
"""生成 qwen3_xml 迁移逐行标注文档。

安全策略：本脚本源码不含任何方言标签字面量——代码段与标注的"代码摘"
列全部在运行时从真实文件 / git 历史提取（按无标签子串定位行），
标签字节永远不经过编写通道。
"""
import subprocess

OLD_C = "6ea8a51"   # 迁移前基线
NEW_C = "6ff2eb2"   # 本次提交
MAT = "overlay/vllm/vllm/entrypoints/openai/cache_edit/materialize.py"
FLOW = "overlay/vllm/vllm/entrypoints/openai/cache_edit/flow.py"


def git(*args):
    r = subprocess.run(["git", *args], capture_output=True, text=True,
                       encoding="utf-8")
    return r.stdout


def cur(path):
    return open(path, encoding="utf-8").read().splitlines()


def old(path):
    return git("show", f"{OLD_C}:{path}").splitlines()


def between(lines, start, end):
    """首个含 start 的行 → 其后首个含 end 的行（不含 end）。带行号。"""
    a = next(i for i, l in enumerate(lines) if start in l)
    b = next(i for i in range(a + 1, len(lines)) if end in lines[i])
    return [(i + 1, lines[i]) for i in range(a, b)]


def block(title, seg):
    if not seg:
        return f"**{title}**（EXTRACT-FAIL）\n"
    body = "\n".join(f"{n:>4} | {t}" for n, t in seg)
    return f"**{title}**（左侧为文件行号）\n\n```python\n{body}\n```\n"


def frag_of(seg, key):
    """seg 内首个含 key（无标签子串）的行 → 代码摘（去首尾空白）。"""
    for _, t in seg:
        if key in t:
            return t.strip()
    return key + "（LOOKUP-FAIL）"


def ann(rows, segs, header="代码（摘，运行时提取）"):
    """rows: [(无标签查找子串, 说明)]；代码摘列从 segs 里自动提取。"""
    out = [f"| {header} | 说明 |", "|---|---|"]
    for key, note in rows:
        frag = None
        for s in segs:
            frag = frag_of(s, key)
            if not frag.endswith("（LOOKUP-FAIL）"):
                break
        out.append(f"| `{frag}` | {note} |")
    return "\n".join(out) + "\n"


mn, mo = cur(MAT), old(MAT)
fn, fo = cur(FLOW), old(FLOW)

# ---- 提取段（全部按无标签锚点定位） ----
m2 = between(mn, "def _fmt_arg", "def _serialize_assistant")
m3n = between(mn, "def _serialize_assistant", "# 原生模板 tools preamble 尾段")
m4n = between(mn, "# 原生模板 tools preamble 尾段",
              "# ---------------- 在位标记扫描")
m3o = between(mo, "def _serialize_assistant", "def _tools_text")
m4o = between(mo, "def _tools_text", "# ---------------- 在位标记扫描")
m5n = between(mn, "    strip = strip_positions or set()", "    def _emit_user")
m5o = between(mo, "    strip = strip_positions or set()", "    def _emit_user")
m5n_loop = between(mn, "    for i, m in enumerate(rest",
                   "    # ---- occurrence 内部消歧")
m5o_loop = between(mo, "    for i, m in enumerate(rest",
                   "    # ---- occurrence 内部消歧")
f1 = between(fn, "# ---------------- 输出侧 tool parser",
             "# ---------------- chat 托管主入口")
f2 = between(fn, "    rid = f\"chatce-", "    # ---- 7) 术后")
f2o = between(fo, "    rid = f\"chatce-", "    # ---- 7) 术后")
f4 = between(fn, "    del_tok = sum(d[\"tokens\"]", "        \"usage\": {")
f4o = between(fo, "    del_tok = sum(d[\"tokens\"]", "        \"usage\": {")
f5 = between(fn, "def _stream_chat_response",
             "    from starlette.responses")
f6 = between(fn, "        try:", "            # 先答后删：正常完成后执行")
f6o = between(fo, "        try:", "            # 先答后删：正常完成后执行")

doc = []
A = doc.append

A("# qwen3_xml 方言迁移逐行标注（commit 6ff2eb2，2026-10-31）")
A("")
A("> 迁移目标：托管管线**输入侧渲染**与原生 chat_template.jinja 逐字节"
  "一致（qwen3_xml 方言），并把**输出侧 tool parser** 接入托管路径"
  "（此前托管响应恒为原始文本 + finish=stop，parser 完全旁路）。")
A("> 权威规格：`deploy/qwen36_chat_template.jinja`（容器内模型模板的"
  "逐字节快照，base64 传输入库——显示链路会吞标签，肉眼对拍不可靠）。")
A("> 本文档代码段由 `tools/gen_migration_doc.py` 从 git 基线与当前文件"
  "运行时提取；标注中的方言标签一律用占位词描述（开标签/闭标签），"
  "真实字节见代码段。")
A("")
A("## 0. 改动总量")
A("")
A("**生产逻辑核心 = 2 个文件 × 2 棵 overlay 树（内容逐字节一致）**：")
A("")
A("- `materialize.py`：每树 181 行改动（输入侧渲染方言整体切换）")
A("- `flow.py`：每树 127 行（overlay-026 计 132 为 diff 上下文差异）"
  "（输出侧 parser 接入）")
A("- 两树合计 ≈ **616 行生产代码改动**")
A("")
A("全提交 20 文件 +1260/-1167。构成：核心生产 616 + 新增对拍套件 224 + "
  "模板快照 154 + legacy 对拍三件套退役删除 817 + 测试改造 209 + "
  "文档与 patch 重导出其余。逐文件：")
A("")
A("```")
A(git("diff", "--stat", f"{OLD_C}..{NEW_C}").rstrip())
A("```")
A("")

# ================= materialize.py =================
A("## 1. materialize.py——输入侧渲染整体切换（5 处）")
A("")
A("### M1 模块 docstring（方言声明 + 已知差异清单）")
A("")
A("声明口径合同：渲染机器与原生模板逐字节对齐（对拍验收指向 "
  "`deploy/test_render_parity_local.py` + `deploy/diag_render_diff.py`）；"
  "剥离语义升级为双口径保壳（user 消息保 role:user 空壳、tool 消息保 "
  "role:tool 空 wrapper 壳——剥离即手术红线的 wrapper 版）；尾部新增"
  "**已知差异**清单（user/assistant content parts 数组段间用换行拼接 vs "
  "原生无分隔拼接——遗留内部口径，与 tool_calls/tools 无关，记录不修）。")
A("")
A("### M2 `_fmt_arg`（新增）——参数值口径")
A("")
A(block("新代码", m2))
A(ann([
    ("isinstance(v, str)", "字符串参数值**原样**返回（模板对字符串恒等的"
     " string 分派）"),
    ("return json.dumps(v, ensure_ascii=False)",
     "非字符串参数值 → tojson 口径（数字/布尔/嵌套结构出 JSON 字面量；"
     "默认分隔符，中文不转义）——与模板的 tojson 逐字节等价"),
], [m2]))
A("### M3 `_serialize_assistant` 重写——工具调用 hermes JSON → XML 形态"
  "（模板 L105-130 逐字节移植）")
A("")
A(block("旧实现（hermes JSON 方言：单行 JSON 体）", m3o))
A(block("新实现（qwen3_xml 方言）", m3n))
A(ann([
    ("text = c",
     "content 字符串独立成变量——旧实现把 content 与工具块混在同一 parts "
     "列表统一换行连接；模板对两者连接规则不同，必须分离"),
    ("blocks = []",
     "工具调用块列表，与 text 分离——块间/首块前缀规则独立施加"),
    ("args = _tc_input", "arguments JSON 串转 dict（不变；模板遍历 dict "
     "即 JSON 对象序，参数顺序保真）"),
    ("params += f",
     "参数块行 = 参数开标签 + 键 + 换行 + 值 + 换行 + 参数闭标签 + 换行"
     "（值口径由 M2 提供）——模板 L122-124 三段输出的逐字节等价"),
    ("blocks.append(f",
     "块骨架 = 工具调用开标签 + 换行 + 函数开标签 + 函数名 + 闭尖号 + "
     "换行 + 参数串 + 函数闭标签 + 换行 + 工具调用闭标签"
     "（模板 L108-112 与 L129 的拼接等价）"),
    ("if not blocks:",
     "无工具调用 → 纯 content（模板不进 tool_calls 分支）"),
    ("joined = ",
     "多块间单个换行 = 模板对非首块的前置换行（模板 L114-116）"),
    ("return (text +",
     "首块前缀规则：content 非空白 → 前置空行串（模板 L108 的 "
     "content|trim 为真分支）；空白或空 → 无前缀（模板 L111 else 分支）。"
     "注意条件是 strip 后真值，与模板语义一致"),
], [m3n]))
A("### M4 `_tools_text` 重写 + `_TOOLS_PREAMBLE_TAIL` 常量；"
  "`normalize_tools` 退役")
A("")
A(block("旧实现（自造标题 + 整包 JSON + 内部 schema 形态转换）", m4o))
A(block("新实现（原生 preamble 复刻）", m4n))
A(ann([
    ("_TOOLS_PREAMBLE_TAIL = (",
     "模块级常量：输出格式教程尾段全文（示例函数块 + IMPORTANT 提醒四"
     "条）——模板 tools 分支的逐字节拷贝。这是 qwen3_xml 的输出指示："
     "模型靠它学会输出 XML 工具调用，输出侧 parser 才认得出"),
    ("body = ",
     "逐工具一行 JSON：**保持 OpenAI function schema 原生形态**（不再 "
     "normalize 成内部 name/description/input_schema 形态）——与模板对 "
     "每个 tool 的 tojson 输出逐字节一致"),
    ("return (",
     "preamble 三段式：标题头 + tools 区块开标签 + 逐工具 JSON + tools "
     "区块闭标签 + 教程尾段。旧自造标题整体作废"),
    ("def _tools_text",
     "新签名只做纯渲染（无形态转换）"),
], [m4n]))
A("> `normalize_tools` 整体删除（17 行）：内部 schema 形态转换是 hermes "
  "时代产物——原生形态直接烘焙后，转换层失去存在意义。")
A("")
A("### M5 `materialize()` 主体——system 组装顺序翻转 + tool 消息独立"
  "发射 + pending 机器退役")
A("")
A(block("旧实现（tools 附在 system 文本之后 + pending 收集合并机器）", m5o))
A(block("新实现（preamble 在前 + _emit_tool 独立发射器）", m5n))
A(ann([
    ("tools = list(tools or [])",
     "原为 normalize_tools 调用——M4 退役后仅浅拷贝保形"),
    ("sys_txt = (t + ",
     "**顺序翻转**：preamble 在前、system 文本在后（旧实现相反）。原生"
     "模板 tools 分支的输出序即如此——这是跨管线命中的必要条件之一"),
    ("def _emit_tool(i, t):",
     "tool 消息**独立发射器**（替代旧 pending 收集 + 并入后继 user 消息"
     "的机器）。模板对 role:tool 自带处理：user 信封 + 环境标签对包装 + "
     "连续 tool 消息合并——托管层不再自造合并逻辑，交还模板"),
    ("txt = _serialize_content(t.get(\"content\")).strip()",
     "段文本 = 内容 strip 后原样（模板对 tool content 同样做首尾 trim）；"
     "与旧实现的关键差异：**无换行后缀**"),
    ("\"content\": \"\"",
     "剥离（carried）→ 保壳：content 置空但消息与 wrapper 壳保留——"
     "手术删 span 后剩的正是这个空壳形态（剥离即手术红线的 wrapper 版）"),
    ("segments.append({\"pos\": pos,",
     "段注册：mi 指向本条独立 tool 消息、off=0（段文本 = 整条 content）"
     "——occurrence 消歧机器沿用不变"),
], [m5n]))
A(block("主循环：新（tool 即时发射）", m5n_loop))
A(block("主循环：旧（pending 收集 + 三处并入点 + 末尾 flush）", m5o_loop))
A(ann([
    ("_emit_tool(i, m)",
     "tool 消息即时发射（原为 pending.append 收集、延后合并）"),
    ("out.append({\"role\": \"assistant\",",
     "assistant 分支去掉 pending flush 前置块（不再有合并副作用）"),
    ("segs, dropped = [], False",
     "parts 数组分支：原 pending 吸收点删除——parts 段机器只管自己的 parts"),
    ("_emit_user([], True, urole)",
     "消息级剥离：空段列表 + dropped 保壳（原携带 pending 段合并剥离）"),
    ("_emit_user([[c + ",
     "消息级保留：直接构造单段（不再先吸收 pending）"),
], [m5n_loop]))
A("> 旧实现另有 `if pending:` 字符串并入分支与函数末尾的 pending flush "
  "块，本次整体删除（见上「主循环：旧」尾部）。")
A("")
A("> M5 净效果：物化输出的消息序列与原生形态一一对应（system/user/"
  "assistant/tool 各自独立），所有包装（环境标签对、连续合并、thinking "
  "格式）交还模板处理——托管层只保留**可删段**语义。这是本地对拍 13 项"
  "全绿的结构基础。")
A("")

# ================= flow.py =================
A("## 2. flow.py——输出侧 tool parser 接入（6 处）")
A("")
A("> 背景：托管路径此前响应组装**完全不经 vLLM 输出 parser**——content "
  "恒为原始生成文本、finish_reason 恒 stop；qwen3_xml 下模型输出的 XML "
  "工具调用文本原样漏给客户端。本次按原生 serving 同款机器与门控接入。")
A("")
A("### F1 三个 helper（全新增）")
A("")
A(block("新代码", f1))
A(ann([
    ("pc = getattr(serving_chat, \"parser_cls\", None)",
     "parser 类取自 serving 实例（serve 以 QWEN36_TOOL_PARSER=qwen3_xml "
     "启动时由原生 serving 构造）"),
    ("if pc is None or not auto or not request.tools:",
     "三门控：未配 parser / 未开 enable_auto_tools / 请求不带 tools → "
     "原始文本路径（与原生一致，不带 tools 的请求行为零变化）"),
    ("if request.tool_choice == \"none\":",
     "tool_choice=none 显式禁用 → 原始文本路径"),
    ("return pc(tok, request.tools,",
     "parser 构造——与原生 serving 完全同参（tokenizer/tools/"
     "chat_template_kwargs/model_config）"),
    ("except Exception as e:",
     "构造失败降级不报错（原始文本路径，仅日志）"),
    ("def _tool_calls_wire(calls):",
     "非流式适配：parser 返回的工具对象列表 → OpenAI wire 形态 dict"
     "（id 缺失时自造）"),
    ("def _dm_tool_calls_wire(tcs):",
     "流式适配：增量消息携带的工具对象（pydantic）→ 可 JSON 化 dict"
     "（model_dump 窄化）"),
], [f1]))
A("### F2 非流式：tparser 构造 + 流式分支透传")
A("")
A(block("新代码", f2))
A(block("旧代码", f2o))
A(ann([
    ("tparser = _tool_parser_ctx(serving_chat, request, tok, ctk)",
     "分流前的统一构造点：非流式直接用，流式经参数透传（见 F5 签名）"),
    ("return _stream_chat_response(eng, rid, ids, fresh_spans, segments,",
     "流式分支新增 tparser/request 两个透传参数"),
    ("gen_ids = list(out.outputs[0].token_ids)",
     "生成 token id 全量捕获——原生 parse 需要 model_output_token_ids"),
], [f2]))
A("### F3 非流式：parse + tool_calls 装配（生成完成后、手术前）")
A("")
A(ann([
    ("tool_calls, content_out, finish = None, out_text, \"stop\"",
     "三态初值：默认原始文本路径"),
    ("tparser.parse(",
     "一次性解析——与原生 serving 逐参同款（三元组返回：reasoning/"
     "content/工具对象）"),
    ("if calls:",
     "有工具调用 → wire 形态 + content 取解析余量 + finish_reason 切换"
     "为 tool_calls（OpenAI 语义）"),
    ("_log(f\"tool parse failed",
     "解析失败降级回原始文本（不报错、不影响删除契约——托管路径的自愈"
     "优先级始终高于工具解析）"),
], [f2]))
A("### F4 非流式：响应组装")
A("")
A(block("新代码", f4))
A(block("旧代码", f4o))
A(ann([
    ("message = {\"role\": \"assistant\", \"content\": content_out}",
     "content 从原始生成文本改为解析余量（无工具调用时二者相同）"),
    ("if tool_calls:",
     "条件挂载 tool_calls 字段（无工具调用时字段不出现——与原生一致）"),
    ("\"finish_reason\": finish",
     "原硬编码 stop → 三态变量（stop / tool_calls）"),
], [f4]))
A("### F5 流式：签名扩位 + docstring 口径")
A("")
A(block("新代码（签名与 docstring）", f5))
A(ann([
    ("tparser=None, request=None",
     "两个默认参数——未迁移调用点行为不变（默认原始文本路径）"),
    ("parse_delta",
     "docstring 口径合同：增量驱动、工具文本抑制、增量下发、失败降级"),
], [f5]))
A("### F6 流式：gen() 内增量循环（含闭包陷阱修复）")
A("")
A(block("新代码", f6))
A(block("旧代码", f6o))
A(ann([
    ("tp = tparser",
     "**闭包陷阱修复（实测抓出的真 bug）**：gen() 内对 tparser 有降级"
     "赋值（parse_delta 失败置 None），Python 因此把它当 gen() 局部变量"
     "——首轮读取即 UnboundLocalError，全部流式请求中途夭折（S7/C5/C7 "
     "共 8 项连坐）。进生成器先做局部快照，此后只读写 tp"),
    ("prev_ntok = 0",
     "token 指针初始化：引擎输出在本流为累计制，增量靠切片"),
    ("dtok = list(o.token_ids)[prev_ntok:]",
     "累计 token id → 增量切片（原生引擎流本身是增量制无需此步——"
     "这是托管流的适配差）"),
    ("dm = tp.parse_delta(",
     "增量解析——与原生 streaming 逐参同款；返回增量消息或 None"
     "（None = 缓冲中或控制 token，不发帧）"),
    ("tp = None",
     "解析失败 → 降级原始文本流（注意置的是局部快照 tp，不再碰外层"
     "变量——这正是本修复的核心）"),
    ("if c:",
     "content 照常流出（解析余量）"),
    ("if tcs:",
     "工具调用文本被抑制，改以 delta.tool_calls 增量下发；tools_seen "
     "标记用于尾帧 finish 映射"),
    ("if o.finish_reason:",
     "tparser 分支的完成出口（与原始路径同构——两分支各有一份）"),
    ("continue",
     "tparser 分支专属：本轮增量已被 parser 消费，不得再落原始路径"
     "（否则文本双发）"),
    ("if tools_seen and finish == \"stop\":",
     "OpenAI 语义：流中出现过工具调用 → 尾帧 finish_reason 映射为 "
     "tool_calls"),
], [f6]))
A("> 原始文本路径（tp 为 None）逐字节保留原实现——不带 tools 的请求行为"
  "零变化（回归佐证：冒烟 46/46、并发 24/24 全绿）。")
A("")

# ================= 测试与文档 =================
A("## 3. 测试/工具侧改动（deploy/）")
A("")
A("| 文件 | 改动 | 要点 |")
A("|---|---|---|")
A("| `test_render_parity_local.py` | 新增 +224 | 对**原生模板**逐字节"
  "对拍（本地 jinja 复刻 transformers 环境），13 项场景：完整链/压缩"
  "保壳/剥离即手术/无 system+tools/双工具调用+连续 tool/双 tool 剥离"
  "其一/user 消息与块级保壳/真实语料 t1（完整 31071 字符逐字节一致） |")
A("| `qwen36_chat_template.jinja` | 新增 +154 | 模板权威快照入库"
  "（base64 传输校验）——对拍的地面真值 |")
A("| `test_materialize_parity.py` / `legacy_materialize_v1.py` / "
  "`materialize_corpus.py` | 退役删除 -817 | hermes 时代对**旧实现**的"
  "对拍三件套——对旧实现拍失去意义，对原生模板拍接棒 |")
A("| `test_local_units.py` | 89 | 旧对拍节替换为 qwen3_xml 结构钉死节"
  "（38 项全绿） |")
A("| `diag_render_diff.py` | 39 | 验收口径升级：原生侧保壳变体（保留空 "
  "content 的 tool 消息）必须逐字节一致；整删变体降级为参考（分叉于空壳"
  "所在块）；加机器可读 PASS/FAIL 行 |")
A("| `verify_plain_hit.py` | 38 | 场景 1 双口径：保壳（主验收——渲染逐"
  "字节一致 12952 chars）+ 整删（参考，分叉 @char208） |")
A("| `diag_tool_parser.py` | 16 | docstring 更新 + 托管线机器可读验收行 |")
A("| `test_concurrency.py` / `test_edit_blocks.py` / `edit_bodies/"
  "README.md` | 39 | 数字校准（见下表）+ edit_blocks 顺手 v2 化"
  "（退役字段改 session_id、裸常量标记改对象形态） |")
A("")
A("语料渲染数字校准（XML 方言整体比 hermes 多 12~22 token）：")
A("")
A("| 量 | 旧（hermes） | 新（qwen3_xml） |")
A("|---|---|---|")
A("| t0 注册轮完整链 | 7014 | 7026 |")
A("| t1 删除轮完整链 | 7020 | 7032 |")
A("| t1 压缩链（手术后） | 2580 | 2592 |")
A("| t2/t3 完整链 | — | 7046 |")
A("| t2/t3 压缩链 | 2584 | 2606 |")
A("")
A("文档侧：README Phase 10 条目（+54）、DEPLOY.md 本地套件指引（+5）、"
  "逐行 16 讲解方言注记（+15）、`diffs/vllm-cache-edit.patch` 重导出"
  "（-106/+2075）。")
A("")

# ================= 验证 =================
A("## 4. 验证结果（10007 · 910B3 卡 0-3 · TP=4 · QWEN36_TOOL_PARSER="
  "qwen3_xml）")
A("")
A("| 验证项 | 结果 |")
A("|---|---|")
A("| diag_tool_parser 托管线 | tool_calls=YES finish=tool_calls → "
  "**PASS**（迁移前：finish=stop + 原始 JSON 文本，parser 认不出） |")
A("| 契约冒烟 | **46/46**（含 S2b 删除量对账 4439） |")
A("| verify_plain_hit | 场景 1 保壳渲染逐字节一致 12952 chars（迁移前 "
  "hermes 方言 0 块可命中 → 跨管线命中性兑现）；场景 2 hash_map 差分"
  "铁证命中 |")
A("| 并发压测 | **24/24**（含流式 C5/C7——闭包修复后回归） |")
A("| test_edit_blocks | **5/5**（v2 化后） |")
A("| 本地单测 | local_units 38/38 + render_parity_local 13/13 |")
A("| CPU diag（20002/10007 双机一致） | 压缩链与原生保壳渲染逐字节一致"
  "（语料 7032/2592） |")
A("")
A("## 5. 已知差异与边界（记录不修）")
A("")
A("1. user/assistant content parts 数组段间用换行拼接 vs 原生模板无分隔"
  "拼接（遗留内部口径，不涉及 tool_calls/tools；多 part 消息跨管线命中"
  "会差首条 part 之后的内容）")
A("2. 对话以 tool 消息结尾时，尾随 assistant 消息的 thinking 格式跨轮"
  "翻转（模板 last_query_index 逻辑，预存在）——追平守卫逐 token 重渲染"
  "比对会安全降级为全量 prefill，正确性无损")
A("3. api-optimize 插件（另仓库）的 materialize 拷贝仍是 hermes 方言，"
  "如需迁移另立任务")
A("")
A("---")
A("")
A(f"*生成：tools/gen_migration_doc.py（代码段与代码摘均从 git 基线 "
  f"{OLD_C} 与当前文件运行时提取；EXTRACT-FAIL/LOOKUP-FAIL 自检零出现"
  "为通过）*")

out = "\n".join(doc)
path = "docs/讲解/qwen3_xml迁移逐行标注.md"
open(path, "w", encoding="utf-8", newline="\n").write(out)
bad = out.count("（EXTRACT-FAIL）") + out.count("（LOOKUP-FAIL）")
print(f"written: {path} ({len(out.splitlines())} lines)")
print(f"self-check failures: {bad}")
