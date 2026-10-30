# SPDX-License-Identifier: Apache-2.0
# ⚠️ 新旧对拍参照模块（purge-legacy-contract / 任务 1.2）——**快照，勿改**。
# 本文件是契约 v2 重写前 materialize.py 的逐字节副本（取自本 change 实施
# 前的 overlay），仅被 deploy/test_materialize_parity.py 用作渲染字节对拍的
# 旧实现参照。它不进 overlay、不被安装、不参与运行时。
# 新实现在 overlay/vllm/vllm/entrypoints/openai/cache_edit/materialize.py。
"""服务端托管上下文物化（multi-instance-cache-edit 契约）。

在位删除标记 cache_control: "delete"（唯一合法取值；客户端设一次、
永久携带于每轮全量重发——值永不变）：
  - 消息级：tool 消息（整条 tool 结果为可删段）/ 字符串 content 的
    user 消息（整条消息为一个可删段）
  - 块级：user content parts 中的 text part（仅该 part 可删）

物化职责：
  - OpenAI 归一化（连续 tool 消息合并、assistant tool_calls 渲染）——
    渲染机器与旧版逐字一致（前缀对齐红线：剥离字节不得漂移）；
  - 标记块 = 唯一可删段（内部合成为 tool_result 块，继承既有序列化与
    消息壳保留机器——标记不改变渲染字节）；
  - strip_positions（carried 标记集合）→ 物化时剥离；整消息全删时保留
    空壳占位（手术保留壳语义的物化对偶）；
  - 未剥离的标记块 → segments（消息内偏移 + 文档序 + occurrence 内部
    消歧），供 flow 按文档序在渲染文本中定位手术 span。

退役（相对旧契约）：text_id 寻址、cache_labels 合并、occurrence-label
对外契约——寻址完全由块上标记自含（occurrence 仅保留为内部消歧机器，
不进 wire format）。

结构坐标（账本/本地记录的键）：pos = "<raw_msg_idx>"（消息级）或
"<raw_msg_idx>.<part_idx>"（块级），相对客户端原始请求消息列表——
append-only 全量重发下跨轮、跨实例稳定。
"""

import json


# ---------------- 序列化（与旧版逐字一致——渲染机器不动）----------------
def _serialize_tool_result(b):
    c = b.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(x.get("text", "") for x in c
                       if x.get("type") == "text")
    return json.dumps(c, ensure_ascii=False)


def _serialize_assistant(msg_or_blocks):
    """assistant 消息/响应内容 → 录制回复文本（hermes 风格 tool_call）。"""
    blocks = (msg_or_blocks.get("content")
              if isinstance(msg_or_blocks, dict) else msg_or_blocks) or []
    if isinstance(blocks, str):
        return blocks
    parts = []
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


def _tools_text(tools):
    return "# Tools (JSON schemas)\n" + json.dumps(tools, ensure_ascii=False)


# ---------------- 在位标记扫描（raw 消息层）----------------
def _mark_value(m):
    """读取 cache_control 值；非 "delete" → ValueError（显式 400）。"""
    v = m.get("cache_control")
    if v is None:
        return None
    if v != "delete":
        raise ValueError(
            'cache_control must be the bare constant "delete" '
            f"(got {v!r}); set it once and carry it forever")
    return v


def scan_marks(messages):
    """扫描原始消息，返回 {pos_key: True}。

    pos_key = "<msg_idx>"（消息级）或 "<msg_idx>.<part_idx>"（块级）。
    text_id（退役字段）与非法挂法 → ValueError（flow 转 400）。
    """
    out = {}
    for i, m in enumerate(messages or []):
        if not isinstance(m, dict):
            continue
        if m.get("text_id") is not None:
            raise ValueError(
                "text_id is retired; mark deletable content with "
                'cache_control: "delete" instead')
        role = m.get("role")
        if _mark_value(m) is not None:
            if role == "tool":
                out[str(i)] = True
                continue
            if role == "user":
                if isinstance(m.get("content"), list):
                    raise ValueError(
                        "message-level cache_control on list-content user "
                        "message is unsupported; mark individual text parts")
                out[str(i)] = True
                continue
            raise ValueError(
                'cache_control "delete" is only supported on tool messages,'
                f" user messages (string content) and user text parts "
                f"(got role {role!r})")
        c = m.get("content")
        if isinstance(c, list):
            for j, b in enumerate(c):
                if isinstance(b, dict) and _mark_value(b) is not None:
                    if b.get("type") != "text":
                        raise ValueError(
                            f"cache_control on unsupported part type "
                            f"{b.get('type')!r} (text parts only)")
                    out[f"{i}.{j}"] = True
    return out


def has_marks(messages):
    """消息是否携带 cache_control 标记（分流判据用；非法值不在此报）。"""
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        if m.get("cache_control") is not None:
            return True
        c = m.get("content")
        if isinstance(c, list):
            for b in c:
                if isinstance(b, dict) \
                        and b.get("cache_control") is not None:
                    return True
    return False


def has_retired_text_id(messages):
    """消息是否携带退役的 text_id（分流到托管路径以显式 400）。"""
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        if m.get("text_id") is not None:
            return True
        c = m.get("content")
        if isinstance(c, list):
            for b in c:
                if isinstance(b, dict) and b.get("text_id") is not None:
                    return True
    return False


# ---------------- 托管形态判别 ----------------
def is_managed(messages):
    """托管管线判别：content 块数组 / role:"tool" / assistant.tool_calls /
    在位标记 → 物化管线。纯字符串消息走直通渲染（行为与原生一致）。"""
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        if isinstance(m.get("content"), list):
            return True
        if (m.get("role") == "tool" or m.get("tool_calls")
                or m.get("cache_control") is not None):
            return True
    return False


def _check_blocks(m):
    """未知块类型明确报错（vision 等非文本块静默丢弃是不可接受的）。"""
    role = m.get("role")
    known = (("text", "tool_use", "thinking") if role == "assistant"
             else ("text", "tool_result"))
    for b in m.get("content") or []:
        if isinstance(b, dict) and b.get("type") not in known:
            raise ValueError(
                f"unsupported block type {b.get('type')!r} in {role} "
                "message (managed path is text/tool_result/tool_use only)")


# ---------------- OpenAI 原生形态归一化 ----------------
def is_openai_native(messages):
    """OpenAI 原生托管信号：role:"tool" / assistant.tool_calls /
    消息级或块级 cache_control → 归一化重建（内部块形态）。"""
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        if (m.get("role") == "tool" or m.get("tool_calls")
                or m.get("cache_control") is not None):
            return True
        c = m.get("content")
        if isinstance(c, list) and any(
                isinstance(b, dict) and b.get("cache_control") is not None
                for b in c):
            return True
    return False


def _tc_input(raw):
    """tool_calls[].function.arguments → 解析值（容错：解析失败保留原值）。"""
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except Exception:
            return raw
    return raw


def normalize_tools(tools):
    """OpenAI function schema → Claude 形态（烘焙文本与生产轨迹逐字一致）。"""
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


def normalize_openai(messages):
    """OpenAI 原生消息 → 内部块形态（标记随行，位置 = 原始消息下标）。

    映射规则（渲染与旧版逐字一致；标记只改变"可删段注册"，不改变字节）：
      - assistant.tool_calls → tool_use 块（id=call id，content 文本前置）；
      - role:"tool" → tool_result 块（tool_use_id=tool_call_id；消息携带
        cache_control → 块带 _mark="<msg_idx>"）；连续 tool 消息合并进其
        后最近的 user 消息（块序 tool_result 在前）；
      - cache_control（块级 parts / 消息级简写）→ 合成 tool_result 块
        （_mark=位置键）——结构寻址、序列化、壳保留语义全部继承
        tool_result（零新增渲染机器）；
    非信号消息（纯字符串 / 无标记块数组）原样通过（幂等）。
    """
    if not is_openai_native(messages):
        return messages
    out = []
    pending = []      # 连续 role:"tool" → 合并进后续 user 消息

    def _tool_blocks():
        blocks = []
        for t in pending:
            b = {"type": "tool_result",
                 "tool_use_id": t.get("tool_call_id"),
                 "content": t.get("content") or ""}
            if t.get("cache_control") is not None:
                b["_mark"] = t["_mark_pos"]
            blocks.append(b)
        return blocks

    for mi, m in enumerate(messages or []):
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "tool":
            if not m.get("tool_call_id"):
                raise ValueError("role:tool message missing tool_call_id")
            t = dict(m)
            if t.get("cache_control") is not None:
                t["_mark_pos"] = str(mi)
            pending.append(t)
            continue
        if role == "assistant" and m.get("tool_calls"):
            blocks = []
            c = m.get("content")
            if isinstance(c, str) and c:
                blocks.append({"type": "text", "text": c})
            elif isinstance(c, list):
                blocks += [{"type": "text", "text": b.get("text", "")}
                           for b in c
                           if isinstance(b, dict)
                           and b.get("type") == "text"]
            for tc in m["tool_calls"]:
                if not isinstance(tc, dict) or not tc.get("id"):
                    raise ValueError("tool_calls entry missing id")
                fn = tc.get("function") or {}
                blocks.append({"type": "tool_use", "id": tc["id"],
                               "name": fn.get("name"),
                               "input": _tc_input(fn.get("arguments"))})
            if pending:      # 后继为 assistant：tool 消息独立成 user 消息
                out.append({"role": "user", "content": _tool_blocks()})
                pending = []
            out.append({"role": "assistant", "content": blocks})
            continue
        if role == "user":
            mark = _mark_value(m)
            c = m.get("content")
            if mark is not None:
                # 消息级简写（字符串 content）：整条消息为一个可删段
                if not isinstance(c, str):
                    raise ValueError(
                        "message-level cache_control requires string "
                        "content (mark individual parts for list content)")
                blocks = (_tool_blocks() if pending else []) + \
                    [{"type": "tool_result", "_mark": str(mi),
                      "tool_use_id": None, "content": c}]
                pending = []
                out.append({"role": "user", "content": blocks})
                continue
            has_mark_part = isinstance(c, list) and any(
                isinstance(b, dict) and b.get("cache_control") is not None
                for b in c)
            if has_mark_part:
                blocks = _tool_blocks() if pending else []
                pending = []
                for j, b in enumerate(c):
                    if not isinstance(b, dict) or b.get("type") != "text":
                        raise ValueError(
                            "unsupported content part in user message "
                            "(text only)")
                    if b.get("cache_control") is not None:
                        if b["cache_control"] != "delete":
                            raise ValueError(
                                'cache_control must be "delete"')
                        blocks.append({"type": "tool_result",
                                       "_mark": f"{mi}.{j}",
                                       "tool_use_id": None,
                                       "content": b.get("text", "")})
                    else:
                        blocks.append({"type": "text",
                                       "text": b.get("text", "")})
                out.append({"role": "user", "content": blocks})
                continue
            if pending:
                blocks = _tool_blocks()
                pending = []
                if isinstance(c, str):
                    blocks.append({"type": "text", "text": c})
                elif isinstance(c, list):
                    blocks += [b for b in c if isinstance(b, dict)]
                out.append({"role": "user", "content": blocks})
                continue
            out.append(m)
            continue
        if pending:          # system 等其他角色：先冲刷 tool 消息
            out.append({"role": "user", "content": _tool_blocks()})
            pending = []
        out.append(m)
    if pending:
        out.append({"role": "user", "content": _tool_blocks()})
    return out


# ---------------- 物化主入口 ----------------
def materialize(messages, tools=None, strip_positions=None):
    """结构化消息 → (序列化 messages, 标记段列表)。

    messages：chat 协议形态（首条可为 system；user content 块数组或字符串；
    assistant 块数组或字符串）。
    tools：body.tools（JSON schemas）——烘焙进 system 消息文本。
    strip_positions：{pos_key}——carried 标记集合，物化时剥离
    （整消息全删保留空壳占位——与手术的保壳语义对偶）。
    返回 (out_messages, segments)；segments 按文档序：
      {"pos": pos_key, "ref": 显示身份（tool_call_id 或 pos）,
       "mi": out 消息下标, "off": 消息 content 内字符偏移,
       "text": 段文本（首尾空白对齐后）, "occurrence": 内部消歧序号}
    """
    strip = strip_positions or set()
    msgs = normalize_openai(
        [m for m in (messages or []) if isinstance(m, dict)])
    tools = normalize_tools(tools)
    out = []
    segments = []

    # ---- system 消息 + tools 烘焙（与旧版逐字一致）----
    rest = msgs
    sys_txt = None
    if msgs and msgs[0].get("role") == "system":
        c = msgs[0].get("content")
        sys_txt = c if isinstance(c, str) else \
            "\n".join(b.get("text", "") for b in c or []
                      if isinstance(b, dict))
        rest = msgs[1:]
    if tools:
        t = _tools_text(tools)
        sys_txt = (sys_txt + "\n\n" + t) if sys_txt else t
    if sys_txt is not None:
        out.append({"role": "system", "content": sys_txt})

    for m in rest:
        if m.get("role") == "assistant":
            out.append({"role": "assistant",
                        "content": _serialize_assistant(m)})
            continue
        c = m.get("content")
        if isinstance(c, str):
            out.append({"role": m.get("role") or "user", "content": c + "\n"})
            continue
        _check_blocks(m)
        segs, dropped_here = [], False     # [txt, pos, ref]
        for b in c or []:
            t = b.get("type")
            if t == "tool_result":
                pos = b.get("_mark")
                if pos is not None:
                    if pos in strip:
                        # carried 标记：物化剥离（消息壳保留——手术保壳
                        # 语义的对偶；不追加 \n，被删 span 含原尾随 \n）
                        dropped_here = True
                        continue
                    segs.append([_serialize_tool_result(b) + "\n", pos,
                                 b.get("tool_use_id") or pos])
                    continue
                segs.append([_serialize_tool_result(b) + "\n", None, None])
            elif t == "text":
                segs.append([b.get("text", "") + "\n", None, None])
        # 首尾空白对齐渲染（chat template strip 整条消息 content 首尾空白——
        # 与旧版逐字一致，前缀对齐红线）
        while segs and not segs[0][0].strip():
            segs.pop(0)
        if segs:
            segs[0][0] = segs[0][0].lstrip()
        while segs and not segs[-1][0].strip():
            segs.pop()
        if segs:
            segs[-1][0] = segs[-1][0].rstrip()
        if segs:
            off = 0
            for txt, pos, ref in segs:
                if pos is not None:
                    segments.append({"pos": pos, "ref": ref,
                                     "mi": len(out), "off": off,
                                     "text": txt})
                off += len(txt)
            out.append({"role": m.get("role") or "user",
                        "content": "".join(txt for txt, _, _ in segs)})
        elif dropped_here:
            # 消息壳保留：手术只删段文本不删 <|im_start|>user…<|im_end|> 壳；
            # 跳过空消息会使序列分叉 → 命中崩到全重算（AMORTIZE 语义）
            out.append({"role": m.get("role") or "user", "content": ""})

    # ---- occurrence 内部消歧：按全文实际出现序（文档序定位所需，
    #      不进 wire format；与旧版同口径）----
    SEP = "\x00"
    full = SEP.join(m.get("content") or "" for m in out)
    base, acc = [], 0
    for m in out:
        base.append(acc)
        acc += len(m.get("content") or "") + len(SEP)
    for seg in segments:
        own = base[seg["mi"]] + seg["off"]
        cnt, p = 0, full.find(seg["text"])
        while 0 <= p < own:
            cnt += 1
            p = full.find(seg["text"], p + 1)
        seg["occurrence"] = cnt + 1
    return out, segments
