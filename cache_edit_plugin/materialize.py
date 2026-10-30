# SPDX-License-Identifier: Apache-2.0
"""服务端托管上下文物化（契约 v2：plugin-port-v2 自侵入式实现逐字移植）。

⚠️ 本文件与侵入式 overlay/vllm/.../cache_edit/materialize.py 必须保持
逐字节一致（渲染字节红线）；任何改动双侧同步。

在位删除标记 cache_control: {"type":"delete"}（唯一合法形态；客户端设
一次、永久携带于每轮全量重发——值永不变）：
  - 消息级：tool 消息（整条 tool 结果为可删段）/ 字符串 content 的
    user 消息（整条消息为一个可删段）
  - 块级：user content parts 中的 text part（仅该 part 可删）

输入契约：**纯 OpenAI Chat Completions 形态**（契约 v2）——本模块不再
接受任何 Claude 形态内容（tool_use/tool_result/thinking 块、text_id
寻址）；托管路径遇到非 text 的 content part → ValueError（flow 转 400）。

物化职责：
  - OpenAI 归一化（连续 tool 消息并入后继 user 消息、assistant
    tool_calls → hermes 工具调用文本）——渲染机器与契约 v1 逐字一致
    （前缀对齐红线：剥离字节不得漂移，新旧实现对拍见
    deploy/test_materialize_parity.py）；
  - 标记 = 唯一可删段（tool 消息 / 被标记的 text part / 被标记的字符串
    user 消息）；
  - strip_positions（carried 标记集合）→ 物化时剥离；整消息全删时保留
    空壳占位（手术保留壳语义的物化对偶）；
  - 未剥离的标记段 → segments（消息内偏移 + 文档序 + occurrence 内部
    消歧），供 flow 按文档序在渲染文本中定位手术 span。

结构坐标（账本/本地记录的键）：pos = "<raw_msg_idx>"（消息级）或
"<raw_msg_idx>.<part_idx>"（块级），相对客户端原始请求消息列表——
append-only 全量重发下跨轮、跨实例稳定。

内部渲染细节（非输入契约）：tools 烘焙沿用历史 schema 形状转换
（normalize_tools），保证烘焙字节与生产轨迹逐字一致。
"""

import json


# ---------------- 序列化（渲染机器——与契约 v1 逐字一致，一个字节都不许动）----------------
def _serialize_content(c):
    """OpenAI 消息 content（tool 结果 / 文本）→ 纯文本。

    str 直取；块数组取 text part 拼接；None → ""；其他（结构化对象）
    JSON 序列化（ensure_ascii=False 保留原字符——字节确定性）。
    """
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(x.get("text", "") for x in c
                       if isinstance(x, dict) and x.get("type") == "text")
    return json.dumps(c, ensure_ascii=False)


def _tc_input(raw):
    """tool_calls[].function.arguments → 解析值（容错：解析失败保留原值）。"""
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except Exception:
            return raw
    return raw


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


# ---------------- 在位标记扫描（raw 消息层）----------------
def _mark_value(m):
    """读取 cache_control 值；非法形态 → ValueError（显式 400）。

    契约 v2：值 MUST 为对象 {"type": "delete"}——type 字段必须等于
    "delete"，额外键忽略（控制对象可携带元数据）；其余一切取值（含
    契约 v1 的裸常量 "delete"）显式拒绝。
    """
    v = m.get("cache_control")
    if v is None:
        return None
    if not isinstance(v, dict) or v.get("type") != "delete":
        raise ValueError(
            'cache_control must be the object {"type": "delete"} '
            f"(got {v!r}); set it once and carry it forever")
    return v


def scan_marks(messages):
    """扫描原始消息，返回 {pos_key: True}。

    pos_key = "<msg_idx>"（消息级）或 "<msg_idx>.<part_idx>"（块级）。
    非法挂法 / 非法值 → ValueError（flow 转 400）。
    """
    out = {}
    for i, m in enumerate(messages or []):
        if not isinstance(m, dict):
            continue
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
                'cache_control {"type": "delete"} is only supported on tool '
                "messages, user messages (string content) and user text "
                f"parts (got role {role!r})")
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


# ---------------- 物化主入口 ----------------
def materialize(messages, tools=None, strip_positions=None):
    """OpenAI 消息 → (序列化 messages, 标记段列表)。

    messages：OpenAI Chat Completions 形态（首条可为 system；user content
    为字符串或 text part 数组；assistant content 为字符串（可空）+ 可选
    tool_calls；tool 消息带 tool_call_id）。
    tools：body.tools（OpenAI function schemas）——烘焙进 system 消息文本。
    strip_positions：{pos_key}——carried 标记集合，物化时剥离
    （整消息全删保留空壳占位——与手术的保壳语义对偶）。
    返回 (out_messages, segments)；segments 按文档序：
      {"pos": pos_key, "ref": 显示身份（tool_call_id 或 pos）,
       "mi": out 消息下标, "off": 消息 content 内字符偏移,
       "text": 段文本（首尾空白对齐后）, "occurrence": 内部消歧序号}
    """
    strip = strip_positions or set()
    tools = normalize_tools(tools)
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
        sys_txt = (sys_txt + "\n\n" + t) if sys_txt else t
    if sys_txt is not None:
        out.append({"role": "system", "content": sys_txt})

    # pending：连续 tool 消息 → 并入后继 user 侧消息（渲染序 tool 结果在前）
    pending = []   # [(raw_msg_idx, tool_msg)]

    def _tool_segs():
        """pending 里的 tool 消息 → 段列表 + 是否发生过剥离（保壳判定）。"""
        segs, dropped = [], False
        for i, t in pending:
            txt = _serialize_content(t.get("content")) + "\n"
            if _mark_value(t) is not None:
                pos = str(i)
                if pos in strip:
                    dropped = True
                    continue
                segs.append([txt, pos, t.get("tool_call_id") or pos])
            else:
                segs.append([txt, None, None])
        return segs, dropped

    def _emit_user(segs, dropped, role="user"):
        """段列表 → 消息：首尾空白对齐 + 段注册 + 输出（或空壳）。"""
        # 首尾空白对齐渲染（chat template strip 整条消息 content 首尾空白——
        # 与契约 v1 逐字一致，前缀对齐红线）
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
            out.append({"role": role,
                        "content": "".join(txt for txt, _, _ in segs)})
        elif dropped:
            # 消息壳保留：手术只删段文本不删 <|im_start|>user…<|im_end|> 壳；
            # 跳过空消息会使序列分叉 → 命中崩到全重算（AMORTIZE 语义）
            out.append({"role": role, "content": ""})

    for i, m in enumerate(rest, start=len(msgs) - len(rest)):
        # ↑ pos 键 = **原始消息列表**下标（与 scan_marks 同坐标系）——
        #   system 剥离后 enumerate 用 start 补回偏移
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "tool":
            if not m.get("tool_call_id"):
                raise ValueError("role:tool message missing tool_call_id")
            pending.append((i, m))
            continue
        if role == "assistant":
            if pending:
                segs, dropped = _tool_segs()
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
            segs, dropped = _tool_segs()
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
            segs, dropped = _tool_segs()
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
            segs, dropped = _tool_segs()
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
        segs, dropped = _tool_segs()
        _emit_user(segs, dropped)

    # ---- occurrence 内部消歧：按全文实际出现序（文档序定位所需，
    #      不进 wire format；与契约 v1 同口径）----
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
