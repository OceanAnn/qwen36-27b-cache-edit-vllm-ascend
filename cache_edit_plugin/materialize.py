# SPDX-License-Identifier: Apache-2.0
"""服务端托管上下文（server-managed-context）物化层。

结构化 agent 消息（user content 块数组含 tool_result[tool_use_id]、
assistant 含 tool_use 块）→ 序列化 messages + 自动标签。客户端零契约：
不发送 cache_labels、不参与修剪，只发自然格式全量消息 + 删除指令。

序列化与段装配语义移植自测试侧（replay_trajectory._serialize_* 与
bench_lazy_delete.build_msgs，多年实锚验证），位对齐由
test_materialize_align.py 对拍守护（防双实现漂移——托管链与测试链必须
逐字节一致，否则前缀命中崩 0）。

已删段替换（块级，按 tool_use_id——不做文本搜索，对客户端历史内容
漂移免疫）：
  substitutions = {ref: {"mode": "tombstone"|"pure", "tombstone_text": str}}
  - tombstone：该块序列化为删除回执的 tombstone_text 原位占位
    （含尾随 \n 整段替换，与手术构造的替换链逐字对齐）
  - pure：该块从序列化中移除；段全删的消息保留空壳
"""

import json


# ---------------- 序列化（移植自 replay_trajectory，勿改动语义）----------------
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


# ---------------- 托管形态判别 ----------------
_KNOWN_USER_BLOCKS = ("text", "tool_result")
_KNOWN_ASST_BLOCKS = ("text", "tool_use", "thinking")


def is_managed(messages):
    """托管形态判别：任一消息 content 为块数组 → 托管管线。

    纯字符串消息的请求走 inline-only 旧路径（显式 cache_labels 契约，
    行为不变）。块数组形态原生模板无法正确渲染（jinja str(list)），
    必须经物化——text-only 块数组也安全落入（等价纯字符串渲染，单测
    对拍守护）。
    """
    for m in messages or []:
        if isinstance(m, dict) and isinstance(m.get("content"), list):
            return True
    return False


def _check_blocks(m):
    """未知块类型明确报错（vision 等非文本块静默丢弃是不可接受的）。"""
    role = m.get("role")
    known = _KNOWN_ASST_BLOCKS if role == "assistant" else _KNOWN_USER_BLOCKS
    for b in m.get("content") or []:
        if isinstance(b, dict) and b.get("type") not in known:
            raise ValueError(
                f"unsupported block type {b.get('type')!r} in {role} "
                "message (managed path is text/tool_result/tool_use only)")


def merge_labels(auto_labels, explicit_labels):
    """显式 cache_labels 与自动标签合并：显式覆盖同 ref；不在自动集的
    追加（文本段等无 tool_use_id 结构的显式声明仍可用）。"""
    merged = {lb["cache_reference"]: lb for lb in (auto_labels or [])}
    for lb in (explicit_labels or []):
        merged[lb["cache_reference"]] = lb
    return list(merged.values())


# ---------------- 物化主入口 ----------------
def materialize(messages, tools=None, substitutions=None):
    """结构化消息 → (序列化 messages, 自动标签列表)。

    messages：chat 协议形态——首条可为 system（content 字符串或块数组），
      user content 块数组（text / tool_result[tool_use_id]），assistant
      content 块数组（text / tool_use）或字符串；纯字符串 user 消息
      原样通过（+尾 \n，与 build_msgs 一致——模板 strip 后渲染等价）。
    tools：body.tools（JSON schemas）——烘焙进 system 消息文本（与测试
      侧 system_text 拼装一致；不传给模板，保持与既有链位对齐）。
    substitutions：{ref: {"mode": "tombstone"|"pure", "tombstone_text"}}
      ——已删 ref 的 tool_result 块按 mode 替换/移除（块级按 tool_use_id）。
    返回 (out_messages, labels)；labels 与显式 cache_labels 同构
    （ref/content/occurrence v2），span 定位口径完全一致。
    """
    subst = substitutions or {}
    msgs = [m for m in (messages or []) if isinstance(m, dict)]
    out = []
    seen_tid = set()
    seg_marks = []     # (msg_idx, 段在消息 content 内偏移, txt, tid)

    # ---- system 消息 + tools 烘焙（与 system_text 拼装逐字一致）----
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
        segs, dropped_here = [], False
        for b in c or []:
            t = b.get("type")
            if t == "tool_result":
                tid = b.get("tool_use_id")
                sub = subst.get(tid) if tid else None
                if sub is not None:
                    # 已删段块级替换：tombstone → 回执标记文本原位占位
                    # （不追加 \n——被删 span 含原文本尾随 \n，替换链此处
                    # 即 marker 直连后续内容）；pure → 跳过块
                    dropped_here = True
                    if sub.get("mode") == "tombstone" \
                            and sub.get("tombstone_text"):
                        segs.append([sub["tombstone_text"], None])
                    continue
                segs.append([_serialize_tool_result(b) + "\n", tid])
            elif t == "text":
                segs.append([b.get("text", "") + "\n", None])
        # 首尾空白对齐渲染：chat template 会 strip 整条消息 content 的
        # 首尾空白——首段 lstrip / 末段 rstrip 后再注册 label，使 content
        # 与渲染文本逐字一致（否则首段前导 \n 错借模板 user\n 换行 →
        # span 提前一格 → 链与重发分叉 → mamba 门控放大为 0 命中）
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
            for txt, tid in segs:
                if tid and tid not in seen_tid:
                    seen_tid.add(tid)
                    seg_marks.append((len(out), off, txt, tid))
                off += len(txt)
            out.append({"role": m.get("role") or "user",
                        "content": "".join(txt for txt, _ in segs)})
        elif dropped_here:
            # 消息壳保留：手术只删段文本，不删 <|im_start|>user…
            # <|im_end|> 壳。跳过空消息会使序列在此处分叉 → 命中崩到
            # 全重算水平（AMORTIZE 语义：位置保留、内容删除）
            out.append({"role": m.get("role") or "user", "content": ""})

    # ---- occurrence v2：按全文实际出现序（与服务端 _find_occurrence
    # 同为 pos+1 步进，含重叠出现；消息边界用标签不可能匹配的分隔符，
    # 与渲染文本中模板标记隔断消息等价；嵌套出现计入）----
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
