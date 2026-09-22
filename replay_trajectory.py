#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生产轨迹 → Cache Edit 服务回放工具（便携版，仅标准库）。

⚠ 本文件现在是**库**：`load_records()`（伪 JSON 修复解析）、
`_serialize_tool_result/_serialize_assistant/_tools_text`（消息序列化）
被全部 serve 测试工具（precision_test_serve / real_scenario_test /
sliding_window_test / test_agent_flow）引用。本文件自身的 CLI 回放功能
面向**已移除的 standalone 服务**（vllm_service.py / recorded_reply），
不再可用；serve 协议的逐轮回放对应工具是 sliding_window_test.py。

输入：Claude 风格的生产轨迹 JSONL（每行一条完整请求/响应记录，messages 为
到该轮为止的完整会话状态）。已知此类日志含未转义引号/裸反斜杠（伪 JSON），
本工具内置上下文感知修复解析器。

处理链：解析 → 轨迹重建（user 增量 / assistant 录制回复 / 动态 tools 增量）
→ tool_result（可选大文本块）打 cache_reference → 按删除策略内联删除 →
逐轮回放（recorded_reply 灌录，测前缀命中）→ 指标报告 + 可选质量探针。

直接执行本文件将得到库入口提示（退出码 2，无网络请求）。
"""
import argparse
import glob
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

# ---------------- 宽容 JSONL 解析（生产日志修复） ----------------
KEY_RE = re.compile(r"^[A-Za-z_$][A-Za-z0-9_$.\-]{0,63}$")


def _repair_json(s, force_literal=frozenset()):
    """修复字符串值内未转义引号与裸反斜杠（上下文感知状态机）。

    判定规则（跟踪真实括号栈，字符串内字符不影响栈）：
    - `"` + `:`     → 真终止符当且仅当字符串体是 key 形（ASCII 标识符 ≤64）
    - `"` + `,`     → 对象语境：其后必须是 `"key":` 模式；数组语境：其后是值开头
    - `"` + `}`/`]` → 其后（跳空白）是 , } ] 或行尾 → 真
    - 其他（汉字/字母/数字等紧跟）→ 字面引号，转义
    - **内嵌 JSON 保护**：字符串体以 `{`/`[` 开头且括号计数未平衡（结构
      未闭合）时，疑似提前终止 → 字面量。实测必要：menuNavigation 的
      tool_result content 内嵌整段 JSON，其 `","key":"` 模式会伪装成
      真终止符
    裸反斜杠（非 \"\\/bfnrtu 之一）→ 双写转义。
    返回 (修复后的字符串, 判定为真终止符的原串位置列表)。
    """
    out = []
    i, n = 0, len(s)
    in_str, str_start = False, 0
    stack = []
    reals = []
    while i < n:
        c = s[i]
        if not in_str:
            if c == '"':
                in_str, str_start = True, i + 1
            elif c in "{[":
                stack.append(c)
            elif c in "}]":
                if stack:
                    stack.pop()
            out.append(c)
            i += 1
            continue
        if c == "\\":
            nxt2 = s[i + 1] if i + 1 < n else ""
            if nxt2 and nxt2 in '"\\/bfnrtu':
                out.append(c)
                out.append(nxt2)
                i += 2
            else:
                out.append("\\\\")
                i += 1
            continue
        if c != '"':
            out.append(c)
            i += 1
            continue
        j = i + 1
        while j < n and s[j] in " \t\r\n":
            j += 1
        nxt = s[j] if j < n else ""
        body = s[str_start:i]
        keyish = bool(KEY_RE.match(body))
        real = False
        if nxt == ":":
            real = keyish
        elif nxt == ",":
            ctx = stack[-1] if stack else "{"
            k = j + 1
            while k < n and s[k] in " \t\r\n":
                k += 1
            if ctx == "{":
                if k < n and s[k] == '"':
                    m = s.find('"', k + 1)
                    if m > 0:
                        p = m + 1
                        while p < n and s[p] in " \t\r\n":
                            p += 1
                        real = p < n and s[p] == ":"
            else:
                real = keyish or (k < n and s[k] in '"{[tfn-0123456789')
        elif nxt in "}]":
            k = j + 1
            while k < n and s[k] in " \t\r\n":
                k += 1
            after = s[k] if k < n else ""
            real = after in ",}]" or after == "" or keyish
        if real and i not in force_literal and body[:1] in "{[":
            bal = (body.count("{") + body.count("[")
                   - body.count("}") - body.count("]"))
            if bal > 0:
                real = False  # 内嵌 JSON 未闭合，拒绝提前终止
        if real:
            reals.append(i)
            in_str = False
            out.append(c)
        else:
            out.append('\\"')
        i += 1
    return "".join(out), reals


def lenient_loads(line):
    try:
        return json.loads(line, strict=False)
    except json.JSONDecodeError:
        pass
    # 修复 + 解析；失败则翻转失败点之前最后一个"真终止符"判定为字面量，
    # 有界回退（处理未知伪 JSON 模式）
    force = set()
    last_err = None
    for _ in range(100):
        repaired, reals = _repair_json(line, force_literal=force)
        try:
            return json.loads(repaired, strict=False)
        except json.JSONDecodeError as e:
            last_err = e
            cands = [p for p in reals if p < e.pos]
            if not cands:
                break
            force.add(cands[-1])
    raise ValueError(
        f"lenient parse failed at pos {last_err.pos if last_err else '?'}"
        f" ({last_err.msg if last_err else 'unknown'})")


def load_records(path):
    """读一个轨迹文件 → 记录列表（时间序）。"""
    recs = []
    with open(path, encoding="utf-8") as fh:
        for ln, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                recs.append(lenient_loads(line))
            except Exception as e:
                raise SystemExit(f"[parse-error] {path}:{ln}: {e}")
    recs.sort(key=lambda r: r.get("startedAt") or r.get("timestamp") or "")
    return recs


# ---------------- 轨迹重建 ----------------
def _msg_text_sig(m):
    """消息文本签名（忽略 cache_control 等标记差异）。"""
    c = m.get("content")
    if isinstance(c, str):
        return (m.get("role"), c)
    parts = []
    for b in c or []:
        t = b.get("type")
        if t == "text":
            parts.append(("t", b.get("text", "")))
        elif t == "tool_use":
            parts.append(("u", b.get("id"), b.get("name")))
        elif t == "tool_result":
            parts.append(("r", b.get("tool_use_id")))
        elif t == "thinking":
            parts.append(("k",))
    return (m.get("role"), tuple(parts))


def _serialize_tool_result(b):
    c = b.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(x.get("text", "") for x in c if x.get("type") == "text")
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
            parts.append(f"<tool_call>\n{json.dumps(call, ensure_ascii=False)}\n</tool_call>")
        # thinking 块：网关未回传给下一轮，跳过（与生产一致）
    return "\n".join(p for p in parts if p)


def _tools_text(tools):
    return "# Tools (JSON schemas)\n" + json.dumps(tools, ensure_ascii=False)


def build_turns(records, label_text_over=0):
    """记录序列 → 回放轮次列表。"""
    turns = []
    warnings = []
    prev_names = set()
    for i, rec in enumerate(records):
        req = rec.get("request", {})
        msgs = req.get("messages", [])
        prev_msgs = (records[i - 1].get("request", {}).get("messages", [])
                     if i > 0 else [])
        # 前缀一致性（按文本签名）
        if len(msgs) < len(prev_msgs):
            warnings.append(f"record {i}: messages 收缩（{len(prev_msgs)}->{len(msgs)}），"
                            f"网关可能改写了历史 —— 本记录按全量重建处理")
        common = min(len(msgs), len(prev_msgs))
        for k in range(common):
            if _msg_text_sig(msgs[k]) != _msg_text_sig(prev_msgs[k]):
                warnings.append(f"record {i}: msg[{k}] 与上一记录不一致（历史被改写）")
                break
        delta = msgs[len(prev_msgs):] if len(msgs) >= len(prev_msgs) else msgs
        user_delta = [m for m in delta if m.get("role") == "user"]

        # 该轮 user 内容块
        blocks = []
        for m in user_delta:
            c = m.get("content")
            if isinstance(c, str):
                blocks.append({"type": "text", "content": c})
                continue
            for bi, b in enumerate(c or []):
                t = b.get("type")
                if t == "text":
                    txt = b.get("text", "")
                    if label_text_over and len(txt) > label_text_over:
                        blocks.append({"type": "cache_reference",
                                       "cache_reference": f"txt_r{i}_b{bi}",
                                       "content": txt})
                    else:
                        blocks.append({"type": "text", "content": txt})
                elif t == "tool_result":
                    blocks.append({"type": "cache_reference",
                                   "cache_reference": b.get("tool_use_id"),
                                   "content": _serialize_tool_result(b)})
                elif t is not None:
                    warnings.append(f"record {i}: 忽略未知块类型 {t!r}")

        # 录制回复：优先取下一记录中的 assistant 消息（权威），否则序列化响应
        reply = None
        if i + 1 < len(records):
            nmsgs = records[i + 1].get("request", {}).get("messages", [])
            ndelta = nmsgs[len(msgs):] if len(nmsgs) >= len(msgs) else []
            asst = next((m for m in ndelta if m.get("role") == "assistant"), None)
            if asst is not None:
                reply = _serialize_assistant(asst)
        if reply is None:
            reply = _serialize_assistant(rec.get("response", {}))

        # 动态 tools 增量（load_tools 场景）
        tools = req.get("tools", [])
        names = [t.get("name") for t in tools]
        new_tools = [t for t in tools if t.get("name") not in prev_names]
        prev_names = set(names)
        if new_tools and i > 0:
            blocks.insert(0, {"type": "text",
                              "content": "# Newly loaded tools\n" +
                              json.dumps(new_tools, ensure_ascii=False)})

        turns.append({
            "record": i,
            "blocks": blocks,
            "recorded_reply": reply,
            "production_input_tokens": (rec.get("usage", {})
                                        .get("inputTokens")),
        })
    return turns, warnings


def initial_system(records):
    """system 提示词 + 初始 tools（放进 system，构成稳定可命中前缀）。"""
    req = records[0].get("request", {})
    sys_txt = ""
    s = req.get("system", "")
    if isinstance(s, str):
        sys_txt = s
    else:
        sys_txt = "\n".join(b.get("text", "") for b in s or [])
    tools = req.get("tools", [])
    if tools:
        sys_txt += "\n\n" + _tools_text(tools)
    return sys_txt


# ---------------- 服务客户端 ----------------
class Client:
    def __init__(self, base):
        self.base = base.rstrip("/")

    def call(self, path, payload=None, timeout=1800):
        url = self.base + path
        if payload is None:
            req = urllib.request.Request(url)
        else:
            req = urllib.request.Request(
                url, data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read())
            except Exception:
                return e.code, {"detail": str(e)}


# ---------------- 删除策略 ----------------
class DeletePolicy:
    def __init__(self, spec):
        self.kind, self.arg = "none", None
        if spec and spec != "none":
            kind, _, arg = spec.partition(":")
            self.kind, self.arg = kind, arg

    def due(self, turn_idx, declared, session_tokens):
        """返回本轮应删的 ref 列表。declared: {ref: 注入轮次}"""
        if self.kind == "none":
            return []
        if self.kind == "age":
            n = int(self.arg)
            return [r for r, t in declared.items() if turn_idx - t >= n]
        if self.kind == "size":
            cap = int(self.arg)
            if session_tokens <= cap or not declared:
                return []
            # 最老优先，逐个删到低于阈值
            refs = sorted(declared.items(), key=lambda kv: kv[1])
            out, tot = [], session_tokens
            # 没有精确段长，只能全删最老的（保守）；返回全部超龄前先删一个最老的
            return [refs[0][0]]
        raise ValueError(f"unknown policy {self.kind}")


# ---------------- 回放主流程 ----------------
def main():
    """CLI 已随 standalone 服务移除——本文件仅为库（见模块 docstring）。"""
    print("本文件现为库入口：CLI 已随 standalone 服务（vllm_service.py）移除，"
          "不发起任何网络请求。\n"
          "serve 协议对应工具：sliding_window_test.py / real_scenario_test.py"
          " / test_agent_flow.py / bench_lazy_delete.py",
          file=sys.stderr)
    sys.exit(2)


if __name__ == "__main__":
    main()
if __name__ == "__main__":
    main()
