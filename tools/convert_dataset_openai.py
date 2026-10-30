# SPDX-License-Identifier: Apache-2.0
"""生产轨迹数据集 → OpenAI 原生消息格式转换器。

输入：dataset/*.jsonl（Claude 风格生产轨迹，每行一条 request/response 记录，
  messages 为块数组：user[text/tool_result]、assistant[text/tool_use/thinking]，
  请求级 system / tools 为 Claude 形态；日志含未转义引号 → lenient 解析）。
输出：dataset_openai/<同名>（外层记录结构原样保留，仅重写 request 侧）：
  - request.system（字符串或块数组）→ messages[0] 的 {"role":"system"} 消息
  - user 消息内 tool_result 块 → 独立 {"role":"tool","tool_call_id":<tool_use_id>,
    "content":<文本>} 消息（保持块序，先于同消息内文本）
  - user 文本块 → {"role":"user","content":<joined>}（多块 \n 连接）
  - assistant：text 块 → content；tool_use 块 → tool_calls[]（id=tool_use_id，
    arguments=input 的 JSON 字符串）；thinking 块丢弃（网关不回传，与生产一致）
  - request.tools：Claude {name,description,input_schema} → OpenAI
    {"type":"function","function":{name,description,parameters}}
  - cache_control 等标记字段丢弃（生产侧 Claude 形态标记不构成契约；
    回放侧由 replay_openai.py 按删除策略注入契约 v2 对象标记
    {"type": "delete"}，故 dataset_openai 不嵌标记）
校验：转换后逐记录检查 role:"tool" 的 tool_call_id 均能回指此前 assistant
  tool_calls（保序配对）；失败即报错退出（数据完整性优先）。
用法：python convert_dataset_openai.py --src dataset --dst dataset_openai
      python convert_dataset_openai.py --src error_dataset --dst error_dataset_openai
"""
import argparse
import json
import os
import sys

from replay_trajectory import lenient_loads

_CLAUDE_BLOCK_TYPES = {"tool_use", "tool_result", "thinking"}   # 文档参考用


def _is_claude_message(m):
    """消息是否需要块→OpenAI 归一化。

    判定：content 为块数组（list）即需要——无论块类型（纯 text 块数组也
    归一化为纯字符串 content，剥离 cache_control 等 Claude 标记）；已是
    OpenAI 形态（content 为 str/None、role:"tool"、带 tool_calls）则透传。
    """
    if m.get("role") == "tool" or m.get("tool_calls"):
        return False
    return isinstance(m.get("content"), list)


def _blocks_to_text(blocks):
    """块数组 → 纯文本（text 块拼接；非 text 块报错——数据完整性）。"""
    parts = []
    for b in blocks:
        if not isinstance(b, dict):
            raise ValueError(f"non-dict block: {b!r}")
        t = b.get("type")
        if t == "text":
            parts.append(b.get("text", ""))
        elif t == "thinking":
            continue
        else:
            raise ValueError(f"unexpected block type {t!r} in text-only context")
    return "\n".join(p for p in parts if p)


def _tool_result_text(b):
    """tool_result 块 content → 字符串（与 _serialize_tool_result 同构）。"""
    c = b.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(x.get("text", "") for x in c
                       if isinstance(x, dict) and x.get("type") == "text")
    return json.dumps(c, ensure_ascii=False)


def _convert_user(m):
    """user 消息（Claude 块）→ [role:"tool"..., role:"user"]。"""
    out = []
    texts = []
    for b in m.get("content") or []:
        if not isinstance(b, dict):
            raise ValueError(f"non-dict block: {b!r}")
        t = b.get("type")
        if t == "tool_result":
            out.append({"role": "tool",
                        "tool_call_id": b.get("tool_use_id"),
                        "content": _tool_result_text(b)})
        elif t == "text":
            texts.append(b.get("text", ""))
        else:
            raise ValueError(f"unexpected block type {t!r} in user message")
    if texts:
        out.append({"role": "user", "content": "\n".join(texts)})
    return out


def _convert_assistant(m):
    """assistant 消息（Claude 块）→ 单条 OpenAI assistant 消息。"""
    texts, calls = [], []
    for b in m.get("content") or []:
        if not isinstance(b, dict):
            raise ValueError(f"non-dict block: {b!r}")
        t = b.get("type")
        if t == "text":
            texts.append(b.get("text", ""))
        elif t == "tool_use":
            inp = b.get("input")
            args = inp if isinstance(inp, str) else json.dumps(
                inp, ensure_ascii=False)
            calls.append({"id": b.get("id"), "type": "function",
                          "function": {"name": b.get("name"),
                                       "arguments": args}})
        elif t == "thinking":
            continue          # 网关不回传（与生产一致）
        else:
            raise ValueError(f"unexpected block type {t!r} in assistant message")
    msg = {"role": "assistant"}
    msg["content"] = "\n".join(texts) if texts else None
    if calls:
        msg["tool_calls"] = calls
    return [msg]


def convert_message(m):
    if not _is_claude_message(m):
        return [m]           # 已是 OpenAI 形态：原样通过
    role = m.get("role")
    if role == "user":
        return _convert_user(m)
    if role == "assistant":
        return _convert_assistant(m)
    # system 块形态（少见但允许）
    return [{"role": "system", "content": _blocks_to_text(m.get("content") or [])}]


def claude_tool_to_openai(t):
    return {"type": "function",
            "function": {"name": t.get("name"),
                         "description": t.get("description", ""),
                         "parameters": t.get("input_schema", {})}}


def convert_record(rec):
    """单条记录：外层结构保留，request.messages/system/tools → OpenAI。"""
    out = dict(rec)
    req = rec.get("request", {})
    if not isinstance(req, dict):
        raise ValueError("record.request is not a dict")
    new_req = dict(req)
    msgs = list(req.get("messages") or [])
    new_msgs = []
    sysv = req.get("system")
    if sysv is not None:
        txt = sysv if isinstance(sysv, str) else _blocks_to_text(sysv or [])
        new_msgs.append({"role": "system", "content": txt})
    for m in msgs:
        new_msgs.extend(convert_message(m))
    new_req["messages"] = new_msgs
    new_req.pop("system", None)
    if "tools" in req:
        new_req["tools"] = [claude_tool_to_openai(t)
                            for t in (req["tools"] or [])]
    out["request"] = new_req
    return out


def validate_record(rec):
    """role:"tool" 的 tool_call_id 必须回指此前 assistant tool_calls（保序）。"""
    seen_calls = set()
    for i, m in enumerate(rec["request"].get("messages", [])):
        if m.get("role") == "assistant":
            for c in m.get("tool_calls") or []:
                if c.get("id"):
                    seen_calls.add(c["id"])
        elif m.get("role") == "tool":
            tc = m.get("tool_call_id")
            if tc not in seen_calls:
                raise ValueError(
                    f"msg[{i}] tool_call_id {tc!r} has no preceding "
                    "assistant tool_call")
    return True


def convert_file(src, dst):
    recs = []
    with open(src, encoding="utf-8") as fh:
        for ln, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                recs.append(lenient_loads(line))
            except Exception as e:
                raise SystemExit(f"[parse-error] {src}:{ln}: {e}")
    recs.sort(key=lambda r: r.get("startedAt") or r.get("timestamp") or "")
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    stats = {"records": 0, "tool_msgs": 0, "tool_calls": 0,
             "user_msgs": 0, "asst_msgs": 0, "system_msgs": 0}
    with open(dst, "w", encoding="utf-8") as fh:
        for rec in recs:
            conv = convert_record(rec)
            validate_record(conv)
            for m in conv["request"]["messages"]:
                r = m.get("role")
                if r == "tool":
                    stats["tool_msgs"] += 1
                elif r == "user":
                    stats["user_msgs"] += 1
                elif r == "assistant":
                    stats["asst_msgs"] += 1
                    stats["tool_calls"] += len(m.get("tool_calls") or [])
                elif r == "system":
                    stats["system_msgs"] += 1
            fh.write(json.dumps(conv, ensure_ascii=False) + "\n")
            stats["records"] += 1
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="dataset")
    ap.add_argument("--dst", default="dataset_openai")
    args = ap.parse_args()
    files = sorted(f for f in os.listdir(args.src)
                   if f.endswith((".jsonl", ".json")))
    if not files:
        raise SystemExit(f"no dataset files under {args.src}")
    for fn in files:
        base = os.path.splitext(fn)[0]
        dst = os.path.join(args.dst, base + ".jsonl")   # 统一输出 jsonl
        stats = convert_file(os.path.join(args.src, fn), dst)
        print(f"{fn} -> {dst}: {stats}")


if __name__ == "__main__":
    main()
