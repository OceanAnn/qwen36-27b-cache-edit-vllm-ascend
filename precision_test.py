#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cache Edit 精度测试：轨迹终态快照 + 删除/不删除双臂对照。

⚠ 本文件现在是**库**：`assemble()`（轨迹→打标块组装）与 `compare_answers()`
（tool_call 工具名/参数 或 文本相似度）被 precision_test_serve /
real_scenario_test / sliding_window_test / test_agent_flow 引用。
本文件自身的 CLI 面向**已移除的 standalone 服务**（vllm_service.py），
不再可用；serve 协议的对应工具是 precision_test_serve.py。

定位：删除哪些 tool_result 由客户端（agent）决定；本工具验证**推理侧**——
"给定任意删除集合，删除后回答不劣化"。无客户端策略时用代用策略：
保留最近 K 个 tool_result，其余全删（跨历史多段中段删除，最狠情形）。

每个 jsonl 文件（一个问题轨迹）的流程：
  1. 取**最后一条记录**（含完整会话终态：system/tools/messages/最终响应）
  2. 组装三件套：
     - 注入历史 = messages 到最后一个 assistant 轮之前（assistant 轮转文本，
       旧 tool_result 打 cache_reference 标，保留的转纯文本）
     - 录制回复 = 最后一个 assistant 轮（作为正规 assistant 轮灌入）
     - 测试问题 Q = 最后 assistant 轮之后的 user 消息（原样发）
  3. 臂 A（基线）：注入历史（recorded_reply 灌录）→ 问 Q（真生成）
  4. 臂 B（删除）：reset + 重注入（命中臂 A 缓存，很快）
     → [内联 edit{删旧 tool_result}] + Q（真生成）← 被测对象
  5. 对比 A/B：回答含 <tool_call> 则比工具名+参数（客观判据）；
     纯文本则并排存档 + difflib 相似度。生产录制答案作参考。

直接执行本文件将得到库入口提示（退出码 2，无网络请求）。
"""
import argparse
import difflib
import glob
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay_trajectory import (  # noqa: E402
    Client, _serialize_assistant, _serialize_tool_result, _tools_text,
    load_records)

# 完整 <tool_call>{...}</tool_call> 或缺闭合标签的裸形式（实测 Qwen3.6
# 工具调用响应常以 EOS 结束、无 </tool_call>）
CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*(?:</tool_call>|$)", re.S)


def parse_calls(text):
    out = []
    for m in CALL_RE.finditer(text or ""):
        try:
            j = json.loads(m.group(1))
            out.append({"name": j.get("name"),
                        "arguments": j.get("arguments")})
        except Exception:
            out.append({"name": None, "arguments": m.group(1)[:200]})
    return out


def _norm(x):
    try:
        return json.dumps(x, ensure_ascii=False, sort_keys=True)
    except Exception:
        return str(x)


def compare_answers(a, b):
    """A/B 回答对比。返回判据类型 + 结果。"""
    ca, cb = parse_calls(a), parse_calls(b)
    if ca or cb:
        names_a = [c["name"] for c in ca]
        names_b = [c["name"] for c in cb]
        names_match = names_a == names_b
        args_match = (_norm([c["arguments"] for c in ca]) ==
                      _norm([c["arguments"] for c in cb])) if names_match else False
        return {"kind": "tool_call", "names_match": names_match,
                "args_match": args_match,
                "names": [names_a, names_b]}
    sim = difflib.SequenceMatcher(None, a or "", b or "").ratio()
    return {"kind": "text", "similarity": round(sim, 3)}


def collect_tool_results(msgs):
    """全部 tool_result（按出现顺序）。"""
    trs = []
    for i, m in enumerate(msgs):
        c = m.get("content")
        if not isinstance(c, list):
            continue
        for b in c:
            if b.get("type") == "tool_result" and b.get("tool_use_id"):
                trs.append((b["tool_use_id"], i))
    # 去重保序
    seen, out = set(), []
    for tid, i in trs:
        if tid not in seen:
            seen.add(tid)
            out.append((tid, i))
    return out


def assemble(record, keep_recent, reask=False, delete_count=None):
    """终态记录 → (system, 注入块, 录制回复, 问题块, 待删 ref 列表)。

    reask=False（默认）：历史 = 最后 assistant 轮之前；问题 = 其后的 user 消息
    （复现生产最终轮）。适合多轮轨迹的末轮重放。
    reask=True（单记录终态）：全部消息入缓存（含最终 user 消息里的
    tool_result，全部打标可删）；问题 = 原始用户问题（msg[0] 最后一个
    text 块）重问。适合"一条记录就是完整终态"的文件——4 个 tool_result
    全部成为可删对象。
    delete_count=K：删最老 K 个 tool_result（优先于 keep_recent）。
    """
    req = record.get("request", {})
    s = req.get("system", "")
    sys_txt = s if isinstance(s, str) else \
        "\n".join(b.get("text", "") for b in s or [])
    tools = req.get("tools", [])
    if tools:
        sys_txt += "\n\n" + _tools_text(tools)

    msgs = req.get("messages", [])
    la = max((i for i, m in enumerate(msgs)
              if m.get("role") == "assistant"), default=-1)

    trs = collect_tool_results(msgs)
    if delete_count is not None:
        # 删最老 K 个 → 保留最新 len(trs)-K 个
        n_keep = max(0, len(trs) - delete_count)
        keep = {tid for tid, _ in trs[-n_keep:]} if n_keep else set()
    else:
        keep = {tid for tid, _ in (trs[-keep_recent:] if keep_recent > 0 else [])}
    deletable = [(tid, i) for tid, i in trs if tid not in keep]

    def blocks_of(msgs_, label=True, deletable_set=None):
        blocks = []
        for m in msgs_:
            c = m.get("content")
            if m.get("role") == "assistant":
                blocks.append({"type": "text",
                               "content": _serialize_assistant(m)})
                continue
            if isinstance(c, str):
                blocks.append({"type": "text", "content": c})
                continue
            for b in c or []:
                t = b.get("type")
                if t == "text":
                    blocks.append({"type": "text", "content": b.get("text", "")})
                elif t == "tool_result":
                    txt = _serialize_tool_result(b)
                    tid = b.get("tool_use_id")
                    if label and deletable_set and tid in deletable_set:
                        blocks.append({"type": "cache_reference",
                                       "cache_reference": tid, "content": txt})
                    else:
                        blocks.append({"type": "text", "content": txt})
        return blocks

    if reask:
        # 全部消息入缓存；删除目标不受 la 限制
        deletable_in_history = {tid for tid, _ in deletable}
        history = blocks_of(msgs, deletable_set=deletable_in_history)
        recorded = ""
        c0 = msgs[0].get("content") if msgs else None
        if isinstance(c0, str):
            texts = [c0]
        else:
            texts = [b.get("text", "") for b in c0 or []
                     if b.get("type") == "text"]
        q0 = texts[-1].strip() if texts else "请根据以上工具数据总结当前情况。"
        question = [{"type": "text", "content": q0}]
    else:
        deletable_in_history = {tid for tid, i in deletable if i < la} \
            if la >= 0 else set()
        if la >= 0:
            history = blocks_of(msgs[:la], deletable_set=deletable_in_history)
            recorded = _serialize_assistant(msgs[la])
            question = blocks_of(msgs[la + 1:], label=False)
        else:
            history, recorded = [], ""
            question = blocks_of(msgs, label=False)

    ref_answer = _serialize_assistant(record.get("response", {}))
    return {"system": sys_txt, "history": history, "recorded": recorded,
            "question": question,
            "deletable_refs": sorted(deletable_in_history),
            "tool_results_total": len(trs),
            "ref_answer": ref_answer}


def main():
    """CLI 已随 standalone 服务移除——本文件仅为库（见模块 docstring）。"""
    print("本文件现为库入口：CLI 已随 standalone 服务（vllm_service.py）移除，"
          "不发起任何网络请求。\n"
          "serve 协议对应工具：precision_test_serve.py（--dry-run 可用）"
          " / real_scenario_test.py / sliding_window_test.py",
          file=sys.stderr)
    sys.exit(2)


if __name__ == "__main__":
    main()
if __name__ == "__main__":
    main()
