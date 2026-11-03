# -*- coding: utf-8 -*-
"""冷启动 S3 miss 决定性对拍：手术压缩链 C' vs S3 请求 token ids。

CPU 侧（容器内，真实 tokenizer + 当前 cache_edit 模块）复算冒烟 S2/S3：
  S2: _effective_prompt(fresh) → ids2 / fresh_spans → _recompact → C'
  S3: _effective_prompt(carried strip) → ids3
对拍 C' == ids3（剥离≡手术红线）。分叉则打印首个分歧 token 的上下文。
用法（容器内）：python /workspace/invasive-cache-edit/deploy/diag_compact_vs_strip.py
"""
import json
import os
import sys

BIG = "".join(
    f"terminal row {i:03d}: online status ok, load {'x' * 40}, "
    f"latency fine, uptime {'y' * 30}, session stable\n"
    for i in range(120))
NOTE = ("NOTE: the dataset refreshes daily at 02:00; VIP terminals are "
        "counted by role membership and the retention window is 90 days. "
        + "policy detail line with retention escalation vendor window and "
        "quarterly review checklist item. " * 60)
EXTRA = ("analysis context follows below for the operations team. "
         + "historical baseline metric and configuration record entry with "
         "indexed fields and per-site aggregates. " * 145)

MSGS = [
    {"role": "system", "content": "You are a terse test assistant."},
    {"role": "user", "content": "query terminals"},
    {"role": "assistant", "content": "running query", "tool_calls": [
        {"id": "call_001", "type": "function",
         "function": {"name": "query",
                      "arguments": json.dumps({"k": "vip"})}}]},
    {"role": "tool", "tool_call_id": "call_001", "content": BIG,
     "cache_control": {"type": "delete"}},
    {"role": "user", "content": [
        {"type": "text", "text": NOTE, "cache_control": {"type": "delete"}},
        {"type": "text", "text": EXTRA}]},
    {"role": "user", "content": "summarize the status"},
]

MARK = {"type": "delete"}


class FakeReq:
    """flow._effective_prompt 所需的最小请求形态。"""
    tools = None
    chat_template_kwargs = None


def main():
    from transformers import AutoTokenizer
    from vllm.entrypoints.openai.cache_edit import flow
    tok = AutoTokenizer.from_pretrained("/models/Qwen3.6-27B",
                                        trust_remote_code=True)

    marks = flow.materialize.scan_marks(MSGS)
    print("marks:", sorted(marks))

    # S2：fresh（先答后删——完整渲染 + 定位 fresh span）
    ids2, segments, fresh_spans = flow._effective_prompt(
        tok, FakeReq, MSGS, set(), sorted(marks))
    span_list = sorted(fresh_spans.values())
    print(f"S2: ids={len(ids2)} segments={len(segments)} "
          f"fresh_spans={fresh_spans}")

    # 手术侧压缩链（与 _execute_fresh 完全同构）
    compact_ids, src_of, delta_of = flow._recompact(
        list(ids2), span_list, tok)
    print(f"C': compact={len(compact_ids)}")

    # S3：carried（剥离渲染）
    ids3, segs3, _fs = flow._effective_prompt(
        tok, FakeReq, MSGS, set(marks), [])
    print(f"S3: ids={len(ids3)}")

    if compact_ids == ids3:
        print("RESULT: C' == S3 ids  （红线成立——分叉不在 API 侧）")
        return 0
    # 分叉定位
    n = min(len(compact_ids), len(ids3))
    i = 0
    while i < n and compact_ids[i] == ids3[i]:
        i += 1
    print(f"RESULT: DIVERGE at token {i} (len C'={len(compact_ids)} "
          f"vs S3={len(ids3)})")
    lo, hi = max(0, i - 8), min(n, i + 8)
    print(f"  C'[{lo}:{hi}] = {[repr(tok.decode([t])) for t in compact_ids[lo:hi]]}")
    print(f"  S3[{lo}:{hi}] = {[repr(tok.decode([t])) for t in ids3[lo:hi]]}")
    tC = tok.decode(compact_ids[max(0, i - 40):i + 40])
    tS = tok.decode(ids3[max(0, i - 40):i + 40])
    print("  C' text ctx:", repr(tC))
    print("  S3 text ctx:", repr(tS))
    return 1


if __name__ == "__main__":
    sys.exit(main())
