# -*- coding: utf-8 -*-
"""数据集轮数统计（与 replay_openai.build_turns 同口径）。"""
import json
import os
import sys

sys.path.insert(0, "/workspace/invasive-cache-edit/deploy")
from replay_openai import build_turns   # noqa: E402

root = sys.argv[1] if len(sys.argv) > 1 else "/workspace/invasive-cache-edit/dataset_openai"
total = 0
for f in sorted(os.listdir(root)):
    if not f.endswith(".jsonl"):
        continue
    with open(os.path.join(root, f), encoding="utf-8") as fh:
        recs = [json.loads(l) for l in fh if l.strip()]
    recs.sort(key=lambda r: r.get("startedAt") or "")
    tools, turns = build_turns(recs[-1])
    n_tool = sum(1 for t in turns
                 if "<tool_call>" in (t["recorded_reply"] or ""))
    print(f"{f:>16}: turns={len(turns):>3} (tool={n_tool})")
    total += len(turns)
print(f"TOTAL: {total}")
