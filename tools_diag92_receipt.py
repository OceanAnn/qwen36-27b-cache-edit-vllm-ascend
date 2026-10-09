#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""92/B 删除回执体检：errors / deferred / per-item st。"""
import json

PATH = r"D:\Desktop\全局自适应\qwen36-27b-cache-edit-vllm-ascend\results_errds\requests.jsonl"

for ln in open(PATH, encoding="utf-8"):
    r = json.loads(ln)
    if r.get("kind") != "delete" or r.get("traj") != "92.jsonl":
        continue
    arm = r.get("arm")
    if arm not in ("B", "BS"):
        continue
    dl = r.get("deleted") or []
    errs = r.get("errors") or []
    dfd = r.get("deferred") or []
    sts = [d.get("st") for d in dl]
    print(f"arm={arm} deleted={len(dl)} st_set={sorted(set(sts))} "
          f"errors={len(errs)} deferred={len(dfd)}")
    for d in dl:
        if d.get("st") != 200:
            print(f"  !! {d.get('ref')} st={d.get('st')} "
                  f"{str(d)[:160]}")
    for e in errs[:5]:
        print(f"  ERR {str(e)[:200]}")
    for d in dfd[:5]:
        print(f"  DFD {str(d)[:200]}")
    # 手术 token 合计 vs 理论
    tot = sum(d.get("tokens") or 0 for d in dl)
    print(f"  手术 token 合计={tot}")
