# -*- coding: utf-8 -*-
"""删除轮 → 下一轮 命中/重算分布分析（旧/新回放数据通用）。

用法（容器内）:
  python /workspace/invasive-cache-edit/deploy/analyze_post_delete.py \
      /workspace/replay_openai_age3.json [/workspace/replay_openai_age3_new.json ...]
"""
import json
import sys

for f in sys.argv[1:]:
    try:
        d = json.load(open(f))
    except Exception as e:
        print(f, "ERR", e)
        continue
    print(f"== {f}")
    reports = d.get("reports") or (d.get("data") or {}).get("reports") or []
    for rep in reports:
        rows = [r for r in rep.get("rows") or []]
        for i, r in enumerate(rows):
            if r.get("status") != 200:
                continue
            nxt = rows[i + 1] if i + 1 < len(rows) else None
            if not r.get("deleted_tokens"):
                continue
            nxt_s = "-"
            if nxt:
                nxt_s = (f"pt={nxt.get('prompt_tokens'):>6} "
                         f"cached={nxt.get('cached_tokens'):>6} "
                         f"re={nxt.get('recomputed_tokens'):>6}")
            print(f"  {rep.get('file', '?')[:14]} turn {r.get('turn'):>3}: "
                  f"del={r.get('deleted_tokens'):>6} "
                  f"pt={r.get('prompt_tokens'):>6} "
                  f"cached={r.get('cached_tokens'):>6} "
                  f"| NEXT: {nxt_s}")
