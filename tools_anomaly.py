# -*- coding: utf-8 -*-
"""92/f694 异常细查：TTFT/E2E/prep/删除明细。"""
import json

r = json.load(open('results_errds/report.json', encoding='utf-8'))
for t in r['trajectories']:
    if t['file'] not in ('92.jsonl', 'f694.jsonl'):
        continue
    print('===', t['file'], '===')
    for arm in ['A', 'B', 'BS']:
        d = (t.get('arms') or {}).get(arm)
        if not d:
            continue
        a = d.get('ask') or {}
        print(f"  {arm}: TTFT={a.get('ttft')} E2E={a.get('wall')} "
              f"cached={a.get('cached')}/{a.get('prompt')} "
              f"prep={d.get('prep_wall')}")
        dl = d.get('delete') or {}
        print(f"      del: n={dl.get('n')} wall={dl.get('wall')} "
              f"surgery={dl.get('surgery_ms')}ms tokens={dl.get('tokens')}")
