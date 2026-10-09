# -*- coding: utf-8 -*-
"""error_dataset 三臂结果分析：概览 + 嵌套对核验 + 幻觉指标。"""
import json

r = json.load(open('results_errds/report.json', encoding='utf-8'))
print('=== 每轨迹每臂概览 ===')
for t in r['trajectories']:
    print(f"{t['file']}: segs={t['n_segs']} del={t['n_del']}")
    for arm in ['A', 'B', 'BS']:
        d = (t.get('arms') or {}).get(arm)
        if not d:
            continue
        a = d.get('ask') or {}
        dl = d.get('delete') or {}
        summ = d.get('summaries') or {}
        hit = a.get('cached')
        pr = a.get('prompt')
        pct = f"{100 * hit / pr:.1f}%" if (hit and pr) else '—'
        print(f"  {arm}: st={a.get('st')} hit={hit}/{pr}({pct}) "
              f"gen={a.get('gen_tokens')} del={dl.get('n', 0)} "
              f"summ={len(summ)}")

print()
print('=== 嵌套对删除核验（575c = 原 e14f66f5） ===')
PAIR = ('func_1789349788240_8517', 'func_1789350164076_4111')
for ln in open('results_errds/requests.jsonl', encoding='utf-8'):
    rr = json.loads(ln)
    if (rr.get('kind') == 'delete' and rr.get('traj') == '575c.jsonl'
            and rr.get('ref') in PAIR):
        dl = rr.get('deleted') or []
        print(f"  {rr['ref']}: st={rr.get('st')} deleted={len(dl)} "
              f"err={rr.get('error')}")

errs = 0
for ln in open('results_errds/requests.jsonl', encoding='utf-8'):
    rr = json.loads(ln)
    if rr.get('error') or (rr.get('st') not in (200, None)):
        errs += 1
print()
print('总错误请求数:', errs)
