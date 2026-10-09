# -*- coding: utf-8 -*-
"""example4 真值提取：段5/段1 的真实细节 + 原始答案。"""
import json
import re
import sys

sys.path.insert(0, '.')
from replay_trajectory import load_records

rec = load_records('dataset/example4.jsonl')[-1]
msgs = rec['request']['messages']
segs = []
for m in msgs:
    c = m.get('content')
    if isinstance(c, list):
        for b in c:
            if b.get('type') == 'tool_result':
                txt = b.get('content')
                if isinstance(txt, list):
                    txt = ' '.join(str(x.get('text', ''))
                                   for x in txt if isinstance(x, dict))
                segs.append(str(txt))

s5 = segs[5]
print('=== 段5(删) 长度', len(s5), '===')
for kw in ('ssidName', 'siteName', 'userName', 'failReason',
           'authenTime', 'ssid', 'SSID'):
    hits = re.findall(kw + r"['\" ]{0,3}[:：]\s*['\" ]{0,3}([^'\"，,}]{1,40})", s5)
    if hits:
        uniq = list(dict.fromkeys(hits))[:4]
        print(' ', kw, '=', uniq)

p = s5.find('totalSize')
if p >= 0:
    print('  totalSize 上下文:', s5[p:p + 90].replace('\n', ' '))
p = s5.find('haca002')
if p >= 0:
    print('  haca002 上下文:',
          s5[max(0, p - 100):p + 130].replace('\n', ' ')[:200])

s1 = segs[1]
print()
print('=== 段1(删) 长度', len(s1), '==="22" 上下文 ===')
p = s1.find('22')
if p >= 0:
    print(s1[max(0, p - 130):p + 90].replace('\n', ' ')[:210])

print()
print('=== 段12(留) 内容头 300 字 ===')
print(segs[12][:300])

r = json.load(open('results_ex4/report.json', encoding='utf-8'))
t = r['trajectories'][0]
oa = t.get('orig_answer') or ''
print()
print('=== 原始轨迹答案（真值，前 500 字）===')
print(str(oa)[:500])
