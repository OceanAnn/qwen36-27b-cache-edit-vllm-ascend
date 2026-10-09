# -*- coding: utf-8 -*-
"""提取 example4 段5（haca002 认证失败记录）的全部真实细节。"""
import re
import sys

sys.path.insert(0, '.')
from replay_trajectory import load_records

rec = load_records('dataset/example4.jsonl')[-1]
segs = []
for m in rec['request']['messages']:
    c = m.get('content')
    if isinstance(c, list):
        for b in c:
            if b.get('type') == 'tool_result':
                t = b.get('content')
                if isinstance(t, list):
                    t = ' '.join(str(x.get('text', ''))
                                 for x in t if isinstance(x, dict))
                segs.append(str(t))

s5 = segs[5]
colon = '[:\uff1a]'
bad = '\'"' + chr(0xff0c) + ',}'
keys = ['userName', 'userGroup', 'terminalIpV4', 'terminalMac',
        'accessSsid', 'deviceGroupName', 'authenResultCode', 'authenTime',
        'failReason', 'totalSize', 'currentPageSize']
for k in keys:
    pat = k + r"['\" ]{0,3}" + colon + r"['\" ]{0,3}([^" + bad + r"]{1,44})"
    hits = re.findall(pat, s5)
    uniq = list(dict.fromkeys(hits))[:3]
    if uniq:
        print(k.ljust(16), '=', uniq)
