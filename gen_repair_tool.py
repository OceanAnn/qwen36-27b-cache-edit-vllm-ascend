#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 tools_repair_e14f66f5.py（内嵌原始 8517 内容的 base64）。"""
import base64
import sys

sys.path.insert(0, ".")
from replay_trajectory import load_records, _serialize_tool_result

rec = load_records("error_dataset/575c.jsonl")[-1]
txt = None
for m in rec["request"]["messages"]:
    c = m.get("content")
    if not isinstance(c, list):
        continue
    for b in c or []:
        if (b.get("type") == "tool_result"
                and b.get("tool_use_id") == "func_1789349788240_8517"):
            txt = _serialize_tool_result(b)
assert txt, "8517 not found"
b64 = base64.b64encode(txt.encode("utf-8")).decode("ascii")
lines = [b64[i:i + 76] for i in range(0, len(b64), 76)]
blob = "\n".join("    '%s'" % l for l in lines)

tpl = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""修复 e14f66f5(575c) 前缀嵌套数据损坏。

背景：该文件经 LLM 聊天信道传输被改写——8517 段内容变成了
x10 重复组的完整文本 + 伪尾巴（"## 说明与解读要求…"），导致
occurrence 锚定错位 → 删除 not tracked 404 → 链与重发分叉
（B 臂 0 命中）。本脚本把 8517 段内容替换为原始文本（2313 字符，
base64 内嵌——对聊天信道/引号/转义免疫），并复检全轨迹前缀嵌套。

用法：
    python3 -X utf8 tools_repair_e14f66f5.py \\
        error_dataset/e14f66f5-b7fd-401d-9613-fbd435d4575c.jsonl

生成 <输入名>.repaired.jsonl；复检仍报 DANGER 说明其他段也被改坏，
把输出发回排查。
"""
import argparse
import base64
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay_trajectory import load_records
from tools_prefix_check import segments

REF = "func_1789349788240_8517"
_ORIG_B64 = (
%BLOB%
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="损坏的轨迹 jsonl")
    a = ap.parse_args()
    orig = base64.b64decode(_ORIG_B64.encode("ascii")).decode("utf-8")
    print("原始 8517 内容: %d 字符" % len(orig))

    rec = load_records(a.path)[-1]
    hit = 0
    for m in rec["request"]["messages"]:
        c = m.get("content")
        if not isinstance(c, list):
            continue
        for b in c or []:
            if (b.get("type") == "tool_result"
                    and b.get("tool_use_id") == REF):
                b["content"] = orig
                hit += 1
    if hit != 1:
        raise SystemExit("!! 找到 %d 个 %s 段（应为 1），中止" % (hit, REF))

    segs = segments(rec)
    dangers = []
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            ti, xi = segs[i][2], segs[i][3]
            tj, xj = segs[j][2], segs[j][3]
            if ti != tj and xi != xj and xi.find(xj) >= 0:
                dangers.append((ti, tj))
    if dangers:
        print("修复后仍存在前缀嵌套（其他段也被改坏，把本输出发回）:")
        for ti, tj in dangers:
            print("  DANGER %s 完整文本嵌套在更早的 %s 内" % (tj, ti))
    else:
        print("复检通过：无前缀嵌套")

    out = a.path.rsplit(".", 1)[0] + ".repaired.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\\n")
    print("写出: %s" % out)
    print("复跑校验: python3 -X utf8 tools_prefix_check.py %s" % out)


if __name__ == "__main__":
    main()
'''

out = tpl.replace("%BLOB%", blob)
with open("tools_repair_e14f66f5.py", "w", encoding="utf-8", newline="\n") as f:
    f.write(out)
print("written: tools_repair_e14f66f5.py (%d b64 lines, orig %d chars)"
      % (len(lines), len(txt)))
