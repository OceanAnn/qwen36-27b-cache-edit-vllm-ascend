#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HTML 结构自检：标签配对 + 表格行列完整性（渲染报告后运行）。"""
import re
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "results_lazy_bench/report.html"
h = open(path, encoding="utf-8").read()

# 1) 配对检查（void 元素除外）
void = {"br", "line", "rect", "polyline", "input", "img", "hr", "meta",
        "link"}
stack, errs = [], []
for m in re.finditer(r'<(/?)(\w+)[^>]*?(/?)>', h):
    close, tag, selfclose = m.group(1), m.group(2).lower(), m.group(3)
    if tag in void or selfclose:
        continue
    if not close:
        stack.append((tag, m.start()))
    else:
        if not stack or stack[-1][0] != tag:
            top = stack[-1][0] if stack else "(empty)"
            errs.append(f"mismatch </{tag}> at {m.start()} (top={top})")
        else:
            stack.pop()
for tag, pos in stack:
    errs.append(f"unclosed <{tag}> at {pos}")
print("tag balance:", "OK" if not errs else errs[:10])

# 2) 表格行完整性：每个 <tr> 内 <td>/<th> 数量一致（按表分组）
TD = r'<t[dh](?:\s[^>]*)?>'
bad = []
for ti, table in enumerate(re.findall(r'<table>.*?</table>', h, re.S)):
    rows = re.findall(r'<tr>(.*?)</tr>', table, re.S)

    def _cells(r):
        # 有效列数：colspan=N 记 N（跨列提示行为合法单行）
        n = 0
        for m in re.finditer(TD + r'(?:(.*?)</t[dh]>)?', r, re.S):
            cs = re.search(r'colspan=["\']?(\d+)', m.group(0))
            n += int(cs.group(1)) if cs else 1
        return n
    counts = [_cells(r) for r in rows]
    if len(set(counts)) > 1:
        bad.append(f"table#{ti} row cells {counts}")
print("table rows:", "OK" if not bad else bad)

# 3) <tr> 直接子级不应有非 td/th/th 内容（foster parenting 源）
for ti, table in enumerate(re.findall(r'<table>.*?</table>', h, re.S)):
    for r in re.findall(r'<tr>(.*?)</tr>', table, re.S):
        inner = re.sub(TD + r'.*?</t[dh]>', '', r, flags=re.S).strip()
        if inner:
            print(f"table#{ti} stray content in <tr>: {inner[:80]!r}")
            break

# 4) svg 有图形
svgs = re.findall(r'<svg.*?</svg>', h, re.S)
empty = [i for i, s in enumerate(svgs)
         if not re.search(r'<(line|rect|polyline)', s)]
print(f"svg: {len(svgs)} total, empty: {empty if empty else 'none'}")
