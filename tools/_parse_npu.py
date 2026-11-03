# -*- coding: utf-8 -*-
"""npu-smi 卡状态解析（HBM 占用 → FREE/BUSY；自动识别 UTF-16/UTF-8）。

用法：python tools/_parse_npu.py <npu-smi 输出文件>
（PowerShell 重定向产出为 UTF-16，自动兼容。）
"""
import io
import re
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                              errors="replace")
path = sys.argv[1] if len(sys.argv) > 1 else \
    r"C:\Users\Administrator\AppData\Local\Temp\opencode\npu20002.txt"
raw = open(path, "rb").read()
enc = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8"
txt = raw.decode(enc, errors="replace")
# 每张卡两行：NPU 头行（编号 910B4/910B3）+ Chip 行（末尾 HBM X/Y）
cards = {}
for m in re.finditer(r"\| (\d)\s+910B\d[^\n]*\n[^\n]*", txt):
    card = m.group(1)
    pairs = re.findall(r"(\d+)\s*/\s*(\d+)", m.group(0))
    if pairs:
        used, total = max(pairs, key=lambda p: int(p[1]))
        cards[card] = (int(used), int(total))
for card in sorted(cards):
    used, total = cards[card]
    state = "FREE" if used < 5000 else "BUSY"
    print(f"card {card}: HBM {used}/{total} MB -> {state}")
