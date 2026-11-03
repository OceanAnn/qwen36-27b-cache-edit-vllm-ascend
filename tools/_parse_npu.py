# -*- coding: utf-8 -*-
"""20002 npu-smi 卡状态解析（HBM 占用 → 干净卡选择）。"""
import io
import re
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                              errors="replace")
txt = open(r"C:\Users\Administrator\AppData\Local\Temp\opencode\npu20002.txt",
           encoding="utf-16", errors="replace").read()
# 每张卡两行：NPU 头行（编号 910B4）+ Chip 行（末尾 HBM X/Y）
pat = re.compile(r"\| (\d)\s+910B4.*\n.*?")
cards = {}
for m in re.finditer(r"\| (\d)\s+910B4[^\n]*\n[^\n]*", txt):
    card = m.group(1)
    pairs = re.findall(r"(\d+)\s*/\s*(\d+)", m.group(0))
    if pairs:
        used, total = max(pairs, key=lambda p: int(p[1]))
        cards[card] = (int(used), int(total))
for card in sorted(cards):
    used, total = cards[card]
    state = "FREE" if used < 5000 else "BUSY"
    print(f"card {card}: HBM {used}/{total} MB -> {state}")
