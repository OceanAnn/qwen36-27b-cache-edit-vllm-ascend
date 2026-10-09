# -*- coding: utf-8 -*-
"""92.jsonl 重复内容出现位置排查：验证 occurrence 错位假设。

假设：重复内容的 occurrence 消歧按"带标签段的序号"声明，但 _find_occurrence
在**完整渲染文本**里找第 N 次出现——若存在更早的未带标签出现（assistant
消息引用/未标段/系统提示），所有 occurrence 编号右移一位 → span 定位到错误
位置 → 手术删错 token → 压缩链与重发 prompt 全程分叉（0 命中）。
"""
import sys

sys.path.insert(0, '.')
from replay_trajectory import load_records
import bench_lazy_delete as B

rec = load_records('error_dataset/92.jsonl')[-1]
rec["_system"] = B.system_text(rec)

# prep 形态的消息 + 标签（与 bench 一致）
msgs, labels = B.build_msgs(rec)
full_text = "\n".join(m["content"] for m in msgs)

# 重复内容的判定：与 bench 的 seen_txt 一致
from collections import Counter
cc = Counter(lb["content"] for lb in labels)
dups = {c: n for c, n in cc.items() if n > 1}
print(f"段数 {len(labels)}，重复内容组 {len(dups)}")
for c, n in dups.items():
    print(f"\n=== x{n}: {c[:60]!r}...")
    # 该内容在完整渲染文本中的全部出现位置
    pos, occurrences = 0, []
    while True:
        p = full_text.find(c, pos)
        if p < 0:
            break
        occurrences.append(p)
        pos = p + 1
    print(f"  渲染文本中出现 {len(occurrences)} 次: {occurrences[:8]}")
    # 每个带标签段声明的 occurrence 与实际应得位置
    seen = 0
    for lb in labels:
        if lb["content"] != c:
            continue
        seen += 1
        declared = lb.get("occurrence", 1)
        # 声明 occurrence=declared → 插件定位到第 declared 次出现
        if declared <= len(occurrences):
            got = occurrences[declared - 1]
            print(f"  标签 occurrence={declared} → 定位到渲染位置 {got}")
        else:
            print(f"  标签 occurrence={declared} 超出渲染出现数 "
                  f"{len(occurrences)} ← 定位失败!")
    # 更直接：渲染出现数 vs 带标签段数
    if len(occurrences) != sum(1 for lb in labels
                               if lb["content"] == c):
        print(f"  *** 渲染出现数({len(occurrences)}) != 带标签段数"
              f"({sum(1 for lb in labels if lb['content'] == c)})"
              f" → 存在未带标签的出现，occurrence 编号错位! ***")
