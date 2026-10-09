#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""前缀嵌套内容检测（删除 404 / 手术错靶的数据级根因排查）。

问题形态：段 S（后出现）的**完整标签文本**（序列化全文 + 尾 \\n）逐字
出现在更早段 L 的内容里 → S 的 occurrence=1 锚定到 L 段内
（而非 S 自己的位置）→
  - L 也在删除表：L 先删（会话序）→ 手术 span 覆盖 S 的标签 → 标签被
    重写丢弃 → S 删除报 not tracked 404 → S 内容留在链上而客户端重发
    已删 → 链与重发分叉（混合模型下 B 臂命中崩 0）
  - L 不删、只删 S：S 的手术删掉 L 的一部分（错靶）→ 同样分叉
共同开头（未达 S 全长即分岔）是正常形态，不算嵌套；内容完全相同的
重复段由 occurrence 消歧正常处理（见 tools_dup_check.py）。

注意：本分支 bench 的 occurrence 已改为**按渲染全文实际出现序**计算
（嵌套出现计入），嵌套数据不再触发 404/错靶——本检测用于：① 客户端
自行打标前的数据筛查（须同语义）；② 旧协议/旧客户端的 404 归因。

检测模型与插件一致：label content = _serialize_tool_result(b) + "\\n"，
S 错锚 ⟺ L_txt.find(S_txt) >= 0（S 的完整标签文本含尾 \\n 出现在 L 内）。

用法：
    python3 -X utf8 tools_prefix_check.py error_dataset/
    python3 -X utf8 tools_prefix_check.py dataset/575c.jsonl --keep-recent 5

输出：逐文件 DANGER（嵌套+后果预测）/ NEAR（长共同前缀，脆弱提示）/
CLEAN；发现危险对时进程退出码 1。
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay_trajectory import load_records, _serialize_tool_result


def segments(rec):
    """[(msg_idx, seg_idx, tid, label_txt)] 按会话序；label_txt 含尾 \\n。"""
    out = []
    for mi, m in enumerate(rec["request"]["messages"]):
        c = m.get("content")
        if not isinstance(c, list):
            continue
        for si, b in enumerate(c or []):
            if (b.get("type") == "tool_result"
                    and b.get("tool_use_id")):
                out.append((mi, si, b["tool_use_id"],
                            _serialize_tool_result(b) + "\n"))
    return out


def check_file(path, keep_recent):
    rec = load_records(path)[-1]     # 与 bench 同口径：终态记录
    segs = segments(rec)
    tids = [t for _, _, t, _ in segs]
    keep = set(tids[-keep_recent:]) if len(tids) > keep_recent else set(tids)
    del_set = set(tids) - keep

    dangers, nears = [], []
    for i in range(len(segs)):
        for j in range(len(segs)):
            if i >= j:
                continue
            # i 更早、j 更晚：j 的标签若出现在 i 的文本内 → j 锚定错位
            _, _, ti, xi = segs[i]
            _, _, tj, xj = segs[j]
            if ti == tj or xi == xj:
                continue
            if xi.find(xj) >= 0:
                dangers.append((i, j))
            elif xj.find(xi) >= 0:
                pass                    # j 含 i 全文但 j 更晚：i 锚定自身，无害
            else:
                n = 0
                while (n < min(len(xi), len(xj))
                       and xi[n] == xj[n]):
                    n += 1
                if n >= 0.8 * min(len(xi), len(xj)) and n > 40:
                    nears.append((i, j, n))

    name = os.path.basename(path)
    if not dangers and not nears:
        print(f"{name}: CLEAN（{len(segs)} 段，无前缀嵌套）")
        return 0

    for i, j in dangers:
        mi, si, ti, xi = segs[i]
        mj, sj, tj, xj = segs[j]
        print(f"{name}: DANGER 前缀嵌套 —— {tj}（msg[{mj}] seg{sj}，"
              f"{len(xj)} 字符）的完整文本出现在更早的 {ti}"
              f"（msg[{mi}] seg{si}，{len(xi)} 字符）内容内")
        pos = xi.find(xj)
        print(f"    嵌套位置: {ti} 文本第 {pos} 字符起；"
              f"{ti} 该处后续: {xi[pos + len(xj):pos + len(xj) + 50]!r}")
        di, dj = ti in del_set, tj in del_set
        if di and dj:
            print(f"    后果(keep_recent={keep_recent}): 两者均删 → {ti} 先删"
                  f"丢弃 {tj} 标签 → {tj} 删除 not tracked 404 →"
                  f"链与重发分叉（B 臂命中崩 0）")
        elif dj:
            print(f"    后果(keep_recent={keep_recent}): 仅 {tj} 删 → 手术错靶"
                  f"（删掉 {ti} 的一部分）→ 链与重发分叉")
        elif di:
            print(f"    后果(keep_recent={keep_recent}): 仅 {ti} 删 → 本次运行"
                  f"无症状，但 {tj} 标签已错锚（后续轮次删除会 404/错靶）")
        else:
            print(f"    后果(keep_recent={keep_recent}): 两者均保留 → 本次运行"
                  f"无症状（错锚标签仍在册，属隐患）")
        print(f"    修复: 恢复 {ti} 的原始内容使其在 {tj} 全长内分岔；"
              f"或剔除该轨迹（其余文件可正常测试）")
    for i, j, n in nears:
        _, _, ti, xi = segs[i]
        _, _, tj, xj = segs[j]
        print(f"{name}: NEAR 长共同前缀 —— {ti} 与 {tj} 共同开头 {n} 字符"
              f"（较短段的 {100 * n // min(len(xi), len(xj))}%），"
              f"未构成嵌套；数据若再改动可能触发")
    return 1 if dangers else 0


def main():
    ap = argparse.ArgumentParser(
        description="前缀嵌套 tool_result 检测（删除 404 / 错靶根因）")
    ap.add_argument("path", help="轨迹 jsonl/json 文件或目录")
    ap.add_argument("--keep-recent", type=int, default=5,
                    help="与 bench 一致的保留窗口（默认 5），用于后果预测")
    a = ap.parse_args()

    if os.path.isdir(a.path):
        files = sorted(set(
            glob.glob(os.path.join(a.path, "*.json"))
            + glob.glob(os.path.join(a.path, "*.jsonl"))))
    else:
        files = [a.path]
    if not files:
        raise SystemExit(f"no files under {a.path}")

    rc = 0
    for f in files:
        try:
            rc |= check_file(f, a.keep_recent)
        except Exception as e:
            print(f"{os.path.basename(f)}: 解析失败 {e!r}")
            rc |= 1
    print(f"\nchecked {len(files)} file(s) —— "
          + ("存在问题，见 DANGER 行" if rc else "全部通过"))
    sys.exit(rc)


if __name__ == "__main__":
    main()
