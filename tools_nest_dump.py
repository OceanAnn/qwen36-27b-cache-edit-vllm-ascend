#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""前缀嵌套全景定位 + occurrence 锚定验证 + 删除仿真（一站式诊断）。

输出四部分：
  [0] bench 版本探测 —— build_msgs 是 v2（渲染序 occurrence，含嵌套
      计数）还是旧计数法；并显示实际 import 的 bench 文件路径（排查
      跑错目录/旧代码）
  [1] 前缀嵌套关系 dump —— 文件里所有"短段完整标签文本嵌在更早段
      内容内"的关系，**直接输出宿主段与嵌套段原文**（嵌套区域标注）
  [2] occurrence 锚定验证 —— 用当前 bench 的 build_msgs 标签逐个检查
      "occ 次出现位置 == 段自身位置"；锚错的列出实际落点所在消息
  [3] 删除序列仿真 —— 按 bench 顺序 + serving.py 标签重写语义
      （重叠→丢弃→后续 not tracked），字符级预测 404
  [4] 其他隐患 —— 重复 tool_use_id（同 tid 多块：删除只删第一处，
      其余副本留在链上导致分叉）

用法：
    python3 -X utf8 tools_nest_dump.py error_dataset/e14f66f5-b7fd-401d-9613-fbd435d4575c.jsonl
    python3 -X utf8 tools_nest_dump.py <文件> --keep-recent 5 --full   # 不截断长段
"""
import argparse
import inspect
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay_trajectory import (load_records, _serialize_tool_result,
                               _serialize_assistant)
import bench_lazy_delete as B

SEP = "\x00"
CLIP = 2800


def clip(t, full_mode):
    if full_mode or len(t) <= CLIP:
        return t
    h = CLIP // 2
    return (t[:h] + "\n……（中略 %d 字符）……\n" % (len(t) - CLIP * 1)
            + t[-h:])


def seg_positions(rec):
    """镜像 build_msgs 的构造（含首尾 strip），返回 (out, seg_marks)。

    seg_marks: (out_idx, 段在消息 content 内偏移, 标签文本, tid)——
    与 build_msgs 输出的标签逐字节一致（调用方做一致性断言）。
    """
    out = [{"role": "system", "content": rec["_system"]}]
    seen_tid = set()
    marks = []
    for m in rec["request"]["messages"]:
        if m["role"] == "assistant":
            out.append({"role": "assistant",
                        "content": _serialize_assistant(m)})
            continue
        c = m.get("content")
        if isinstance(c, str):
            out.append({"role": m["role"], "content": c + "\n"})
            continue
        segs, dropped = [], False
        for b in c or []:
            t = b.get("type")
            if t == "tool_result":
                tid = b.get("tool_use_id")
                segs.append([_serialize_tool_result(b) + "\n", tid])
            elif t == "text":
                segs.append([b.get("text", "") + "\n", None])
        while segs and not segs[0][0].strip():
            segs.pop(0)
        if segs:
            segs[0][0] = segs[0][0].lstrip()
        while segs and not segs[-1][0].strip():
            segs.pop()
        if segs:
            segs[-1][0] = segs[-1][0].rstrip()
        if segs:
            off = 0
            for txt, tid in segs:
                if tid and tid not in seen_tid:
                    seen_tid.add(tid)
                    marks.append((len(out), off, txt, tid))
                off += len(txt)
            out.append({"role": m["role"],
                        "content": "".join(t for t, _ in segs)})
    return out, marks


def nth_find(text, pat, n):
    """第 n 次出现（1-based），与服务端 _find_occurrence 同为 pos+1 步进。"""
    p = -1
    for _ in range(n):
        p = text.find(pat, p + 1)
        if p < 0:
            return -1
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="轨迹 jsonl")
    ap.add_argument("--keep-recent", type=int, default=5)
    ap.add_argument("--full", action="store_true", help="段落原文不截断")
    a = ap.parse_args()

    # ---- [0] bench 版本 ----
    src = inspect.getsource(B.build_msgs)
    v2 = "seg_marks" in src
    print("=== [0] bench 版本 ===")
    print("bench 文件 : %s" % B.__file__)
    print("build_msgs : %s" % (
        "occurrence v2（渲染全文出现序，嵌套计入）" if v2
        else "!! 旧计数法（同内容标签计数）——嵌套数据必 404，"
             "请 git pull 到 b17bb19+"))

    rec = load_records(a.path)[-1]
    rec["_system"] = B.system_text(rec)

    # ---- 构造标签 + 位置（并断言与 build_msgs 一致）----
    out, marks = seg_positions(rec)
    msgs, labels = B.build_msgs(rec)
    lab_by_tid = {l["cache_reference"]: l for l in labels}
    for mi, off, txt, tid in marks:
        lb = lab_by_tid.get(tid)
        if lb is None or lb["content"] != txt:
            print("!! 内部一致性断言失败: %s（镜像与 build_msgs 不一致，"
                  "结果不可信）" % tid)
            return 1
    full = SEP.join(m.get("content") or "" for m in out)
    base, acc = [], 0
    for m in out:
        base.append(acc)
        acc += len(m.get("content") or "") + len(SEP)

    # ---- [1] 前缀嵌套关系 ----
    print("\n=== [1] 前缀嵌套关系（标签文本层）===")
    hosts = {}
    for i in range(len(marks)):
        for j in range(len(marks)):
            if i >= j:
                continue
            _, _, xi, ti = marks[i]
            _, _, xj, tj = marks[j]
            if ti == tj or xi == xj:
                continue
            p = xi.find(xj)
            if p >= 0:
                hosts.setdefault(i, []).append((j, p))
    if not hosts:
        print("（无前缀嵌套）")
    for i, js in hosts.items():
        mi, off, xi, ti = marks[i]
        # 同文本嵌套段区域重合：标注去重；段列表按文本分组显示
        regions = sorted(set((p, p + len(marks[j][2])) for j, p in js),
                         reverse=True)
        n_segs = len(js)
        print("\n--- 宿主段 %s（msg[%d] 内偏移 %d，%d 字符；"
              "嵌套 %d 个段 / %d 个重合区域）---"
              % (ti, mi, off, len(xi), n_segs, len(regions)))
        marked = xi
        for s, e in regions:
            marked = (marked[:s] + ">>>[嵌套区域开始]>>>\n" + marked[s:e]
                      + "\n<<<[嵌套区域结束]<<<" + marked[e:])
        print(clip(marked, a.full))
        groups = {}
        for j, p in js:
            groups.setdefault((marks[j][2], p), []).append(marks[j][3])
        for (xj, p), tids in sorted(groups.items(), key=lambda x: x[0][1]):
            mj, offj = next((marks[j][0], marks[j][1])
                            for j in range(len(marks))
                            if marks[j][3] == tids[0])
            print("\n    ↳ 嵌套段 %s（msg[%d] 偏移 %d，%d 字符，"
                  "嵌在宿主第 %d 字符处）%s:"
                  % (tids[0], mj, offj, len(xj), p,
                     "（同文本 ×%d：%s）" % (len(tids),
                                             ",".join(t[-5:] for t in tids))
                     if len(tids) > 1 else ""))
            print("      " + clip(xj, a.full).replace("\n", "\n      "))

    # ---- [2] occurrence 锚定验证 ----
    print("\n=== [2] occurrence 锚定验证（occ 次出现 == 自身位置？）===")
    bad = 0
    for mi, off, txt, tid in marks:
        lb = lab_by_tid[tid]
        occ = lb.get("occurrence", 1)
        own = base[mi] + off
        anchor = nth_find(full, txt, occ)
        if anchor != own:
            bad += 1
            # 实际落点在哪个消息
            am = next((k for k in range(len(base) - 1, -1, -1)
                       if anchor >= base[k]), 0)
            print("  !! 锚错 %s occ=%d 自身=%d 实际锚定=%d（落在 msg[%d]）"
                  % (tid, occ, own, anchor, am - 1))
    if bad:
        print("  共 %d 个标签锚错 → 删除必然 404/错靶" % bad)
    else:
        print("  全部 %d 个标签锚定正确" % len(marks))

    # ---- [3] 删除序列仿真 ----
    print("\n=== [3] 删除序列仿真（keep_recent=%d，B 臂，字符级）==="
          % a.keep_recent)
    all_tids = [t for t, _ in B.tool_refs(rec)]
    keep = set(all_tids[-a.keep_recent:]) if len(all_tids) > a.keep_recent \
        else set(all_tids)
    del_tids = [t for t in all_tids if t not in keep]
    spans = {}
    for mi, off, txt, tid in marks:
        lb = lab_by_tid[tid]
        occ = lb.get("occurrence", 1)
        spans[tid] = (nth_find(full, txt, occ), nth_find(full, txt, occ)
                      + len(txt))
    dropped_by, errors = {}, []
    for t in del_tids:
        if t not in spans:
            errors.append((t, "not tracked（标签已被先前手术丢弃）"))
            continue
        A, E = spans.pop(t)
        for t2 in list(spans):
            a2, b2 = spans[t2]
            if a2 >= E:
                spans[t2] = (a2 - (E - A), b2 - (E - A))
            elif b2 > A:
                spans.pop(t2)
                dropped_by[t2] = t
    for t, why in errors:
        print("  !! %s: %s" % (t, why))
    for t2, t in dropped_by.items():
        if t2 in [e[0] for e in errors]:
            print("     （%s 的标签在删除 %s 时被丢弃）" % (t2, t))
    if not errors:
        print("  %d 次删除仿真全部成功，无标签丢弃、无 404" % len(del_tids))

    # ---- [4] 其他隐患 ----
    print("\n=== [4] 其他隐患 ===")
    raw = []
    for mi, m in enumerate(rec["request"]["messages"]):
        c = m.get("content")
        if not isinstance(c, list):
            continue
        for si, b in enumerate(c or []):
            if b.get("type") == "tool_result" and b.get("tool_use_id"):
                raw.append((b["tool_use_id"], mi, si))
    cnt = Counter(t for t, _, _ in raw)
    dups = {t: c for t, c in cnt.items() if c > 1}
    if dups:
        for t, c in dups.items():
            pos = [(mi, si) for tt, mi, si in raw if tt == t]
            print("  !! 重复 tool_use_id %s ×%d（位置 %s）——删除只删"
                  "第一处，其余副本留在链上 → 重发分叉"
                  % (t, c, pos))
    else:
        print("  （无重复 tool_use_id）")
    print("\n结论: %s" % (
        "数据+锚定均正常——若实机仍 404，大概率运行的是旧 bench"
        "（见 [0] 版本探测）"
        if not bad and not errors and not dups else "见上方 !! 标记项"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
