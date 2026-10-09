#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""token 级对齐诊断：压缩链 vs 重发 prompt 的首个分叉点。

复刻插件 span 定位（_find_occurrence + rstrip 回退 + offset_mapping
token 边界）与手术压缩语义（B=删 span；BS=span 替换为回执 marker token），
对比 bench 重发（build_msgs drop/tombstones → chat template → encode），
报告首个分叉 token 位置、所在块、上下文文本与附近 span。

用法（远程容器内）：
    python3 -X utf8 tools_diag_align.py --traj 92 --arm B
    python3 -X utf8 tools_diag_align.py --traj f694 --arm BS
"""
import argparse
import bisect
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay_trajectory import load_records
import bench_lazy_delete as B

BLOCK = 1536


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True, help="如 92 / f694")
    ap.add_argument("--arm", default="B", choices=["B", "BS"])
    ap.add_argument("--model", default="/models/Qwen3.6-27B")
    ap.add_argument("--keep-recent", type=int, default=5)
    ap.add_argument("--requests", default="results_errds/requests.jsonl")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)

    ds = f"error_dataset/{a.traj}.jsonl"
    rec = load_records(ds)[-1]
    rec["_system"] = B.system_text(rec)

    def render(msgs):
        text = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        return text, tok.encode(text, add_special_tokens=False)

    # ---- prep（与 bench/插件一致）----
    msgs, labels = B.build_msgs(rec)
    prep_text, prep_ids = render(msgs)
    enc = tok(prep_text, add_special_tokens=False,
              return_offsets_mapping=True)
    starts = [o[0] for o in enc["offset_mapping"]]
    if len(starts) != len(prep_ids):
        print(f"!! offset_mapping 长度 {len(starts)} != encode 长度 "
              f"{len(prep_ids)} —— tidx 映射不可靠!")

    def tidx(p):
        return bisect.bisect_left(starts, p)

    def find_occurrence(text, content, n):
        pos = -1
        for _ in range(n):
            pos = text.find(content, pos + 1)
            if pos < 0:
                return -1
        return pos

    # ---- span 定位（复刻 serving.py）----
    spans = {}
    contents = {}        # ref -> 定位用的 content（含 rstrip 后）
    rstrip_hits = []
    mid_token = []      # 边界落在 token 中间的 span（BPE 跨界合并）
    for lb in labels:
        ref, content = lb["cache_reference"], lb["content"]
        occ = int(lb.get("occurrence") or 1)
        pos = find_occurrence(prep_text, content, occ)
        if pos < 0:
            stripped = content.rstrip()
            if stripped and stripped != content:
                p2 = find_occurrence(prep_text, stripped, occ)
                if p2 >= 0:
                    pos = p2
                    content = stripped
                    rstrip_hits.append(ref)
        if pos < 0:
            print(f"!! 标签 {ref} 定位失败（prep 会 400，但实际没有）")
            continue
        end = pos + len(content)
        contents[ref] = content
        A, Bb = tidx(pos), tidx(end)
        # token 边界对齐校验：pos 与 end 都必须是某 token 的起点
        ok_start = (A < len(starts) and starts[A] == pos)
        ok_end = (Bb < len(starts) and starts[Bb] == end)
        if not (ok_start and ok_end):
            mid_token.append(
                (ref, "start" if not ok_start else "",
                 "end" if not ok_end else "", pos, end))
        spans[ref] = (A, Bb)
    if mid_token:
        print(f"\n!! {len(mid_token)} 个 span 边界落在 token 中间"
              f"（手术与重发必然分叉）:")
        for ref, ws, we, pos, end in mid_token[:8]:
            frag = prep_text[max(0, pos - 20):end + 20].replace("\n", "\\n")
            print(f"   {ref} {ws}{we} char[{pos},{end}) "
                  f"上下文: …{frag[:70]}…")
    if rstrip_hits:
        print(f"rstrip 回退触发（span 不含尾 \\n）: {len(rstrip_hits)} 段: "
              f"{rstrip_hits[:5]}")

    tids = [t for t, _ in B.tool_refs(rec)]
    del_tids = tids[:-a.keep_recent] if len(tids) > a.keep_recent else []
    del_spans = sorted((spans[t][0], spans[t][1], t) for t in del_tids
                       if t in spans)
    print(f"traj={a.traj} arm={a.arm}: 段 {len(tids)} 删 {len(del_tids)} "
          f"| prep_ids={len(prep_ids)}")
    print(f"最早 span 起点 token={del_spans[0][0]} "
          f"(块 {del_spans[0][0] // BLOCK})")
    overlaps = [(s1, s2) for (s1, e1, t1), (s2, e2, t2)
                in zip(del_spans, del_spans[1:]) if s2 < e1]
    if overlaps:
        print(f"!! 删除 span 相互重叠: {overlaps[:3]}")

    # ---- compact（前向游走构造 + compact→prep 索引映射）----
    mids = {}
    if a.arm == "BS":
        markers = {}
        for ln in open(a.requests, encoding="utf-8"):
            rr = json.loads(ln)
            if (rr.get("kind") == "delete" and rr.get("arm") == "BS"
                    and rr.get("traj") == f"{a.traj}.jsonl"):
                tt = (rr.get("deleted") or [{}])[0].get("tombstone_text")
                if tt:
                    markers[rr.get("ref")] = tt
        missing = [t for _, _, t in del_spans if t not in markers]
        if missing:
            print(f"!! 回执缺 marker: {missing}")
        for t in markers:
            mids[t] = tok.encode(markers[t], add_special_tokens=False)

    compact, c2p, cspans = [], [], []   # c2p: compact idx -> prep idx
    j = 0
    for A, E, t in del_spans:
        while j < A:
            compact.append(prep_ids[j])
            c2p.append(j)
            j += 1
        if a.arm == "B":
            cspans.append((len(compact), len(compact), t))
            pass                        # 删除 [A,E)
        else:
            cspans.append((len(compact), len(compact) + len(mids[t]), t))
            for tk in mids[t]:          # 替换为 marker
                compact.append(tk)
                c2p.append(None)
        j = E
    while j < len(prep_ids):
        compact.append(prep_ids[j])
        c2p.append(j)
        j += 1

    # ---- resend ----
    if a.arm == "B":
        rmsgs, _ = B.build_msgs(rec, drop_ids=set(del_tids))
    else:
        rmsgs, _ = B.build_msgs(rec, drop_ids=set(del_tids),
                                tombstones=markers)
    resend_text, resend_ids = render(rmsgs)

    print(f"compact={len(compact)} resend={len(resend_ids)} "
          f"delta={len(compact) - len(resend_ids)}")

    # ---- 首个分叉 ----
    n = min(len(compact), len(resend_ids))
    div = next((i for i in range(n) if compact[i] != resend_ids[i]), None)
    if div is None and len(compact) != len(resend_ids):
        div = n
    if div is None:
        print("✓ 完全一致（对齐无问题——异常另有原因）")
        return
    print(f"\n>>> 首个分叉 @ token {div} (块 {div // BLOCK})")
    # 分叉点对应的 prep 位置（marker 区为 None → 取 span 起点）
    pj = c2p[div] if div < len(c2p) else None
    if pj is None:
        pj = next((c2p[i] for i in range(div, -1, -1)
                   if c2p[i] is not None), 0)
    # ---- 交界尸检：分叉点两侧 prep token + 附近 span 边界 ----
    pu = next((c2p[i] for i in range(div, -1, -1) if c2p[i] is not None), 0)
    print(f"\n--- 交界尸检: compact[{div}] -> prep[{pj}] ---")
    for i in range(max(0, pu - 3), min(len(prep_ids), pj + 8)):
        tag = ""
        for A, E, t in del_spans:
            if A <= i < E:
                tag = f"  <- {t} span[{A},{E})"
        print(f"  p[{i}] {tok.decode([prep_ids[i]])!r}{tag}")
    for A, E, t in del_spans:
        if A <= pj + 80 and E >= pu - 80:
            ct = contents.get(t, "")
            print(f"  span {t} [{A},{E}) len={E - A} "
                  f"头: {ct[:60]!r}")
            print(f"          尾: {ct[-60:]!r}")
            if abs(E - pj) <= 100:      # 交界 span：dump 起点边界 token
                print(f"    -- span 起点边界 p[{max(0, A - 10)},"
                      f"{A + 5}) --")
                for i in range(max(0, A - 10), min(len(prep_ids), A + 5)):
                    print(f"    p[{i}] {tok.decode([prep_ids[i]])!r}")
    pp = starts[pj]
    print(f"--- prep 原文上下文 (char {pp}) ---")
    print(repr(prep_text[max(0, pp - 160):pp + 160]))
    lo = max(0, div - 30)
    print("--- compact 上下文 ---")
    print(repr(tok.decode(compact[lo:div + 30])))
    print("--- resend 上下文 ---")
    print(repr(tok.decode(resend_ids[lo:div + 30])))
    print("--- compact 逐 token (div-6..div+6) ---")
    for i in range(max(0, div - 6), min(len(compact), div + 7)):
        mark = " <<<" if i == div else ""
        print(f"  c[{i}] {compact[i]!r} "
              f"{tok.decode([compact[i]])!r}{mark}")
    print("--- resend 逐 token (div-6..div+6) ---")
    for i in range(max(0, div - 6), min(len(resend_ids), div + 7)):
        mark = " <<<" if i == div else ""
        print(f"  r[{i}] {resend_ids[i]!r} "
              f"{tok.decode([resend_ids[i]])!r}{mark}")
    # 分叉点附近的压缩坐标 span
    print("--- 附近 span（压缩坐标） ---")
    for ca, ce, t in cspans:
        if ca - 300 <= div <= ce + 300:
            print(f"  {t}: compact[{ca},{ce}) 分叉-起点={div - ca} "
                  f"终点-分叉={ce - div}")
            if a.arm == "BS" and t in markers:
                print(f"    marker 文本尾 30 字: "
                      f"{markers[t][-30:]!r}")
                print(f"    span 后第 1 token: "
                      f"{tok.decode([compact[ce]])!r}" if ce < len(compact)
                      else "")


if __name__ == "__main__":
    main()
