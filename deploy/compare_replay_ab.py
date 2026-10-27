# -*- coding: utf-8 -*-
"""A/B 两臂对照报告：精度影响（同轮比对）+ 删除经济学。

A 臂（无删除）与 B 臂（age:N 删除）同轮对照：
  - 精度：同轮 compare 的名称/参数匹配率 A vs B——B 不显著劣化即
    "删除不改变生成精度"的直接证据；
  - 前缀对齐口径：rec 调用名列表是 gen 的前缀（或相等）记 prefix 命中
    （模型照生产开局、后续多走的形态不算失配）；
  - 经济学：prompt 压缩（A.pt - B.pt）、删除 token、摊销重算、TTFT 变化。
"""
import json
import sys

pa = sys.argv[1] if len(sys.argv) > 1 else "/workspace/replay_openai_none.json"
pb = sys.argv[2] if len(sys.argv) > 2 else "/workspace/replay_openai_age3.json"
ra, rb = json.load(open(pa, encoding="utf-8")), json.load(open(pb, encoding="utf-8"))
A = {rep["file"]: rep for rep in ra["reports"]}
B = {rep["file"]: rep for rep in rb["reports"]}


def names_of(row):
    c = row.get("compare") or {}
    if c.get("kind") == "tool_call":
        return c.get("names") or [[], []]
    return None


def prefix_hit(row):
    """rec 是 gen 的前缀（或相等）→ True（tool 轮）。"""
    c = row.get("compare") or {}
    if c.get("kind") != "tool_call":
        return None
    ga, rc = (c.get("names") or [[], []])
    if not rc:
        return False
    return ga[:len(rc)] == rc


def rate(rows, key):
    vals = [r for r in rows if (r.get("compare") or {}).get("kind") == "tool_call"]
    if not vals:
        return "n/a"
    n = sum(1 for r in vals if key(r))
    return f"{n}/{len(vals)} ({100 * n / len(vals):.1f}%)"


tot_a, tot_b = [], []
eco = {"del_tok": 0, "a_pt": 0, "b_pt": 0, "a_ttft": 0.0, "b_ttft": 0.0,
       "n": 0}
print(f"{'file':<16} {'turns':>5} | A names | A prefix | B names | B prefix"
      f" | del_tok | pt压缩 | ttft A→B")
for f in sorted(set(A) & set(B)):
    rows_a = [r for r in A[f]["rows"] if r.get("status") == 200]
    rows_b = [r for r in B[f]["rows"] if r.get("status") == 200]
    by_t_a = {r["turn"]: r for r in rows_a}
    by_t_b = {r["turn"]: r for r in rows_b}
    common = sorted(t for t in set(by_t_a) & set(by_t_b) if t >= 1)
    ca = [by_t_a[t] for t in common]
    cb = [by_t_b[t] for t in common]
    tot_a += ca
    tot_b += cb
    d = sum(r["deleted_tokens"] for r in cb)
    pt_cut = sum(by_t_a[t]["prompt_tokens"] - by_t_b[t]["prompt_tokens"]
                 for t in common)
    ta = sum(r["ttft_s"] or 0 for r in ca) / max(1, len(ca))
    tb = sum(r["ttft_s"] or 0 for r in cb) / max(1, len(cb))
    eco.update({"del_tok": eco["del_tok"] + d,
                "a_pt": eco["a_pt"] + sum(r["prompt_tokens"] for r in ca),
                "b_pt": eco["b_pt"] + sum(r["prompt_tokens"] for r in cb),
                "a_ttft": eco["a_ttft"] + ta * len(ca),
                "b_ttft": eco["b_ttft"] + tb * len(cb),
                "n": eco["n"] + len(ca)})
    print(f"{f:<16} {len(common):>5} | {rate(ca, lambda r: (r['compare']['names_match'])):>7}"
          f" | {rate(ca, prefix_hit):>8} | {rate(cb, lambda r: (r['compare']['names_match'])):>7}"
          f" | {rate(cb, prefix_hit):>8}"
          f" | {d:>7} | {pt_cut:>6} | {ta:.2f}s→{tb:.2f}s")

print("\n== 汇总（成熟轮，turn>=1） ==")
print("A 名称匹配:", rate(tot_a, lambda r: r["compare"]["names_match"]))
print("A 前缀对齐:", rate(tot_a, prefix_hit))
print("B 名称匹配:", rate(tot_b, lambda r: r["compare"]["names_match"]))
print("B 前缀对齐:", rate(tot_b, prefix_hit))
sa = [r for r in tot_a if (r.get("compare") or {}).get("kind") == "text"]
sb = [r for r in tot_b if (r.get("compare") or {}).get("kind") == "text"]
if sa:
    print("A 文本相似度均值: %.3f" % (
        sum(r["compare"]["similarity"] for r in sa) / len(sa)))
if sb:
    print("B 文本相似度均值: %.3f" % (
        sum(r["compare"]["similarity"] for r in sb) / len(sb)))
print(f"\n删除经济学: 累计删除 {eco['del_tok']} token | "
      f"prompt 求和 A {eco['a_pt']} → B {eco['b_pt']}"
      f"（-{eco['a_pt'] - eco['b_pt']}）")
print(f"TTFT 均值 A {eco['a_ttft'] / max(1, eco['n']):.3f}s → "
      f"B {eco['b_ttft'] / max(1, eco['n']):.3f}s")

print("\n== B 臂删除/摊销明细（前 12 条删除轮） ==")
shown = 0
for f in sorted(B):
    for r in B[f]["rows"]:
        if r.get("status") == 200 and r.get("deleted_tokens"):
            print(f"   {f} turn {r['turn']}: del={r['deleted_tokens']}"
                  f" refs={len(r.get('deleted_refs') or [])}"
                  f" next pt={r['prompt_tokens']}"
                  f" re={r['recomputed_tokens']}"
                  f" ttft={r['ttft_s']}s")
            shown += 1
            if shown >= 12:
                break
    if shown >= 12:
        break
