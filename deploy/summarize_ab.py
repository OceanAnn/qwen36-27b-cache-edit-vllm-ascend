# -*- coding: utf-8 -*-
"""A/B 臂回放汇总对比（multi-instance-cache-edit 版）。"""
import json
import sys


def load(f):
    return json.load(open(f))["reports"]


def agg(reports, key):
    return sum(r["perf"][key] or 0 for r in reports)


def main(fa, fb):
    A, B = load(fa), load(fb)
    print(f"{'file':>16} | {'A hit%':>7} {'A ttft':>7} | {'B hit%':>7} "
          f"{'B ttft':>7} {'B del':>7}")
    for a, b in zip(A, B):
        pa, pb = a["perf"], b["perf"]
        print(f"{a['file']:>16} | {pa['hit_pct']:>7} {pa['ttft_avg_s']:>7} "
              f"| {pb['hit_pct']:>7} {pb['ttft_avg_s']:>7} "
              f"{pb['deleted_tokens_total']:>7}")
    ptA, ptB = agg(A, "prompt_tokens_total"), agg(B, "prompt_tokens_total")
    ctA, ctB = agg(A, "cached_tokens_total"), agg(B, "cached_tokens_total")
    print("\n== OVERALL ==")
    print(f"A: turns={sum(r['turns'] for r in A)} "
          f"prompt_tokens={ptA} cached={ctA} "
          f"hit={100 * ctA / ptA:.1f}% "
          f"ttft_avg={agg(A, 'ttft_avg_s') / len(A):.3f}s "
          f"ttft_max={max(r['perf']['ttft_max_s'] for r in A):.1f}s")
    print(f"B: turns={sum(r['turns'] for r in B)} "
          f"prompt_tokens={ptB} cached={ctB} "
          f"hit={100 * ctB / ptB:.1f}% "
          f"ttft_avg={agg(B, 'ttft_avg_s') / len(B):.3f}s "
          f"ttft_max={max(r['perf']['ttft_max_s'] for r in B):.1f}s")
    print(f"B deleted_total={agg(B, 'deleted_tokens_total')} "
          f"fresh_delete_turns={agg(B, 'fresh_delete_turns')}")
    d = ptA - ptB
    print(f"prompt processing delta: {ptA} -> {ptB} ({d:+}, "
          f"{100 * d / ptA:+.1f}%)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
