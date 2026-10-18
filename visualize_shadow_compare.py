# -*- coding: utf-8 -*-
"""影子测试对比可视化：手动契约 vs 零契约（server-managed-context）。

生成自包含 HTML（内联 SVG，无外部依赖）：
  1. 汇总卡片：每臂重算（手动→零契约 Δ%）、命中率、删除量
  2. 质量对比表：工具名/名参一致率、文本相似度、形态分歧
  3. 逐文件重算表（A/B/BS/C 两模式并排）
  4. 每文件 ×2 图：逐轮命中率曲线（删除轮标记）+ 累计重算曲线
     （零契约=实线，手动=浅虚线——重叠即位对齐的视觉证明）
  5. 基准回归表（--bench-baseline/--bench-new 可选）
  6. 验证记录（--notes 多行文本）

用法：
  python -X utf8 visualize_shadow_compare.py \
      --manual results_shadow/shadow_report.json \
      --zero-contract results_shadow_zc/shadow_report.json \
      --bench-baseline results_t3_errds/report.json \
      --bench-new results_bench_zc_full/report.json \
      --out compare_report.html \
      --notes "冒烟 22/22 PASS；agent flow 29/29；并发 28/28；f694 抽检 33 项 0 泄漏"
"""
import argparse
import json
import os

ARMS = ("A", "B", "BS", "C")
COLORS = {"A": "#2e9e6b", "B": "#2e6be6", "BS": "#b0561d", "C": "#8a8f98"}
ARM_NAMES = {"A": "A 不删除", "B": "B 内联纯删", "BS": "BS 墓碑+摘要",
             "C": "C 朴素修剪"}


def load(p):
    return json.load(open(p, encoding="utf-8"))


def arm_recompute(arm):
    return sum((c["prompt"] or 0) - (c["cached"] or 0)
               for c in arm["rounds"] if "err" not in c)


def arm_hit(arm):
    pr = sum(c["prompt"] or 0 for c in arm["rounds"] if "err" not in c)
    ca = sum(c["cached"] or 0 for c in arm["rounds"] if "err" not in c)
    return ca / pr if pr else 0.0


def cmp_stats(arm):
    """与 agent_rhythm_shadow_test.arm_cmp_stats 同语义。"""
    st = {"n": 0, "tool_n": 0, "name_ok": 0, "args_ok": 0,
          "text_n": 0, "sim_sum": 0.0, "diverge": 0}
    for c in arm["rounds"]:
        if "err" in c:
            continue
        cr = c.get("cmp")
        if cr is None:
            continue
        st["n"] += 1
        k = cr.get("kind")
        if k == "tool_call":
            st["tool_n"] += 1
            if cr.get("names_match"):
                st["name_ok"] += 1
                if cr.get("args_match"):
                    st["args_ok"] += 1
            else:
                names = cr.get("names") or [[], []]
                if not names[1]:
                    st["diverge"] += 1
        elif k == "text":
            if cr.get("_gen_has_calls"):
                st["diverge"] += 1
                continue
            st["text_n"] += 1
            st["sim_sum"] += cr.get("similarity") or 0.0
    return st


def cum_recompute(arm):
    out, acc = [], 0
    for c in arm["rounds"]:
        if "err" in c:
            continue
        acc += (c["prompt"] or 0) - (c["cached"] or 0)
        out.append(acc)
    return out


def hit_series(arm):
    return [c["cached"] / c["prompt"] if c.get("prompt") else 0.0
            for c in arm["rounds"] if "err" not in c]


def del_turns(arm):
    return {t["turn"] for t in arm["turns"]
            if "err" not in t and t.get("deleted")}


def esc(s):
    return (s or "").replace("&", "&amp;").replace("<", "&lt;") \
        .replace(">", "&gt;")


def linechart(series, dels=None, ylab="", ylim=None, h=170, w=760,
              dashed=()):
    """series = [(label, color, [(x, y), ...])]；dels = 删除轮 x 集合。"""
    if not series or not any(s[2] for s in series):
        return "<div class=nodata>（无数据）</div>"
    xs = [x for _, _, pts in series for x, _ in pts]
    ys = [y for _, _, pts in series for _, y in pts]
    x0, x1 = (min(xs), max(xs)) if xs else (0, 1)
    lo, hi = (ylim if ylim else (min(ys), max(ys)))
    if hi <= lo:
        hi = lo + 1
    pad_l, pad_r, pad_t, pad_b = 56, 12, 10, 22
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    def X(x):
        return pad_l + (x - x0) / max(1e-9, x1 - x0) * pw

    def Y(y):
        return pad_t + (1 - (y - lo) / (hi - lo)) * ph

    parts = [f'<svg viewBox="0 0 {w} {h}" class="chart" ' 
             f'xmlns="http://www.w3.org/2000/svg">']
    for gy in range(5):
        v = lo + (hi - lo) * gy / 4
        y = Y(v)
        parts.append(f'<line x1={pad_l} y1={y:.1f} x2={w - pad_r} y2={y:.1f} '
                     f'stroke="#e3e6ea" stroke-width="1"/>')
        parts.append(f'<text x={pad_l - 6} y={y + 4:.1f} text-anchor="end" '
                     f'class="tick">{v:.2f}</text>')
    if dels:
        for dx in sorted(dels):
            if x0 <= dx <= x1:
                parts.append(f'<line x1={X(dx):.1f} y1={pad_t} '
                             f'x2={X(dx):.1f} y2={h - pad_b} stroke="#f0b8b8" '
                             f'stroke-width="1.2"/>')
    for label, color, pts in series:
        if not pts:
            continue
        d = "M " + " L ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in pts)
        dash = ' stroke-dasharray="5 4" opacity="0.45"' if label in dashed \
            else ""
        parts.append(f'<path d="{d}" fill="none" stroke="{color}" '
                     f'stroke-width="1.8"{dash}/>')
    parts.append(f'<text x={w - pad_r} y={h - 6} text-anchor="end" '
                 f'class="tick">轮 →</text>')
    parts.append(f'<text x={pad_l - 48} y={pad_t + 4} class="tick">{esc(ylab)}</text>')
    parts.append("</svg>")
    legend = "".join(
        f'<span class="lg"><i style="background:{c}' \
        f'{";opacity:.45" if l in dashed else ""}"></i>'
        f'{esc(l)}</span>' for l, c, _ in series)
    return "".join(parts) + f'<div class="legend">{legend}</div>'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manual", required=True, help="手动契约 shadow_report.json")
    ap.add_argument("--zero-contract", required=True,
                    help="零契约 shadow_report.json")
    ap.add_argument("--bench-baseline", help="基线基准 report.json（可选）")
    ap.add_argument("--bench-new", help="本次基准 report.json（可选）")
    ap.add_argument("--notes", default="", help="验证记录（多行文本）")
    ap.add_argument("--out", default="compare_report.html")
    args = ap.parse_args()

    man, zc = load(args.manual), load(args.zero_contract)
    man_f = {r["file"]: r for r in man["results"] if r.get("status") == "ok"}
    zc_f = {r["file"]: r for r in zc["results"] if r.get("status") == "ok"}

    H = []
    H.append(f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>影子对比：手动契约 vs 零契约</title><style>
 body{{font-family:"Microsoft YaHei",system-ui,sans-serif;margin:0;background:#f5f6f8;color:#222}}
 .wrap{{max-width:1080px;margin:0 auto;padding:24px 20px 60px}}
 h1{{font-size:22px;margin:0 0 4px}} h2{{font-size:17px;margin:34px 0 10px;
   border-left:4px solid #2e6be6;padding-left:10px}}
 .meta{{color:#667;font-size:13px;margin-bottom:4px}}
 .cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:14px 0}}
 .card{{background:#fff;border:1px solid #e3e6ea;border-radius:10px;padding:12px 14px}}
 .card .t{{font-size:12px;color:#667}} .card .v{{font-size:20px;font-weight:600;margin-top:2px}}
 .card .d{{font-size:12px;color:#2e9e6b;margin-top:2px}}
 table{{border-collapse:collapse;background:#fff;width:100%;font-size:13px}}
 th,td{{border:1px solid #e3e6ea;padding:6px 10px;text-align:right}}
 th:first-child,td:first-child{{text-align:left}}
 th{{background:#eef1f5}} tr.ok td{{background:#f2faf6}}
 .file{{background:#fff;border:1px solid #e3e6ea;border-radius:10px;padding:12px 16px;margin:12px 0}}
 .file h3{{margin:2px 0 8px;font-size:15px}}
 .chart{{width:100%;height:auto;background:#fff}}
 .tick{{font-size:10px;fill:#889}} .legend{{font-size:12px;color:#556;margin:2px 0 8px}}
 .lg{{margin-right:14px}} .lg i{{display:inline-block;width:14px;height:3px;
   margin-right:4px;vertical-align:middle}}
 .nodata{{color:#99a;font-size:13px}}
 .notes{{background:#fff;border:1px solid #d8e6d8;border-radius:10px;padding:12px 16px;
   font-size:13px;white-space:pre-wrap;line-height:1.7}}
 .tag{{display:inline-block;background:#2e9e6b;color:#fff;border-radius:4px;
   font-size:11px;padding:1px 7px;margin-left:8px;vertical-align:2px}}
</style></head><body><div class="wrap">
<h1>影子测试对比：手动契约 vs 零契约（server-managed-context）<span class="tag">error_dataset 全量</span></h1>
<div class="meta">手动契约：{esc(man.get('mode'))} · {man['total_s']}s · {man['ts']}</div>
<div class="meta">零契约：{esc(zc.get('mode'))} · {zc['total_s']}s · {zc['ts']}</div>
<div class="meta">keep_recent={man.get('keep_recent')} gen_tokens={man.get('gen_tokens')}</div>""")

    # ---- 1. 汇总卡片 ----
    tot = {}
    for arm in ARMS:
        mr = sum(arm_recompute(r[f"arm_{arm}"]) for r in man_f.values())
        zr = sum(arm_recompute(r[f"arm_{arm}"]) for r in zc_f.values())
        mh = (sum(arm_hit(r[f"arm_{arm}"]) for r in man_f.values())
              / max(1, len(man_f)))
        zh = (sum(arm_hit(r[f"arm_{arm}"]) for r in zc_f.values())
              / max(1, len(zc_f)))
        del_t = sum(r[f"arm_{arm}"]["turns"][0].get("deleted", 0)
                    for r in zc_f.values()
                    for _ in [0]) if False else sum(
            t.get("deleted", 0) for r in zc_f.values()
            for t in r[f"arm_{arm}"]["turns"] if "err" not in t)
        segs = sum(r[f"arm_{arm}"]["dropped"] for r in zc_f.values())
        tot[arm] = (mr, zr, mh, zh, del_t, segs)
    H.append("<h2>1. 全程重算与命中（5 文件汇总）</h2><div class='cards'>")
    for arm in ARMS:
        mr, zr, mh, zh, del_t, segs = tot[arm]
        dr = (zr - mr) / mr * 100 if mr else 0
        H.append(
            f"<div class='card'><div class='t'>{esc(ARM_NAMES[arm])}</div>"
            f"<div class='v'>{zr:,}</div>"
            f"<div class='d'>重算差 {dr:+.1f}%（手动 {mr:,}）</div>"
            f"<div class='t'>命中 {mh:.3f} → {zh:.3f}"
            + (f" · 删除 {del_t:,} tok / {segs} 段"
               if del_t else " · 无删除") + "</div></div>")
    H.append("</div>")

    # ---- 2. 质量对比 ----
    H.append("<h2>2. 生成质量（vs 原轨迹逐轮对比，两模式并排）</h2>"
             "<table><tr><th>臂</th><th>模式</th><th>对比轮</th>"
             "<th>工具轮</th><th>工具名一致率</th><th>名参一致率</th>"
             "<th>文本轮</th><th>文本相似度</th><th>形态分歧</th></tr>")
    for arm in ("A", "B", "BS"):
        for tag, rep in (("手动", man), ("零契约", zc)):
            st = {"n": 0, "tool_n": 0, "name_ok": 0, "args_ok": 0,
                  "text_n": 0, "sim_sum": 0.0, "diverge": 0}
            for r in rep["results"]:
                if r.get("status") != "ok":
                    continue
                s = cmp_stats(r[f"arm_{arm}"])
                for k in st:
                    st[k] += s[k]
            nm = st["name_ok"] / st["tool_n"] if st["tool_n"] else 0
            am = st["args_ok"] / st["tool_n"] if st["tool_n"] else 0
            sim = st["sim_sum"] / st["text_n"] if st["text_n"] else 0
            H.append(f"<tr><td>{arm}</td><td>{tag}</td><td>{st['n']}</td>"
                     f"<td>{st['tool_n']}</td><td>{nm:.3f}</td><td>{am:.3f}</td>"
                     f"<td>{st['text_n']}</td><td>{sim:.3f}</td>"
                     f"<td>{st['diverge']}</td></tr>")
    H.append("</table>")

    # ---- 3. 逐文件重算表 ----
    H.append("<h2>3. 逐文件重算（tok，手动 → 零契约）</h2>"
             "<table><tr><th>文件</th>" + "".join(
                 f"<th>{a} 重算</th><th>{a} 命中</th>" for a in ARMS) +
             "</tr>")
    for f in sorted(zc_f):
        if f not in man_f:
            continue
        row = [f"<td>{esc(f)}</td>"]
        cls = " class=ok"
        for a in ARMS:
            mr = arm_recompute(man_f[f][f"arm_{a}"])
            zr = arm_recompute(zc_f[f][f"arm_{a}"])
            zh = arm_hit(zc_f[f][f"arm_{a}"])
            same = "＝" if mr == zr else f"{(zr - mr) / mr * 100:+.1f}%"
            row.append(f"<td>{mr:,} → {zr:,} <small>{same}</small></td>"
                       f"<td>{zh:.3f}</td>")
        H.append(f"<tr{cls}>{''.join(row)}</tr>")
    H.append("</table>")

    # ---- 4. 每文件曲线 ----
    H.append("<h2>4. 逐轮曲线（实线=零契约，浅虚线=手动契约；红竖线=删除轮）</h2>")
    for f in sorted(zc_f):
        if f not in man_f:
            continue
        H.append(f"<div class='file'><h3>{esc(f)}"
                 f"（{zc_f[f]['turns']} 轮 · tool_result "
                 f"{zc_f[f]['tool_results_total']} · 保留 "
                 f"{zc_f[f]['keep_recent']}）</h3>")
        for title, fn, ylab, ylim in (
                ("逐轮命中率（删除 dip → 下一轮愈合）", hit_series, "命中", (0, 1)),
                ("累计重算", cum_recompute, "tok", None)):
            series = []
            for a in ("A", "B", "BS", "C"):
                za = zc_f[f][f"arm_{a}"]
                ma = man_f[f][f"arm_{a}"]
                pts = [(i + 1, v) for i, v in enumerate(fn(za))]
                mpts = [(i + 1, v) for i, v in enumerate(fn(ma))]
                series.append((f"{a}·零契约", COLORS[a], pts))
                series.append((f"{a}·手动", COLORS[a], mpts))
            dels = (del_turns(zc_f[f]["arm_B"]) |
                    del_turns(zc_f[f]["arm_BS"]))
            dashed = {f"{a}·手动" for a in ARMS}
            ys = [v for _, _, p in series for _, v in p]
            ylim2 = ylim or (0, max(ys) * 1.05 if ys else 1)
            H.append(f"<div class='meta'>{title}</div>")
            H.append(linechart(series, dels=dels, ylab=ylab, ylim=ylim2,
                               dashed=dashed))
        H.append("</div>")

    # ---- 5. 基准回归 ----
    if args.bench_baseline and args.bench_new:
        bb, bn = load(args.bench_baseline), load(args.bench_new)
        bb_f = {t["file"]: t for t in bb["trajectories"]}
        bn_f = {t["file"]: t for t in bn["trajectories"]}
        H.append("<h2>5. 基准回归（终态命中，基线 → 本次薄封装 build_msgs）</h2>"
                 "<table><tr><th>文件</th><th>A 基线</th><th>A 本次</th>"
                 "<th>B 基线</th><th>B 本次</th><th>BS 基线</th>"
                 "<th>BS 本次</th></tr>")

        def bh(t, arm):
            ask = ((t.get("arms") or {}).get(arm) or {}).get("ask") or {}
            return ask["cached"] / ask["prompt"] if ask.get("prompt") else 0
        avgs = {k: [] for k in ("Ab", "An", "Bb", "Bn", "BSb", "BSn")}
        for f in sorted(bn_f):
            if f not in bb_f:
                continue
            cells = [f"<td>{esc(f)}</td>"]
            for arm, bk, nk in (("A", "Ab", "An"), ("B", "Bb", "Bn"),
                                ("BS", "BSb", "BSn")):
                vb, vn = bh(bb_f[f], arm), bh(bn_f[f], arm)
                avgs[bk].append(vb)
                avgs[nk].append(vn)
                cells.append(f"<td>{vb:.3f}</td><td>{vn:.3f}</td>")
            H.append(f"<tr class=ok>{''.join(cells)}</tr>")
        cells = ["<td><b>平均</b></td>"]
        for bk, nk in (("Ab", "An"), ("Bb", "Bn"), ("BSb", "BSn")):
            vb = sum(avgs[bk]) / max(1, len(avgs[bk]))
            vn = sum(avgs[nk]) / max(1, len(avgs[nk]))
            cells.append(f"<td><b>{vb:.3f}</b></td><td><b>{vn:.3f}</b></td>")
        H.append(f"<tr>{''.join(cells)}</tr></table>")

    # ---- 6. 验证记录 ----
    if args.notes:
        H.append("<h2>6. 验证记录</h2><div class='notes'>"
                 + esc(args.notes) + "</div>")

    H.append("</div></body></html>")
    with open(args.out, "w", encoding="utf-8") as fp:
        fp.write("".join(H))
    print(f"报告: {args.out} ({os.path.getsize(args.out)} bytes)")


if __name__ == "__main__":
    main()
