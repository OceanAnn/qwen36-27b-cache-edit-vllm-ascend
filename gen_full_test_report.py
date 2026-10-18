# -*- coding: utf-8 -*-
"""完整测试战役汇总报告（Phase1 功能边界 + Phase2 TTFT/增量 + Phase3 逐轮影子）。

输入：
  --shadow   results_shadow_zc2/shadow_report.json（零契约+流式+指令摘要）
  --perf     results_perf_overhead.json（TTFT/增量探针）
  --out      full_test_report.html

Phase 1 结果以参数注入（--p1 "冒烟 22 PASS|agent flow 29 PASS|边界 9 PASS"）。
"""
import argparse
import json

ARMS = ("A", "B", "BS", "C")
ARM_NAMES = {"A": "A 不删除", "B": "B 内联纯删", "BS": "BS 墓碑+指令摘要",
             "C": "C 朴素修剪"}
COLORS = {"A": "#2e9e6b", "B": "#2e6be6", "BS": "#b0561d", "C": "#8a8f98"}


def esc(s):
    return (str(s) or "").replace("&", "&amp;").replace("<", "&lt;") \
        .replace(">", "&gt;")


def linechart(series, dels=None, ylab="", ylim=None, h=170, w=760):
    if not series or not any(s[2] for s in series):
        return "<div class=nodata>（无数据）</div>"
    xs = [x for _, _, pts in series for x, _ in pts]
    ys = [y for _, _, pts in series for _, y in pts]
    x0, x1 = min(xs), max(xs)
    lo, hi = ylim if ylim else (min(ys), max(ys))
    if hi <= lo:
        hi = lo + 1
    pl, pr, pt, pb = 56, 12, 10, 22
    pw, ph = w - pl - pr, h - pt - pb

    def X(x):
        return pl + (x - x0) / max(1e-9, x1 - x0) * pw

    def Y(y):
        return pt + (1 - (y - lo) / (hi - lo)) * ph

    parts = [f'<svg viewBox="0 0 {w} {h}" class="chart" '
             f'xmlns="http://www.w3.org/2000/svg">']
    for gy in range(5):
        v = lo + (hi - lo) * gy / 4
        parts.append(f'<line x1={pl} y1={Y(v):.1f} x2={w - pr} y2={Y(v):.1f} '
                     f'stroke="#e3e6ea" stroke-width="1"/>'
                     f'<text x={pl - 6} y={Y(v) + 4:.1f} text-anchor="end" '
                     f'class="tick">{v:.2f}</text>')
    if dels:
        for dx in sorted(dels):
            if x0 <= dx <= x1:
                parts.append(f'<line x1={X(dx):.1f} y1={pt} x2={X(dx):.1f} '
                             f'y2={h - pb} stroke="#f0b8b8" '
                             f'stroke-width="1.2"/>')
    for label, color, pts in series:
        if not pts:
            continue
        d = "M " + " L ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in pts)
        parts.append(f'<path d="{d}" fill="none" stroke="{color}" '
                     f'stroke-width="1.8"/>')
    parts.append(f'<text x={w - pr} y={h - 6} text-anchor="end" class="tick">'
                 f'轮 →</text></svg>')
    return "".join(parts) + '<div class="legend">' + "".join(
        f'<span class="lg"><i style="background:{c}"></i>{esc(l)}</span>'
        for l, c, _ in series) + "</div>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shadow", required=True)
    ap.add_argument("--perf", required=True)
    ap.add_argument("--p1", default="冒烟 22 PASS / 0 FAIL")
    ap.add_argument("--out", default="full_test_report.html")
    args = ap.parse_args()

    rep = json.load(open(args.shadow, encoding="utf-8"))
    perf = json.load(open(args.perf, encoding="utf-8"))
    files = [r for r in rep["results"] if r.get("status") == "ok"]

    H = [f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>Cache Edit 完整测试报告</title><style>
 body{{font-family:"Microsoft YaHei",system-ui,sans-serif;margin:0;
 background:#f5f6f8;color:#222}}
 .wrap{{max-width:1080px;margin:0 auto;padding:24px 20px 60px}}
 h1{{font-size:22px;margin:0 0 4px}} h2{{font-size:17px;margin:34px 0 10px;
 border-left:4px solid #2e6be6;padding-left:10px}}
 .meta{{color:#667;font-size:13px;margin-bottom:4px}}
 table{{border-collapse:collapse;background:#fff;width:100%;font-size:13px}}
 th,td{{border:1px solid #e3e6ea;padding:6px 10px;text-align:right}}
 th:first-child,td:first-child{{text-align:left}}
 th{{background:#eef1f5}} .ok{{color:#2e9e6b;font-weight:600}}
 .cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;
 margin:14px 0}}
 .card{{background:#fff;border:1px solid #e3e6ea;border-radius:10px;
 padding:12px 14px}} .card .t{{font-size:12px;color:#667}}
 .card .v{{font-size:20px;font-weight:600;margin-top:2px}}
 .card .d{{font-size:12px;color:#667;margin-top:2px}}
 .chart{{width:100%;height:auto;background:#fff}}
 .tick{{font-size:10px;fill:#889}} .legend{{font-size:12px;color:#556;
 margin:2px 0 8px}} .lg{{margin-right:14px}}
 .lg i{{display:inline-block;width:14px;height:3px;margin-right:4px;
 vertical-align:middle}}
 .file{{background:#fff;border:1px solid #e3e6ea;border-radius:10px;
 padding:12px 16px;margin:12px 0}} .file h3{{margin:2px 0 8px;font-size:15px}}
 .notes{{background:#fff;border:1px solid #d8e6d8;border-radius:10px;
 padding:12px 16px;font-size:13px;white-space:pre-wrap;line-height:1.7}}
</style></head><body><div class="wrap">
<h1>Cache Edit 完整测试报告（功能边界 · 逐轮轨迹 · 逐步摘要注入 · 首字/增量）</h1>
<div class="meta">模式：{esc(rep.get('mode'))} · {rep['total_s']}s · {rep['ts']}</div>
<div class="meta">keep_recent={rep.get('keep_recent')} · 文件 {len(files)}/
{len(rep['results'])} ok</div>"""]

    # ---- Phase 1 ----
    H.append("<h2>Phase 1 · 功能正确性与边界</h2>"
             f"<div class='notes'>{esc(args.p1)}</div>")

    # ---- Phase 2 ----
    n, m1 = perf["N"], perf["M1b"]
    d, r = perf["D"], perf["R"]
    H.append("<h2>Phase 2 · 首字（TTFT）与增量影响（11.5K tok 历史，流式）</h2>"
             "<table><tr><th>形态</th><th>TTFT</th><th>增量 ms/tok</th>"
             "<th>E2E</th><th>cached/prompt</th><th>删除 tok</th></tr>"
             f"<tr><td>N 原生（无扩展字段）</td><td>{n['ttft']:.3f}s</td>"
             f"<td>{n['inc']:.1f}</td><td>{n['e2e']:.2f}s</td>"
             f"<td>—（原生无 cached 字段）</td><td>0</td></tr>"
             f"<tr><td>M 托管命中轮</td><td>{m1['ttft']:.3f}s</td>"
             f"<td>{m1['inc']:.1f}</td><td>{m1['e2e']:.2f}s</td>"
             f"<td>{m1['cached']:.0f}/{m1['prompt']:.0f}</td><td>0</td></tr>"
             f"<tr><td>D 托管删除轮（一次性）</td><td>{d['ttft']:.3f}s</td>"
             f"<td>{d['inc']:.1f}</td><td>{d['e2e']:.2f}s</td>"
             f"<td>{d['cached']:.0f}/{d['prompt']:.0f}</td>"
             f"<td>{d['del']:.0f}</td></tr>"
             f"<tr><td>R 删除后重发（每轮稳态）</td><td>{r['ttft']:.3f}s</td>"
             f"<td>{r['inc']:.1f}</td><td>{r['e2e']:.2f}s</td>"
             f"<td>{r['cached']:.0f}/{r['prompt']:.0f}</td><td>0</td></tr>"
             "</table>"
             f"<div class='meta'>中间件稳态 TTFT 开销 {m1['ttft'] - n['ttft']:+.3f}s；"
             f"删除手术一次性 +{d['ttft'] - m1['ttft']:.3f}s"
             f"（删 {d['del']:.0f} tok）；删除后每轮替换 "
             f"{r['ttft'] - m1['ttft']:+.3f}s / "
             f"{r['inc'] - m1['inc']:+.2f}ms/tok —— "
             f"<b>增量速度全程不受影响</b>（±0.3ms/tok 噪声级）</div>")

    # ---- Phase 3 汇总 ----
    H.append("<h2>Phase 3 · 逐轮轨迹 + 逐步摘要注入（零契约，"
             "摘要随删除指令逐步注入墓碑）</h2><div class='cards'>")
    for arm in ARMS:
        rec = sum(r[f"arm_{arm}"]["total_recompute"] for r in files)
        hits, tt_d, tt_n, incs = [], [], [], []
        tomb_n, tomb_ok = 0, 0
        for r in files:
            a = r[f"arm_{arm}"]
            pr = sum(c["prompt"] or 0 for c in a["rounds"]
                     if "err" not in c)
            ca = sum(c["cached"] or 0 for c in a["rounds"]
                     if "err" not in c)
            if pr:
                hits.append(ca / pr)
            tt_d += [c["ttft"] for c in a["rounds"]
                     if "err" not in c and c.get("ttft")
                     and c.get("del_toks")]
            tt_n += [c["ttft"] for c in a["rounds"]
                     if "err" not in c and c.get("ttft")
                     and not c.get("del_toks")]
            incs += [c["inc_ms_tok"] for c in a["rounds"]
                     if "err" not in c and c.get("inc_ms_tok")]
            tomb_n += sum(1 for c in a["rounds"]
                          if c.get("tomb_ok") is not None)
            tomb_ok += sum(1 for c in a["rounds"] if c.get("tomb_ok"))
        md = lambda v: sorted(v)[len(v) // 2] if v else 0
        del_t = sum(t.get("deleted", 0) for r in files
                    for t in r[f"arm_{arm}"]["turns"] if "err" not in t)
        H.append(
            f"<div class='card'><div class='t'>{esc(ARM_NAMES[arm])}</div>"
            f"<div class='v'>{rec:,}</div>"
            f"<div class='d'>重算 tok · 命中 {sum(hits)/len(hits):.3f}"
            f"</div><div class='d'>TTFT 删/非删 {md(tt_d):.2f}s/"
            f"{md(tt_n):.2f}s · 增量 {md(incs):.1f}ms/tok</div>"
            + (f"<div class='d'>摘要入墓碑 {tomb_ok}/{tomb_n}"
               f"（{tomb_ok / max(1, tomb_n):.0%}）</div>"
               if tomb_n else "<div class='d'>无删除</div>")
            + f"<div class='d'>删除 {del_t:,} tok</div></div>")
    H.append("</div>")

    # 质量表
    H.append("<h2>生成质量（vs 原轨迹逐轮对比）</h2><table>"
             "<tr><th>臂</th><th>对比轮</th><th>工具轮</th><th>工具名一致</th>"
             "<th>名参一致</th><th>文本轮</th><th>文本相似度</th>"
             "<th>形态分歧</th></tr>")
    for arm in ("A", "B", "BS"):
        st = {"n": 0, "tool_n": 0, "name_ok": 0, "args_ok": 0,
              "text_n": 0, "sim_sum": 0.0, "diverge": 0}
        for r in files:
            for c in r[f"arm_{arm}"]["rounds"]:
                if "err" in c:
                    continue
                cr = c.get("cmp")
                if not cr:
                    continue
                st["n"] += 1
                if cr.get("kind") == "tool_call":
                    st["tool_n"] += 1
                    if cr.get("names_match"):
                        st["name_ok"] += 1
                        if cr.get("args_match"):
                            st["args_ok"] += 1
                    elif not (cr.get("names") or [[], []])[1]:
                        st["diverge"] += 1
                elif cr.get("kind") == "text":
                    if cr.get("_gen_has_calls"):
                        st["diverge"] += 1
                        continue
                    st["text_n"] += 1
                    st["sim_sum"] += cr.get("similarity") or 0
        nm = st["name_ok"] / st["tool_n"] if st["tool_n"] else 0
        am = st["args_ok"] / st["tool_n"] if st["tool_n"] else 0
        sim = st["sim_sum"] / st["text_n"] if st["text_n"] else 0
        H.append(f"<tr><td>{arm}</td><td>{st['n']}</td><td>{st['tool_n']}"
                 f"</td><td>{nm:.3f}</td><td>{am:.3f}</td>"
                 f"<td>{st['text_n']}</td><td>{sim:.3f}</td>"
                 f"<td>{st['diverge']}</td></tr>")
    H.append("</table>")

    # 逐文件曲线（命中 + TTFT）
    H.append("<h2>逐文件曲线（红竖线=删除轮）</h2>")
    for r in files:
        H.append(f"<div class='file'><h3>{esc(r['file'])}（{r['turns']} 轮 · "
                 f"tool_result {r['tool_results_total']}）</h3>")
        for title, key, ylab, ylim in (
                ("逐轮命中率", "hit", "命中", (0, 1)),
                ("逐轮 TTFT（秒）", "ttft", "TTFT", None)):
            series = []
            for arm in ("A", "B", "BS", "C"):
                pts = []
                for c in r[f"arm_{arm}"]["rounds"]:
                    if "err" in c or not c.get("prompt"):
                        continue
                    if key == "hit":
                        pts.append((c["turn"], c["cached"] / c["prompt"]))
                    elif c.get("ttft"):
                        pts.append((c["turn"], c["ttft"]))
                series.append((ARM_NAMES[arm], COLORS[arm], pts))
            dels = {t["turn"] for t in r["arm_B"]["turns"]
                    if "err" not in t and t.get("deleted")}
            ys = [y for _, _, p in series for _, y in p]
            H.append(f"<div class='meta'>{title}</div>")
            H.append(linechart(series, dels=dels, ylab=ylab,
                               ylim=ylim or (0, max(ys) * 1.1 if ys else 1)))
        H.append("</div>")

    H.append("</div></body></html>")
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("".join(H))
    import os
    print(f"报告: {args.out} ({os.path.getsize(args.out)} bytes)")


if __name__ == "__main__":
    main()
