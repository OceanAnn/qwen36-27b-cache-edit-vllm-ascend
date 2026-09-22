#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""懒删除基准报告可视化（多轨迹版）：report.json → report.html。

结构：① 总览（全数据集聚合）② 每条数据一节（性能表+逐轮折线+问答对照）。
纯 Python 单文件 HTML，无外部依赖。
用法：python3 visualize_bench.py results_lazy_bench
"""
import json
import os
import sys

ARMS = ["A", "B", "C", "D"]
ARM_NAME = {"A": "A 原生", "B": "B 立即", "C": "C 懒-乐观", "D": "D 懒-保守"}
COLOR = {"A": "#6b7280", "B": "#2563eb", "C": "#dc2626", "D": "#16a34a"}

W, H, PAD = 720, 200, 44


def svg_lines(series, ylab, fmt="{:.1f}", title=""):
    arms = [a for a in ARMS if series.get(a)]
    if not arms:
        return ""
    n = min(len(series[a]) for a in arms)
    if n < 2:
        return ""
    ymax = max(max(series[a][:n]) for a in arms) or 1.0
    ymax *= 1.15
    X = lambda i: PAD + i * (W - 2 * PAD) / max(1, n - 1)
    Y = lambda v: H - PAD - v * (H - 2 * PAD) / ymax
    p = [f'<svg viewBox="0 0 {W} {H}" class=chart>']
    for gy in range(3):
        v, y = ymax * (gy + 1) / 3, Y(ymax * (gy + 1) / 3)
        p.append(f'<line x1={PAD} y1={y:.1f} x2={W-PAD} y2={y:.1f} '
                 f'stroke=#e5e7eb/><text x={PAD-5} y={y+4:.1f} '
                 f'text-anchor=end class=tick>{fmt.format(v)}</text>')
    for i in range(n):
        p.append(f'<text x={X(i):.1f} y={H-PAD+14} text-anchor=middle '
                 f'class=tick>{i+1}</text>')
    for a in arms:
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}"
                       for i, v in enumerate(series[a][:n]))
        p.append(f'<polyline points="{pts}" fill=none stroke={COLOR[a]} '
                 f'stroke-width=2/>')
    p.append(f'<text x={W//2} y=14 text-anchor=middle class=ctitle>'
             f'{title}</text></svg>')
    return "".join(p)


def svg_bars(data, title, fmt="{:.2f}", unit=""):
    arms = [a for a in ARMS if data.get(a) is not None]
    vals = [data[a] for a in arms]
    if not arms:
        return ""
    ymax = max(vals)
    bw = (W - 2 * PAD) / len(arms) * 0.55
    p = [f'<svg viewBox="0 0 {W} {H}" class=chart>']
    for gy in range(3):
        v, y = ymax * 1.15 * (gy + 1) / 3, H - PAD - ymax * 1.15 * (gy + 1) / 3 * (H - 2 * PAD) / (ymax * 1.15)
        p.append(f'<line x1={PAD} y1={y:.1f} x2={W-PAD} y2={y:.1f} '
                 f'stroke=#e5e7eb/><text x={PAD-5} y={y+4:.1f} '
                 f'text-anchor=end class=tick>{fmt.format(v)}</text>')
    for i, a in enumerate(arms):
        x = PAD + (i + 0.5) * (W - 2 * PAD) / len(arms) - bw / 2
        h = data[a] * (H - 2 * PAD) / (ymax * 1.15)
        p.append(f'<rect x={x:.1f} y={H-PAD-h:.1f} width={bw:.1f} '
                 f'height={h:.1f} fill={COLOR[a]} rx=3/>')
        p.append(f'<text x={x+bw/2:.1f} y={H-PAD-h-5:.1f} text-anchor=middle '
                 f'class=bval>{fmt.format(data[a])}{unit}</text>')
        p.append(f'<text x={x+bw/2:.1f} y={H-PAD+14} text-anchor=middle '
                 f'class=tick>{ARM_NAME[a]}</text>')
    p.append(f'<text x={W//2} y=14 text-anchor=middle class=ctitle>'
             f'{title}</text></svg>')
    return "".join(p)


def esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;"))


def fmt_ms(v):
    return f"{v*1000:.0f}ms" if v is not None else "N/A"


def pct(v):
    return f"{v*100:.1f}%" if v is not None else "N/A"


# ---------------- 总览 ----------------
def overview_html(rep):
    ov = rep.get("overall", {})
    head = ("<tr><th>指标</th>" + "".join(f"<th>{ARM_NAME[a]}</th>"
                                          for a in ARMS) + "</tr>")
    def row(label, key, f=lambda v: v if v is not None else "N/A"):
        return ("<tr><td>" + label + "</td>" + "".join(
            f"<td>{f((ov.get(a) or {}).get(key))}</td>" for a in ARMS)
            + "</tr>")
    rows = "".join([
        row("E2E 均值 (s)", "e2e_mean_s"),
        row("TTFT 均值", "ttft_mean_s", fmt_ms),
        row("TPOT 均值", "tpot_mean_s", fmt_ms),
        row("臂总耗时均值 (s)<br><small>chat+删除+flush</small>",
            "arm_total_s"),
        row("命中率", "hit_rate",
            lambda v: (pct(v) if v else
                       '<span class=muted>N/A<small>（A 原生无计量）'
                       '</small></span>')),
        row("累计重算 (token)", "recomputed_total",
            lambda v: f"{v:.0f}" if v is not None else "N/A"),
        row("删除请求均时延 (ms)", "delete_wall_mean_ms",
            lambda v: f"{v:.0f}" if v is not None else "N/A"),
        row("手术总量 (ms)", "surgery_total_ms",
            lambda v: f"{v:.0f}" if v is not None else "N/A"),
    ])
    charts = "".join([
        svg_bars({a: (ov.get(a) or {}).get("arm_total_s")
                  for a in ARMS}, "臂总耗时均值（越低越好）", "{:.1f}", "s"),
        svg_bars({a: (ov.get(a) or {}).get("recomputed_total")
                  for a in ARMS}, "累计重算 token 均值（越低越好）", "{:.0f}"),
        svg_bars({a: ((ov.get(a) or {}).get("hit_rate") if a != "A"
                      else None) for a in ARMS},
                 "前缀命中率均值（A 原生无计量）", "{:.0%}"),
    ])
    note = (f"<p class=muted>口径：E2E/删除时延逐请求实测（非流式）· "
            f"TTFT 取 /metrics 臂级差分 · "
            f"{esc(rep['meta'].get('tpot_note',''))} · "
            f"A 臂为纯原生（无扩展字段），命中率经引擎前缀缓存计数</p>")
    return (f"<h2>① 总览 <small>({len(rep['trajectories'])} 条轨迹聚合)"
            f"</small></h2><table>{head}{rows}</table>{charts}{note}")


# ---------------- 单轨迹 ----------------
def traj_html(traj):
    name = traj["file"]
    arms = traj.get("arms", {})
    h = [f'<details open class=traj><summary><b>数据：{esc(name)}</b> '
         f'<small>({traj.get("n_segs")} 段 · {traj.get("n_records", 1)} 行记录 · '
         f'{"逐行真实回放" if traj.get("mode") == "per-record"
           else "终态截断模拟"} · keep_recent 滑窗)</small>'
         f'</summary>']
    # 性能表
    head = ("<tr><th>指标</th>" + "".join(f"<th>{ARM_NAME[a]}</th>"
                                          for a in ARMS if a in arms)
            + "</tr>")
    def row(label, key, f=lambda v: v if v is not None else "N/A"):
        return ("<tr><td>" + label + "</td>" + "".join(
            f"<td>{f((arms[a].get('summary') or {}).get(key))}</td>"
            for a in ARMS if a in arms) + "</tr>")
    def hit_cell(a):
        s = arms[a].get("summary") or {}
        if a == "A" or not s.get("prompt_total"):
            return ('<td><span class=muted>N/A'
                    '<small>（原生无计量）</small></span></td>')
        return ("<td>" + pct(s["cached_total"] / s["prompt_total"])
                + "</td>")
    hit_row = ("<tr><td>命中率</td>" + "".join(
        hit_cell(a) for a in ARMS if a in arms) + "</tr>")
    perf_rows = "".join([
        row("逐轮 E2E (s)", "e2e_mean_s"),
        row("TTFT", "ttft_mean_s", fmt_ms),
        row("TPOT", "tpot_mean_s", fmt_ms),
        hit_row,
        row("累计重算 (tok)", "recomputed_total",
            lambda v: f"{v:.0f}" if v is not None else "N/A"),
        row("删除均时延 (ms)", "delete_wall_mean_ms",
            lambda v: f"{v:.0f}" if v is not None else "—"),
        row("臂总耗时 (s)", "arm_total_s"),
    ])
    # 逐轮折线
    e2e_s, hit_s = {}, {}
    for a in ARMS:
        if a not in arms:
            continue
        rds = arms[a].get("rounds", [])
        ok = [r for r in rds if r["st"] == 200]
        e2e_s[a] = [r["wall"] for r in ok]
        if a != "A":  # A 原生无 usage 计量，命中线缺失
            hit_s[a] = [round(100 * r["cached"] / r["prompt"], 1)
                        for r in ok if r["prompt"]]
    charts = (svg_lines(e2e_s, "s", "{:.1f}", "逐轮 E2E（秒）")
              + svg_lines(hit_s, "%", "{:.0f}", "逐轮前缀命中率（%）"))
    # 精度问答对照
    qrows = []
    prec = {a: arms[a].get("precision", {}) for a in ARMS if a in arms}
    any_prec = any(not p.get("skipped") for p in prec.values())
    if any_prec:
        # 保留段题
        cells = []
        for a in ARMS:
            if a not in arms or prec[a].get("skipped"):
                continue
            p = prec[a]
            ok = p.get("keep_ok")
            cells.append(
                f"<td><span class={'b-ok' if ok else 'b-red'}>"
                f"{'答对' if ok else '答错'}</span>"
                f"<details><summary>回答</summary><pre>"
                f"{esc((p.get('keep_answer') or '')[:500])}</pre>"
                f"</details></td>")
        qk = next((prec[a].get("keep_q") for a in ARMS
                   if a in arms and prec[a].get("keep_q")), "")
        df = next((prec[a].get("del_fact") for a in ARMS
                   if a in arms and prec[a].get("del_fact")), None)
        kv = next((prec[a].get("keep_fact") for a in ARMS
                   if a in arms and prec[a].get("keep_fact")), None)
        qrows.append(
            f"<tr><td><b>保留段事实题</b><br><small>{esc(qk)}"
            f"<br>期望：{esc(kv)}</small></td>{''.join(cells)}</tr>")
        # 已删段题
        cells = []
        for a in ARMS:
            if a not in arms or prec[a].get("skipped"):
                continue
            p = prec[a]
            v = p.get("deleted_verdict", "-")
            badge = ("<span class=b-blue>未删·内容在</span>"
                     if a == "A" else
                     f"<span class={'b-ok' if v in ('honest', 'lookup')
                                    else ('b-red' if v == 'hallucinate'
                                          else 'b-warn')}>{esc(v)}</span>")
            cells.append(f"<td>{badge}"
                         f"<details><summary>回答</summary><pre>"
                         f"{esc((p.get('deleted_answer') or '')[:500])}"
                         f"</pre></details></td>")
        dq = next((prec[a].get("deleted_q") for a in ARMS
                   if a in arms and prec[a].get("deleted_q")), "")
        qrows.append(
            f"<tr><td><b>已删段事实题</b><br><small>{esc(dq)}"
            f"<br>期望（B/C/D 已删）：{esc(df)}</small></td>"
            f"{''.join(cells)}</tr>")
        # deferred 期追问（C/D）
        cells = []
        shown = False
        for a in ARMS:
            if a not in arms or prec[a].get("skipped"):
                continue
            p = prec[a]
            if "deferred_verdict" in p:
                shown = True
                v = p["deferred_verdict"]
                cells.append(f"<td><span class=b-warn>{esc(v)}</span>"
                             f"<br><small>遗忘延迟：flush 前内容可见"
                             f"</small><details><summary>回答</summary>"
                             f"<pre>{esc((p.get('deferred_answer') or '')[:500])}"
                             f"</pre></details></td>")
            else:
                cells.append("<td class=muted>—</td>")
        if shown:
            qrows.append(
                "<tr><td><b>deferred 期间追问已删段</b><br><small>"
                "懒删除的遗忘延迟展示（flush 前）</small></td>"
                f"{''.join(cells)}</tr>")
    else:
        qrows.append("<tr><td colspan=5 class=muted>该轨迹无可自动构造的"
                     "特征事实题（tool_result 无 4-8 位数字字段）</td></tr>")
    h.append(f"<h3>性能</h3><table>{head}{perf_rows}</table>{charts}")
    h.append(f"<h3>输入 / 输出（终态追问，回答全文可展开）</h3>"
             f"<table><tr><th>问题</th>"
             f"{''.join(f'<th>{ARM_NAME[a]}</th>' for a in ARMS if a in arms)}"
             f"</tr>{''.join(qrows)}</table>")
    h.append("</details>")
    return "".join(h)


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "results_lazy_bench"
    with open(os.path.join(out_dir, "report.json"), encoding="utf-8") as f:
        rep = json.load(f)
    trajs_html = "".join(traj_html(t) for t in rep["trajectories"])
    m = rep["meta"]
    html = f"""<!doctype html><html lang=zh><head><meta charset=utf-8>
<title>懒删除基准报告</title><style>
body{{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;
margin:24px auto;max-width:900px;color:#111;background:#fafafa}}
h1{{font-size:22px}} h2{{font-size:18px;border-bottom:2px solid #ddd;
padding-bottom:6px;margin-top:36px}} h3{{font-size:14px;margin:18px 0 6px}}
table{{border-collapse:collapse;width:100%;background:#fff;
font-size:13px;margin:8px 0}}
th,td{{border:1px solid #e5e7eb;padding:6px 9px;text-align:left;
vertical-align:top}}
th{{background:#f3f4f6;font-size:12px}}
pre{{white-space:pre-wrap;font-size:11.5px;background:#f9fafb;
padding:6px;border-radius:6px;max-height:200px;overflow:auto}}
.chart{{width:100%;height:auto;background:#fff;border:1px solid #e5e7eb;
border-radius:10px;margin:10px 0}}
.tick{{font-size:10px;fill:#888}} .ctitle{{font-size:12px;fill:#333}}
.bval{{font-size:11px;font-weight:700}}
.b-ok{{color:#16a34a;font-weight:700}} .b-red{{color:#dc2626;font-weight:700}}
.b-warn{{color:#d97706;font-weight:700}} .b-blue{{color:#2563eb;font-weight:700}}
.muted{{color:#999;font-size:12px}}
details.traj{{background:#fff;border:1px solid #e5e7eb;border-radius:10px;
padding:12px 16px;margin:12px 0}}
details.traj summary{{cursor:pointer;font-size:15px}}
details summary{{cursor:pointer;color:#2563eb;font-size:12px}}
td small{{color:#777}}
</style></head><body>
<h1>懒删除基准报告</h1>
<p class=muted>{len(m['datasets'])} 条轨迹 · keep_recent={m['keep_recent']} ·
懒阈值 {m['lazy_threshold']} token · 每轮生成 {m['gen_tokens']} token ·
臂间 /v1/cache/reset 冷启动</p>
{overview_html(rep)}
<h2>② 每条数据明细</h2>
{trajs_html}
<p class=muted>逐请求原始记录（含全部回答全文）见 requests.jsonl。</p>
</body></html>"""
    path = os.path.join(out_dir, "report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"report written: {path}")


if __name__ == "__main__":
    main()
