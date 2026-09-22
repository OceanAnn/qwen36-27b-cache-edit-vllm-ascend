#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""cache-edit 三臂基准报告：report.json → report.html。

结构：① 总览（全轨迹聚合：TTFT / E2E / 命中 / 答对率）② 每条数据一节
（问题与删除摘要 + 三臂输入输出对照 + 性能）。纯 Python 单文件 HTML。
用法：python3 visualize_bench.py results_lazy_bench
"""
import json
import os
import sys

ARMS = ["A", "B", "C"]
ARM_NAME = {"A": "A 原生", "B": "B cache-edit", "C": "C 修剪重算"}
COLOR = {"A": "#6b7280", "B": "#2563eb", "C": "#dc2626"}

W, H, PAD = 720, 190, 46


def svg_bars(data, title, fmt="{:.2f}", unit=""):
    arms = [a for a in ARMS if data.get(a) is not None]
    if not arms:
        return "<p class=muted>（该指标不可用）</p>"
    ymax = max(data[a] for a in arms)
    bw = (W - 2 * PAD) / len(arms) * 0.5
    p = [f'<svg viewBox="0 0 {W} {H}" class=chart>']
    for gy in range(3):
        v = ymax * 1.15 * (gy + 1) / 3
        y = H - PAD - v * (H - 2 * PAD) / (ymax * 1.15)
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


def verdict_badge(v):
    if v == "correct":
        return '<span class=b-ok>答对</span>'
    if v == "open-qa":
        return '<span class=b-blue>开放问答（未判定）</span>'
    if v in ("honest", "lookup", "abnormal"):
        return f'<span class=b-warn>{v}</span>'
    if v == "residual":
        return '<span class=b-warn>residual</span>'
    if v == "hallucinate":
        return '<span class=b-red>hallucinate</span>'
    return esc(v or "-")


def overview_html(rep):
    ov = rep.get("overall", {})
    head = ("<tr><th>指标</th>" + "".join(f"<th>{ARM_NAME[a]}</th>"
                                          for a in ARMS) + "</tr>")

    def row(label, key, f=lambda v: v if v is not None else "N/A"):
        return ("<tr><td>" + label + "</td>" + "".join(
            f"<td>{f((ov.get(a) or {}).get(key))}</td>" for a in ARMS)
            + "</tr>")

    rows = "".join([
        row("提问 TTFT 均值", "ttft_mean_s", fmt_ms),
        row("提问 E2E 均值 (s)", "e2e_mean_s"),
        row("前缀命中率", "hit_rate", pct),
        row("提问重算 token 均值", "recomputed_mean",
            lambda v: f"{v:.0f}" if v is not None else "N/A"),
        row("事实题答对率", "correct_rate", pct),
        row("删除 token 均值<br><small>仅 B 臂</small>", "del_tokens_mean",
            lambda v: f"{v:.0f}" if v is not None else "—"),
        row("删除总耗时均值 (s)<br><small>仅 B 臂</small>", "del_wall_mean_s"),
        row("手术时间均值 (ms)<br><small>仅 B 臂</small>", "surgery_mean_ms",
            lambda v: f"{v:.0f}" if v is not None else "—"),
    ])
    charts = "".join([
        svg_bars({a: (ov.get(a) or {}).get("ttft_mean_s") for a in ARMS},
                 "提问 TTFT 均值（越低越好）", "{:.2f}", "s"),
        svg_bars({a: (ov.get(a) or {}).get("e2e_mean_s") for a in ARMS},
                 "提问 E2E 均值（越低越好）", "{:.2f}", "s"),
    ])
    m = rep["meta"]
    note = (f"<p class=muted>每臂流程：全量入缓存（模拟历史）→ "
            f"[B: 插件删除旧段] → 修剪后提问（保留最近 {m['keep_recent']} 条 "
            f"tool_result，A 臂不删全量提问）· 生成 {m['gen_tokens']} token · "
            f"TTFT 逐请求 /metrics 差分 · "
            f"{esc(m.get('tpot_note', ''))}</p>")
    return (f"<h2>① 总览 <small>({len(rep['trajectories'])} 条轨迹聚合)"
            f"</small></h2><table>{head}{rows}</table>{charts}{note}")


def questions_html(rep):
    """问题清单：每条轨迹一行（问题 / 期望 / 三臂判定 + 性能）。"""
    rows = []
    for i, t in enumerate(rep["trajectories"], 1):
        arms = t.get("arms", {})
        if not any("ask" in (arms.get(a) or {}) for a in ARMS):
            continue
        a0 = next(arms[a] for a in ARMS
                  if a in arms and "ask" in arms[a])
        fact = a0.get("fact")
        cells = []
        for a in ARMS:
            d = arms.get(a)
            if not d or "ask" not in d:
                cells.append('<td class=muted>—</td>')
                continue
            q = d["ask"]
            cells.append(
                f"<td>{verdict_badge(d.get('verdict'))}<br><small>"
                f"TTFT {fmt_ms(q.get('ttft'))} · E2E {q.get('wall')}s"
                f"</small></td>")
        rows.append(
            f"<tr><td>{i}</td><td>{esc(t['file'])}</td>"
            f"<td>{esc(a0.get('question', ''))}</td>"
            f"<td>{esc(f'{fact[0]} = {fact[1]}') if fact else '—'}</td>"
            + "".join(cells) + "</tr>")
    if not rows:
        return ""
    return ("<h2>② 问题清单</h2><table><tr><th>#</th><th>轨迹</th>"
            "<th>问题</th><th>期望事实</th><th>A 原生</th>"
            "<th>B cache-edit</th><th>C 修剪重算</th></tr>"
            + "".join(rows) + "</table>")


def traj_html(traj):
    arms = traj.get("arms", {})
    avail = [a for a in ARMS if a in arms]
    h = [f'<details open class=traj><summary><b>数据：{esc(traj["file"])}</b> '
         f'<small>({traj.get("n_segs")} 段 · 删除 {traj.get("n_del")} 保'
         f'{len(traj.get("keep_ids", [])) or ""}留最近)</small></summary>']
    a0 = arms.get(avail[0], {}) if avail else {}
    q = a0.get("question", "")
    fact = a0.get("fact")
    h.append(f'<h3>输入</h3><table>'
             f'<tr><td style="width:110px"><b>问题</b></td><td>{esc(q)}</td>'
             f'</tr>'
             + (f'<tr><td><b>期望事实</b></td><td>{esc(fact[0])} = '
                f'{esc(fact[1])}</td></tr>' if fact else "")
             + f'<tr><td><b>上下文</b></td><td>原始 {traj.get("n_segs")} 条 '
             f'tool_result，保留最近 5 条、删除 {traj.get("n_del")} 条'
             f'（A 臂全量；B 臂插件删除后命中压缩链；C 臂客户端修剪重算）'
             f'</td></tr></table>')
    # 性能表
    head = ("<tr><th>指标</th>" + "".join(f"<th>{ARM_NAME[a]}</th>"
                                          for a in avail) + "</tr>")

    def prow(label, f):
        return ("<tr><td>" + label + "</td>" + "".join(
            f"<td>{f(arms[a])}</td>" for a in avail) + "</tr>")

    def g_ttf(d):
        return fmt_ms((d.get("ask") or {}).get("ttft"))

    def g_e2e(d):
        v = (d.get("ask") or {}).get("wall")
        return f"{v}s" if v is not None else "N/A"

    def g_hit(d):
        q = d.get("ask") or {}
        return pct(q["cached"] / q["prompt"]) if q.get("prompt") else "N/A"

    def g_rec(d):
        v = (d.get("ask") or {}).get("recomputed")
        return f"{v}" if v is not None else "N/A"

    def g_del(d):
        dd = d.get("delete") or {}
        if not dd.get("n"):
            return "—"
        return (f"{dd.get('tokens')} tok / {dd.get('n')} 段 · "
                f"{dd.get('wall')}s（手术 {dd.get('surgery_ms')}ms）")

    perf = "".join([
        prow("提问 TTFT", g_ttf),
        prow("提问 E2E", g_e2e),
        prow("命中率", g_hit),
        prow("重算 token", g_rec),
        prow("删除耗时", g_del),
    ])
    # 输出对照
    orows = []
    for a in avail:
        d = arms[a]
        q = d.get("ask") or {}
        orows.append(
            f"<td><b>{ARM_NAME[a]}</b> · {verdict_badge(d.get('verdict'))}"
            f"<br><small>TTFT {fmt_ms(q.get('ttft'))} · E2E "
            f"{q.get('wall')}s · 命中 "
            f"{pct(q['cached']/q['prompt']) if q.get('prompt') else 'N/A'}"
            f"</small><details open><summary>回答全文</summary><pre>"
            f"{esc(q.get('answer') or '')}</pre></details></td>")
    h.append(f"<h3>性能</h3><table>{head}{perf}</table>")
    h.append("<h3>输出（三臂回答对照）</h3><table><tr>"
             + "".join(orows) + "</tr></table>")
    h.append("</details>")
    return "".join(h)


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "results_lazy_bench"
    with open(os.path.join(out_dir, "report.json"), encoding="utf-8") as f:
        rep = json.load(f)
    trajs_html = "".join(traj_html(t) for t in rep["trajectories"])
    m = rep["meta"]
    html = f"""<!doctype html><html lang=zh><head><meta charset=utf-8>
<title>cache-edit 三臂基准报告</title><style>
body{{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;
margin:24px auto;max-width:960px;color:#111;background:#fafafa}}
h1{{font-size:22px}} h2{{font-size:18px;border-bottom:2px solid #ddd;
padding-bottom:6px;margin-top:36px}} h3{{font-size:14px;margin:18px 0 6px}}
table{{border-collapse:collapse;width:100%;background:#fff;
font-size:13px;margin:8px 0}}
th,td{{border:1px solid #e5e7eb;padding:6px 9px;text-align:left;
vertical-align:top}}
th{{background:#f3f4f6;font-size:12px}}
pre{{white-space:pre-wrap;font-size:11.5px;background:#f9fafb;
padding:6px;border-radius:6px;max-height:320px;overflow:auto}}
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
<h1>cache-edit 三臂基准报告</h1>
<p class=muted>{len(m['datasets'])} 条轨迹 · 保留最近 {m['keep_recent']} 条
tool_result · 生成 {m['gen_tokens']} token · 臂间 /v1/cache/reset 冷启动</p>
{overview_html(rep)}
{questions_html(rep)}
<h2>③ 每条数据明细</h2>
{trajs_html}
<p class=muted>逐请求原始记录见 requests.jsonl。</p>
</body></html>"""
    path = os.path.join(out_dir, "report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"report written: {path}")


if __name__ == "__main__":
    main()
