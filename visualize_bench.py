#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""cache-edit 三臂基准报告：report.json → report.html。

风格参考 sw_test_results/ex3_k5：顶部指标卡片 + 逐轨迹白卡
（性能表 + 原始问题蓝框 + 三臂回答三列对照）。纯 Python 单文件 HTML。
用法：python3 visualize_bench.py results_lazy_bench
"""
import json
import os
import re
import sys

ARMS = ["A", "B", "B2", "BN", "BT", "BS", "C"]
ARM_NAME = {"A": "A · 原生", "B": "B · cache-edit",
            "B2": "B2 · 内联删除", "BN": "BN · 尾部提示",
            "BT": "BT · 原位墓碑", "BS": "BS · 摘要墓碑", "C": "C · 修剪重算"}
HD_CLS = {"A": "hd-a", "B": "hd-b", "B2": "hd-b2", "BN": "hd-bn",
          "BT": "hd-bt", "BS": "hd-bs", "C": "hd-c", "O": "hd-o"}


def present_arms(rep):
    """报告中实际在场的臂（顺序按 ARMS）——旧报告无 BN/BT 时不显示空列。"""
    have = {a for t in rep.get("trajectories", [])
            for a in (t.get("arms") or {})}
    return [a for a in ARMS if a in have] or ARMS


def strip_think(text):
    """渲染层兜底去思考：成对块 / 未闭合 / 首个 </think> 之前（Qwen3
    模板把 <think> 预置在 prompt 里，输出只有闭合标签）。"""
    if not text:
        return text
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    i = t.find("<think>")
    if i >= 0:
        t = t[:i]
    j = t.find("</think>")
    if j >= 0:
        t = t[j + len("</think>"):]
    return t.strip()


def esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;"))


def fmt_ms(v):
    return f"{v*1000:.0f}ms" if v is not None else "N/A"


def pct(v):
    return f"{v*100:.1f}%" if v is not None else "N/A"


def fmt_tok(v):
    return f"{v:.0f}" if v is not None else "—"


def fmt_cnt(v):
    """计数显示：整值去掉 .0（均值语义，并发时可为小数）。"""
    if v is None:
        return "—"
    return f"{v:.0f}" if float(v).is_integer() else f"{v:.1f}"


def hit_of(q):
    if q.get("cached") is None or not q.get("prompt"):
        return None
    return q["cached"] / q["prompt"]


def verdict_badge(v):
    if v == "correct":
        return '<span class="vb ok">答对</span>'
    if v == "open-qa":
        return '<span class="vb blue">开放问答</span>'
    if v in ("honest", "lookup", "abnormal"):
        return f'<span class="vb warn">{v}</span>'
    if v == "residual":
        return '<span class="vb warn">residual</span>'
    if v == "hallucinate":
        return '<span class="vb bad">hallucinate</span>'
    return esc(v or "-")


def arm_perf_line(d):
    q = d.get("ask") or {}
    hit = hit_of(q)
    s = (f"TTFT {fmt_ms(q.get('ttft'))} · E2E {q.get('wall')}s · "
         f"命中 {pct(hit)} · 重算 {fmt_tok(q.get('recomputed'))} tok")
    if q.get("inc_ms_tok") is not None:
        s += f" · 增量token {q['inc_ms_tok']}ms/tok"
    if q.get("inc_ms_char") is not None:
        s += f" · 增量字符 {q['inc_ms_char']}ms/字"
    return s


def overview_html(rep):
    ov = rep.get("overall", {})
    trajs = rep["trajectories"]
    disp = present_arms(rep)
    n_ok = sum(1 for t in trajs for a in disp
               if (t.get("arms", {}).get(a) or {}).get("ask"))
    cards = []

    def card(v, k):
        cards.append(f'<div class="card"><div class="v">{v}</div>'
                     f'<div class="k">{k}</div></div>')

    card(len(trajs), "轨迹文件")
    card(f"{n_ok}/{len(trajs) * len(disp)}", f"{len(disp)} 臂成功")
    for a in disp:
        card(pct((ov.get(a) or {}).get("hit_rate")),
             f"{ARM_NAME[a].split(' · ')[0]} 提问命中")
    for a in ("B", "C"):
        if a in disp:
            card(fmt_tok((ov.get(a) or {}).get("recomputed_mean")),
                 f"{ARM_NAME[a].split(' · ')[0]} 重算 tok 均值")
    b_r = (ov.get("B") or {}).get("recomputed_mean")
    c_r = (ov.get("C") or {}).get("recomputed_mean")
    if b_r is not None and c_r is not None:
        card(f"{c_r - b_r:.0f}", "B vs C 每条节省 tok")
    if (ov.get("B") or {}).get("del_tokens_mean") is not None:
        card(f"{ov['B']['del_tokens_mean']:.0f}", "B 删除 tok 均值")
        card(f"{ov['B'].get('del_wall_mean_s', 0):.2f}s", "B 删除耗时均值")
        card(f"{ov['B'].get('surgery_mean_ms', 0):.0f}ms",
             "B KVCache 操作耗时均值")

    head = ("<tr><th>指标</th>" + "".join(f"<th>{ARM_NAME[a]}</th>"
                                           for a in disp) + "</tr>")

    def row(label, key, f=lambda v: "N/A" if v is None else v):
        return ("<tr><td>" + label + "</td>" + "".join(
            f"<td>{f((ov.get(a) or {}).get(key))}</td>" for a in disp)
            + "</tr>")

    rows = "".join([
        row("平均提问 token 长度", "prompt_mean", fmt_tok),
        row("提问 TTFT 均值", "ttft_mean_s", fmt_ms),
        row("提问 TTFT 最大", "ttft_max_s", fmt_ms),
        row("提问 E2E 均值 (s)", "e2e_mean_s"),
        row("提问 E2E 最大 (s)", "wall_max_s"),
        row("前缀命中率", "hit_rate", pct),
        row("提问重算 token 均值", "recomputed_mean", fmt_tok),
        row("<b>增量token性能 (ms/token)</b><br><small>token 增量·逐帧间隔实测</small>",
            "inc_ms_tok_mean",
            lambda v: f"{v:.2f}" if v is not None else "N/A"),
        row("增量token性能 p90 (ms)<br><small>相邻帧间隔 90 分位</small>",
            "inc_ms_tok_p90_mean",
            lambda v: f"{v:.2f}" if v is not None else "N/A"),
        row("<b>增量字符性能 (ms/字符)</b><br><small>字符增量·解码窗口/字符数</small>",
            "inc_ms_char_mean",
            lambda v: f"{v:.3f}" if v is not None else "N/A"),
        row("事实题答对率", "correct_rate", pct),
        row("删除 token 均值<br><small>仅 B / B2</small>", "del_tokens_mean",
            fmt_tok),
        row("删除总耗时均值 (s)<br><small>仅 B（独立端点；B2 内联无此项）</small>",
            "del_wall_mean_s"),
        row("KVCache 操作时间均值 (ms)<br><small>B 独立 / B2 内联</small>",
            "surgery_mean_ms",
            lambda v: fmt_tok(v)),
    ])
    m = rep["meta"]
    a_note = ("A 臂命中经 /metrics 计数器差分计量（原生 usage 不报 "
              "cached_tokens）" if m.get("cache_metrics_ok")
              else "A 臂命中未计量（本引擎 /metrics 无前缀命中计数器）")
    s_note = (f"流式{('开' if m.get('stream') else '关')} · "
              + esc(m.get("conc_note") or
                    f"提问并发 {m.get('concurrency', 1)}") + " · "
              + esc(m.get("incr_note", "")) + " · "
              + esc(m.get("tpot_note", "")))
    note = (f"<p class=meta>每臂：重新注入（性能不计）→ [B: 独立端点删除，"
            f"单独计时 | B2: 内联删除，先删后答同一请求，手术计入 TTFT]"
            f" → 提问（保留最近 {m['keep_recent']} 条 tool_result，"
            f"A 臂不删全量提问）· 生成 {m['gen_tokens']} token · "
            f"臂间 reset 冷启动 · {a_note}<br>{s_note}</p>")
    return (f'<h2>总览</h2><div class="cards">{"".join(cards)}</div>'
            f"<table>{head}{rows}</table>{note}")


def questions_html(rep):
    rows = []
    disp = present_arms(rep)
    for i, t in enumerate(rep["trajectories"], 1):
        arms = t.get("arms", {})
        if not any("ask" in (arms.get(a) or {}) for a in disp):
            continue
        cells = []
        for a in disp:
            d = arms.get(a)
            if not d or "ask" not in d:
                cells.append('<td class=muted>—</td>')
                continue
            cells.append(
                f"<td>{verdict_badge(d.get('verdict'))}<br><small>"
                f"TTFT {fmt_ms(d['ask'].get('ttft'))} · "
                f"E2E {d['ask'].get('wall')}s</small></td>")
        q = next((arms[a].get("question") for a in disp
                  if a in arms and arms[a].get("question")), "")
        rows.append(f"<tr><td>{i}</td><td>{esc(t['file'])}</td>"
                    f"<td>{esc(q)}</td>" + "".join(cells) + "</tr>")
    if not rows:
        return ""
    return ("<h2>问题清单</h2><table><tr><th>#</th><th>轨迹</th>"
            "<th>原始用户问题（模型作答对象）</th>"
            + "".join(f"<th>{ARM_NAME[a]}</th>" for a in disp)
            + "</tr>" + "".join(rows) + "</table>")


def traj_html(i, traj):
    arms = traj.get("arms", {})
    avail = [a for a in ARMS if a in arms]
    keep_n = len(traj.get("keep_ids", [])) or ""
    h = [f'<div class="file"><h3>#{i} {esc(traj["file"])}'
         f'（tool_result {traj.get("n_segs")} 个，删除 '
         f'{traj.get("n_del")} 段，保留最近 {keep_n}）</h3>']

    head = ("<tr><th></th>" + "".join(f"<th>{ARM_NAME[a]}</th>"
                                      for a in avail) + "</tr>")

    def prow(label, f):
        return ("<tr><td>" + label + "</td>" + "".join(
            f"<td>{f(arms[a])}</td>" for a in avail) + "</tr>")

    def g_ttf(d):
        return fmt_ms((d.get("ask") or {}).get("ttft"))

    def g_e2e(d):
        v = (d.get("ask") or {}).get("wall")
        return f"{v}s" if v is not None else "N/A"

    def g_conc(d):
        c = (d.get("ask") or {}).get("conc", 1)
        return f"{c} 路不同轨迹并发" if c > 1 else "单发"

    def g_inctok(d):
        q = d.get("ask") or {}
        v = q.get("inc_ms_tok")
        s = f"{v} ms/token" if v is not None else "—"
        if q.get("inc_ms_tok_p90") is not None:
            s += f"（p90 {q['inc_ms_tok_p90']}）"
        return s

    def g_incchar(d):
        v = (d.get("ask") or {}).get("inc_ms_char")
        return f"{v} ms/字符" if v is not None else "—"

    def g_hit(d):
        q = d.get("ask") or {}
        if q.get("cached") is None:
            # 并发模式 A 臂：逐请求与窗口合计均不可靠 → 不计量
            if q.get("conc", 1) > 1:
                return "—（并发窗口不可归因）"
            return "—（原生未计量）"
        return pct(hit_of(q))

    def g_rec(d):
        v = (d.get("ask") or {}).get("recomputed")
        if v is None:
            q = d.get("ask") or {}
            if q.get("conc", 1) > 1:
                return "—（并发窗口不可归因）"
            return "—（原生未计量）"
        return f"{v}"

    def g_del(d):
        dd = d.get("delete") or {}
        if not dd.get("n"):
            return "—"
        if dd.get("mode") == "inline":
            return (f"内联：KVCache 操作 {dd.get('surgery_ms')}ms · "
                    f"{dd.get('tokens')} tok / {dd.get('n')} 段"
                    f"（计入 TTFT）")
        if dd.get("wall") is None:
            return (f"{dd.get('tokens')} tok / {dd.get('n')} 段 · "
                    f"KVCache 操作 {dd.get('surgery_ms')}ms")
        return (f"{dd.get('tokens')} tok / {dd.get('n')} 段 · "
                f"{dd.get('wall')}s（KVCache 操作 "
                f"{dd.get('surgery_ms')}ms）")

    perf = "".join([
        prow("提问 TTFT", g_ttf),
        prow("提问 E2E", g_e2e),
        prow("命中率", g_hit),
        prow("重算 token", g_rec),
        prow("<b>增量token性能</b><br><small>token 增量·ms/token</small>",
             g_inctok),
        prow("<b>增量字符性能</b><br><small>字符增量·ms/字符</small>",
             g_incchar),
        prow("删除耗时", g_del),
    ])

    q0 = next((arms[a].get("question") for a in avail
               if arms[a].get("question")), "")
    h.append(f"<table>{head}{perf}</table>")
    h.append(f'<div class="qbox"><div class="qh">原始用户问题'
             f'（历史首条消息，不重发——模型在末条 tool_result 后直接作答）'
             f"</div><pre>{esc(q0)}</pre></div>")
    # 段摘要模块（与"原始用户问题"同级，独立于任何臂的答案区）：BS 臂
    # 携带的删除时要点（来自 abstract/<同名>.jsonl，ask 尾部段落的数据源）
    summ = next((arms[a].get("summaries") for a in avail
                 if arms[a].get("summaries")), None)
    if summ:
        items = "".join(
            f"<div>· <b>{esc(str(k)[:34])}</b>: {esc(str(v))}</div>"
            for k, v in summ.items())
        h.append('<div class="qbox sbox"><div class="qh sh">'
                 '段摘要（删除时保留的要点 · abstract/&lt;同名&gt;.jsonl，'
                 'BS 臂 ask 尾部段落的数据源）'
                 f"</div>{items}</div>")

    boxes = []
    for a in avail:
        d = arms[a]
        q = d.get("ask") or {}
        boxes.append(
            f'<div class="box"><div class="hd {HD_CLS[a]}">{ARM_NAME[a]}'
            f" · {verdict_badge(d.get('verdict'))}</div>"
            f'<div class="meta">{arm_perf_line(d)}</div>'
            f"<pre>{esc(strip_think(q.get('answer') or ''))}</pre></div>")
    # 原始回答（轨迹真实发生的 response，供对照）
    oa = traj.get("orig_answer")
    oa_disp = esc(strip_think(oa)) if oa else \
        '<span class="muted">（轨迹无 response 记录）</span>'
    boxes.append(
        f'<div class="box"><div class="hd hd-o">原始 · 轨迹真实回答</div>'
        f'<div class="meta">数据集内记录的最终 assistant 回答'
        f'（ground truth）</div><pre>{oa_disp}</pre></div>')
    h.append(f'<div class="ans">{"".join(boxes)}</div>')
    h.append("</div>")
    return "".join(h)


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "results_lazy_bench"
    with open(os.path.join(out_dir, "report.json"), encoding="utf-8") as f:
        rep = json.load(f)
    m = rep["meta"]
    trajs_html = "".join(traj_html(i, t)
                         for i, t in enumerate(rep["trajectories"], 1))
    html = f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>T3-Bench · cache-edit 三臂终态基准报告</title><style>
body{{font-family:-apple-system,'Segoe UI','Microsoft YaHei',sans-serif;
margin:0;background:#f5f6f8;color:#1a1a2e}}
.wrap{{max-width:1200px;margin:0 auto;padding:24px}}
h1{{font-size:22px}}h2{{font-size:17px;margin:32px 0 12px;
border-left:4px solid #4a6cf7;padding-left:10px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));
gap:12px;margin:16px 0}}
.card{{background:#fff;border-radius:10px;padding:14px 16px;
box-shadow:0 1px 4px rgba(0,0,0,.08)}}
.card .v{{font-size:22px;font-weight:700;color:#4a6cf7}}
.card .k{{font-size:12px;color:#666;margin-top:2px}}
.file{{background:#fff;border-radius:12px;margin:18px 0;padding:18px 20px;
box-shadow:0 1px 4px rgba(0,0,0,.08)}}
.file h3{{margin:0 0 6px;font-size:16px}}
table{{border-collapse:collapse;font-size:13px;margin:8px 0;width:100%}}
td,th{{border:1px solid #e3e5ea;padding:4px 10px;text-align:left}}
th{{background:#f0f2f7}}
.ans{{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));
gap:10px;margin-top:10px}}
@media(max-width:900px){{.ans{{grid-template-columns:1fr}}}}
.ans .box{{border:1px solid #e3e5ea;border-radius:8px;overflow:hidden}}
.ans .hd{{padding:6px 12px;font-size:12px;font-weight:600;color:#fff}}
.hd-a{{background:#5b7c99}}.hd-b{{background:#2e9e5b}}.hd-c{{background:#b0653a}}
.hd-b2{{background:#0e7490}}.hd-bn{{background:#8a6d1a}}.hd-bt{{background:#9d3b6b}}\n.hd-bs{{background:#166a3a}}\n.hd-o{{background:#7c5cbf}}\n.ans pre{{margin:0;padding:12px;max-height:340px;overflow:auto;
font-size:12.5px;white-space:pre-wrap;word-break:break-word}}
.meta{{font-size:12.5px;color:#555;margin:4px 0;padding:6px 12px 0}}
.qbox{{border:1px solid #d7dce8;border-left:4px solid #4a6cf7;
background:#f4f6fd;border-radius:8px;margin-top:10px;overflow:hidden}}
.qbox .qh{{padding:5px 12px;font-size:12px;font-weight:600;color:#4a6cf7}}
.sbox{{border-left-color:#38a169;background:#f4fdf7}}
.sbox .sh{{color:#276749}}
.sbox .qh + div{{padding-top:6px}}
.sbox div{{font-size:12.5px;padding:2px 12px;color:#22543d;
word-break:break-all}}
.sbox div:last-child{{padding-bottom:10px}}
.qbox pre{{margin:0;padding:10px 12px;font-size:13px;white-space:pre-wrap;
word-break:break-word;background:#fff}}
.vb{{font-weight:600}} .vb.ok{{color:#16a34a}} .vb.bad{{color:#dc2626}}
.vb.warn{{color:#d97706}} .vb.blue{{color:#2563eb}}
.muted{{color:#999;font-size:12px}}
td small{{color:#777}}
</style></head><body><div class="wrap">
<h1>T3-Bench · 三臂终态基准报告（Tri-Arm Terminal-state）</h1>
<div class="meta">{len(m['datasets'])} 条轨迹 · 保留最近 {m['keep_recent']} 条
tool_result · {esc(str(m.get('gen_tokens', '不设上限')))} · 流式
{('开' if m.get('stream') else '关')} · {esc(m.get('conc_note') or
('提问并发 %d 路（不同轨迹）' % m.get('concurrency', 1)))} ·
按臂顺序测试（臂间重启 serve，每问先注入再提问）</div>
{overview_html(rep)}
{questions_html(rep)}
<h2>逐条数据</h2>
{trajs_html}
<p class=muted>逐请求原始记录见 requests.jsonl。</p>
</div></body></html>"""
    path = os.path.join(out_dir, "report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"report written: {path}")


if __name__ == "__main__":
    main()
