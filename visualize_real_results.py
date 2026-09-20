#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 real_scenario_test.py 的结果渲染成自包含 HTML 可视化报告。

内容：
  1) 总览卡片（文件数/删除量/手术耗时/命中率/A-B 判定分布）
  2) 每条轨迹的收益条形图（A/B 命中 vs 重算、删除 token）
  3) 每条轨迹的 A/B 回答并排对照（删除 vs 不删除的结果分别是什么）

用法：python3 visualize_real_results.py results_real/
输出：results_real/real_report.html（无外部依赖，浏览器直接打开）
"""
import html
import json
import os
import sys

CSS = """
body{font-family:-apple-system,'Segoe UI','Microsoft YaHei',sans-serif;
     margin:0;background:#f5f6f8;color:#1a1a2e}
.wrap{max-width:1200px;margin:0 auto;padding:24px}
h1{font-size:22px} h2{font-size:17px;margin:32px 0 12px;
   border-left:4px solid #4a6cf7;padding-left:10px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));
       gap:12px;margin:16px 0}
.card{background:#fff;border-radius:10px;padding:14px 16px;
      box-shadow:0 1px 4px rgba(0,0,0,.08)}
.card .v{font-size:24px;font-weight:700;color:#4a6cf7}
.card .k{font-size:12px;color:#666;margin-top:2px}
.file{background:#fff;border-radius:12px;margin:18px 0;padding:18px 20px;
      box-shadow:0 1px 4px rgba(0,0,0,.08)}
.file h3{margin:0 0 6px;font-size:16px;display:flex;gap:10px;align-items:center}
.badge{font-size:11px;padding:2px 10px;border-radius:99px;color:#fff}
.b-ok{background:#2e9e5b}.b-warn{background:#d99100}.b-err{background:#d94848}
.b-skip{background:#8a8fa3}.b-info{background:#4a6cf7}
table{border-collapse:collapse;font-size:13px;margin:8px 0;width:100%}
td,th{border:1px solid #e3e5ea;padding:4px 10px;text-align:left}
th{background:#f0f2f7}
.bar-row{display:flex;align-items:center;gap:8px;margin:5px 0;font-size:12px}
.bar-label{width:170px;color:#444;text-align:right;flex-shrink:0}
.bar-track{flex:1;background:#edeff3;border-radius:4px;height:16px;
           display:flex;overflow:hidden}
.bar-hit{background:#4a6cf7;height:100%}
.bar-miss{background:#e8c268;height:100%}
.bar-del{background:#d94848;height:100%}
.bar-num{width:120px;font-family:monospace;flex-shrink:0}
.ans{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px;margin-top:10px}
@media(max-width:900px){.ans{grid-template-columns:1fr}}
.ans .box{border:1px solid #e3e5ea;border-radius:8px;overflow:hidden}
.ans .hd{padding:6px 12px;font-size:12px;font-weight:600;color:#fff}
.hd-a{background:#5b7c99}.hd-b{background:#b0653a}.hd-c{background:#6b6f7d}
.qbox{border:1px solid #d7dce8;border-left:4px solid #4a6cf7;background:#f4f6fd;
      border-radius:8px;margin-top:10px;overflow:hidden}
.qbox .qh{padding:5px 12px;font-size:12px;font-weight:600;color:#4a6cf7}
.qbox pre{margin:0;padding:10px 12px;font-size:13px;line-height:1.6;
          white-space:pre-wrap;word-break:break-word;background:#fff}
.ans pre{margin:0;padding:12px;max-height:340px;overflow:auto;
         font-size:12.5px;line-height:1.55;white-space:pre-wrap;
         word-break:break-word;background:#fff}
.meta{font-size:12.5px;color:#555;margin:4px 0}
.footer{color:#999;font-size:12px;margin:28px 0;text-align:center}
"""


def esc(s):
    return html.escape(str(s if s is not None else ""))


def verdict_badge(r):
    st = r.get("status")
    if st == "ok":
        c = r.get("compare") or {}
        if c.get("kind") == "tool_call":
            if c.get("names_match"):
                cls, txt = ("b-ok" if c.get("args_match") else "b-warn",
                            "工具一致" + ("·参数一致" if c.get("args_match")
                                          else "·参数近似"))
            else:
                cls, txt = "b-err", "工具不一致"
        else:
            sim = c.get("similarity", 0)
            cls = "b-ok" if sim >= 0.6 else ("b-warn" if sim >= 0.35
                                             else "b-err")
            txt = f"文本相似 {sim}"
        return cls, txt
    if st == "skipped":
        return "b-skip", "跳过（无可删段）"
    return "b-err", "错误"


def bars_html(r):
    """A/B/C 命中 vs 重算 + 删除量条形图。"""
    a, b, c = r.get("arm_A"), r.get("arm_B"), r.get("arm_C")
    rows = []

    def hit_bar(label, cached, prompt):
        if not prompt:
            return
        pct = min(100, round(100 * (cached or 0) / prompt))
        rows.append(
            f'<div class="bar-row"><div class="bar-label">{esc(label)}</div>'
            f'<div class="bar-track">'
            f'<div class="bar-hit" style="width:{pct}%"></div>'
            f'<div class="bar-miss" style="width:{100 - pct}%"></div>'
            f'</div><div class="bar-num">{cached}/{prompt} '
            f'({pct}%)</div></div>')

    if a:
        hit_bar("A 不删·提问轮", a.get("cached"), a.get("prompt"))
    if c and c.get("prompt"):
        hit_bar("C 无插件·手动裁剪", c.get("cached"), c.get("prompt"))
    if b:
        hit_bar("B 插件·删除当轮", b.get("cached"), b.get("prompt"))
        hit_bar("B 注入轮(复用A缓存)", b.get("inject_cached"),
                a.get("prompt"))
        del_tok = b.get("deleted_tokens", 0)
        if del_tok:
            rows.append(
                f'<div class="bar-row"><div class="bar-label">'
                f'删除 token（会话缩短）</div>'
                f'<div class="bar-track">'
                f'<div class="bar-del" style="width:100%"></div></div>'
                f'<div class="bar-num">{del_tok}</div></div>')
    return "".join(rows)


def file_html(r, idx):
    cls, txt = verdict_badge(r)
    a, b, c = r.get("arm_A"), r.get("arm_B"), r.get("arm_C")
    parts = [f'<div class="file"><h3>#{idx} {esc(r["file"])}'
             f'<span class="badge {cls}">{esc(txt)}</span></h3>']
    parts.append(f'<div class="meta">tool_result 共 '
                 f'{r.get("tool_results_total", "?")} 个 · 保留最近 '
                 f'{r.get("keep_recent", "?")} · 删除 '
                 f'{r.get("deletable_count", 0)} 段'
                 f'{"" if r.get("status") == "ok" else " · " + esc((r.get("reason") or r.get("error") or "")[:90])}'
                 f'</div>')
    if r.get("status") == "ok" and a and b:
        head = ('<tr><th></th><th>A 不删除</th><th>B 插件删除</th>'
                + ('<th>C 无插件基线</th>' if c and c.get("prompt")
                   else '') + '</tr>')
        rows = [head,
                f'<tr><td>提问轮 prompt / 命中</td>'
                f'<td>{a["prompt"]} / {a["cached"]}</td>'
                f'<td>{b["prompt"]} / {b["cached"]}</td>'
                + (f'<td>{c["prompt"]} / {c["cached"]}</td>'
                   if c and c.get("prompt") else '') + '</tr>',
                f'<tr><td>重算 token</td><td>{a["recomputed"]}</td>'
                f'<td>{b["recomputed"]}</td>'
                + (f'<td>{c["recomputed"]}</td>'
                   if c and c.get("prompt") else '') + '</tr>',
                f'<tr><td>生成耗时</td><td>{a["gen_s"]}s</td>'
                f'<td>{b["gen_s"]}s（含手术 {b["surgery_ms"]}ms）</td>'
                + (f'<td>{c["gen_s"]}s</td>' if c and c.get("prompt")
                   else '') + '</tr>',
                f'<tr><td>回答判定</td>'
                f'<td colspan="3">{esc(json.dumps(r["compare"], ensure_ascii=False))}'
                f'</td></tr></table>']
        parts.append("".join(rows))
        if c and c.get("prompt") and c.get("cached") is not None:
            gain = (b["cached"] or 0) - (c["cached"] or 0)
            saved = (c.get("recomputed", 0) - b.get("recomputed", 0))
            parts.append(
                f'<div class="meta"><b>插件净收益</b>：命中 +{gain} tok'
                f'（{(b["cached"] or 0) / max(1, b["prompt"]):.0%} vs '
                f'{(c["cached"] or 0) / max(1, c["prompt"]):.0%}）'
                f'　重算节省 {saved} tok</div>')
        parts.append(bars_html(r))
        parts.append(
            f'<div class="qbox"><div class="qh">提问（该轨迹的原始用户问题）'
            f'</div><pre>{esc(r.get("question", ""))}</pre></div>')
        parts.append(
            f'<div class="ans">'
            f'<div class="box"><div class="hd hd-a">A · 不删除的回答</div>'
            f'<pre>{esc(a["reply"])}</pre></div>'
            f'<div class="box"><div class="hd hd-b">'
            f'B · 插件删除{b["deleted_tokens"]}tok 后的回答</div>'
            f'<pre>{esc(b["reply"])}</pre></div>'
            + (f'<div class="box"><div class="hd hd-c">'
               f'C · 无插件手动裁剪后的回答</div>'
               f'<pre>{esc(c.get("reply", ""))}</pre></div>'
               if c else
               '<div class="box"><div class="hd hd-c">C · 未执行</div>'
               '<pre></pre></div>') + '</div>')
        refc = r.get("ref_compare") or {}
        if refc:
            parts.append(
                '<div class="meta">参考（与生产录制答案对比）：'
                f'A {esc(json.dumps(refc.get("A_vs_prod"), ensure_ascii=False))}'
                f'　B {esc(json.dumps(refc.get("B_vs_prod"), ensure_ascii=False))}'
                '</div>')
    elif a:
        parts.append(
            f'<div class="meta">A 基线已生成（prompt {a["prompt"]} / 命中 '
            f'{a["cached"]}）；B 臂未执行</div>')
        parts.append(
            f'<div class="qbox"><div class="qh">提问（该轨迹的原始用户问题）'
            f'</div><pre>{esc(r.get("question", ""))}</pre></div>')
        parts.append(
            f'<div class="ans"><div class="box">'
            f'<div class="hd hd-a">A · 不删除的回答</div>'
            f'<pre>{esc(a["reply"])}</pre></div>'
            f'<div class="box"><div class="hd" '
            f'style="background:#8a8fa3">B · 跳过</div>'
            f'<pre>{esc(r.get("reason") or "")}</pre></div></div>')
    parts.append("</div>")
    return "".join(parts)


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "results_real"
    rp = os.path.join(d, "real_report.json")
    if not os.path.exists(rp):
        raise SystemExit(f"未找到 {rp}（先运行 real_scenario_test.py）")
    data = json.load(open(rp, encoding="utf-8"))
    agg, results = data.get("aggregate", {}), data.get("results", [])
    ok = [r for r in results if r.get("status") == "ok"]

    cards = [
        (agg.get("files", len(results)), "轨迹文件"),
        (f"{agg.get('ok', 0)}/{agg.get('files', 0)}", "A/B 对照成功"),
        (agg.get("total_deleted_segments", 0), "删除段数"),
        (agg.get("total_deleted_tokens", 0), "删除 token（会话缩短）"),
        (f"{agg.get('total_surgery_ms', 0)}ms", "手术总耗时"),
    ]
    if ok:
        cards += [
            (f"{agg.get('avg_hit_rate_A', 0):.0%}", "A 不删除 平均命中"),
            (f"{agg.get('avg_hit_rate_B', 0):.0%}", "B 插件删除 平均命中"),
            (f"{agg.get('avg_hit_rate_C', 0):.0%}", "C 无插件 平均命中")
            if "avg_hit_rate_C" in agg else ("—", "C 无插件 平均命中"),
        ]
        pb = agg.get("plugin_benefit") or {}
        if pb:
            cards += [
                (f"+{pb.get('hit_gain', 0):.0%}", "插件净收益：命中率提升"),
                (f"{pb.get('recompute_saved_total', 0)}", "插件净收益：重算节省 tok"),
            ]
        cards.append(
            (f"{agg.get('avg_recomputed_A', 0)}→{agg.get('avg_recomputed_B', 0)}",
             "平均重算 token A→B"))
    cards_html = "".join(f'<div class="card"><div class="v">{esc(v)}</div>'
                         f'<div class="k">{esc(k)}</div></div>'
                         for v, k in cards)

    # 收益汇总条形图（各文件 B 删除量 / 命中率）
    gain_rows = []
    max_del = max([((r.get("arm_B") or {}).get("deleted_tokens", 0))
                   for r in results] or [1]) or 1
    for r in ok:
        b = r["arm_B"]
        del_tok = b.get("deleted_tokens", 0)
        gain_rows.append(
            f'<div class="bar-row"><div class="bar-label">'
            f'{esc(r["file"][:24])}</div>'
            f'<div class="bar-track">'
            f'<div class="bar-del" style="width:{round(100 * del_tok / max_del)}">'
            f'</div></div><div class="bar-num">{del_tok} tok</div></div>')
    gain_html = ("".join(gain_rows) if gain_rows
                 else '<div class="meta">无删除发生（所有轨迹 tool_result '
                      '数 ≤ keep_recent）</div>')

    files_html = "".join(file_html(r, i + 1)
                         for i, r in enumerate(results))
    verdicts = json.dumps(agg.get("verdicts", {}), ensure_ascii=False)

    page = f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>Cache Edit 真实场景测试报告</title><style>{CSS}</style></head>
<body><div class="wrap">
<h1>Cache Edit 真实场景测试报告</h1>
<div class="meta">时间 {esc(data.get('ts', ''))} · 策略 保留最近
{esc(data.get('keep_recent', '?'))} 个 tool_result · 生成上限
{('不限制' if not data.get('gen_tokens') else str(data.get('gen_tokens')) + ' tok')} · 总耗时 {esc(data.get('total_s', '?'))}s
· A/B 判定分布 {esc(verdicts)}</div>
<h2>总览</h2><div class="cards">{cards_html}</div>
<h2>删除收益（每条轨迹删除的 token / 会话缩短量）</h2>{gain_html}
<h2>逐轨迹详情（A/B 回答对照）</h2>{files_html}
<div class="footer">cache-edit-plugin real scenario report ·
self-contained html</div>
</div></body></html>"""

    out = os.path.join(d, "real_report.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"可视化报告: {out}（浏览器打开；无外部依赖）")


if __name__ == "__main__":
    main()
