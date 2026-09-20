#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""滑动窗口删除测试：真实 agent 节奏（逐轮回放 + 边走边删）vs 终态批删。

动机：真实 agent 每轮产生新 tool_result，删除应随会话进行（滑动窗口：
存活数超过 K 就删最老的），而不是终态一次性批删。增量删除每条缝之后
都有"愈合轮"（下一轮重算尾部、注册完整新链），缺口不累积；批删的
链式传导损失（~0.4 块/段）会一次爆发。

每文件三臂（同一多轮消息形态，逐轮 max_tokens=1 回放 + 终态真生成）：
  A 基线：逐轮回放（无删除）→ 提问（原始问题）
  B 滑窗：逐轮回放 + 每轮滑窗删除（保留最近 K 个 tool_result）→ 提问
  C 批删：复用 A 的回放链 → 提问时一次性删除（同 keep-K 策略）
        （= real_scenario_test 的 B 臂，用于同场对比）

核心指标：
  - B 的逐轮命中率（删除轮 dip、下一轮恢复 = 愈合证据）
  - B vs C 的全会话总重算（滑窗摊销 vs 批删爆发）
  - A/B/C 回答三方对比

用法：
  python3 sliding_window_test.py traj_folder/ --keep-recent 5 --out-dir results_sw
  python3 sliding_window_test.py traj_folder/ --dry-run
"""
import argparse
import glob
import html
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay_trajectory import (  # noqa: E402
    _serialize_assistant, _serialize_tool_result, _tools_text, load_records)
from precision_test import compare_answers           # noqa: E402
from precision_test_serve import chat                 # noqa: E402

GEN = int(os.environ.get("GEN_TOKENS", "2048"))


# ---------------- 轨迹 → 多轮 serve 消息（同 test_agent_flow 形态）----------------
def system_text(record):
    req = record.get("request", {})
    s = req.get("system", "")
    sys_txt = s if isinstance(s, str) else \
        "\n".join(b.get("text", "") for b in s or [])
    if req.get("tools"):
        sys_txt += "\n\n" + _tools_text(req["tools"])
    return sys_txt


def tool_refs(record):
    out, seen = [], set()
    for i, m in enumerate(record["request"]["messages"]):
        c = m.get("content")
        if not isinstance(c, list):
            continue
        for b in c:
            if b.get("type") == "tool_result" and b.get("tool_use_id"):
                tid = b["tool_use_id"]
                if tid not in seen:
                    seen.add(tid)
                    out.append((tid, i))
    return out


def build_msgs(record, upto, drop_ids=None):
    """messages[:upto] → (serve messages, labels)。段尾统一 \\n 保证删后对齐。
    labels = 全部存活 tool_result（每轮重新声明，保持链注册连续性）。"""
    drop = set(drop_ids or [])
    out = [{"role": "system", "content": record["_system"]}]
    labels = []
    for m in record["request"]["messages"][:upto]:
        if m["role"] == "assistant":
            out.append({"role": "assistant",
                        "content": _serialize_assistant(m)})
            continue
        c = m.get("content")
        if isinstance(c, str):
            out.append({"role": m["role"], "content": c + "\n"})
            continue
        segs = []
        for b in c or []:
            t = b.get("type")
            if t == "tool_result":
                tid = b.get("tool_use_id")
                if tid in drop:
                    continue
                txt = _serialize_tool_result(b) + "\n"
                segs.append(txt)
                labels.append({"cache_reference": tid, "content": txt})
            elif t == "text":
                segs.append(b.get("text", "") + "\n")
        if segs:
            out.append({"role": m["role"], "content": "".join(segs)})
    return out, labels


def get_question(record):
    msgs = record["request"]["messages"]
    c0 = msgs[0].get("content") if msgs else None
    if isinstance(c0, str):
        texts = [c0]
    else:
        texts = [b.get("text", "") for b in c0 or []
                 if b.get("type") == "text"]
    return texts[-1].strip() if texts else ""


def usage_of(r):
    return r.get("usage", {}) or {}


def reply_text(r):
    try:
        return r["choices"][0]["message"]["content"] or ""
    except Exception:
        return ""


def sliding_deletions(visible_prev, visible_now, dropped, keep):
    """滑窗策略：本轮可删的段（只能删上一轮已注册的）。

    新到达的 tool_result 本轮还没注册进链（链是上一轮请求注册的），
    不可删——否则 404。政策目标：本轮结束后存活数 ≤ keep。
    """
    registered = [t for t in visible_prev if t not in dropped]
    arrivals = [t for t in visible_now if t not in visible_prev]
    to_del, live_reg = [], list(registered)
    while live_reg and len(live_reg) + len(arrivals) > keep:
        to_del.append(live_reg.pop(0))
    return to_del


# ---------------- 回放 ----------------
def replay(base, record, n_turns, keep, sliding, ck, tag):
    """逐轮回放。sliding=True：每轮按滑窗策略内联删除（仅删已注册段）。
    返回 (turns 指标列表, dropped 集合)。"""
    refs = record["_refs"]
    dropped, turns = set(), []
    prev_upto = 0
    for i in range(1, n_turns + 1):
        upto = 2 * i - 1
        visible_now = [tid for tid, idx in refs if idx < upto]
        visible_prev = [tid for tid, idx in refs if idx < prev_upto]
        to_del = sliding_deletions(visible_prev, visible_now, dropped,
                                   keep) if sliding else []
        msgs, labels = build_msgs(record, upto,
                                  drop_ids=dropped | set(to_del))
        edits = [{"type": "delete", "cache_reference": t}
                 for t in to_del] or None
        t0 = time.time()
        st, r = chat(base, msgs, labels=labels or None, edits=edits,
                     max_tokens=1)
        dt = round(time.time() - t0, 1)
        if st != 200:
            ck and ck(f"{tag}t{i} HTTP {st}", False)
            turns.append({"err": st})
            prev_upto = upto
            continue
        u = usage_of(r)
        turns.append({"turn": i, "prompt": u.get("prompt_tokens"),
                      "cached": u.get("cached_tokens") or 0,
                      "deleted": u.get("cache_deleted_input_tokens", 0),
                      "deleted_segs": len(to_del),
                      "surgery_ms": round(sum(d.get("surgery_ms", 0)
                                              for d in u.get("deleted", [])),
                                          1),
                      "s": dt})
        dropped |= set(to_del)
        if ck:
            ck(f"{tag}t{i} 200", True)
        prev_upto = upto
    return turns, dropped


def ask(base, record, upto, dropped, question, gen, extra_dels=None):
    """终态提问。extra_dels：滑窗在提问轮补删的段（并行到达场景的余量）。"""
    drop_all = set(dropped) | set(extra_dels or [])
    msgs, labels = build_msgs(record, upto, drop_ids=drop_all)
    edits = [{"type": "delete", "cache_reference": t}
             for t in (extra_dels or [])] or None
    st, r = chat(base, msgs + [{"role": "user", "content": question}],
                 labels=labels or None, edits=edits, max_tokens=gen)
    if st != 200:
        return {"err": st, "body": json.dumps(r, ensure_ascii=False)[:200]}
    u = usage_of(r)
    return {"reply": reply_text(r), "prompt": u.get("prompt_tokens"),
            "cached": u.get("cached_tokens") or 0,
            "recomputed": (u.get("prompt_tokens") or 0)
            - (u.get("cached_tokens") or 0),
            "deleted": u.get("cache_deleted_input_tokens", 0)}


# ---------------- 单文件 ----------------
def run_one(base, path, keep, gen):
    records = load_records(path)
    if not records:
        return {"file": os.path.basename(path), "status": "empty"}
    record = records[-1]
    record["_system"] = system_text(record)
    record["_refs"] = tool_refs(record)
    q = get_question(record)
    n_msgs = len(record["request"]["messages"])
    n_turns = (n_msgs + 1) // 2
    result = {"file": os.path.basename(path),
              "records": len(records), "turns": n_turns,
              "tool_results_total": len(record["_refs"]),
              "keep_recent": keep, "question": q}
    if not q:
        result["status"] = "error"
        result["error"] = "无法提取原始问题"
        return result
    if len(record["_refs"]) <= keep:
        result["status"] = "skipped"
        result["reason"] = (f"tool_result 共 {len(record['_refs'])} 个 "
                            f"≤ keep={keep}，滑窗不会触发删除")
        return result
    errs = []

    def ck(what, ok):
        if not ok:
            errs.append(what)

    # ---- 臂 A：回放（无删除）+ 提问 ----
    turns_a, _ = replay(base, record, n_turns, keep, False, ck, "A-")
    a = ask(base, record, n_msgs, set(), q, gen)
    if "err" in a or errs:
        result["status"] = "error"
        result["error"] = f"{errs} {a.get('body', '')}"
        return result
    # ---- 臂 C：批删（A 的链上一次删完再问）----
    batch_drop = {tid for tid, _ in record["_refs"][:-keep]}
    c = ask(base, record, n_msgs, batch_drop, q, gen)
    # ---- 臂 B：滑窗回放 + 提问（含并行到达余量的补删）----
    turns_b, dropped_b = replay(base, record, n_turns, keep, True, ck, "B-")
    all_refs = [tid for tid, _ in record["_refs"]]
    live_b = [t for t in all_refs if t not in dropped_b]
    ask_dels = live_b[:-keep] if len(live_b) > keep else []
    b = ask(base, record, n_msgs, dropped_b, q, gen, extra_dels=ask_dels)
    if "err" in b or errs:
        result["status"] = "error"
        result["error"] = f"{errs} {b.get('body', '')}"
        return result

    def miss(t):
        return (t.get("prompt") or 0) - (t.get("cached") or 0)

    ra = sum(miss(t) for t in turns_a if "err" not in t)
    rb = sum(miss(t) for t in turns_b if "err" not in t)
    sw_del = sum(t.get("deleted", 0) for t in turns_b if "err" not in t) \
        + b.get("deleted", 0)
    sw_segs = sum(t.get("deleted_segs", 0)
                  for t in turns_b if "err" not in t) + len(ask_dels)
    result.update({
        "status": "ok",
        "arm_A": {**a, "replay_recompute": ra,
                  "total_recompute": ra + a["recomputed"]},
        "arm_B": {**b, "replay_recompute": rb,
                  "replay_deleted": sum(t.get("deleted", 0)
                                        for t in turns_b if "err" not in t),
                  "replay_surgery_ms": sum(t.get("surgery_ms", 0)
                                           for t in turns_b
                                           if "err" not in t),
                  "ask_deleted": b.get("deleted", 0),
                  "total_recompute": rb + b["recomputed"]},
        "arm_C": {**c, "total_recompute": ra + c.get("recomputed", 0)},
        "turns_A": turns_a, "turns_B": turns_b,
        "sw_del_tokens": sw_del,
        "sw_del_segs": sw_segs,
    })
    result["compare_AB"] = compare_answers(a["reply"], b["reply"])
    result["compare_AC"] = compare_answers(a["reply"], c.get("reply", ""))
    return result


# ---------------- 汇总 / 输出 ----------------
def summarize(results):
    ok = [r for r in results if r.get("status") == "ok"]
    agg = {"files": len(results), "ok": len(ok),
           "skipped": sum(1 for r in results
                          if r.get("status") == "skipped"),
           "error": sum(1 for r in results
                        if r.get("status") in ("error", "empty"))}
    if ok:
        agg["avg_total_recompute"] = {
            arm: round(sum(r[arm]["total_recompute"] for r in ok) / len(ok))
            for arm in ("arm_A", "arm_B", "arm_C")}
        agg["avg_ask_hit"] = {
            arm: round(sum(
                (r[arm]["cached"] / r[arm]["prompt"])
                for r in ok if r[arm].get("prompt")) / len(ok), 3)
            for arm in ("arm_A", "arm_B", "arm_C")}
        agg["sw_vs_batch_saved"] = round(
            sum(r["arm_C"]["total_recompute"] - r["arm_B"]["total_recompute"]
                for r in ok) / len(ok))
        # 愈合证据：删除轮 vs 下一轮命中率
        dip, heal = [], []
        for r in ok:
            for i, t in enumerate(r["turns_B"]):
                if "err" in t or not t.get("prompt"):
                    continue
                if t.get("deleted_segs"):
                    dip.append(t["cached"] / t["prompt"])
                    if i + 1 < len(r["turns_B"]):
                        nt = r["turns_B"][i + 1]
                        if "err" not in nt and nt.get("prompt"):
                            heal.append(nt["cached"] / nt["prompt"])
        if dip:
            agg["hit_on_delete_turn"] = round(sum(dip) / len(dip), 3)
            agg["hit_on_next_turn"] = round(sum(heal) / len(heal), 3) \
                if heal else None
    return agg


CSS = """body{font-family:-apple-system,'Segoe UI','Microsoft YaHei',sans-serif;
margin:0;background:#f5f6f8;color:#1a1a2e}
.wrap{max-width:1200px;margin:0 auto;padding:24px}
h1{font-size:22px}h2{font-size:17px;margin:32px 0 12px;border-left:4px solid #4a6cf7;padding-left:10px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:16px 0}
.card{background:#fff;border-radius:10px;padding:14px 16px;box-shadow:0 1px 4px rgba(0,0,0,.08)}
.card .v{font-size:22px;font-weight:700;color:#4a6cf7}.card .k{font-size:12px;color:#666;margin-top:2px}
.file{background:#fff;border-radius:12px;margin:18px 0;padding:18px 20px;box-shadow:0 1px 4px rgba(0,0,0,.08)}
.file h3{margin:0 0 6px;font-size:16px}
table{border-collapse:collapse;font-size:13px;margin:8px 0;width:100%}
td,th{border:1px solid #e3e5ea;padding:4px 10px;text-align:left}th{background:#f0f2f7}
.turnbar{display:inline-block;height:10px;background:#4a6cf7;border-radius:2px;vertical-align:middle}
.turnbar.del{background:#d94848}
.ans{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px;margin-top:10px}
@media(max-width:900px){.ans{grid-template-columns:1fr}}
.ans .box{border:1px solid #e3e5ea;border-radius:8px;overflow:hidden}
.ans .hd{padding:6px 12px;font-size:12px;font-weight:600;color:#fff}
.hd-a{background:#5b7c99}.hd-b{background:#2e9e5b}.hd-c{background:#b0653a}
.ans pre{margin:0;padding:12px;max-height:340px;overflow:auto;font-size:12.5px;white-space:pre-wrap;word-break:break-word}
.meta{font-size:12.5px;color:#555;margin:4px 0}
.qbox{border:1px solid #d7dce8;border-left:4px solid #4a6cf7;background:#f4f6fd;border-radius:8px;margin-top:10px;overflow:hidden}
.qbox .qh{padding:5px 12px;font-size:12px;font-weight:600;color:#4a6cf7}
.qbox pre{margin:0;padding:10px 12px;font-size:13px;white-space:pre-wrap;word-break:break-word;background:#fff}"""


def esc(s):
    return html.escape(str(s if s is not None else ""))


def render_html(data, out_path):
    agg, results = data.get("aggregate", {}), data.get("results", [])
    cards = [(agg.get("files", 0), "轨迹文件"),
             (f"{agg.get('ok', 0)}/{agg.get('files', 0)}", "三臂成功"),
             (agg.get("avg_ask_hit", {}).get("arm_A", 0), "A 提问命中"),
             (agg.get("avg_ask_hit", {}).get("arm_B", 0), "B 滑窗提问命中"),
             (agg.get("avg_ask_hit", {}).get("arm_C", 0), "C 批删提问命中"),
             (agg.get("avg_total_recompute", {}).get("arm_B", 0), "B 全程重算 tok"),
             (agg.get("avg_total_recompute", {}).get("arm_C", 0), "C 全程重算 tok"),
             (f"{agg.get('sw_vs_batch_saved', 0)}", "滑窗 vs 批删 每条节省 tok")]
    if agg.get("hit_on_delete_turn") is not None:
        cards.append((f"{agg['hit_on_delete_turn']}→{agg.get('hit_on_next_turn')}",
                      "删除轮→下一轮命中（愈合）"))
    cards_html = "".join(
        f'<div class="card"><div class="v">{esc(v)}</div>'
        f'<div class="k">{esc(k)}</div></div>' for v, k in cards)
    files_html = []
    for idx, r in enumerate(results):
        if r.get("status") != "ok":
            files_html.append(
                f'<div class="file"><h3>#{idx + 1} {esc(r["file"])}'
                f'<span class="meta"> · {esc(r.get("status"))} '
                f'{esc((r.get("reason") or r.get("error") or "")[:80])}'
                f'</span></h3></div>')
            continue
        rows = []
        maxp = max([t.get("prompt") or 1 for t in r["turns_B"]] or [1])
        for t in r["turns_B"]:
            if "err" in t:
                rows.append(f'<tr><td>{t.get("turn")}</td>'
                            f'<td colspan="5">HTTP {t["err"]}</td></tr>')
                continue
            pct = min(100, round(100 * (t.get("cached") or 0)
                                 / max(1, t.get("prompt") or 1)))
            w = max(2, round(100 * (t.get("prompt") or 0) / maxp))
            cls = "turnbar del" if t.get("deleted_segs") else "turnbar"
            del_cell = ""
            if t.get("deleted_segs"):
                del_cell = f'{t["deleted"]} / {t["deleted_segs"]}段'
            rows.append(
                f'<tr><td>t{t["turn"]}</td>'
                f'<td><span class="{cls}" style="width:{w * 3}px"></span></td>'
                f'<td>{t.get("prompt")}</td><td>{t.get("cached")} '
                f'({pct}%)</td>'
                f'<td>{del_cell}</td>'
                f'<td>{t.get("surgery_ms") or ""}</td></tr>')
        a, b, c = r["arm_A"], r["arm_B"], r["arm_C"]
        files_html.append(f"""
<div class="file"><h3>#{idx + 1} {esc(r["file"])}（{r["turns"]} 轮，
tool_result {r["tool_results_total"]} 个，滑窗删
{r["sw_del_segs"]} 段/{r["sw_del_tokens"]} tok）</h3>
<table><tr><th></th><th>A 基线</th><th>B 滑窗</th><th>C 批删</th></tr>
<tr><td>提问 命中/重算</td><td>{a["cached"]}/{a["recomputed"]}</td>
<td>{b["cached"]}/{b["recomputed"]}</td><td>{c["cached"]}/{c["recomputed"]}</td></tr>
<tr><td>全程总重算（回放+提问）</td><td>{a["total_recompute"]}</td>
<td>{b["total_recompute"]}</td><td>{c["total_recompute"]}</td></tr>
<tr><td>A/B·A/C 回答判定</td>
<td colspan="3">AB {esc(json.dumps(r["compare_AB"], ensure_ascii=False))}
　AC {esc(json.dumps(r["compare_AC"], ensure_ascii=False))}</td></tr></table>
<h2 style="margin:14px 0 6px">B 滑窗逐轮（红条=发生删除的轮）</h2>
<table><tr><th>轮</th><th></th><th>prompt</th><th>命中</th>
<th>删除 tok</th><th>手术 ms</th></tr>{''.join(rows)}</table>
<div class="qbox"><div class="qh">提问（原始用户问题）</div>
<pre>{esc(r.get("question", ""))}</pre></div>
<div class="ans">
<div class="box"><div class="hd hd-a">A · 不删除</div><pre>{esc(a["reply"])}</pre></div>
<div class="box"><div class="hd hd-b">B · 滑窗删除</div><pre>{esc(b["reply"])}</pre></div>
<div class="box"><div class="hd hd-c">C · 批删</div><pre>{esc(c["reply"])}</pre></div>
</div></div>""")
    page = f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>滑动窗口 vs 批删 测试报告</title><style>{CSS}</style></head>
<body><div class="wrap"><h1>滑动窗口删除 vs 终态批删（真实 agent 节奏）</h1>
<div class="meta">策略 保留最近 {esc(data.get('keep_recent', '?'))} 个
tool_result · 生成上限 {('不限制' if not data.get('gen_tokens')
else str(data.get('gen_tokens')) + ' tok')}</div>
<h2>总览</h2><div class="cards">{cards_html}</div>
<h2>逐轨迹</h2>{''.join(files_html)}</div></body></html>"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(page)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--keep-recent", type=int,
                    default=int(os.environ.get("KEEP_RECENT", "5")))
    ap.add_argument("--gen-tokens", type=int, default=GEN)
    ap.add_argument("--out-dir", default="results_sw")
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.data, "*.json"))) + \
        sorted(glob.glob(os.path.join(args.data, "*.jsonl"))) \
        if os.path.isdir(args.data) else [args.data]
    if args.max_files:
        paths = paths[:args.max_files]
    if not paths:
        raise SystemExit(f"未找到轨迹文件：{args.data}")

    if args.dry_run:
        for p in paths:
            records = load_records(p)
            if not records:
                print(f"== {os.path.basename(p)}: 空文件/解析失败")
                continue
            r = records[-1]
            r["_system"] = system_text(r)
            r["_refs"] = tool_refs(r)
            print(f"== {os.path.basename(p)}: {len(records)} records, "
                  f"{(len(r['request']['messages']) + 1) // 2} 轮, "
                  f"tool_result {len(r['_refs'])} 个, "
                  f"问题 {len(get_question(r))}c"
                  + ("  [跳过：≤keep]" if len(r["_refs"]) <= args.keep_recent
                     else ""))
        return

    import urllib.request
    try:
        with urllib.request.urlopen(
                args.base_url + "/v1/cache/edit/health", timeout=5) as r:
            assert r.status == 200
    except Exception:
        raise SystemExit(f"serve not reachable at {args.base_url}")

    os.makedirs(args.out_dir, exist_ok=True)
    results = []
    t0 = time.time()
    for i, p in enumerate(paths):
        print(f"\n[{i + 1}/{len(paths)}] {os.path.basename(p)}", flush=True)
        try:
            r = run_one(args.base_url, p, args.keep_recent, args.gen_tokens)
        except Exception as e:
            r = {"file": os.path.basename(p), "status": "error",
                 "error": repr(e)}
        results.append(r)
        if r.get("status") == "ok":
            a, b, c = r["arm_A"], r["arm_B"], r["arm_C"]
            print(f"   全程重算 A={a['total_recompute']} "
                  f"B(滑窗)={b['total_recompute']} "
                  f"C(批删)={c['total_recompute']}   "
                  f"提问命中 A={a['cached']}/{a['prompt']} "
                  f"B={b['cached']}/{b['prompt']} "
                  f"C={c['cached']}/{c['prompt']}", flush=True)
        else:
            print(f"   [{r.get('status')}] "
                  f"{(r.get('reason') or r.get('error') or '')[:120]}",
                  flush=True)

    agg = summarize(results)
    out = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"),
           "keep_recent": args.keep_recent, "gen_tokens": args.gen_tokens,
           "aggregate": agg, "results": results,
           "total_s": round(time.time() - t0)}
    with open(os.path.join(args.out_dir, "sw_report.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    render_html(out, os.path.join(args.out_dir, "sw_report.html"))
    print(f"\n报告: {args.out_dir}/sw_report.json + sw_report.html "
          f"({round(time.time() - t0)}s)", flush=True)


if __name__ == "__main__":
    main()
