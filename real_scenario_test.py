#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""真实场景批量测试：轨迹文件夹 → 每条轨迹"删除 vs 不删除"A/B 对照 + 收益指标。

删除策略（当前未定，代用）：**保留最近 K 个 tool_result**（--keep-recent，
默认 5），其余全删（历史多段中段删除，最狠情形）。

每条轨迹（一个文件，取最后一条记录的终态）：
  提取：伪 JSON 修复解析 → messages/tools/system → 打标块组装
        （旧 tool_result → cache_reference，保留段转纯文本）
  臂 A（不删除）：注入（max_tokens=1）→ 问原始问题（真生成）
  臂 B（删除）  ：注入（命中 A 缓存，很快）→ 内联删除旧 tool_result
                  + 问同一问题（真生成，被测对象）
  对比：tool_call 比工具名+参数（客观）；纯文本比相似度；另与生产录制答案参考对比。

产出：out/real_report.json（原始数据）+ real_report.txt（控制台汇总）
可视化：python3 visualize_real_results.py out/  → out/real_report.html

用法：
  python3 real_scenario_test.py traj_folder/ --keep-recent 5 --out-dir results_real
  python3 real_scenario_test.py traj_folder/ --dry-run     # 只解析/组装，不调服务
"""
import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay_trajectory import load_records                    # noqa: E402
from precision_test import assemble, compare_answers          # noqa: E402
from precision_test_serve import build_msgs, chat             # noqa: E402


def file_label(r):
    b = r.get("arm_B") or {}
    return b.get("deleted_tokens", 0)


def run_one(base, path, keep_recent, gen_tokens, window):
    records = load_records(path)
    if not records:
        return {"file": os.path.basename(path), "status": "empty"}
    plan = assemble(records[-1], keep_recent, reask=True)
    msgs, labels, q = build_msgs(plan)
    result = {
        "file": os.path.basename(path),
        "records": len(records),
        "tool_results_total": plan["tool_results_total"],
        "keep_recent": keep_recent,
        "question": q[:200],
        "deletable_count": len(plan["deletable_refs"]),
    }
    if not q:
        result["status"] = "error"
        result["error"] = "无法提取原始问题（首消息无文本块）"
        return result

    # ---- 臂 A：不删除 ----
    t0 = time.time()
    st, r_inj = chat(base, msgs, labels=labels, max_tokens=1)
    t_inj = round(time.time() - t0, 1)
    if st != 200:
        result["status"] = "error"
        result["error"] = f"臂 A 注入失败 HTTP {st}: " \
                          f"{json.dumps(r_inj, ensure_ascii=False)[:200]}"
        return result
    t0 = time.time()
    st, ra = chat(base, msgs + [{"role": "user", "content": q}],
                  labels=labels, max_tokens=gen_tokens)
    dt_a = round(time.time() - t0, 1)
    if st != 200:
        result["status"] = "error"
        result["error"] = f"臂 A 生成失败 HTTP {st}: " \
                          f"{json.dumps(ra, ensure_ascii=False)[:200]}"
        return result
    ua = ra.get("usage", {})
    result["arm_A"] = {
        "reply": ra["choices"][0]["message"]["content"],
        "prompt": ua.get("prompt_tokens"),
        "cached": ua.get("cached_tokens") or 0,
        "recomputed": (ua.get("prompt_tokens") or 0) - (ua.get("cached_tokens") or 0),
        "inject_cached": r_inj.get("usage", {}).get("cached_tokens") or 0,
        "inject_s": t_inj, "gen_s": dt_a,
    }

    # ---- 臂 B：删除（保留最近 keep_recent 个）----
    if not plan["deletable_refs"]:
        result["status"] = "skipped"
        result["reason"] = (f"无可删 tool_result（共 "
                            f"{plan['tool_results_total']} 个 ≤ "
                            f"keep_recent={keep_recent}，不触发删除）")
        result["compare"] = None
        return result
    t0 = time.time()
    st, rb_inj = chat(base, msgs, labels=labels, max_tokens=1)
    t_inj_b = round(time.time() - t0, 1)
    if st != 200:
        result["status"] = "error"
        result["error"] = f"臂 B 注入失败 HTTP {st}"
        return result
    msgs_b, labels_b, _ = build_msgs(plan, drop_refs=plan["deletable_refs"])
    edits = [{"type": "delete", "cache_reference": r}
             for r in plan["deletable_refs"]]
    t0 = time.time()
    st, rb = chat(base, msgs_b + [{"role": "user", "content": q}],
                  labels=labels_b, edits=edits, max_tokens=gen_tokens,
                  window=window)
    dt_b = round(time.time() - t0, 1)
    if st != 200:
        result["status"] = "error"
        result["error"] = f"臂 B 删除+生成失败 HTTP {st}: " \
                          f"{json.dumps(rb, ensure_ascii=False)[:300]}"
        return result
    ub = rb.get("usage", {})
    dl = ub.get("deleted", [])
    result["arm_B"] = {
        "reply": rb["choices"][0]["message"]["content"],
        "prompt": ub.get("prompt_tokens"),
        "cached": ub.get("cached_tokens") or 0,
        "recomputed": (ub.get("prompt_tokens") or 0) - (ub.get("cached_tokens") or 0),
        "inject_cached": rb_inj.get("usage", {}).get("cached_tokens") or 0,
        "inject_s": t_inj_b, "gen_s": dt_b,
        "deleted_tokens": ub.get("cache_deleted_input_tokens", 0),
        "deleted_segments": len(dl),
        "surgery_ms": round(sum(d.get("surgery_ms", 0) for d in dl), 1),
        "blocks_injected": sum(d.get("blocks_injected", 0) for d in dl),
        "deleted_detail": [{"ref": d.get("cache_reference"),
                            "tokens": d.get("tokens"),
                            "surgery_ms": d.get("surgery_ms")}
                           for d in dl],
    }
    result["status"] = "ok"
    result["compare"] = compare_answers(result["arm_A"]["reply"],
                                        result["arm_B"]["reply"])
    result["ref_compare"] = {
        "A_vs_prod": compare_answers(result["arm_A"]["reply"],
                                     plan["ref_answer"]),
        "B_vs_prod": compare_answers(result["arm_B"]["reply"],
                                     plan["ref_answer"])}
    return result


def summarize(results):
    ok = [r for r in results if r.get("status") == "ok"]
    agg = {
        "files": len(results),
        "ok": len(ok),
        "skipped": sum(1 for r in results if r.get("status") == "skipped"),
        "error": sum(1 for r in results if r.get("status") in
                     ("error", "empty")),
        "total_deleted_tokens": sum((r.get("arm_B") or {}).get(
            "deleted_tokens", 0) for r in ok),
        "total_deleted_segments": sum((r.get("arm_B") or {}).get(
            "deleted_segments", 0) for r in ok),
        "total_surgery_ms": round(sum((r.get("arm_B") or {}).get(
            "surgery_ms", 0) for r in ok), 1),
        "tool_results_total": sum(r.get("tool_results_total", 0)
                                  for r in results),
    }
    if ok:
        agg["avg_hit_rate_A"] = round(sum(
            (r["arm_A"]["cached"] / r["arm_A"]["prompt"])
            for r in ok if r["arm_A"].get("prompt")) / len(ok), 3)
        agg["avg_hit_rate_B"] = round(sum(
            (r["arm_B"]["cached"] / r["arm_B"]["prompt"])
            for r in ok if r["arm_B"].get("prompt")) / len(ok), 3)
        agg["avg_recomputed_A"] = round(sum(
            r["arm_A"]["recomputed"] for r in ok) / len(ok))
        agg["avg_recomputed_B"] = round(sum(
            r["arm_B"]["recomputed"] for r in ok) / len(ok))
        verdicts = {}
        for r in ok:
            c = r["compare"]
            v = (f"tool_match={c['names_match']}/{c['args_match']}"
                 if c["kind"] == "tool_call"
                 else f"text_sim={c['similarity']}")
            verdicts[v] = verdicts.get(v, 0) + 1
        agg["verdicts"] = verdicts
    return agg


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", help="轨迹文件夹或文件（.json/.jsonl）")
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--keep-recent", type=int, default=5,
                    help="保留最近 K 个 tool_result（默认 5），其余删")
    ap.add_argument("--gen-tokens", type=int, default=640)
    ap.add_argument("--window", type=int, default=0)
    ap.add_argument("--out-dir", default="results_real")
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true",
                    help="只解析/组装，不调服务")
    args = ap.parse_args()

    if os.path.isdir(args.data):
        paths = sorted(glob.glob(os.path.join(args.data, "*.json"))) + \
            sorted(glob.glob(os.path.join(args.data, "*.jsonl")))
    else:
        paths = [args.data]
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
            plan = assemble(records[-1], args.keep_recent, reask=True)
            n_del = len(plan["deletable_refs"])
            print(f"== {os.path.basename(p)}: {len(records)} records, "
                  f"tool_result={plan['tool_results_total']}, "
                  f"待删={n_del} (keep_recent={args.keep_recent}), "
                  f"历史 {sum(len(b.get('content') or '') for b in plan['history'])}c, "
                  f"问题 {sum(len(b.get('content') or '') for b in plan['question'])}c"
                  + ("" if n_del else "  [B 臂跳过：无可删段]"))
        return

    import urllib.request
    try:
        with urllib.request.urlopen(
                args.base_url + "/v1/cache/edit/health", timeout=5) as r:
            assert r.status == 200
    except Exception:
        raise SystemExit(f"serve not reachable at {args.base_url} "
                         f"（先运行 run_vllm_serve.sh 或 run_real_scenario.sh）")

    os.makedirs(args.out_dir, exist_ok=True)
    results = []
    t_all = time.time()
    for i, p in enumerate(paths):
        print(f"\n[{i + 1}/{len(paths)}] {os.path.basename(p)}", flush=True)
        try:
            r = run_one(args.base_url, p, args.keep_recent,
                        args.gen_tokens, args.window)
        except Exception as e:
            r = {"file": os.path.basename(p), "status": "error",
                 "error": repr(e)}
        results.append(r)
        if r.get("status") == "ok":
            b = r["arm_B"]
            c = r["compare"]
            verdict = (f"tool_match={c['names_match']}/{c['args_match']}"
                       if c["kind"] == "tool_call"
                       else f"text_sim={c['similarity']}")
            print(f"   [{verdict}] 删 {b['deleted_tokens']}tok/"
                  f"{b['deleted_segments']}段 手术 {b['surgery_ms']}ms "
                  f"B命中 {b['cached']}/{b['prompt']} "
                  f"(A {r['arm_A']['cached']}/{r['arm_A']['prompt']})",
                  flush=True)
        elif r.get("status") == "skipped":
            print(f"   [跳过] {r.get('reason')}", flush=True)
        else:
            print(f"   [错误] {r.get('error', '')[:150]}", flush=True)

    agg = summarize(results)
    out = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"),
           "keep_recent": args.keep_recent,
           "gen_tokens": args.gen_tokens,
           "aggregate": agg, "results": results,
           "total_s": round(time.time() - t_all)}
    with open(os.path.join(args.out_dir, "real_report.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    lines = ["", "=" * 72,
             f"真实场景批量测试汇总（{agg['files']} 文件：ok={agg['ok']} "
             f"skipped={agg['skipped']} error={agg['error']}）",
             "=" * 72,
             f"tool_result 总数: {agg['tool_results_total']}"
             f"   删除段数: {agg['total_deleted_segments']}"
             f"   删除 token: {agg['total_deleted_tokens']}",
             f"手术总耗时: {agg['total_surgery_ms']}ms   "
             f"（平均 {round(agg['total_surgery_ms'] / max(1, agg['total_deleted_segments']), 1)}ms/段）"]
    if agg.get("ok"):
        lines += [
            f"平均命中率  A(不删): {agg['avg_hit_rate_A']:.1%}   "
            f"B(删除后本轮): {agg['avg_hit_rate_B']:.1%}",
            f"平均重算 token  A: {agg['avg_recomputed_A']}   "
            f"B: {agg['avg_recomputed_B']}",
            f"A/B 判定分布: {json.dumps(agg['verdicts'], ensure_ascii=False)}"]
    lines.append("=" * 72)
    for r in results:
        tag = r.get("status")
        if tag == "ok":
            b = r["arm_B"]
            lines.append(f"  {r['file']:28s} ok    删{b['deleted_tokens']:>6}tok "
                         f"手术{b['surgery_ms']:>8}ms "
                         f"B命中{b['cached']:>6}/{b['prompt']}")
        else:
            lines.append(f"  {r['file']:28s} {tag:6s} "
                         f"{(r.get('reason') or r.get('error') or '')[:60]}")
    summary = "\n".join(lines)
    print(summary, flush=True)
    with open(os.path.join(args.out_dir, "real_report.txt"), "w",
              encoding="utf-8") as f:
        f.write(summary + "\n")
    print(f"\nreport: {args.out_dir}/real_report.json")
    print(f"可视化: python3 visualize_real_results.py {args.out_dir}")


if __name__ == "__main__":
    main()
