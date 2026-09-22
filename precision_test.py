#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cache Edit 精度测试：轨迹终态快照 + 删除/不删除双臂对照。

⚠ 本文件现在是**库**：`assemble()`（轨迹→打标块组装）与 `compare_answers()`
（tool_call 工具名/参数 或 文本相似度）被 precision_test_serve /
real_scenario_test / sliding_window_test / test_agent_flow 引用。
本文件自身的 CLI 面向**已移除的 standalone 服务**（vllm_service.py），
不再可用；serve 协议的对应工具是 precision_test_serve.py。

定位：删除哪些 tool_result 由客户端（agent）决定；本工具验证**推理侧**——
"给定任意删除集合，删除后回答不劣化"。无客户端策略时用代用策略：
保留最近 K 个 tool_result，其余全删（跨历史多段中段删除，最狠情形）。

每个 jsonl 文件（一个问题轨迹）的流程：
  1. 取**最后一条记录**（含完整会话终态：system/tools/messages/最终响应）
  2. 组装三件套：
     - 注入历史 = messages 到最后一个 assistant 轮之前（assistant 轮转文本，
       旧 tool_result 打 cache_reference 标，保留的转纯文本）
     - 录制回复 = 最后一个 assistant 轮（作为正规 assistant 轮灌入）
     - 测试问题 Q = 最后 assistant 轮之后的 user 消息（原样发）
  3. 臂 A（基线）：注入历史（recorded_reply 灌录）→ 问 Q（真生成）
  4. 臂 B（删除）：reset + 重注入（命中臂 A 缓存，很快）
     → [内联 edit{删旧 tool_result}] + Q（真生成）← 被测对象
  5. 对比 A/B：回答含 <tool_call> 则比工具名+参数（客观判据）；
     纯文本则并排存档 + difflib 相似度。生产录制答案作参考。

用法：
  python3 precision_test.py traj_dir/ --keep-recent 5 --out-dir results
  python3 precision_test.py traj_dir/ --dry-run          # 只解析组装，不调服务
"""
import argparse
import difflib
import glob
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay_trajectory import (  # noqa: E402
    Client, _serialize_assistant, _serialize_tool_result, _tools_text,
    load_records)

# 完整 <tool_call>{...}</tool_call> 或缺闭合标签的裸形式（实测 Qwen3.6
# 工具调用响应常以 EOS 结束、无 </tool_call>）
CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*(?:</tool_call>|$)", re.S)


def parse_calls(text):
    out = []
    for m in CALL_RE.finditer(text or ""):
        try:
            j = json.loads(m.group(1))
            out.append({"name": j.get("name"),
                        "arguments": j.get("arguments")})
        except Exception:
            out.append({"name": None, "arguments": m.group(1)[:200]})
    return out


def _norm(x):
    try:
        return json.dumps(x, ensure_ascii=False, sort_keys=True)
    except Exception:
        return str(x)


def compare_answers(a, b):
    """A/B 回答对比。返回判据类型 + 结果。"""
    ca, cb = parse_calls(a), parse_calls(b)
    if ca or cb:
        names_a = [c["name"] for c in ca]
        names_b = [c["name"] for c in cb]
        names_match = names_a == names_b
        args_match = (_norm([c["arguments"] for c in ca]) ==
                      _norm([c["arguments"] for c in cb])) if names_match else False
        return {"kind": "tool_call", "names_match": names_match,
                "args_match": args_match,
                "names": [names_a, names_b]}
    sim = difflib.SequenceMatcher(None, a or "", b or "").ratio()
    return {"kind": "text", "similarity": round(sim, 3)}


def collect_tool_results(msgs):
    """全部 tool_result（按出现顺序）。"""
    trs = []
    for i, m in enumerate(msgs):
        c = m.get("content")
        if not isinstance(c, list):
            continue
        for b in c:
            if b.get("type") == "tool_result" and b.get("tool_use_id"):
                trs.append((b["tool_use_id"], i))
    # 去重保序
    seen, out = set(), []
    for tid, i in trs:
        if tid not in seen:
            seen.add(tid)
            out.append((tid, i))
    return out


def assemble(record, keep_recent, reask=False, delete_count=None):
    """终态记录 → (system, 注入块, 录制回复, 问题块, 待删 ref 列表)。

    reask=False（默认）：历史 = 最后 assistant 轮之前；问题 = 其后的 user 消息
    （复现生产最终轮）。适合多轮轨迹的末轮重放。
    reask=True（单记录终态）：全部消息入缓存（含最终 user 消息里的
    tool_result，全部打标可删）；问题 = 原始用户问题（msg[0] 最后一个
    text 块）重问。适合"一条记录就是完整终态"的文件——4 个 tool_result
    全部成为可删对象。
    delete_count=K：删最老 K 个 tool_result（优先于 keep_recent）。
    """
    req = record.get("request", {})
    s = req.get("system", "")
    sys_txt = s if isinstance(s, str) else \
        "\n".join(b.get("text", "") for b in s or [])
    tools = req.get("tools", [])
    if tools:
        sys_txt += "\n\n" + _tools_text(tools)

    msgs = req.get("messages", [])
    la = max((i for i, m in enumerate(msgs)
              if m.get("role") == "assistant"), default=-1)

    trs = collect_tool_results(msgs)
    if delete_count is not None:
        # 删最老 K 个 → 保留最新 len(trs)-K 个
        n_keep = max(0, len(trs) - delete_count)
        keep = {tid for tid, _ in trs[-n_keep:]} if n_keep else set()
    else:
        keep = {tid for tid, _ in (trs[-keep_recent:] if keep_recent > 0 else [])}
    deletable = [(tid, i) for tid, i in trs if tid not in keep]

    def blocks_of(msgs_, label=True, deletable_set=None):
        blocks = []
        for m in msgs_:
            c = m.get("content")
            if m.get("role") == "assistant":
                blocks.append({"type": "text",
                               "content": _serialize_assistant(m)})
                continue
            if isinstance(c, str):
                blocks.append({"type": "text", "content": c})
                continue
            for b in c or []:
                t = b.get("type")
                if t == "text":
                    blocks.append({"type": "text", "content": b.get("text", "")})
                elif t == "tool_result":
                    txt = _serialize_tool_result(b)
                    tid = b.get("tool_use_id")
                    if label and deletable_set and tid in deletable_set:
                        blocks.append({"type": "cache_reference",
                                       "cache_reference": tid, "content": txt})
                    else:
                        blocks.append({"type": "text", "content": txt})
        return blocks

    if reask:
        # 全部消息入缓存；删除目标不受 la 限制
        deletable_in_history = {tid for tid, _ in deletable}
        history = blocks_of(msgs, deletable_set=deletable_in_history)
        recorded = ""
        c0 = msgs[0].get("content") if msgs else None
        if isinstance(c0, str):
            texts = [c0]
        else:
            texts = [b.get("text", "") for b in c0 or []
                     if b.get("type") == "text"]
        q0 = texts[-1].strip() if texts else "请根据以上工具数据总结当前情况。"
        question = [{"type": "text", "content": q0}]
    else:
        deletable_in_history = {tid for tid, i in deletable if i < la} \
            if la >= 0 else set()
        if la >= 0:
            history = blocks_of(msgs[:la], deletable_set=deletable_in_history)
            recorded = _serialize_assistant(msgs[la])
            question = blocks_of(msgs[la + 1:], label=False)
        else:
            history, recorded = [], ""
            question = blocks_of(msgs, label=False)

    ref_answer = _serialize_assistant(record.get("response", {}))
    return {"system": sys_txt, "history": history, "recorded": recorded,
            "question": question,
            "deletable_refs": sorted(deletable_in_history),
            "tool_results_total": len(trs),
            "ref_answer": ref_answer}


def run_file(cli, path, keep_recent, gen_tokens, window, reask=False,
             delete_count=None):
    records = load_records(path)
    if not records:
        return {"file": os.path.basename(path), "status": "empty"}
    last = records[-1]
    plan = assemble(last, keep_recent, reask=reask, delete_count=delete_count)
    result = {"file": os.path.basename(path),
              "records": len(records),
              "mode": "reask" if reask else "final-turn",
              "delete_count": delete_count,
              "tool_results_total": plan["tool_results_total"]}
    # 可删数为 0 → 跳过（轨迹太短，删除不触发）
    if not plan["deletable_refs"]:
        result["status"] = "skipped"
        result["reason"] = (f"无可删 tool_result（全轨迹共 "
                            f"{plan['tool_results_total']} 个，keep_recent="
                            f"{keep_recent}；需历史内出现超过保留数的 "
                            f"tool_result 才会触发删除）")
        return result
    result["status"] = "ok"
    result["deletable_refs"] = plan["deletable_refs"]

    def inject():
        cli.call("/v1/session/reset", {"system": plan["system"]})
        if plan["history"]:
            st, r = cli.call("/v1/chat", {
                "content": plan["history"], "max_tokens": 1,
                "recorded_reply": plan["recorded"]})
            if st != 200:
                raise RuntimeError(f"inject failed: {st} "
                                   f"{json.dumps(r, ensure_ascii=False)[:200]}")
            return r
        return {}

    # ---- 臂 A：不删除 ----
    inj_a = inject()
    st, ra = cli.call("/v1/chat", {"content": plan["question"],
                                   "max_tokens": gen_tokens})
    if st != 200:
        result["status"] = "error"
        result["error"] = f"arm A: HTTP {st} {json.dumps(ra, ensure_ascii=False)[:200]}"
        return result
    result["arm_A"] = {"reply": ra["reply"], "cached": ra["cached_tokens"],
                       "prompt": ra["prompt_tokens"],
                       "session": ra["total_tokens"],
                       "inject_cached": inj_a.get("cached_tokens")}
    # ---- 臂 B：删除 ----
    inj_b = inject()
    content = [{"type": "edit",
                "edits": [{"type": "delete", "cache_reference": r_}
                          for r_ in plan["deletable_refs"]]}]
    if window:
        content[0]["window_blocks"] = window
    content += plan["question"]
    st, rb = cli.call("/v1/chat", {"content": content,
                                   "max_tokens": gen_tokens})
    if st != 200:
        result["status"] = "error"
        result["error"] = f"arm B: HTTP {st} {json.dumps(rb, ensure_ascii=False)[:300]}"
        return result
    result["arm_B"] = {"reply": rb["reply"], "cached": rb["cached_tokens"],
                       "prompt": rb["prompt_tokens"],
                       "session": rb["total_tokens"],
                       "inject_cached": inj_b.get("cached_tokens"),
                       "deleted_tokens": rb.get("cache_deleted_input_tokens", 0),
                       "deleted": rb.get("deleted", []),
                       "surgery_ms": round(sum(d["surgery_ms"]
                                               for d in rb.get("deleted", [])), 1)}
    # ---- 对比 ----
    result["compare"] = compare_answers(result["arm_A"]["reply"],
                                        result["arm_B"]["reply"])
    result["ref_compare"] = {  # 与生产录制答案的参考对比（信息性）
        "A_vs_prod": compare_answers(result["arm_A"]["reply"],
                                     plan["ref_answer"]),
        "B_vs_prod": compare_answers(result["arm_B"]["reply"],
                                     plan["ref_answer"]),
    }
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="轨迹 jsonl 文件或目录")
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--keep-recent", type=int, default=5,
                    help="保留最近 K 个 tool_result（代用策略），其余删")
    ap.add_argument("--delete-count", type=int, default=None,
                    help="精确删最老 K 个 tool_result（优先于 keep-recent）")
    ap.add_argument("--reask", action="store_true",
                    help="重问模式：全部消息入缓存（含最终消息的 tool_result，"
                         "全部可删），用原始用户问题做测试问题。"
                         "适合单记录终态文件")
    ap.add_argument("--gen-tokens", type=int, default=512)
    ap.add_argument("--window", type=int, default=0, help="W 窗口（默认 0=纯 AMORTIZE）")
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--dry-run", action="store_true",
                    help="只解析/组装，不调服务")
    args = ap.parse_args()

    paths = []
    for p in args.files:
        if os.path.isdir(p):
            paths += sorted(glob.glob(os.path.join(p, "*.jsonl"))) + \
                     sorted(glob.glob(os.path.join(p, "*.json")))
        else:
            paths.append(p)
    if args.max_files:
        paths = paths[:args.max_files]

    if args.dry_run:
        for p in paths:
            records = load_records(p)
            if not records:
                print(f"== {os.path.basename(p)}: 空文件")
                continue
            plan = assemble(records[-1], args.keep_recent, reask=args.reask,
                            delete_count=args.delete_count)
            hchars = sum(len(b.get("content") or "") for b in plan["history"])
            qchars = sum(len(b.get("content") or "") for b in plan["question"])
            nlab = sum(1 for b in plan["history"]
                       if b["type"] == "cache_reference")
            print(f"== {os.path.basename(p)}: {len(records)} records, "
                  f"mode={'reask' if args.reask else 'final-turn'}, "
                  f"system {len(plan['system'])}c, 历史 {hchars}c "
                  f"(打标块 {nlab}), 问题 {qchars}c")
            if plan["deletable_refs"]:
                print(f"   待删 ({len(plan['deletable_refs'])}): "
                      f"{plan['deletable_refs'][:8]}"
                      f"{'...' if len(plan['deletable_refs']) > 8 else ''}")
            else:
                print(f"   [跳过] 历史内无可删 tool_result "
                      f"(全轨迹共 {plan['tool_results_total']} 个)")
        return

    cli = Client(args.base_url)
    st, _ = cli.call("/v1/session")
    if st != 200:
        raise SystemExit(f"service not reachable at {args.base_url} "
                         f"(先运行 run_precision_service.sh)")

    os.makedirs(args.out_dir, exist_ok=True)
    results, t0 = [], time.time()
    for p in paths:
        print(f"== {os.path.basename(p)}", flush=True)
        try:
            r = run_file(cli, p, args.keep_recent, args.gen_tokens,
                         args.window, reask=args.reask,
                         delete_count=args.delete_count)
        except Exception as e:
            r = {"file": os.path.basename(p), "status": "error",
                 "error": repr(e)}
        results.append(r)
        if r["status"] == "ok":
            c = r["compare"]
            verdict = (f"tool_match={c['names_match']}/{c['args_match']}"
                       if c["kind"] == "tool_call"
                       else f"text_sim={c['similarity']}")
            print(f"   [{verdict}] deleted={r['arm_B']['deleted_tokens']}tok "
                  f"surgery={r['arm_B']['surgery_ms']}ms "
                  f"B_cached={r['arm_B']['cached']}/{r['arm_B']['prompt']}",
                  flush=True)
            print(f"   A: {r['arm_A']['reply'][:90]!r}", flush=True)
            print(f"   B: {r['arm_B']['reply'][:90]!r}", flush=True)
        else:
            print(f"   [{r['status']}] {r.get('reason') or r.get('error', '')}",
                  flush=True)

    # ---- 汇总 ----
    ok = [r for r in results if r["status"] == "ok"]
    tool_cases = [r for r in ok if r["compare"]["kind"] == "tool_call"]
    text_cases = [r for r in ok if r["compare"]["kind"] == "text"]
    summary = {
        "base_url": args.base_url,
        "keep_recent": args.keep_recent,
        "window": args.window,
        "gen_tokens": args.gen_tokens,
        "files_total": len(results),
        "files_ok": len(ok),
        "files_skipped": sum(1 for r in results if r["status"] == "skipped"),
        "files_error": sum(1 for r in results if r["status"] == "error"),
        "tool_call_cases": len(tool_cases),
        "tool_names_match": sum(1 for r in tool_cases
                                if r["compare"]["names_match"]),
        "tool_args_match": sum(1 for r in tool_cases
                               if r["compare"]["args_match"]),
        "text_cases": len(text_cases),
        "text_similarity_avg": round(sum(r["compare"]["similarity"]
                                         for r in text_cases) /
                                      max(1, len(text_cases)), 3),
        "deleted_tokens_total": sum(r["arm_B"]["deleted_tokens"] for r in ok),
        "surgery_ms_total": round(sum(r["arm_B"]["surgery_ms"] for r in ok), 1),
        "elapsed_s": round(time.time() - t0, 1),
    }
    report = {"summary": summary, "results": results,
              "args": {k: v for k, v in vars(args).items() if k != "files"}}
    rp = os.path.join(args.out_dir, "precision_report.json")
    with open(rp, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)

    lines = [
        "=" * 60,
        "Cache Edit 精度测试汇总",
        f"  文件: {summary['files_total']} (ok {summary['files_ok']}, "
        f"跳过 {summary['files_skipped']}, 错误 {summary['files_error']})",
        f"  tool_call 判据: {summary['tool_call_cases']} 例, "
        f"工具名一致 {summary['tool_names_match']}, "
        f"参数一致 {summary['tool_args_match']}",
        f"  文本判据: {summary['text_cases']} 例, "
        f"平均相似度 {summary['text_similarity_avg']}",
        f"  删除合计: {summary['deleted_tokens_total']} token, "
        f"手术合计 {summary['surgery_ms_total']}ms",
        f"  耗时: {summary['elapsed_s']}s",
        f"  报告: {rp}",
        "=" * 60,
    ]
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(args.out_dir, "precision_summary.txt"), "w",
              encoding="utf-8") as fh:
        fh.write(txt + "\n\n" + "\n".join(
            f"{r['file']}: {r['status']}" +
            (f" | {r['compare']}" if r["status"] == "ok" else
             f" | {r.get('reason') or r.get('error', '')}") for r in results))


if __name__ == "__main__":
    main()
