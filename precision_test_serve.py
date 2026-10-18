#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""serve 模式精度测试：无状态 cache_labels/cache_edits 协议下的删除 A/B 对照。

与 precision_test.py（standalone 会话协议）同构：复用其轨迹组装与答案对比，
请求侧换成 vllm serve 的标准 /v1/chat/completions + 扩展字段。

每文件流程（--reask 单记录终态，与 standalone 矩阵测试同模式）：
  注入 I = [system, user(全历史， 旧 tool_result 打标), assistant(录制回复)]
  臂 A：I(max_tokens=1) → I+Q 生成（命中注入缓存）        —— 基线
  臂 B：I(max_tokens=1, 命中 A 缓存) → I'+Q + cache_edits（删最老 K 个
        tool_result；I' 为去段后逐字对齐形态）→ 压缩链上生成 —— 被测
  对比：tool_call 比工具名+参数（客观）；纯文本比相似度。

用法：
  python3 precision_test_serve.py dataset/example3.json --reask \
      --delete-count 3 --gen-tokens 512 --out-dir results_serve/del3
"""
import argparse
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay_trajectory import load_records            # noqa: E402
from precision_test import assemble, compare_answers  # noqa: E402

MODEL = os.environ.get("SERVE_MODEL", "qwen36-27b")


def chat(base, messages, labels=None, edits=None, max_tokens=512, window=0,
         tombstone=False, sid=None, tools=None):
    body = {"model": MODEL, "messages": messages, "temperature": 0}
    if max_tokens:      # 0/None = 不限制（服务端默认：生成到 EOS 或上下文上限）
        body["max_tokens"] = max_tokens
    if labels:
        body["cache_labels"] = labels
    if sid:
        body["session_id"] = sid          # 托管路径触发字段（结构化消息物化）
    if tools:
        body["tools"] = tools             # 托管路径：body.tools 服务端烘焙
    if edits:
        body["cache_edits"] = edits
        body["window_blocks"] = window
        if tombstone:
            body["tombstone"] = True  # 内联墓碑删除（回执含 tombstone_text）
    req = urllib.request.Request(
        base + "/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=2400) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except Exception:
            return e.code, {}


def build_msgs(plan, drop_refs=None):
    """终态 → (messages, labels, 问题文本)。

    段序列每段带尾随 "\\n"（含末段）——删除任意段后，剩余拼接与重删后的
    messages 逐字对齐，前缀才能命中压缩链（serve 冒烟测试验证过的规则）。
    """
    drop = set(drop_refs or [])
    blocks = [b for b in plan["history"]
              if not (b.get("type") == "cache_reference"
                      and b["cache_reference"] in drop)]
    segs, labels = [], []
    for b in blocks:
        txt = b.get("content", "") + "\n"
        segs.append(txt)
        if b.get("type") == "cache_reference":
            labels.append({"cache_reference": b["cache_reference"],
                           "content": txt})
    msgs = [{"role": "system", "content": plan["system"]}]
    if segs:
        msgs.append({"role": "user", "content": "".join(segs)})
    if plan["recorded"]:
        msgs.append({"role": "assistant", "content": plan["recorded"]})
    q = "".join(b.get("content", "") for b in plan["question"])
    return msgs, labels, q


def run_file(base, path, keep_recent, gen_tokens, window, reask=False,
             delete_count=None):
    records = load_records(path)
    if not records:
        return {"file": os.path.basename(path), "status": "empty"}
    plan = assemble(records[-1], keep_recent, reask=reask,
                    delete_count=delete_count)
    result = {"file": os.path.basename(path),
              "records": len(records),
              "mode": ("serve-reask" if reask else "serve-final-turn"),
              "delete_count": delete_count,
              "tool_results_total": plan["tool_results_total"]}
    if not plan["deletable_refs"]:
        result["status"] = "skipped"
        result["reason"] = "无可删 tool_result"
        return result
    result["status"] = "ok"
    result["deletable_refs"] = plan["deletable_refs"]

    msgs, labels, q = build_msgs(plan)

    # ---- 臂 A：注入 → 问 ----
    st, _ = chat(base, msgs, labels=labels, max_tokens=1)
    if st != 200:
        result["status"] = "error"
        result["error"] = f"arm A inject: HTTP {st}"
        return result
    st, ra = chat(base, msgs + [{"role": "user", "content": q}],
                  labels=labels, max_tokens=gen_tokens)
    if st != 200:
        result["status"] = "error"
        result["error"] = f"arm A ask: HTTP {st} {json.dumps(ra)[:200]}"
        return result
    ua = ra.get("usage", {})
    result["arm_A"] = {"reply": ra["choices"][0]["message"]["content"],
                       "cached": ua.get("cached_tokens"),
                       "prompt": ua.get("prompt_tokens")}

    # ---- 臂 B：注入（命中 A 缓存）→ 删段 + 问 ----
    st, rb_inj = chat(base, msgs, labels=labels, max_tokens=1)
    if st != 200:
        result["status"] = "error"
        result["error"] = f"arm B inject: HTTP {st}"
        return result
    msgs_b, labels_b, _ = build_msgs(plan, drop_refs=plan["deletable_refs"])
    edits = [{"type": "delete", "cache_reference": r}
             for r in plan["deletable_refs"]]
    st, rb = chat(base, msgs_b + [{"role": "user", "content": q}],
                  labels=labels_b, edits=edits, max_tokens=gen_tokens,
                  window=window)
    if st != 200:
        result["status"] = "error"
        result["error"] = f"arm B ask: HTTP {st} {json.dumps(rb)[:300]}"
        return result
    ub = rb.get("usage", {})
    result["arm_B"] = {
        "reply": rb["choices"][0]["message"]["content"],
        "cached": ub.get("cached_tokens"),
        "prompt": ub.get("prompt_tokens"),
        "inject_cached": rb_inj.get("usage", {}).get("cached_tokens"),
        "deleted_tokens": ub.get("cache_deleted_input_tokens", 0),
        "deleted": ub.get("deleted", []),
        "surgery_ms": round(sum(d.get("surgery_ms", 0)
                                for d in ub.get("deleted", [])), 1)}

    result["compare"] = compare_answers(result["arm_A"]["reply"],
                                        result["arm_B"]["reply"])
    result["ref_compare"] = {
        "A_vs_prod": compare_answers(result["arm_A"]["reply"],
                                     plan["ref_answer"]),
        "B_vs_prod": compare_answers(result["arm_B"]["reply"],
                                     plan["ref_answer"])}
    return result


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--keep-recent", type=int, default=5)
    ap.add_argument("--delete-count", type=int, default=None)
    ap.add_argument("--reask", action="store_true")
    ap.add_argument("--gen-tokens", type=int, default=512)
    ap.add_argument("--window", type=int, default=0)
    ap.add_argument("--out-dir", default="results_serve")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        for p in args.files:
            records = load_records(p)
            if not records:
                print(f"== {os.path.basename(p)}: 空文件")
                continue
            plan = assemble(records[-1], args.keep_recent, reask=args.reask,
                            delete_count=args.delete_count)
            msgs, labels, q = build_msgs(plan)
            hchars = sum(len(m["content"]) for m in msgs
                         if m["role"] == "user")
            print(f"== {os.path.basename(p)}: {len(records)} records, "
                  f"labels={len(labels)}, 历史消息 {hchars}c, "
                  f"问题 {len(q)}c")
            print(f"   待删 ({len(plan['deletable_refs'])}): "
                  f"{plan['deletable_refs'][:8]}"
                  f"{'...' if len(plan['deletable_refs']) > 8 else ''}")
        return

    st = None
    try:
        with urllib.request.urlopen(args.base_url + "/v1/cache/edit/health",
                                    timeout=5) as r:
            st = r.status
    except Exception:
        pass
    if st != 200:
        raise SystemExit(f"serve not reachable at {args.base_url} "
                         f"(先运行 run_vllm_serve.sh)")

    os.makedirs(args.out_dir, exist_ok=True)
    results = []
    for p in args.files:
        print(f"== {os.path.basename(p)}", flush=True)
        try:
            r = run_file(args.base_url, p, args.keep_recent, args.gen_tokens,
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
            b = r["arm_B"]
            print(f"   [{verdict}] deleted={b['deleted_tokens']}tok "
                  f"surgery={b['surgery_ms']}ms "
                  f"B_cached={b['cached']}/{b['prompt']}", flush=True)
            print(f"   A: {r['arm_A']['reply'][:90]!r}", flush=True)
            print(f"   B: {b['reply'][:90]!r}", flush=True)
        else:
            print(f"   [{r['status']}] {r.get('reason') or r.get('error', '')}",
                  flush=True)

    tag = f"del{args.delete_count}" if args.delete_count is not None \
        else f"keep{args.keep_recent}"
    out = {"mode": "serve", "tag": tag, "results": results,
           "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(args.out_dir, "precision_report.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\nreport: {args.out_dir}/precision_report.json "
          f"({len(results)} files)")


if __name__ == "__main__":
    main()
