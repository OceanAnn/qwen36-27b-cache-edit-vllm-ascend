# -*- coding: utf-8 -*-
"""OpenAI 契约真实轨迹回放（cache-edit-openai-native）：精度 + 性能。

数据：dataset_openai/*.jsonl（生产轨迹转 OpenAI 形态）。统一处理两种文件
形态：取每个文件最后一条记录，按 assistant 消息边界切轮——轮请求 =
messages[:k]，录制回复 = 第 k 条 assistant 消息的服务端同口径序列化
（复用容器内 api-optimize 的比较器与物化序列化，保证口径一致）。

两臂：
  A 精度臂（--delete-policy-age 0）：逐轮真生成，与录制回复比对——
    tool 轮比对调用名/参数；文本轮比对 SequenceMatcher 相似度。
    回答"和原来自带的 response 有没有区别"。
  B 性能/删除臂（--delete-policy-age N）：老 tool 结果 N 轮后随问内联
    删除（先答后删），逐轮记录 TTFT/命中/摊销重算/删除回执。

运行（容器内）：
  python /workspace/invasive-cache-edit/deploy/replay_openai.py \
      /workspace/invasive-cache-edit/dataset_openai --out /workspace/r.json
"""
import argparse
import json
import os
import random
import string
import sys
import time
import urllib.error
import urllib.request

MODEL = "qwen36-27b"

sys.path.insert(0, "/workspace/api-optimize")
from precision_test import compare_answers       # noqa: E402  同口径比较器

import importlib.util                            # noqa: E402
_spec = importlib.util.spec_from_file_location(
    "ce_materialize",
    "/workspace/invasive-cache-edit/overlay/vllm/vllm/entrypoints/openai/"
    "cache_edit/materialize.py")
_ce_mat = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ce_mat)


def serialize_openai_assistant(m):
    """OpenAI assistant 消息 → 服务端物化同口径文本（先归一化再序列化）。"""
    conv = _ce_mat.normalize_openai([m])
    return _ce_mat._serialize_assistant(conv[0])


def build_turns(record):
    """终态记录 → (tools, 轮列表)：assistant 边界切轮。"""
    req = record.get("request") or {}
    msgs = req.get("messages") or []
    turns = []
    for k, m in enumerate(msgs):
        if m.get("role") == "assistant":
            turns.append({"req_messages": msgs[:k],
                          "recorded_reply": serialize_openai_assistant(m)})
    return req.get("tools"), turns


def stream_chat(base, body, timeout=1800):
    """SSE → (status, 文本, usage, ttft_s, total_s)。"""
    rq = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    ttft, text, usage, status = None, "", None, 200
    try:
        with urllib.request.urlopen(rq, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                payload = line[6:]
                if payload == "[DONE]":
                    break
                obj = json.loads(payload)
                if obj.get("usage"):
                    usage = obj["usage"]
                for ch in obj.get("choices") or []:
                    d = (ch.get("delta") or {}).get("content")
                    if d:
                        if ttft is None:
                            ttft = time.time() - t0
                        text += d
            return status, text, usage, ttft, time.time() - t0
    except urllib.error.HTTPError as e:
        try:
            return e.code, "", json.loads(e.read() or b"{}"), None, time.time() - t0
        except Exception:
            return e.code, "", {}, None, time.time() - t0


def gen_budget(recorded):
    """录制回复长度 → 生成预算（字符 0.8 倍 + 128，[96, 1024]）。"""
    return max(96, min(1024, int(len(recorded or "") * 0.8) + 128))


def replay_file(base, path, sid, policy_age, max_turns):
    with open(path, encoding="utf-8") as fh:
        recs = [json.loads(l) for l in fh if l.strip()]
    if not recs:
        return None
    recs.sort(key=lambda r: r.get("startedAt") or "")
    tools, turns = build_turns(recs[-1])
    if max_turns:
        turns = turns[:max_turns]

    declared = {}          # tool_call_id -> 注入轮次
    rows, stats = [], {"tool_turns": 0, "names_match": 0, "args_match": 0,
                       "text_turns": 0, "sim_sum": 0.0, "sim_min": 1.0,
                       "errors": 0}
    for ti, t in enumerate(turns):
        req_msgs = t["req_messages"]
        prev_n = len(turns[ti - 1]["req_messages"]) if ti else 0
        for m in req_msgs[prev_n:]:
            if m.get("role") == "tool" and m.get("tool_call_id"):
                declared[m["tool_call_id"]] = ti
        edits = None
        if policy_age and declared:
            due = [r for r, born in declared.items() if ti - born >= policy_age]
            if due:
                edits = [{"type": "delete", "cache_reference": r}
                         for r in due]
        body = {"model": MODEL, "cache_edit_id": sid,
                "messages": req_msgs, "stream": True,
                "max_tokens": gen_budget(t["recorded_reply"]),
                "temperature": 0,
                # 生产轨迹 enable_thinking=False（老测试同约定）
                "chat_template_kwargs": {"enable_thinking": False}}
        if tools:
            body["tools"] = tools
        if edits:
            body["cache_edits"] = edits
        st, text, usage, ttft, total = stream_chat(base, body)
        u = usage or {}
        if st == 200 and u.get("prompt_tokens") is None:
            # 流异常终止（无 usage 尾帧——如超长被引擎中途中止）
            print(f"    [error] turn {ti}: stream ended without usage "
                  f"frame (gen_head={text[:80]!r})", flush=True)
            stats["errors"] += 1
            rows.append({"turn": ti, "status": 502,
                         "error": "stream ended without usage frame",
                         "gen_head": text[:160]})
            break
        if st != 200:
            err = str(usage)[:200]
            print(f"    [error] turn {ti}: HTTP {st} {err}", flush=True)
            stats["errors"] += 1
            rows.append({"turn": ti, "status": st, "error": err})
            break
        u = usage or {}
        c = compare_answers(text, t["recorded_reply"])
        if c["kind"] == "tool_call":
            stats["tool_turns"] += 1
            stats["names_match"] += bool(c["names_match"])
            stats["args_match"] += bool(c["args_match"])
        else:
            stats["text_turns"] += 1
            stats["sim_sum"] += c["similarity"]
            stats["sim_min"] = min(stats["sim_min"], c["similarity"])
        d_tok = ((u.get("prompt_tokens_details") or {})
                 .get("cache_deleted_input_tokens")) or 0
        for r in edits or []:
            declared.pop(r["cache_reference"], None)
        hit = round(100 * (u.get("cached_tokens") or 0)
                    / max(1, u.get("prompt_tokens") or 1), 1)
        rows.append({
            "turn": ti, "status": st,
            "gen_head": text[:160],
            "rec_head": t["recorded_reply"][:160],
            "prompt_tokens": u.get("prompt_tokens"),
            "cached_tokens": u.get("cached_tokens"),
            "hit_pct": hit,
            "recomputed_tokens": u.get("recomputed_tokens"),
            "ttft_s": round(ttft, 3) if ttft is not None else None,
            "total_s": round(total, 3),
            "compare": c, "deleted_tokens": d_tok,
            "deleted_refs": [r["cache_reference"] for r in edits or []],
            "gen_chars": len(text)})
        cmp_disp = (f"tool {int(c['names_match'])}/{int(c['args_match'])}"
                    if c["kind"] == "tool_call" else f"sim {c['similarity']}")
        print(f"    turn {ti:>3}: pt={u.get('prompt_tokens'):>6} "
              f"hit={hit:>5}% re={u.get('recomputed_tokens'):>5} "
              f"ttft={rows[-1]['ttft_s']}s tot={rows[-1]['total_s']}s "
              f"del={d_tok} cmp={cmp_disp}", flush=True)
    ok = [r for r in rows if r.get("status") == 200]
    return {
        "file": os.path.basename(path), "policy": policy_age or "none",
        "turns": len(rows), "ok_turns": len(ok), "stats": stats,
        "precision": {
            "tool_names_match": f"{stats['names_match']}/{stats['tool_turns']}",
            "tool_args_match": f"{stats['args_match']}/{stats['tool_turns']}",
            "text_sim_avg": round(stats["sim_sum"]
                                  / max(1, stats["text_turns"]), 3),
            "text_sim_min": (round(stats["sim_min"], 3)
                             if stats["text_turns"] else None)},
        "perf": {
            "hit_pct": round(100 * sum(r["cached_tokens"] or 0 for r in ok)
                             / max(1, sum(r["prompt_tokens"] or 0
                                          for r in ok)), 1),
            "ttft_avg_s": round(sum(r["ttft_s"] or 0 for r in ok)
                                / max(1, len(ok)), 3),
            "ttft_max_s": max([r["ttft_s"] or 0 for r in ok] or [0]),
            "total_wall_s": round(sum(r["total_s"] for r in ok), 2),
            "deleted_tokens_total": sum(r["deleted_tokens"] for r in ok),
            "prompt_tokens_total": sum(r["prompt_tokens"] or 0 for r in ok),
            "cached_tokens_total": sum(r["cached_tokens"] or 0 for r in ok)},
        "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--base-url", default="http://localhost:8915")
    ap.add_argument("--delete-policy-age", type=int, default=0,
                    help="0=不删；N=注入 N 轮后随问内联删除")
    ap.add_argument("--max-turns", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    paths = []
    for p in args.files:
        if os.path.isdir(p):
            paths += sorted(os.path.join(p, f) for f in os.listdir(p)
                            if f.endswith(".jsonl"))
        else:
            paths.append(p)

    nonce = "".join(random.choices(string.ascii_lowercase, k=8))
    reports = []
    for p in paths:
        sid = f"replay-{os.path.splitext(os.path.basename(p))[0]}-{nonce}"
        print(f"== {os.path.basename(p)} (age={args.delete_policy_age or 'none'}"
              f", sid={sid}) ==", flush=True)
        rep = replay_file(args.base_url, p, sid,
                          args.delete_policy_age, args.max_turns)
        if rep:
            reports.append(rep)
            print(f"   precision: names={rep['precision']['tool_names_match']}"
                  f" args={rep['precision']['tool_args_match']}"
                  f" sim_avg={rep['precision']['text_sim_avg']}"
                  f" sim_min={rep['precision']['text_sim_min']}", flush=True)
            print(f"   perf: hit={rep['perf']['hit_pct']}%"
                  f" ttft_avg={rep['perf']['ttft_avg_s']}s"
                  f" ttft_max={rep['perf']['ttft_max_s']}s"
                  f" deleted={rep['perf']['deleted_tokens_total']}", flush=True)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"nonce": nonce, "reports": reports}, fh,
                      ensure_ascii=False, indent=1)
        print(f"report -> {args.out}", flush=True)

    tot_tool = sum(r["stats"]["tool_turns"] for r in reports)
    tot_names = sum(r["stats"]["names_match"] for r in reports)
    tot_args = sum(r["stats"]["args_match"] for r in reports)
    tot_text = sum(r["stats"]["text_turns"] for r in reports)
    tot_sim = sum(r["stats"]["sim_sum"] for r in reports)
    print(f"\n== OVERALL: files={len(reports)}"
          f" turns={sum(r['turns'] for r in reports)}"
          f" errors={sum(r['stats']['errors'] for r in reports)}", flush=True)
    print(f"   precision: tool names {tot_names}/{tot_tool} |"
          f" args {tot_args}/{tot_tool} | text sim"
          f" {round(tot_sim / max(1, tot_text), 3)} avg over {tot_text} turns",
          flush=True)


if __name__ == "__main__":
    main()
