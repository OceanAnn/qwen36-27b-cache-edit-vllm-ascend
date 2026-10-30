# -*- coding: utf-8 -*-
"""OpenAI 契约真实轨迹回放（multi-instance-cache-edit）：精度 + 性能 + 轮转。

数据：dataset_openai/*.jsonl（生产轨迹转 OpenAI 形态）。统一处理两种文件
形态：取每个文件最后一条记录，按 assistant 消息边界切轮——轮请求 =
messages[:k]，录制回复 = 第 k 条 assistant 消息的服务端同口径序列化
（复用容器内 api-optimize 的比较器与物化序列化，保证口径一致）。

删除契约（契约 v2 在位标记）：老 tool 结果注入 N 轮后，其 tool 消息打上
cache_control: {"type": "delete"}（对象形态，消息级标记），此后【每轮
永久携带】——设一次、值不变、从不摘除（append-only 全量重发）。服务端
三态分类自动处理：fresh（本轮新标记→先答后删）/ carried（已删→物化
剥离，prompt 压缩）。

删除量对账（正确性验收，2026-10-30 用户要求）：每轮用同一 materialize
+ 容器内 tokenizer 独立编码本轮 fresh 段文本，与回执
cache_deleted_input_tokens 比对（容差 = 2×段数 + 2，吸收 span 边界的
BPE 合并差）；无新标记轮回执删除量必须为 0。

三臂：
  A 精度臂（--delete-policy-age 0）：不标记，逐轮真生成，与录制回复比对
    ——回答"和原来自带的 response 有没有区别"（托管基线）。
  B 性能/删除臂（--delete-policy-age N）：标记如上，逐轮记录 TTFT/命中/
    摊销重算/删除回执/三态分类。精度同样逐轮比对（删除对答案的影响）。
  C 轮转臂（--base-urls u1,u2）：多实例逐轮轮转（同 sid 漂移）——
    跨实例追平 + 共享账本正确性 + 性能。

运行（容器内）：
  python /workspace/invasive-cache-edit/deploy/replay_openai.py \
      /workspace/invasive-cache-edit/dataset_openai --out /workspace/r.json
  python /workspace/invasive-cache-edit/deploy/replay_openai.py \
      /workspace/invasive-cache-edit/dataset_openai --delete-policy-age 4 \
      --base-urls http://localhost:8915,http://localhost:8916 --out /workspace/rc.json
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

_TOK = None


def _tokenizer():
    """容器内模型 tokenizer（删除量对账用；懒加载，找不到则跳过对账）。"""
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        for cand in ("/models/Qwen3.6-27B", "/models/Qwen3.6-27B-W8A8"):
            if os.path.isdir(cand):
                _TOK = AutoTokenizer.from_pretrained(cand,
                                                     trust_remote_code=True)
                break
        else:
            _TOK = False
    return _TOK or None


def serialize_openai_assistant(m):
    """OpenAI assistant 消息 → 服务端物化同口径文本。

    契约 v2：materialize 为纯 OpenAI 单路径（内部归一化层已随契约清理
    移除），assistant 序列化直接消费 OpenAI 消息——dataset_openai 的
    记录本就是该形态（tools/convert_dataset_openai.py 转换产物）。
    """
    return _ce_mat._serialize_assistant(m)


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


def apply_marks(req_msgs, marked_ids):
    """给已标记的 tool 消息打永久在位标记（浅拷贝，不改原数据）。

    marked_ids：tool_call_id 集合——一旦进入永不移除（契约：设一次、
    永久携带、值永不变）。标记值 = 契约 v2 对象形态 {"type": "delete"}。
    """
    if not marked_ids:
        return req_msgs
    out = []
    for m in req_msgs:
        if (m.get("role") == "tool"
                and m.get("tool_call_id") in marked_ids):
            m2 = dict(m)
            m2["cache_control"] = {"type": "delete"}
            out.append(m2)
        else:
            out.append(m)
    return out


def stream_chat(base, body, timeout=1800):
    """SSE → (status, 文本, usage, cache_marks, ttft_s, total_s)。"""
    rq = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    ttft, text, usage, marks, status = None, "", None, None, 200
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
                    marks = obj.get("cache_marks") or marks
                for ch in obj.get("choices") or []:
                    d = (ch.get("delta") or {}).get("content")
                    if d:
                        if ttft is None:
                            ttft = time.time() - t0
                        text += d
            return status, text, usage, marks, ttft, time.time() - t0
    except urllib.error.HTTPError as e:
        try:
            return (e.code, "", json.loads(e.read() or b"{}"), None, None,
                    time.time() - t0)
        except Exception:
            return e.code, "", {}, None, None, time.time() - t0


def gen_budget(recorded):
    """录制回复长度 → 生成预算（字符 0.8 倍 + 128，[96, 1024]）。"""
    return max(96, min(1024, int(len(recorded or "") * 0.8) + 128))


def replay_file(bases, path, sid, policy_age, max_turns):
    """bases：实例列表（逐轮轮转 bases[ti % len(bases)]）。"""
    with open(path, encoding="utf-8") as fh:
        recs = [json.loads(l) for l in fh if l.strip()]
    if not recs:
        return None
    recs.sort(key=lambda r: r.get("startedAt") or "")
    tools, turns = build_turns(recs[-1])
    if max_turns:
        turns = turns[:max_turns]

    declared = {}          # tool_call_id -> 注入轮次（未标记）
    marked = set()         # 已标记 tool_call_id —— 永久携带，只增不减
    rows, stats = [], {"tool_turns": 0, "names_match": 0, "args_match": 0,
                       "text_turns": 0, "sim_sum": 0.0, "sim_min": 1.0,
                       "errors": 0, "fresh_turns": 0,
                       "del_checked": 0, "del_bad": 0, "del_max_abs": 0}
    for ti, t in enumerate(turns):
        req_msgs = t["req_messages"]
        prev_n = len(turns[ti - 1]["req_messages"]) if ti else 0
        for m in req_msgs[prev_n:]:
            if m.get("role") == "tool" and m.get("tool_call_id"):
                declared[m["tool_call_id"]] = ti
        new_marks = []
        if policy_age:
            for r, born in list(declared.items()):
                if ti - born >= policy_age:
                    marked.add(r)
                    declared.pop(r, None)
                    new_marks.append(r)
        body = {"model": MODEL, "session_id": sid,
                "messages": apply_marks(req_msgs, marked), "stream": True,
                "max_tokens": gen_budget(t["recorded_reply"]),
                "temperature": 0,
                # 生产轨迹 enable_thinking=False（老测试同约定）
                "chat_template_kwargs": {"enable_thinking": False}}
        if tools:
            body["tools"] = tools

        # ---- 删除量对账（契约正确性）：本轮 fresh 段独立编码 token 数 ----
        # 口径：fresh 段文本来自【发送的同一份消息】经同一 materialize
        # 物化（carried 剥离 = 服务端本地记录的同构视图）；回执
        # cache_deleted_input_tokens 只计本轮 fresh span 的 B-A。
        # 无新标记轮 exp_del = 0 —— 回执删除量必须为 0。
        exp_del, fresh_n = None, 0
        tokz = _tokenizer()
        if tokz:
            try:
                prev = marked - set(new_marks)
                carried_pos = {str(i) for i, m in enumerate(req_msgs)
                               if m.get("role") == "tool"
                               and m.get("tool_call_id") in prev}
                _, segs = _ce_mat.materialize(body["messages"], tools=tools,
                                              strip_positions=carried_pos)
                fresh_segs = [s for s in segs
                              if s.get("ref") in set(new_marks)]
                fresh_n = len(fresh_segs)
                exp_del = sum(len(tokz.encode(s["text"]))
                              for s in fresh_segs)
            except Exception as e:
                print(f"    [warn] del-accounting skipped turn {ti}: {e!r}",
                      flush=True)
                exp_del, fresh_n = None, 0

        base = bases[ti % len(bases)]
        st, text, usage, srv_marks, ttft, total = stream_chat(base, body)
        u = usage or {}
        if st == 200 and u.get("prompt_tokens") is None:
            # 流异常终止（无 usage 尾帧——如超长被引擎中途中止）
            print(f"    [error] turn {ti}: stream ended without usage "
                  f"frame (gen_head={text[:80]!r})", flush=True)
            stats["errors"] += 1
            rows.append({"turn": ti, "status": 502, "base": base,
                         "error": "stream ended without usage frame",
                         "gen_head": text[:160]})
            break
        if st != 200:
            err = str(usage)[:200]
            print(f"    [error] turn {ti}: HTTP {st} {err}", flush=True)
            stats["errors"] += 1
            rows.append({"turn": ti, "status": st, "base": base,
                         "error": err})
            break
        mk = srv_marks or {}
        fresh_pos = mk.get("fresh") or []
        carried_n = len(mk.get("carried_local") or []) \
            + len(mk.get("caught_up") or [])
        if fresh_pos:
            stats["fresh_turns"] += 1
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
        acc = None
        if exp_del is not None:
            tol = 2 * fresh_n + 2      # 每段两侧 BPE 边界合并容差
            acc = {"expected": exp_del, "actual": d_tok,
                   "diff": d_tok - exp_del, "tol": tol,
                   "ok": abs(d_tok - exp_del) <= tol}
            stats["del_checked"] += 1
            stats["del_max_abs"] = max(stats["del_max_abs"],
                                       abs(d_tok - exp_del))
            if not acc["ok"]:
                stats["del_bad"] += 1
                print(f"    [error] del-accounting turn {ti}: receipt="
                      f"{d_tok} expected={exp_del} (tol ±{tol})", flush=True)
        hit = round(100 * (u.get("cached_tokens") or 0)
                    / max(1, u.get("prompt_tokens") or 1), 1)
        rows.append({
            "turn": ti, "status": st, "base": base,
            "gen_head": text[:160],
            "rec_head": t["recorded_reply"][:160],
            "prompt_tokens": u.get("prompt_tokens"),
            "cached_tokens": u.get("cached_tokens"),
            "hit_pct": hit,
            "recomputed_tokens": u.get("recomputed_tokens"),
            "ttft_s": round(ttft, 3) if ttft is not None else None,
            "total_s": round(total, 3),
            "compare": c, "deleted_tokens": d_tok,
            "del_accounting": acc,
            "new_marks": len(new_marks), "marked_total": len(marked),
            "fresh_positions": fresh_pos, "carried_positions": carried_n,
            "gen_chars": len(text)})
        cmp_disp = (f"tool {int(c['names_match'])}/{int(c['args_match'])}"
                    if c["kind"] == "tool_call" else f"sim {c['similarity']}")
        inst = (f"@{base.rsplit(':', 1)[-1]}" if len(bases) > 1 else "")
        acc_disp = (f" exp={exp_del} diff={d_tok - exp_del:+d}"
                    if exp_del is not None else "")
        print(f"    turn {ti:>3}{inst:>6}: pt={u.get('prompt_tokens'):>6} "
              f"hit={hit:>5}% re={u.get('recomputed_tokens'):>5} "
              f"ttft={rows[-1]['ttft_s']}s tot={rows[-1]['total_s']}s "
              f"del={d_tok}{acc_disp} mk=+{len(new_marks)}/{len(marked)} "
              f"cls={len(fresh_pos)}f/{carried_n}c cmp={cmp_disp}", flush=True)
    ok = [r for r in rows if r.get("status") == 200]
    return {
        "file": os.path.basename(path), "policy": policy_age or "none",
        "bases": bases,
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
            "deleted_expected_total": sum(
                (r.get("del_accounting") or {}).get("expected") or 0
                for r in ok),
            "deleted_accounting_checked": stats["del_checked"],
            "deleted_accounting_bad": stats["del_bad"],
            "deleted_accounting_max_abs_diff": stats["del_max_abs"],
            "prompt_tokens_total": sum(r["prompt_tokens"] or 0 for r in ok),
            "cached_tokens_total": sum(r["cached_tokens"] or 0 for r in ok),
            "fresh_delete_turns": stats["fresh_turns"]},
        "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--base-url", default="http://localhost:8915",
                    help="单实例地址")
    ap.add_argument("--base-urls", default="",
                    help="多实例逗号列表（逐轮轮转；如 "
                         "http://localhost:8915,http://localhost:8916）")
    ap.add_argument("--delete-policy-age", type=int, default=0,
                    help="0=不标记；N=tool 结果注入 N 轮后打永久删除标记")
    ap.add_argument("--max-turns", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    bases = ([u.strip() for u in args.base_urls.split(",") if u.strip()]
             or [args.base_url])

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
              f", bases={bases}, sid={sid}) ==", flush=True)
        rep = replay_file(bases, p, sid,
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
                  f" deleted={rep['perf']['deleted_tokens_total']}"
                  f" fresh_turns={rep['perf']['fresh_delete_turns']}",
                  flush=True)
            print(f"   del-accounting: checked="
                  f"{rep['perf']['deleted_accounting_checked']}"
                  f" bad={rep['perf']['deleted_accounting_bad']}"
                  f" max_abs_diff="
                  f"{rep['perf']['deleted_accounting_max_abs_diff']}"
                  f" (receipt={rep['perf']['deleted_tokens_total']}"
                  f" expected={rep['perf']['deleted_expected_total']})",
                  flush=True)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"nonce": nonce, "bases": bases, "reports": reports},
                      fh, ensure_ascii=False, indent=1)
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
    print(f"   del-accounting: bad="
          f"{sum(r['stats']['del_bad'] for r in reports)}/"
          f"{sum(r['stats']['del_checked'] for r in reports)} turns checked"
          f" (max_abs_diff="
          f"{max([r['stats']['del_max_abs'] for r in reports] or [0])})",
          flush=True)


if __name__ == "__main__":
    main()
