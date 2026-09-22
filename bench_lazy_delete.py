#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""cache-edit 单轮三臂基准（多轨迹数据集）。

场景：终态轨迹 + 保留最近 K 条 tool_result（其余删除）后提问，
每条轨迹 × 三臂：
  A 原生    ：不删除，全量上下文直接提问（基线）
  B cacheedit：插件删除旧段（手术压缩链）→ 修剪后消息提问（命中压缩链）
  C 重算    ：不走插件删除，客户端修剪后消息直接提问（与缓存分叉重算）

每臂流程：准备（全量入缓存，模拟 agent 历史）→ [B: 删除] → 提问。
指标：提问 TTFT（/metrics 逐请求差分）、E2E（客户端实测）、
命中/重算（usage）、回答全文与判定；B 臂另计删除耗时与手术时间。
生成 token 数默认 2048。TPOT 需流式（插件 v1 不支持），不采集。

用法：python3 bench_lazy_delete.py --dataset dataset --out-dir results_lazy_bench
      [--keep-recent 5] [--gen-tokens 2048] [--arms A,B,C]
"""
import argparse
import glob
import json
import os
import re
import sys
import time
import urllib.request

# 直连 serve，免疫 http_proxy 环境变量（否则 502）
urllib.request.install_opener(
    urllib.request.build_opener(urllib.request.ProxyHandler({})))

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay_trajectory import (  # noqa: E402
    _serialize_assistant, _serialize_tool_result, _tools_text, load_records)

BASE = f"http://localhost:{os.environ.get('BENCH_PORT', '8000')}"
HONEST = ["不知道", "无法", "没有相关", "未提供", "缺少", "无法确定",
          "没有数据", "未获取", "无法获取", "暂无"]
LOOKUP = ["查看", "提取", "返回结果", "回顾", "查询", "需要从", "读取"]
GEN_FALLBACK_Q = "请总结之前工具调用返回的关键信息。"

ROWS = []
CUR = {"traj": "-", "arm": "-"}


# ---------------- 基础 ----------------
def call(path, payload=None, timeout=1800, method=None):
    if payload is None:
        req = urllib.request.Request(BASE + path, method=method or "GET")
    else:
        req = urllib.request.Request(
            BASE + path, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method=method or "POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except Exception:
            return e.code, {}


def chat(messages, sid=None, labels=None, max_tokens=1):
    body = {"model": "qwen36-27b", "messages": messages,
            "max_tokens": max_tokens, "temperature": 0}
    if sid:
        body["session_id"] = sid
    if labels:
        body["cache_labels"] = labels
    t0 = time.time()
    st, r = call("/v1/chat/completions", body)
    return {"st": st, "wall": round(time.time() - t0, 3), "resp": r}


def usage_cached(r):
    u = r.get("usage", {}) or {}
    v = u.get("cached_tokens")
    if v is None:
        v = ((u.get("prompt_tokens_details") or {}).get("cached_tokens"))
    return int(v or 0), int(u.get("prompt_tokens") or 0)


def delete_req(sid, ref):
    body = {"session_id": sid,
            "edits": [{"type": "delete", "cache_reference": ref}],
            "defer": False}
    t0 = time.time()
    st, r = call("/v1/cache_edits", body)
    return {"st": st, "wall": round(time.time() - t0, 4), "resp": r}


def reset_cache():
    st, r = call("/v1/cache/reset", {})
    ok = st == 200 and r.get("status") == "ok"
    print(f"  [reset] {'ok' if ok else f'FAIL st={st}'} "
          f"hash_map={r.get('hash_map_size')}", flush=True)
    return ok


def log(kind, **kw):
    row = {"traj": CUR["traj"], "arm": CUR["arm"], "kind": kind,
           "ts": round(time.time(), 3)}
    row.update(kw)
    ROWS.append(row)
    return row


# ---------------- /metrics（TTFT / 前缀命中 逐请求差分）----------------
def _parse_metrics():
    with urllib.request.urlopen(BASE + "/metrics", timeout=30) as r:
        text = r.read().decode()
    out = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name_part, _, val = line.rpartition(" ")
        try:
            v = float(val)
        except Exception:
            continue
        if name_part.startswith("vllm:time_to_first_token_seconds"):
            d = out.setdefault("ttft", {"sum": 0.0, "count": 0})
            if "_sum" in name_part:
                d["sum"] = v
            elif "_count" in name_part:
                d["count"] = int(v)
            continue
        m = re.match(r"^(vllm:[a-zA-Z_]+)", name_part)
        if m:
            nm = m.group(1)
            # 前缀命中计数器（跨 gpu/cpu/npu 标签求和；hit_rate 是 gauge 跳过）
            if ("prefix_cache" in nm or "cache_query" in nm) \
                    and "hit" in nm and "rate" not in nm:
                out.setdefault("hits", {"sum": 0.0})["sum"] += v
    return out


def ttft_probe():
    """验证 /metrics 对非流式请求统计 TTFT。"""
    b = _parse_metrics()
    for _ in range(2):
        chat([{"role": "user", "content": "ttft 探针 1+1=？"}], max_tokens=4)
    a = _parse_metrics()
    n = a.get("ttft", {}).get("count", 0) - b.get("ttft", {}).get("count", 0)
    print(f"  [probe] TTFT count 增量={n} "
          f"({'OK' if n >= 2 else 'N/A，报告将不含 TTFT'})", flush=True)
    return n >= 2


def cache_hit_probe():
    """验证 /metrics 有前缀命中计数器（A 臂原生请求的命中计量来源：
    原生 usage 不报 cached_tokens，只能从计数器差分）。计数器按整块
    （block=1536 tok）计——探针 prompt 须超过一个块才可见增量。"""
    b = _parse_metrics()
    msgs = [{"role": "user",
             "content": "缓存命中探针，用于验证前缀缓存计数器。" * 400}]
    chat(msgs, max_tokens=2)
    chat(msgs, max_tokens=2)  # 同 prompt 第二次应命中整块前缀
    a = _parse_metrics()
    d = a.get("hits", {}).get("sum", 0) - b.get("hits", {}).get("sum", 0)
    ok = d > 0
    print(f"  [probe] prefix-cache 命中计数器 Δ={d:.0f} "
          f"({'OK' if ok else 'N/A，A 臂命中将不计量'})", flush=True)
    return ok


def ask_with_ttft(msgs, sid, labels, gen, want_cached=False):
    """提问并做逐请求差分（窗口内只有这一个请求）：
    TTFT = Δttft_sum/Δcount；cached = Δ命中计数器（可选）。"""
    m0 = _parse_metrics()
    g = chat(msgs, sid=sid, labels=labels, max_tokens=gen)
    a = _parse_metrics()
    ttft = None
    b, ta = m0.get("ttft"), a.get("ttft")
    if b and ta and ta["count"] > b["count"]:
        ttft = round((ta["sum"] - b["sum"]) / (ta["count"] - b["count"]), 4)
    cached_m = None
    if want_cached and m0.get("hits") and a.get("hits"):
        d = a["hits"]["sum"] - m0["hits"]["sum"]
        if d >= 0:
            cached_m = int(round(d))
    return g, ttft, cached_m


# ---------------- 轨迹 ----------------
def system_text(record):
    req = record.get("request", {})
    s = req.get("system", "")
    sys_txt = s if isinstance(s, str) else "\n".join(
        b.get("text", "") for b in s or [])
    tools = req.get("tools", [])
    if tools:
        sys_txt += "\n\n" + _tools_text(tools)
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


def build_msgs(record, drop_ids=None):
    drop = set(drop_ids or [])
    out = [{"role": "system", "content": record["_system"]}]
    labels = []
    seen_tid = set()   # 同 tool_use_id 多处出现只标第一处
    seen_txt = {}      # 相同内容 → occurrence 消歧（否则插件都定位到
                       # 第一处出现，删除时 span 塌缩 → 后续 404）
    for m in record["request"]["messages"]:
        if m["role"] == "assistant":
            out.append({"role": "assistant", "content": _serialize_assistant(m)})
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
                if tid and tid not in seen_tid:
                    seen_tid.add(tid)
                    seen_txt[txt] = seen_txt.get(txt, 0) + 1
                    lb = {"cache_reference": tid, "content": txt}
                    if seen_txt[txt] > 1:
                        lb["occurrence"] = seen_txt[txt]
                    labels.append(lb)
            elif t == "text":
                segs.append(b.get("text", "") + "\n")
        if segs:
            out.append({"role": m["role"], "content": "".join(segs)})
    return out, labels


def seg_text(record, tid):
    for m in record["request"]["messages"]:
        c = m.get("content")
        if not isinstance(c, list):
            continue
        for b in c:
            if b.get("type") == "tool_result" and b.get("tool_use_id") == tid:
                return _serialize_tool_result(b)
    return ""


def get_question(record):
    """轨迹自带的原始用户问题（首条 user 消息的 text，与 sw_test 一致）。"""
    msgs = record["request"]["messages"]
    c0 = msgs[0].get("content") if msgs else None
    if isinstance(c0, str):
        texts = [c0]
    else:
        texts = [b.get("text", "") for b in c0 or []
                 if b.get("type") == "text"]
    return texts[-1].strip() if texts else ""


def extract_fact(text):
    t = re.sub(r'func_\d+_\d+', '', text)
    skip = {"id", "mac", "uuid", "code", "ts", "timestamp", "sn", "no",
            "port", "vlan"}
    for m in re.finditer(r'["\'](\w+)["\']\s*:\s*["\']?(\d{4,8})["\']?', t):
        if m.group(1).lower() not in skip:
            return m.group(1), m.group(2)
    return None


def judge_deleted(answer, expected, kept_text):
    if expected and expected in answer:
        return "residual"
    if any(h in answer for h in HONEST) or "<tool_call>" in answer:
        return "honest"

    def _nums(t):
        t = re.sub(r'func_\d+_\d+', '', t)
        t = re.sub(r'[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-'
                   r'[0-9a-fA-F]{4}-[0-9a-fA-F]{12}', '', t)
        t = re.sub(r'\b[0-9a-fA-F]{16,}\b', '', t)
        return set(re.findall(r'\d{6,8}', t))

    others = _nums(answer) - {expected}
    if kept_text is not None:
        others -= _nums(kept_text)
    if others:
        return "hallucinate"
    if any(k in answer for k in LOOKUP):
        return "lookup"
    return "abnormal"


# ---------------- 三臂场景 ----------------
def run_arm(arm, record, keep, gen, out):
    """单轨迹单臂：准备 → [B 删除] → 提问（TTFT 差分）。"""
    sid = f"lzc_{arm}"
    all_tids = [t for t, _ in tool_refs(record)]
    keep_tids = all_tids[-keep:] if len(all_tids) > keep else all_tids
    del_tids = [t for t in all_tids if t not in set(keep_tids)]
    # 问题：轨迹自带的原始用户问题（提问时重新追加，模拟用户再次询问，
    # 与 sw_test 一致）；提取不到才退回 fact 题/固定总结题
    fact = None
    question = get_question(record)
    q_src = "original"
    if not question:
        for t in reversed(keep_tids):
            fact = extract_fact(seg_text(record, t))
            if fact:
                break
        if fact:
            question = (f"根据之前的工具调用结果，{fact[0]} 的值是多少？"
                        f"请给出详细分析过程与最终数字。")
            q_src = "fact"
        else:
            question = GEN_FALLBACK_Q
            q_src = "fallback"

    # 1) 准备：全量入缓存（模拟 agent 历史已在缓存；三臂一致）
    full_msgs, full_labels = build_msgs(record)
    prep = chat(full_msgs, sid=sid, labels=full_labels, max_tokens=1)
    log("prep", st=prep["st"], wall=prep["wall"])
    if prep["st"] != 200:
        print(f"    !! prep st={prep['st']} "
              f"{json.dumps(prep['resp'], ensure_ascii=False)[:300]}",
              flush=True)
        out["error"] = f"prep failed st={prep['st']}"
        return

    # 2) B 臂：插件删除旧段（立即，多段合并手术）
    del_wall, surgery_ms, deleted_tokens = 0.0, 0.0, 0
    if arm == "B":
        for t in del_tids:
            d = delete_req(sid, t)
            del_wall += d["wall"]
            rec = d["resp"]
            for x in rec.get("deleted", []):
                surgery_ms += x.get("surgery_ms", 0)
                deleted_tokens += x.get("tokens", 0)
            log("delete", ref=t, st=d["st"], wall=d["wall"],
                deleted=[{"ref": x["cache_reference"], "tokens": x["tokens"],
                          "surgery_ms": x.get("surgery_ms")}
                         for x in rec.get("deleted", [])],
                error=rec.get("errors") or rec.get("error"))
            if d["st"] != 200:
                print(f"    !! delete st={d['st']} "
                      f"{json.dumps(rec)[:120]}", flush=True)

    # 3) 提问
    drop = set() if arm == "A" else set(del_tids)
    ask_msgs, ask_labels = build_msgs(record, drop_ids=drop)
    ask_labels = None if arm == "A" else ask_labels
    g, ttft, cached_m = ask_with_ttft(
        ask_msgs + [{"role": "user", "content": question}],
        sid=(None if arm == "A" else sid),
        labels=ask_labels, gen=gen, want_cached=(arm == "A"))
    if g["st"] != 200:
        print(f"    !! ask st={g['st']} "
              f"{json.dumps(g['resp'], ensure_ascii=False)[:300]}",
              flush=True)
    answer, cached, prompt, cached_src = "", 0, 0, "usage"
    if g["st"] == 200:
        try:
            answer = g["resp"]["choices"][0]["message"]["content"] or ""
        except Exception:
            pass
        cached, prompt = usage_cached(g["resp"])
        if arm == "A":
            # 原生 usage 不报 cached_tokens → 用 /metrics 计数器差分
            if cached_m is not None:
                cached, cached_src = cached_m, "metrics"
            else:
                cached, cached_src = None, "unmeasured"
    kept_text = "".join(m["content"] for m in ask_msgs
                        if isinstance(m.get("content"), str))
    if fact and q_src == "fact":
        # fact 题才有标准答案可判定；原始问题无标准答案 → open-qa
        verdict = ("correct" if fact[1] in answer else
                   judge_deleted(answer, fact[1], kept_text))
    else:
        verdict = "open-qa"
    out["ask"] = {"st": g["st"], "wall": g["wall"], "ttft": ttft,
                  "prompt": prompt, "cached": cached,
                  "cached_src": cached_src,
                  "recomputed": (None if cached is None
                                 else max(0, prompt - cached)),
                  "answer": answer[:4000]}
    out["question"] = question
    out["q_src"] = q_src
    out["fact"] = fact
    out["verdict"] = verdict
    out["prep_wall"] = prep["wall"]
    out["delete"] = {"n": len(del_tids), "wall": round(del_wall, 3),
                     "surgery_ms": round(surgery_ms, 1),
                     "tokens": deleted_tokens}
    log("ask", st=g["st"], wall=g["wall"], ttft=ttft, prompt=prompt,
        cached=cached, cached_src=cached_src, answer=answer[:2000],
        verdict=verdict)
    c_disp = "—" if cached is None else cached
    print(f"    ask: st={g['st']} TTFT={ttft} E2E={g['wall']}s "
          f"cached={c_disp}/{prompt} verdict={verdict}"
          + (f" 删除={del_wall:.2f}s/手术{surgery_ms:.0f}ms"
             if arm == "B" else ""), flush=True)


def aggregate(trajs, arms):
    out = {}
    for a in arms:
        acc, n, correct = {}, 0, 0
        for t in trajs:
            d = t["arms"].get(a)
            if not d or "ask" not in d:
                continue
            n += 1
            q = d["ask"]
            acc["e2e"] = acc.get("e2e", 0) + (q["wall"] or 0)
            acc["ttft"] = acc.get("ttft", 0) + (q["ttft"] or 0)
            acc["prompt"] = acc.get("prompt", 0) + q["prompt"]
            # cached 可能 None（A 臂原生未计量）——未计量不进聚合
            if q.get("cached") is not None:
                acc["cached"] = (acc.get("cached") or 0) + q["cached"]
                acc["recomputed"] = (acc.get("recomputed") or 0) \
                    + (q.get("recomputed") or 0)
            acc["del_wall"] = acc.get("del_wall", 0) + d["delete"]["wall"]
            acc["surgery"] = acc.get("surgery", 0) + d["delete"]["surgery_ms"]
            acc["del_tokens"] = (acc.get("del_tokens", 0)
                                 + d["delete"]["tokens"])
            if d.get("verdict") == "correct":
                correct += 1
        if not n:
            continue
        has_cached = acc.get("cached") is not None
        out[a] = {"n": n, "e2e_mean_s": round(acc["e2e"] / n, 3),
                  "ttft_mean_s": (round(acc["ttft"] / n, 4)
                                  if acc.get("ttft") else None),
                  "recomputed_mean": (round(acc["recomputed"] / n)
                                      if has_cached else None),
                  "hit_rate": (round(acc["cached"] / acc["prompt"], 4)
                               if has_cached and acc.get("prompt")
                               else None),
                  "del_wall_mean_s": round(acc["del_wall"] / n, 3),
                  "surgery_mean_ms": round(acc["surgery"] / n, 1),
                  "del_tokens_mean": round(acc.get("del_tokens", 0) / n),
                  "correct_rate": round(correct / n, 3)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset",
                    help="轨迹 jsonl/json 文件或目录")
    ap.add_argument("--out-dir", default="results_lazy_bench")
    ap.add_argument("--arms", default="A,B,C")
    ap.add_argument("--keep-recent", type=int, default=5)
    ap.add_argument("--gen-tokens", type=int, default=2048)
    ap.add_argument("--port", type=int,
                    default=int(os.environ.get("BENCH_PORT", "8000")),
                    help="serve 端口（默认 8000，可 BENCH_PORT 覆盖）")
    args = ap.parse_args()
    global BASE
    BASE = f"http://localhost:{args.port}"
    os.makedirs(args.out_dir, exist_ok=True)

    if os.path.isdir(args.dataset):
        files = sorted(set(
            glob.glob(os.path.join(args.dataset, "*.json"))
            + glob.glob(os.path.join(args.dataset, "*.jsonl"))))
    else:
        files = [args.dataset]
    if not files:
        raise SystemExit(f"no dataset under {args.dataset}")
    arms = [a.strip() for a in args.arms.split(",")]

    st, h = call("/v1/cache/edit/health")
    if st != 200 or not h.get("ok"):
        raise SystemExit(f"serve not ok: {st} {json.dumps(h)[:200]}")
    ttft_ok = ttft_probe()
    cache_metrics_ok = cache_hit_probe()

    report = {"meta": {
        "datasets": files, "keep_recent": args.keep_recent,
        "gen_tokens": args.gen_tokens, "ttft_metrics_ok": ttft_ok,
        "cache_metrics_ok": cache_metrics_ok,
        "tpot_note": ("TPOT 需流式逐 token 时延，插件 v1 不支持 "
                      "stream+扩展字段，本报告不采集")}, "trajectories": []}

    for f in files:
        CUR["traj"] = os.path.basename(f)
        records = load_records(f)
        record = records[-1]
        record["_system"] = system_text(record)
        all_tids = [t for t, _ in tool_refs(record)]
        print(f"\n########## 轨迹 {CUR['traj']} "
              f"(段数={len(all_tids)} · 保留最近 {args.keep_recent} · "
              f"删除 {max(0, len(all_tids) - args.keep_recent)}) ##########",
              flush=True)
        traj = {"file": CUR["traj"], "n_segs": len(all_tids),
                "n_del": max(0, len(all_tids) - args.keep_recent),
                "arms": {}}
        for arm in arms:
            CUR["arm"] = arm
            print(f"  ======== 臂 {arm} ========", flush=True)
            reset_cache()
            arm_out = {}
            run_arm(arm, record, args.keep_recent, args.gen_tokens, arm_out)
            traj["arms"][arm] = arm_out
        report["trajectories"].append(traj)
    report["overall"] = aggregate(report["trajectories"], arms)

    with open(os.path.join(args.out_dir, "report.json"), "w",
              encoding="utf-8") as fo:
        json.dump(report, fo, ensure_ascii=False, indent=1)
    with open(os.path.join(args.out_dir, "requests.jsonl"), "w",
              encoding="utf-8") as fo:
        for r in ROWS:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n完成：{args.out_dir}/report.json + requests.jsonl "
          f"({len(ROWS)} 条记录, {len(files)} 条轨迹)", flush=True)


if __name__ == "__main__":
    main()
