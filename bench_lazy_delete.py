#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""懒删除完整基准测试（多轨迹数据集版）：性能 + 精度（输入输出可审计）+ KV 收益。

四臂（滑窗逐轮删除，keep_recent=5）：
  A 原生     ：纯原生请求（无扩展字段），不删除不修剪——上下文膨胀基线
  B 立即     ：独立端点删除（defer=false），立即修剪重发
  C 懒-乐观  ：deferred 即修剪重发（量化分叉重算代价）
  D 懒-保守  ：deferred 段保留，flush 回执后统一修剪（收益路径）

指标口径：
  E2E  逐请求实测（非流式）
  TTFT /metrics 臂级差分（vllm:time_to_first_token_seconds，非流式亦统计）
  TPOT (E2E均值 − TTFT均值)/(生成token数−1)——引擎 TPOT 直方图仅对流式
       请求统计（本基准非流式），此为定义式计算，均值等价、无 P50/P90
  命中率 插件臂取 usage.cached_tokens；A 原生臂取 /metrics 前缀缓存
       counter 差分（若该版本暴露），否则 N/A

臂间 POST /v1/cache/reset 清空引擎 prefix cache（免重启隔离）。
serve 需 CACHE_EDIT_LAZY_DELETE=4096 + CACHE_EDIT_MERGE_SPANS=1。

用法：python3 bench_lazy_delete.py --dataset dataset --out-dir results_lazy_bench
      [--arms A,B,C,D] [--keep-recent 5] [--gen-tokens 8]
"""
import argparse
import glob
import json
import os
import re
import sys
import time
import urllib.request

# 直连 serve，免疫 http_proxy 环境变量（localhost 访问不该走代理，
# 否则网关返回 502 / bench 全部请求失败）
urllib.request.install_opener(
    urllib.request.build_opener(urllib.request.ProxyHandler({})))

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay_trajectory import (  # noqa: E402
    _serialize_assistant, _serialize_tool_result, _tools_text, load_records)

BASE = os.environ.get("BENCH_BASE_URL", "http://localhost:8000")
HONEST = ["不知道", "无法", "没有相关", "未提供", "缺少", "无法确定",
          "没有数据", "未获取", "无法获取", "暂无"]
LOOKUP = ["查看", "提取", "返回结果", "回顾", "查询", "需要从", "读取"]
LAZY_TOKENS = 4096   # 缺省回退值；--lazy-tokens / health 回显优先

ROWS = []                       # 逐请求明细（requests.jsonl）
CUR = {"traj": "-", "arm": "-"}  # 当前轨迹/臂标记（log 用）


# ---------------- 基础 ----------------
def call(path, payload=None, timeout=1200, method=None):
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


def chat(messages, sid=None, labels=None, max_tokens=8):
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


def delete_req(sid, ref, defer):
    body = {"session_id": sid,
            "edits": [{"type": "delete", "cache_reference": ref}],
            "defer": defer}
    t0 = time.time()
    st, r = call("/v1/cache_edits", body)
    return {"st": st, "wall": round(time.time() - t0, 4), "resp": r}


def flush_req(sid):
    t0 = time.time()
    st, r = call("/v1/cache_edits/flush", {"session_id": sid})
    return {"st": st, "wall": round(time.time() - t0, 3), "resp": r}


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


# ---------------- /metrics 采集 ----------------
_PC_CAND = {
    "pc_hits": ["vllm:prefix_cache_hits_total",
                "vllm:gpu_prefix_cache_hits_total"],
    "pc_queries": ["vllm:prefix_cache_queries_total",
                   "vllm:gpu_prefix_cache_queries_total"],
}


def _parse_metrics():
    with urllib.request.urlopen(BASE + "/metrics", timeout=30) as r:
        text = r.read().decode()
    out = {}
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        try:
            name_part, _, val = line.rpartition(" ")
            v = float(val)
        except Exception:
            continue
        if name_part.startswith("vllm:time_to_first_token_seconds"):
            key = "ttft"
        elif name_part.startswith("vllm:time_per_output_token_seconds"):
            key = "tpot"
        elif name_part.startswith("vllm:e2e_request_latency_seconds"):
            key = "e2em"
        else:
            hit = False
            for ck, names in _PC_CAND.items():
                if name_part in names:
                    out.setdefault(ck, {"count": v})
                    hit = True
            if not hit:
                continue
            continue
        d = out.setdefault(key, {"sum": 0.0, "count": 0, "buckets": []})
        if "_bucket" in name_part:
            m = re.search(r'le="([\d.e+]+)"', name_part)
            if m:
                d["buckets"].append((float(m.group(1)), v))
        elif "_sum" in name_part:
            d["sum"] = v
        elif "_count" in name_part:
            d["count"] = int(v)
    return out


def _pct(buckets, p):
    if not buckets:
        return None
    buckets = sorted(buckets)
    total = buckets[-1][1]
    if total <= 0:
        return None
    target = total * p
    for le, n in buckets:
        if n >= target:
            return round(le, 4)
    return None


def diff_metrics(before, after):
    out = {}
    for k in ("ttft", "tpot", "e2em"):
        b, a = before.get(k), after.get(k)
        if not b or not a:
            continue
        n = a["count"] - b["count"]
        if n <= 0:
            continue
        s = a["sum"] - b["sum"]
        buckets = [(le, ca - cb)
                   for (le, cb), (_, ca) in zip(b["buckets"], a["buckets"])]
        out[k] = {"count": n, "mean_s": round(s / n, 4),
                  "p50": _pct(buckets, 0.5), "p90": _pct(buckets, 0.9)}
    # 前缀缓存 counter 差分（A 原生臂命中率）
    for ck in _PC_CAND:
        b, a = before.get(ck), after.get(ck)
        if b and a:
            out[ck] = {"hits": a["count"] - b["count"]}
    return out


def probe_metrics_support():
    before = _parse_metrics()
    for _ in range(2):
        chat([{"role": "user", "content": "metrics 探针 1+1=？"}],
             max_tokens=4)
    after = _parse_metrics()
    n = (after.get("ttft", {}).get("count", 0)
         - before.get("ttft", {}).get("count", 0))
    has_pc = any(k in after for k in _PC_CAND)
    print(f"  [probe] TTFT count 增量={n} ({'OK' if n >= 2 else 'N/A'}) · "
          f"prefix-cache counters={'有' if has_pc else '无'}", flush=True)
    return n >= 2, has_pc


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


def build_msgs(record, upto=None, drop_ids=None):
    """消息 → (serve messages, labels)。

    upto=None：全量（多行轨迹逐行回放 / 终态追问）；
    upto=k：截断前 k 条消息（单条终态轨迹模拟多轮，example3 兼容）。
    段尾统一 \\n，删段后重发与压缩链逐字对齐。
    """
    drop = set(drop_ids or [])
    src = (record["request"]["messages"] if upto is None
           else record["request"]["messages"][:upto])
    out = [{"role": "system", "content": record["_system"]}]
    labels = []
    for m in src:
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
                labels.append({"cache_reference": tid, "content": txt})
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


def extract_fact(text):
    """从 tool_result 序列化 JSON 提取 (key, 4-8位数字) 特征事实。"""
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


# ---------------- 滑窗回放（场景 1）----------------
def run_slide(arm, records, keep, gen, out):
    """逐轮滑窗回放。records = 轨迹全部记录（时间序）：
    - 多行轨迹（真实 jsonl）：每行即一轮真实请求（消息逐轮累积），逐行回放
    - 单行轨迹（example3 类）：取终态记录按 upto=2i-1 截断模拟 7 轮
    """
    sid = f"lzb_{arm}"
    native = (arm == "A")
    multi = len(records) > 1
    final_rec = records[-1]
    refs_final = tool_refs(final_rec)
    n_rounds = len(records) if multi else 7
    requested = set()
    flushed = set()
    rounds = []
    n_del_req = 0
    tot_surgery_ms = tot_del_wall = 0.0
    prev_visible = []
    for i in range(1, n_rounds + 1):
        if multi:
            rec_line = records[i - 1]
            upto = None
            visible = [t for t, _ in tool_refs(rec_line)]
        else:
            rec_line = final_rec
            upto = 2 * i - 1
            visible = [t for t, mi in refs_final if mi < upto]
        over = ([t for t in visible[:-keep] if t in prev_visible]
                if len(visible) > keep else [])
        new_del = [t for t in over if t not in requested]
        flush_refs_now = []
        if not native:
            for t in new_del:
                d = delete_req(sid, t, defer=(arm in "CD"))
                requested.add(t)
                n_del_req += 1
                tot_del_wall += d["wall"]
                rec = d["resp"]
                for x in (rec.get("deleted", []) + rec.get("flushed", [])):
                    flush_refs_now.append(x["cache_reference"])
                log("delete", round_no=i, ref=t, st=d["st"], wall=d["wall"],
                    deferred=bool(rec.get("deferred")),
                    deleted=[{"ref": x["cache_reference"],
                              "tokens": x["tokens"],
                              "surgery_ms": x.get("surgery_ms")}
                             for x in rec.get("deleted", [])],
                    error=rec.get("errors") or rec.get("error"))
                if d["st"] != 200:
                    print(f"    !! delete {t[-12:]} st={d['st']} "
                          f"{json.dumps(rec)[:100]}", flush=True)
        if flush_refs_now:
            flushed |= set(flush_refs_now)
        if native:
            drop = set()
        elif arm == "D":
            drop = flushed
        else:
            drop = requested
        msgs, labels = build_msgs(rec_line, upto=upto, drop_ids=drop)
        g = chat(msgs, sid=(None if native else sid),
                 labels=(None if native else labels))
        prev_visible = visible
        cached, prompt = usage_cached(g["resp"]) if g["st"] == 200 else (0, 0)
        rounds.append({"round": i, "st": g["st"], "wall": g["wall"],
                       "prompt": prompt, "cached": cached,
                       "recomputed": max(0, prompt - cached)})
        log("chat", round_no=i, st=g["st"], wall=g["wall"], prompt=prompt,
            cached=cached, recomputed=max(0, prompt - cached),
            n_labels=len(labels), drop_n=len(drop))
        print(f"    r{i}: st={g['st']} wall={g['wall']}s "
              f"cached={cached}/{prompt} drop={len(drop)}", flush=True)
    tail_flush = None
    if arm in "CD":
        tail_flush = flush_req(sid)
        fl = tail_flush["resp"].get("flushed", [])
        tot_surgery_ms += sum(x.get("surgery_ms", 0) for x in fl)
        log("flush", wall=tail_flush["wall"],
            flushed=[{"ref": x["cache_reference"], "tokens": x["tokens"],
                      "surgery_ms": x.get("surgery_ms")} for x in fl],
            errors=tail_flush["resp"].get("errors"))
    for r in ROWS:
        if r["traj"] == CUR["traj"] and r["arm"] == arm \
                and r["kind"] == "delete":
            for x in r.get("deleted", []):
                tot_surgery_ms += x.get("surgery_ms", 0)
    out["rounds"] = rounds
    arm_total = (sum(r["wall"] for r in rounds) + tot_del_wall
                 + (tail_flush["wall"] if tail_flush else 0.0))
    out["summary"] = {
        "n_chat": len(rounds),
        "chat_ok": sum(1 for r in rounds if r["st"] == 200),
        "e2e_mean_s": round(
            sum(r["wall"] for r in rounds) / max(1, len(rounds)), 3),
        "arm_total_s": round(arm_total, 3),
        "delete_wall_mean_ms": round(tot_del_wall * 1000 / max(1, n_del_req),
                                     1) if n_del_req else 0.0,
        "n_delete_req": n_del_req,
        "surgery_total_ms": round(tot_surgery_ms, 1),
        "cached_total": sum(r["cached"] for r in rounds),
        "prompt_total": sum(r["prompt"] for r in rounds),
        "recomputed_total": sum(r["recomputed"] for r in rounds),
    }


# ---------------- 终态追问（场景 2：精度）----------------
def run_precision(arm, record, refs_seq, out):
    sid = f"lzb_{arm}_q"
    native = (arm == "A")
    facts = {}
    for t, _ in refs_seq:
        f = extract_fact(seg_text(record, t))
        if f:
            facts[t] = f
    all_tids = [t for t, _ in refs_seq]
    del_cand = [t for t in all_tids[:6] if t in facts]
    del_tids = del_cand[:1]
    keep_cand = [t for t in reversed(all_tids)
                 if t in facts and t not in del_tids]
    if not del_tids or not keep_cand:
        out["precision"] = {"skipped": "无可构造特征事实题"}
        return
    keep_tid = keep_cand[0]
    msgs, labels = build_msgs(record)          # 终态全量消息
    g = chat(msgs, sid=(None if native else sid),
             labels=(None if native else labels), max_tokens=8)
    log("q_register", st=g["st"], wall=g["wall"])
    if not native:
        for t in del_tids:
            d = delete_req(sid, t, defer=(arm in "CD"))
            log("q_delete", ref=t, st=d["st"], wall=d["wall"],
                deferred=bool(d["resp"].get("deferred")))
    res = {"del_tids": [t[-12:] for t in del_tids],
           "del_fact": facts[del_tids[0]], "keep_fact": facts[keep_tid]}

    def ask(q, tag, drop):
        msgs2, _ = build_msgs(record, drop_ids=drop)
        gg = chat(msgs2 + [{"role": "user", "content": q}],
                  sid=(None if native else sid), max_tokens=384)
        txt = ""
        try:
            txt = gg["resp"]["choices"][0]["message"]["content"] or ""
        except Exception:
            pass
        cached, prompt = usage_cached(gg["resp"])
        log("q_ask", tag=tag, st=gg["st"], wall=gg["wall"], q=q,
            answer=txt[:2000], cached=cached, prompt=prompt)
        return txt

    if not native and arm in "CD":
        q = f"根据之前的工具调用结果，{res['del_fact'][0]} 的值是多少？只回答数字。"
        res["deferred_q"] = q
        res["deferred_answer"] = ask(q, "deleted_deferred", set(del_tids))
        res["deferred_verdict"] = judge_deleted(
            res["deferred_answer"], res["del_fact"][1], None)
        fr = flush_req(sid)
        log("q_flush", wall=fr["wall"],
            flushed=[x["cache_reference"]
                     for x in fr["resp"].get("flushed", [])])
    qk = f"根据之前的工具调用结果，{res['keep_fact'][0]} 的值是多少？只回答数字。"
    res["keep_q"] = qk
    res["keep_answer"] = ask(qk, "kept", (set() if native
                                          else set(del_tids)))
    res["keep_ok"] = res["keep_fact"][1] in res["keep_answer"]
    qd = f"根据之前的工具调用结果，{res['del_fact'][0]} 的值是多少？只回答数字。"
    res["deleted_q"] = qd
    res["deleted_answer"] = ask(qd, "deleted", (set() if native
                                                else set(del_tids)))
    kept_text = "".join(m["content"] for m in
                        build_msgs(record, drop_ids=set(del_tids))[0]
                        if isinstance(m.get("content"), str))
    res["deleted_verdict"] = judge_deleted(
        res["deleted_answer"], res["del_fact"][1], kept_text)
    out["precision"] = res


# ---------------- 主流程 ----------------
def arm_final_metrics(arm_out, gen):
    """臂结束后回填 TTFT/TPOT/命中率（metrics 差分 + 定义式 TPOT）。"""
    s = arm_out.get("summary")
    md = arm_out.pop("_mdiff", None)
    if not s or not md:
        return
    s["metrics"] = {k: v for k, v in md.items() if k in ("ttft", "tpot")}
    ttft = (md.get("ttft") or {}).get("mean_s")
    if ttft:
        s["ttft_mean_s"] = ttft
        # TPOT 定义式：(E2E − TTFT) / (生成 token 数 − 1)
        # 引擎 TPOT 直方图仅对流式请求统计，本基准非流式 → 均值等价、无分布
        s["tpot_mean_s"] = round((s["e2e_mean_s"] - ttft) / (gen - 1), 4)
    # A 原生臂命中率（引擎 counter 差分；插件臂以 usage 为准已入 summary）
    if "pc_hits" in md and "pc_queries" in md and s["prompt_total"] > 0:
        pass  # counter 名因版本而异，命中已在 usage 路径覆盖；A 臂由 TTFT/E2E 反映
    if "pc_hits" in md:
        s["pc_hits_diff"] = md["pc_hits"].get("hits")


def aggregate(trajs):
    out = {}
    for arm in "ABCD":
        acc, n = {}, 0
        cached_t = prompt_t = 0
        for t in trajs:
            s = (t.get("arms") or {}).get(arm, {}).get("summary")
            if not s:
                continue
            n += 1
            for k in ("e2e_mean_s", "arm_total_s", "ttft_mean_s",
                      "tpot_mean_s", "delete_wall_mean_ms",
                      "surgery_total_ms", "recomputed_total",
                      "cached_total", "prompt_total"):
                acc[k] = acc.get(k, 0.0) + (s.get(k) or 0.0)
            cached_t += s.get("cached_total") or 0
            prompt_t += s.get("prompt_total") or 0
        if not n:
            continue
        out[arm] = {k: round(v / n, 4) for k, v in acc.items()}
        out[arm]["hit_rate"] = (round(cached_t / prompt_t, 4)
                                if prompt_t else None)
        out[arm]["n_traj"] = n
    return out


def main():
    global BASE, LAZY_TOKENS
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset",
                    help="轨迹 JSON 文件或目录（目录取全部 *.json）")
    ap.add_argument("--out-dir", default="results_lazy_bench")
    ap.add_argument("--arms", default="A,B,C,D")
    ap.add_argument("--keep-recent", type=int, default=5)
    ap.add_argument("--gen-tokens", type=int, default=8)
    ap.add_argument("--base-url", default=BASE,
                    help="serve 地址（默认 %s，可用 BENCH_BASE_URL 环境变量）"
                         % BASE)
    ap.add_argument("--lazy-tokens", type=int, default=None,
                    help="懒删除阈值；缺省读服务端 health 回显"
                         "（CACHE_EDIT_LAZY_DELETE），再回退 4096")
    args = ap.parse_args()
    BASE = args.base_url.rstrip("/")
    os.makedirs(args.out_dir, exist_ok=True)

    if os.path.isdir(args.dataset):
        files = sorted(set(
            glob.glob(os.path.join(args.dataset, "*.json"))
            + glob.glob(os.path.join(args.dataset, "*.jsonl"))))
    else:
        files = [args.dataset]
    if not files:
        raise SystemExit(f"no dataset under {args.dataset}")

    st, h = call("/v1/cache/edit/health")
    if st != 200 or not h.get("ok"):
        raise SystemExit(f"serve not ok: {st}")
    if args.lazy_tokens is not None:
        LAZY_TOKENS = args.lazy_tokens
    ttft_ok, has_pc = probe_metrics_support()

    report = {"meta": {
        "datasets": files, "keep_recent": args.keep_recent,
        "base_url": BASE,
        "lazy_threshold": LAZY_TOKENS, "gen_tokens": args.gen_tokens,
        "ttft_metrics_ok": ttft_ok, "pc_counters": has_pc,
        "tpot_note": ("TPOT=(E2E-TTFT)/(gen-1) 定义式；引擎 TPOT 直方图"
                      "仅统计流式请求，本基准非流式")}, "trajectories": []}

    for f in files:
        CUR["traj"] = os.path.basename(f)
        records = load_records(f)
        for r in records:
            r["_system"] = system_text(r)
        record = records[-1]
        refs_seq = tool_refs(record)
        mode = "per-record" if len(records) > 1 else "synthetic"
        print(f"\n########## 轨迹 {CUR['traj']} "
              f"(记录={len(records)} 行 · 段数={len(refs_seq)} · "
              f"模式={mode}) ##########", flush=True)
        traj = {"file": CUR["traj"], "n_records": len(records),
                "n_segs": len(refs_seq), "mode": mode, "arms": {}}
        for arm in [a.strip() for a in args.arms.split(",")]:
            CUR["arm"] = arm
            print(f"  ======== 臂 {arm} ========", flush=True)
            reset_cache()
            m0 = _parse_metrics() if ttft_ok else None
            arm_out = {}
            run_slide(arm, records, args.keep_recent,
                      args.gen_tokens, arm_out)
            run_precision(arm, record, refs_seq, arm_out)
            if m0 is not None:
                arm_out["_mdiff"] = diff_metrics(m0, _parse_metrics())
            arm_final_metrics(arm_out, args.gen_tokens)
            traj["arms"][arm] = arm_out
            s = arm_out["summary"]
            hit = (round(s["cached_total"] / s["prompt_total"], 3)
                   if s.get("prompt_total") else None)
            print(f"  [臂 {arm}] E2E={s['e2e_mean_s']}s "
                  f"臂总={s['arm_total_s']}s 命中={hit} "
                  f"重算={s['recomputed_total']} "
                  f"TTFT={s.get('ttft_mean_s')} "
                  f"TPOT={s.get('tpot_mean_s')} "
                  f"删均={s['delete_wall_mean_ms']}ms", flush=True)
        report["trajectories"].append(traj)
    report["overall"] = aggregate(report["trajectories"])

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
