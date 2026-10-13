#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""agent 节奏影子模式测试（逐轮全生成）：逐轮回放 + 逐轮滑窗删除 +
逐批摘要随轮注入 + **每一轮完整生成并与该轮原轨迹 response 对比**。

影子模式：每轮生成结果只作观测对照（对比进可视化），下一轮的历史
**始终用原轨迹内容**（生成的 response 不进回放历史）。

对比口径（按原 response 形态）：
  - 工具调用轮：工具名一致 / 参数一致（compare_answers tool_call 型）
  - 文本终答轮：文本相似度（text 型）
  - 形态分歧（原=工具调用 生成=文本，或反之）：单独计数标注
  - 末轮无录制（轨迹止于工具结果）：末轮补问生成，无对比

inline-only 协议：删除全部经 chat body 的 cache_edits（BS 臂 marker 按
health 生效模板本地预计算、原位预置，删除随当轮请求内联执行；每批删除
即注入摘要日志——独立 user 消息追加在该轮末尾，历史只增不改）。

每文件四臂（同一多轮消息形态，逐轮完整生成）：
  A   基线：逐轮回放（无删除）
  B   滑窗：逐轮内联纯删除（保留最近 K 个 tool_result）
  BS  滑窗墓碑+逐批摘要：同 B 策略，墓碑替换 + 每批删除即注入摘要日志
  C   朴素修剪：同滑窗策略但客户端纯修剪，从不调删除 API（诚实基线）

关注点（按验收要求）：
  1. 功能正确性：每轮 200、删除轮回执非空、非删除轮零删除、
     A/B/BS 第 2 轮起命中 > 0
  2. 每轮生成 vs 原轨迹 response 对比（全部进可视化）；下一步用原轨迹

用法：
  python3 agent_rhythm_shadow_test.py error_dataset --base-url http://localhost:8915 \
      --abstract-dir abstract --out-dir results_shadow
"""
import argparse
import glob
import html
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay_trajectory import (  # noqa: E402
    _serialize_assistant, _serialize_tool_result, _tools_text, load_records)
from precision_test import compare_answers, parse_calls   # noqa: E402
from precision_test_serve import chat                 # noqa: E402
import bench_lazy_delete as BENCH                     # noqa: E402

GEN = int(os.environ.get("GEN_TOKENS", "2048"))


# ---------------- 轨迹 → 多轮 serve 消息 ----------------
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


def build_msgs(record, upto, drop_ids=None, tombstones=None):
    """messages[:upto] → (serve messages, labels)——委托 bench 实现
    （v2 契约：occurrence 渲染全文出现序/首尾空白对齐/空壳保留/
    墓碑原位替换）。"""
    return BENCH.build_msgs(record, drop_ids=drop_ids,
                            tombstones=tombstones, upto=upto)


def reset_cache(base):
    req = urllib.request.Request(
        base + "/v1/cache/reset", data=b"{}",
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status == 200
    except Exception:
        return False


def apply_notes(msgs, notes):
    """删除批次摘要日志插入消息流（每条在该轮末消息之后）。
    历史只增不改，前缀缓存稳定；从大 idx 往小插入保持坐标有效。"""
    out = list(msgs)
    for idx, text in sorted(notes, key=lambda x: -x[0]):
        out.insert(idx + 1, {"role": "user", "content": text})
    return out


def note_text(batch_no, summaries):
    return ("[已删除数据摘要·第%d批] 以下数据已按保留策略清理，摘要是其"
            "唯一合法出处；明细不可用，需要时请重新调用对应工具查询：\n"
            % batch_no + "\n".join("- " + s for s in summaries))


def extract_questions(record):
    """{msg_idx: 提问文本}——纯字符串 user 消息 = 提问；不含 tool_result
    的 user 消息取最后一个非空 text 块；含 tool_result 的不算提问。"""
    qs = {}
    for i, m in enumerate(record["request"]["messages"]):
        if m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, str):
            if c.strip():
                qs[i] = c.strip()
            continue
        has_tr = any(b.get("type") == "tool_result" for b in c or [])
        if not has_tr:
            texts = [b.get("text", "").strip() for b in c or []
                     if b.get("type") == "text"]
            if texts and texts[-1]:
                qs[i] = texts[-1]
    return qs


def closure_rounds(record):
    """话题闭环点：[(轮 i, 提问, 录制终答)]——轮 i 的 assistant 消息
    不含 tool_call = 该话题终答；话题提问 = 该位置前最近的用户提问。"""
    msgs = record["request"]["messages"]
    qs = sorted(extract_questions(record).items())
    out, qi, last_q = [], 0, None
    n = len(msgs)
    for i in range(1, n // 2 + 2):
        a_idx = 2 * i - 1
        if a_idx >= n:
            break
        while qi < len(qs) and qs[qi][0] <= 2 * i - 2:
            last_q = qs[qi][1]
            qi += 1
        a = msgs[a_idx]
        if a.get("role") == "assistant":
            t = _serialize_assistant(a)
            if "<tool_call>" not in t:
                out.append((i, last_q, t))
    return out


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
    """滑窗策略：本轮可删的段（只能删上一轮已注册的）。"""
    registered = [t for t in visible_prev if t not in dropped]
    arrivals = [t for t in visible_now if t not in visible_prev]
    to_del, live_reg = [], list(registered)
    while live_reg and len(live_reg) + len(arrivals) > keep:
        to_del.append(live_reg.pop(0))
    return to_del


def orig_response(record, i):
    """轮 i 的原轨迹 response（序列化文本）；无录制返回 None。"""
    msgs = record["request"]["messages"]
    a_idx = 2 * i - 1
    if a_idx >= len(msgs) or msgs[a_idx].get("role") != "assistant":
        return None
    return _serialize_assistant(msgs[a_idx])


def user_form(record, i):
    """轮 i 的 user 消息形态描述（导航用）。"""
    msgs = record["request"]["messages"]
    u = msgs[2 * i - 2]
    c = u.get("content")
    if isinstance(c, str):
        return f"文本({len(c)}c)"
    trs = sum(1 for b in c or [] if b.get("type") == "tool_result")
    txts = sum(1 for b in c or [] if b.get("type") == "text")
    return f"tool_result×{trs}" + (f"+text×{txts}" if txts else "")


def cmp_badge(cmp_rec):
    """对比记录 → (短标签, css 类)。形态分歧单独标注。"""
    if cmp_rec is None:
        return "无录制", ""
    k = cmp_rec.get("kind")
    if k == "tool_call":
        if cmp_rec.get("names_match") and cmp_rec.get("args_match"):
            return "名参一致", "ok"
        if cmp_rec.get("names_match"):
            return "名同参异", "mid"
        names = cmp_rec.get("names") or [[], []]
        if not names[1]:
            return "形态分歧(生成=文本)", "bad"
        return "工具名不一致", "bad"
    if k == "text":
        calls = cmp_rec.get("_gen_has_calls")
        if calls:
            return "形态分歧(生成=工具调用)", "bad"
        s = cmp_rec.get("similarity")
        if s is None:
            return "—", ""
        return f"相似度 {round(s, 2)}", "ok" if s >= 0.5 else "mid"
    return "—", ""


# ---------------- 回放（影子模式 · 逐轮全生成）----------------
def replay(base, record, n_turns, keep, sliding, ck, tag, mode="plain",
           summaries=None, gen=2048, closures=None, final_q=None):
    """逐轮回放，**每一轮完整生成**并与该轮原轨迹 response 对比。

    影子模式：生成结果不进回放历史（下一轮 build_msgs 仍取原轨迹
    response）——每轮命中仍 ≈ 上一轮 prompt 的块边界（生成分叉只在
    请求尾部，不破坏下一轮前缀命中链）。

    mode：
      plain（A）  不删除
      inline（B） 滑窗内联纯删除
      tomb（BS）  滑窗内联墓碑删除 + 每批删除即注入摘要日志
      naive（C）  客户端纯修剪，从不调删除 API
    closures：{轮 i: (提问, 录制终答)}——仅用于报告导航标注
    final_q：末轮无录制时，末轮请求 = 终态历史 + 该提问（完整生成）。
    返回 (turns, rounds, dropped, tomb_texts, notes)。"""
    refs = record["_refs"]
    dropped, turns, rounds = set(), [], []
    tomb_texts, notes = {}, []
    prev_upto = 0
    for i in range(1, n_turns + 1):
        upto = 2 * i - 1
        visible_now = [tid for tid, idx in refs if idx < upto]
        visible_prev = [tid for tid, idx in refs if idx < prev_upto]
        to_del = sliding_deletions(visible_prev, visible_now, dropped,
                                   keep) if sliding else []
        del_ms, del_toks, del_segs = 0.0, 0, 0
        if mode == "naive":
            dropped |= set(to_del)
            del_segs = len(to_del)
            to_del = []
        elif mode == "tomb" and to_del:
            # marker 预计算（D4）：删除随本轮请求内联，标记原位预置
            tomb_texts.update(
                {t: BENCH.tomb_template().replace("{ref}", t)
                 for t in to_del})
        msgs, labels = build_msgs(record, upto,
                                  drop_ids=dropped | set(to_del),
                                  tombstones=tomb_texts or None)
        if mode == "tomb" and to_del:
            notes.append((0, list(to_del)))   # 占位，下面用实际 idx 固化
        if notes:
            for k, (idx, batch) in enumerate(notes):
                if idx == 0:
                    notes[k] = (len(msgs) - 1,
                                note_text(k + 1,
                                          [BENCH.seg_summary(
                                              record, t, summaries)
                                           for t in batch]))
            msgs = apply_notes(msgs, notes)
        edits = None
        tomb_flag = False
        if mode == "inline":
            edits = [{"type": "delete", "cache_reference": t}
                     for t in to_del] or None
        elif mode == "tomb":
            edits = [{"type": "delete", "cache_reference": t}
                     for t in to_del] or None
            tomb_flag = bool(to_del)
        is_final_ask = final_q is not None and i == n_turns
        if is_final_ask:
            msgs = msgs + [{"role": "user", "content": final_q}]
        t0 = time.time()
        st, r = chat(base, msgs, labels=labels or None, edits=edits,
                     max_tokens=gen, tombstone=tomb_flag)
        dt = round(time.time() - t0, 1)
        if st != 200:
            ck and ck(f"{tag}t{i} HTTP {st}", False)
            turns.append({"err": st})
            rounds.append({"turn": i, "err": st})
            prev_upto = upto
            continue
        u = usage_of(r)
        if mode == "inline":
            for d in u.get("deleted", []):
                del_ms += d.get("surgery_ms", 0) or 0
            del_toks = u.get("cache_deleted_input_tokens", 0)
            del_segs = len(to_del)
            dropped |= set(to_del)
        elif mode == "tomb" and to_del:
            # 回执权威：marker 文本以回执为准（消息末段语境去尾修正）
            for d in u.get("deleted", []):
                del_ms += d.get("surgery_ms", 0) or 0
                del_toks += d.get("tokens", 0) or 0
                if d.get("tombstone_text"):
                    tomb_texts[d["cache_reference"]] = d["tombstone_text"]
            del_segs = len(to_del)
            dropped |= set(to_del)
        # 功能正确性（关注点 1）
        if to_del or (mode == "tomb" and del_segs):
            ck and ck(f"{tag}t{i} 删除轮回执非空", del_toks > 0)
        elif mode in ("inline", "tomb"):
            ck and ck(f"{tag}t{i} 非删除轮零删除", del_toks == 0)
        if mode != "naive" and i > 1:
            ck and ck(f"{tag}t{i} 命中>0（前缀链复用）",
                      (u.get("cached_tokens") or 0) > 0)
        is_closure = i in (closures or {})
        # ---- 关注点 2：本轮生成 vs 原轨迹 response ----
        reply = reply_text(r)
        o = orig_response(record, i)
        cmp_rec = None
        if o is not None:
            cmp_rec = compare_answers(o, reply)
            if cmp_rec.get("kind") == "text":
                cmp_rec["_gen_has_calls"] = bool(parse_calls(reply))
        rounds.append({
            "turn": i, "user_form": user_form(record, i),
            "orig": o, "orig_kind": ("tool" if o and parse_calls(o)
                                     else ("text" if o else None)),
            "reply": reply, "cmp": cmp_rec,
            "question": closures[i][0] if is_closure else None,
            "final": is_final_ask,
            "prompt": u.get("prompt_tokens"),
            "cached": u.get("cached_tokens") or 0,
            "wall_s": dt})
        turns.append({"turn": i, "prompt": u.get("prompt_tokens"),
                      "cached": u.get("cached_tokens") or 0,
                      "deleted": del_toks,
                      "deleted_segs": del_segs,
                      "closure": is_closure or is_final_ask,
                      "surgery_ms": round(del_ms, 1),
                      "s": dt})
        if ck:
            ck(f"{tag}t{i} 200", True)
        prev_upto = upto
    return turns, rounds, dropped, tomb_texts, notes


# ---------------- 单文件 ----------------
def run_one(base, path, keep, gen, abstract_dir=None):
    records = load_records(path)
    if not records:
        return {"file": os.path.basename(path), "status": "empty"}
    record = records[-1]
    record["_system"] = system_text(record)
    record["_refs"] = tool_refs(record)
    n_msgs = len(record["request"]["messages"])
    n_turns = (n_msgs + 1) // 2
    summaries = BENCH.load_abstract_summaries(path, abstract_dir)
    closures = {i: (q, a) for i, q, a in closure_rounds(record)}
    questions = extract_questions(record)
    last_q = (sorted(questions.values())[-1] if questions
              else get_question(record))
    need_final_ask = bool(questions) and n_turns not in closures
    result = {"file": os.path.basename(path),
              "records": len(records), "turns": n_turns,
              "tool_results_total": len(record["_refs"]),
              "keep_recent": keep, "questions": list(questions.values()),
              "closures": len(closures),
              "final_ask": need_final_ask}
    if not questions:
        result["status"] = "error"
        result["error"] = "无法提取用户提问"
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

    arms_cfg = [
        ("A", "plain", False), ("B", "inline", True),
        ("BS", "tomb", True), ("C", "naive", True),
    ]
    arm_out = {}
    for name, mode, sliding in arms_cfg:
        reset_cache(base)
        turns, rounds, dropped, tomb_texts, notes = replay(
            base, record, n_turns, keep, sliding, ck, f"{name}-",
            mode=mode, summaries=summaries, gen=gen, closures=closures,
            final_q=(last_q if need_final_ask else None))
        ok_rounds = [c for c in rounds if "err" not in c]
        arm_out[name] = {
            "turns": turns, "rounds": rounds,
            "dropped": len(dropped),
            "note_batches": len(notes),
            "total_recompute": sum(
                (c["prompt"] or 0) - (c["cached"] or 0)
                for c in ok_rounds),
            "surgery_ms": sum(t.get("surgery_ms", 0) for t in turns
                              if "err" not in t),
        }
        if errs:
            result["status"] = "error"
            result["error"] = f"{errs}"
            return result

    result.update({"status": "ok"})
    for name in ("A", "B", "BS", "C"):
        result[f"arm_{name}"] = arm_out[name]
    result["turns_A"] = arm_out["A"]["turns"]
    result["turns_B"] = arm_out["B"]["turns"]
    result["turns_BS"] = arm_out["BS"]["turns"]
    result["turns_C"] = arm_out["C"]["turns"]
    sw = arm_out["B"]
    result["sw_del_segs"] = sw["dropped"]
    result["sw_del_tokens"] = sum(t.get("deleted", 0) for t in sw["turns"]
                                  if "err" not in t)
    return result


# ---------------- 汇总 / 输出 ----------------
def arm_cmp_stats(arm):
    """逐轮对比聚合：工具名/参数一致率、文本相似度、形态分歧。"""
    st = {"n": 0, "tool_n": 0, "name_ok": 0, "args_ok": 0,
          "text_n": 0, "sim_sum": 0.0, "diverge": 0}
    for c in arm["rounds"]:
        if "err" in c:
            continue
        cmp_rec = c.get("cmp")
        if cmp_rec is None:
            continue
        st["n"] += 1
        k = cmp_rec.get("kind")
        if k == "tool_call":
            st["tool_n"] += 1
            if cmp_rec.get("names_match"):
                st["name_ok"] += 1
                if cmp_rec.get("args_match"):
                    st["args_ok"] += 1
            else:
                names = cmp_rec.get("names") or [[], []]
                if not names[1]:
                    st["diverge"] += 1        # 原=工具，生成=文本
        elif k == "text":
            if cmp_rec.get("_gen_has_calls"):
                st["diverge"] += 1            # 原=文本，生成=工具
                continue
            st["text_n"] += 1
            st["sim_sum"] += cmp_rec.get("similarity") or 0.0
    return st


def summarize(results):
    ok = [r for r in results if r.get("status") == "ok"]
    agg = {"files": len(results), "ok": len(ok),
           "skipped": sum(1 for r in results
                          if r.get("status") == "skipped"),
           "error": sum(1 for r in results
                        if r.get("status") in ("error", "empty"))}
    arms = ("arm_A", "arm_B", "arm_BS", "arm_C")
    if ok:
        agg["avg_total_recompute"] = {
            arm: round(sum(r[arm]["total_recompute"] for r in ok) / len(ok))
            for arm in arms}
        # 逐轮命中（全部轮）
        for arm in arms:
            hits, prs = [], []
            for r in ok:
                for c in r[arm]["rounds"]:
                    if "err" not in c and c.get("prompt"):
                        hits.append(c["cached"])
                        prs.append(c["prompt"])
            if prs:
                agg.setdefault("avg_round_hit", {})[arm] = round(
                    sum(hits) / sum(prs), 3)
        # 逐轮对比聚合
        for arm in arms:
            acc = {"n": 0, "tool_n": 0, "name_ok": 0, "args_ok": 0,
                   "text_n": 0, "sim_sum": 0.0, "diverge": 0}
            for r in ok:
                s = arm_cmp_stats(r[arm])
                for k in acc:
                    acc[k] += s[k]
            entry = {"对比轮数": acc["n"],
                     "工具轮": acc["tool_n"],
                     "工具名一致率": (round(acc["name_ok"] / acc["tool_n"], 3)
                                    if acc["tool_n"] else None),
                     "名参一致率": (round(acc["args_ok"] / acc["tool_n"], 3)
                                   if acc["tool_n"] else None),
                     "文本轮": acc["text_n"],
                     "文本相似度均值": (round(acc["sim_sum"] / acc["text_n"], 3)
                                      if acc["text_n"] else None),
                     "形态分歧": acc["diverge"]}
            agg.setdefault("round_cmp", {})[arm] = entry
        agg["sw_vs_naive_saved"] = round(
            sum(r["arm_C"]["total_recompute"]
                - r["arm_BS"]["total_recompute"] for r in ok) / len(ok))
        for arm_key, turns_key in (("B", "turns_B"), ("BS", "turns_BS")):
            dip, heal = [], []
            for r in ok:
                for i, t in enumerate(r.get(turns_key) or []):
                    if "err" in t or not t.get("prompt"):
                        continue
                    if t.get("deleted_segs"):
                        dip.append(t["cached"] / t["prompt"])
                        if i + 1 < len(r[turns_key]):
                            nt = r[turns_key][i + 1]
                            if "err" not in nt and nt.get("prompt"):
                                heal.append(nt["cached"] / nt["prompt"])
            if dip:
                agg[f"hit_on_delete_turn_{arm_key}"] = round(
                    sum(dip) / len(dip), 3)
                agg[f"hit_on_next_turn_{arm_key}"] = (
                    round(sum(heal) / len(heal), 3) if heal else None)
    return agg


CSS = """body{font-family:-apple-system,'Segoe UI','Microsoft YaHei',sans-serif;
margin:0;background:#f5f6f8;color:#1a1a2e}
.wrap{max-width:1200px;margin:0 auto;padding:24px}
h1{font-size:22px}h2{font-size:17px;margin:32px 0 12px;border-left:4px solid #4a6cf7;padding-left:10px}
h3{margin:12px 0 6px;font-size:15px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:16px 0}
.card{background:#fff;border-radius:10px;padding:14px 16px;box-shadow:0 1px 4px rgba(0,0,0,.08)}
.card .v{font-size:22px;font-weight:700;color:#4a6cf7}.card .k{font-size:12px;color:#666;margin-top:2px}
.file{background:#fff;border-radius:12px;margin:18px 0;padding:18px 20px;box-shadow:0 1px 4px rgba(0,0,0,.08)}
.file h3{margin:0 0 6px;font-size:16px}
table{border-collapse:collapse;font-size:13px;margin:8px 0;width:100%}
td,th{border:1px solid #e3e5ea;padding:4px 10px;text-align:left}th{background:#f0f2f7}
.turnbar{display:inline-block;height:10px;background:#4a6cf7;border-radius:2px;vertical-align:middle}
.turnbar.del{background:#d94848}
.ans{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:10px;margin-top:10px}
@media(max-width:900px){.ans{grid-template-columns:1fr}}
.ans .box{border:1px solid #e3e5ea;border-radius:8px;overflow:hidden}
.ans .hd{padding:6px 12px;font-size:12px;font-weight:600;color:#fff}
.hd-a{background:#5b7c99}.hd-b{background:#2e9e5b}.hd-bs{background:#8a5bd6}.hd-c{background:#b0653a}
.hd-ok{background:#1f7a44}.hd-mid{background:#a67c00}.hd-bad{background:#a03030}
.ans pre{margin:0;padding:12px;max-height:300px;overflow:auto;font-size:12.5px;white-space:pre-wrap;word-break:break-word}
.meta{font-size:12.5px;color:#555;margin:4px 0}
.qbox{border:1px solid #d7dce8;border-left:4px solid #4a6cf7;background:#f4f6fd;border-radius:8px;margin-top:10px;overflow:hidden}
.qbox .qh{padding:5px 12px;font-size:12px;font-weight:600;color:#4a6cf7}
.qbox pre{margin:0;padding:10px 12px;font-size:13px;white-space:pre-wrap;word-break:break-word;background:#fff}
.qbox.rec{border-left-color:#b8860b}.qbox.rec .qh{color:#b8860b}
details{margin:10px 0;border:1px solid #e3e5ea;border-radius:8px;background:#fff}
details summary{cursor:pointer;padding:8px 14px;font-size:14px;font-weight:600;color:#334}
details[open] summary{border-bottom:1px solid #e3e5ea}
.rnd{padding:10px 14px}"""


def esc(s):
    return html.escape(str(s if s is not None else ""))


def _turn_rows(turns, rounds):
    """逐轮表：命中/删除 + 本轮对比徽标。"""
    rows = []
    maxp = max([t.get("prompt") or 1 for t in turns] or [1])
    rmap = {c["turn"]: c for c in (rounds or []) if "turn" in c}
    for t in turns:
        if "err" in t:
            rows.append(f'<tr><td>{t.get("turn")}</td>'
                        f'<td colspan="6">HTTP {t["err"]}</td></tr>')
            continue
        pct = min(100, round(100 * (t.get("cached") or 0)
                             / max(1, t.get("prompt") or 1)))
        w = max(2, round(100 * (t.get("prompt") or 0) / maxp))
        cls = "turnbar del" if t.get("deleted_segs") else "turnbar"
        del_cell = ""
        if t.get("deleted_segs"):
            del_cell = f'{t["deleted"]} / {t["deleted_segs"]}段'
        mark = "★" if t.get("closure") else ""
        c = rmap.get(t["turn"]) or {}
        badge, bcls = cmp_badge(c.get("cmp"))
        rows.append(
            f'<tr><td>{mark} t{t["turn"]}</td>'
            f'<td><span class="{cls}" style="width:{w * 3}px"></span></td>'
            f'<td>{t.get("prompt")}</td><td>{t.get("cached")} '
            f'({pct}%)</td>'
            f'<td>{del_cell}</td>'
            f'<td>{esc(badge)}</td>'
            f'<td>{t.get("s")}</td></tr>')
    return "".join(rows)


def _round_details(arm_a, others):
    """逐轮明细（折叠面板）：原轨迹 response + 四臂生成对比。

    arm_a：A 臂 rounds（提供 user_form/orig/question 骨架——各臂同构）；
    others：[(名称, css, arm_rounds), ...] 含 A 自身。"""
    out = []
    for ca in arm_a:
        i = ca["turn"]
        q = ca.get("question")
        head = (f't{i} · user: {ca.get("user_form") or "?"} · '
                f'原response: '
                f'{"工具调用" if ca.get("orig_kind") == "tool" else "文本终答" if ca.get("orig_kind") == "text" else "无录制（末轮补问）"}')
        if q:
            head += f' · 话题: {q[:40]}'
        inner = []
        if q:
            inner.append(f'<div class="qbox"><div class="qh">该轮话题提问'
                         f'</div><pre>{esc(q)}</pre></div>')
        o = ca.get("orig")
        if o is not None:
            inner.append(f'<div class="qbox rec"><div class="qh">'
                         f'原轨迹 response（ground truth，下一轮回放'
                         f'即用此原文）</div><pre>{esc(o)}</pre></div>')
        else:
            inner.append(f'<div class="qbox rec"><div class="qh">'
                         f'原轨迹无录制 response（末轮补问：用最后话题'
                         f'提问）</div><pre>（无）</pre></div>')
        boxes = []
        for name, key, rounds in others:
            c = next((x for x in rounds if x.get("turn") == i), {})
            badge, bcls = cmp_badge(c.get("cmp"))
            hd_cls = f"hd-{key}" if bcls == "" else f"hd-{bcls}"
            boxes.append(
                f'<div class="box"><div class="hd {hd_cls}">{name} · '
                f'命中 {c.get("cached", "?")}/{c.get("prompt", "?")}'
                f' · {esc(badge)}</div>'
                f'<pre>{esc(c.get("reply") or "(HTTP err)")}</pre></div>')
        inner.append(f'<div class="ans">{"".join(boxes)}</div>')
        out.append(f'<details><summary>{esc(head)}</summary>'
                   f'<div class="rnd">{"".join(inner)}</div></details>')
    return "".join(out)


def render_html(data, out_path):
    agg, results = data.get("aggregate", {}), data.get("results", [])
    rh = agg.get("avg_round_hit", {})
    rc = agg.get("round_cmp", {})
    tr = agg.get("avg_total_recompute", {})

    def _rc(arm, key):
        return (rc.get(arm) or {}).get(key)

    cards = [(agg.get("files", 0), "轨迹文件"),
             (f"{agg.get('ok', 0)}/{agg.get('files', 0)}", "四臂成功"),
             (rh.get("arm_A", 0), "A 逐轮命中"),
             (rh.get("arm_B", 0), "B 滑窗逐轮命中"),
             (rh.get("arm_BS", 0), "BS 滑窗墓碑+逐批摘要逐轮命中"),
             (rh.get("arm_C", 0), "C 朴素修剪逐轮命中"),
             (_rc("arm_A", "工具名一致率"), "A 工具名一致率"),
             (_rc("arm_B", "工具名一致率"), "B 工具名一致率"),
             (_rc("arm_BS", "工具名一致率"), "BS 工具名一致率"),
             (_rc("arm_A", "文本相似度均值"), "A vs 原答案相似度"),
             (_rc("arm_BS", "文本相似度均值"), "BS vs 原答案相似度"),
             (_rc("arm_BS", "形态分歧"), "BS 形态分歧轮数"),
             (tr.get("arm_A", 0), "A 全程重算"),
             (tr.get("arm_B", 0), "B 全程重算"),
             (tr.get("arm_BS", 0), "BS 全程重算"),
             (tr.get("arm_C", 0), "C 全程重算")]
    if agg.get("hit_on_delete_turn_BS") is not None:
        cards.append((f"{agg['hit_on_delete_turn_BS']}→"
                      f"{agg.get('hit_on_next_turn_BS')}",
                      "BS 删除轮→下一轮命中（愈合）"))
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
        a, b, bs, c = r["arm_A"], r["arm_B"], r["arm_BS"], r["arm_C"]
        stat_rows = []
        for label, arm in (("A 基线", a), ("B 滑窗", b),
                           ("BS 滑窗墓碑+逐批摘要", bs), ("C 朴素修剪", c)):
            s = arm_cmp_stats(arm)
            stat_rows.append(
                f'<tr><td>{label}</td><td>{s["n"]}</td>'
                f'<td>{s["tool_n"]}</td>'
                f'<td>{s["name_ok"]}（{round(100 * s["name_ok"] / s["tool_n"]) if s["tool_n"] else "—"}%）</td>'
                f'<td>{s["args_ok"]}（{round(100 * s["args_ok"] / s["tool_n"]) if s["tool_n"] else "—"}%）</td>'
                f'<td>{s["text_n"]}</td>'
                f'<td>{round(s["sim_sum"] / s["text_n"], 3) if s["text_n"] else "—"}</td>'
                f'<td>{s["diverge"]}</td></tr>')
        others = [("A", "a", a["rounds"]), ("B", "b", b["rounds"]),
                  ("BS", "bs", bs["rounds"]), ("C", "c", c["rounds"])]
        files_html.append(f"""
<div class="file"><h3>#{idx + 1} {esc(r["file"])}（{r["turns"]} 轮逐轮生成，
tool_result {r["tool_results_total"]} 个，话题闭环 {r["closures"]} 个，
滑窗删 {b["dropped"]} 段，BS 逐批摘要 {bs["note_batches"]} 批）</h3>
<table><tr><th>臂</th><th>全程总重算</th><th>手术 ms</th></tr>
<tr><td>A 基线</td><td>{a["total_recompute"]}</td><td></td></tr>
<tr><td>B 滑窗</td><td>{b["total_recompute"]}</td><td>{b["surgery_ms"]}</td></tr>
<tr><td>BS 滑窗墓碑+逐批摘要</td><td>{bs["total_recompute"]}</td>
<td>{bs["surgery_ms"]}</td></tr>
<tr><td>C 朴素修剪</td><td>{c["total_recompute"]}</td><td>（无手术）</td></tr>
</table>
<h3>逐轮对比汇总（vs 原轨迹 response）</h3>
<table><tr><th>臂</th><th>对比轮数</th><th>工具轮</th><th>工具名一致</th>
<th>名+参一致</th><th>文本轮</th><th>文本相似度均值</th><th>形态分歧</th>
</tr>{''.join(stat_rows)}</table>
<h3>逐轮明细（点击展开：原轨迹 response + 四臂生成对比）</h3>
{_round_details(a["rounds"], others)}
<h3>B 滑窗逐轮（红条=删除轮，★=话题闭环轮）</h3>
<table><tr><th>轮</th><th></th><th>prompt</th><th>命中</th>
<th>删除 tok</th><th>vs 原response</th><th>耗时 s</th>
</tr>{_turn_rows(r["turns_B"], b["rounds"])}</table>
<h3>BS 滑窗墓碑+逐批摘要逐轮</h3>
<table><tr><th>轮</th><th></th><th>prompt</th><th>命中</th>
<th>删除 tok</th><th>vs 原response</th><th>耗时 s</th>
</tr>{_turn_rows(r["turns_BS"], bs["rounds"])}</table>
</div>""")
    page = f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>agent 节奏逐轮影子对比测试报告</title><style>{CSS}</style></head>
<body><div class="wrap"><h1>真实 agent 节奏（逐轮滑窗删除 · 逐轮生成对比 · 影子模式）</h1>
<div class="meta">策略 保留最近 {esc(data.get('keep_recent', '?'))} 个
tool_result · <b>每一轮完整生成并与原轨迹 response 对比</b>（工具调用轮比
名+参，文本终答轮比相似度） · 下一步历史始终用原轨迹内容 ·
生成上限 {('不限制' if not data.get('gen_tokens')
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
    ap.add_argument("--out-dir", default="results_shadow")
    ap.add_argument("--abstract-dir",
                    default=os.environ.get("ABSTRACT_DIR", "abstract"),
                    help="BS 臂摘要目录（abstract/<同名>.jsonl，"
                         "缺条目启发式兜底）")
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
            cls = closure_rounds(r)
            print(f"== {os.path.basename(p)}: {len(records)} records, "
                  f"{(len(r['request']['messages']) + 1) // 2} 轮, "
                  f"tool_result {len(r['_refs'])} 个, "
                  f"话题闭环 {len(cls)} 个"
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

    # BENCH 辅助调用（tomb_template 取 health 生效模板）与 --base-url
    # 同源——不依赖 BENCH_PORT env（缺省 8000 时 BS 臂首轮删除即连接拒绝）
    BENCH.BASE = args.base_url

    os.makedirs(args.out_dir, exist_ok=True)
    results = []
    t0 = time.time()
    for i, p in enumerate(paths):
        print(f"\n[{i + 1}/{len(paths)}] {os.path.basename(p)}", flush=True)
        try:
            r = run_one(args.base_url, p, args.keep_recent, args.gen_tokens,
                        abstract_dir=args.abstract_dir)
        except Exception as e:
            r = {"file": os.path.basename(p), "status": "error",
                 "error": repr(e)}
        results.append(r)
        if r.get("status") == "ok":
            a, b, bs, c = (r["arm_A"], r["arm_B"], r["arm_BS"],
                           r["arm_C"])
            try:
                sa, sbs = arm_cmp_stats(a), arm_cmp_stats(bs)
                print(f"   重算 A={a['total_recompute']} "
                      f"B={b['total_recompute']} "
                      f"BS={bs['total_recompute']} "
                      f"C={c['total_recompute']} | "
                      f"工具名一致 A={sa['name_ok']}/{sa['tool_n']} "
                      f"BS={sbs['name_ok']}/{sbs['tool_n']} | "
                      f"文本相似度 A="
                      f"{round(sa['sim_sum'] / sa['text_n'], 2) if sa['text_n'] else '—'} "
                      f"BS="
                      f"{round(sbs['sim_sum'] / sbs['text_n'], 2) if sbs['text_n'] else '—'} "
                      f"| 形态分歧 A={sa['diverge']} BS={sbs['diverge']}",
                      flush=True)
            except Exception as pe:
                print(f"   [汇总打印异常（不影响结果）] {pe!r}", flush=True)
        else:
            print(f"   [{r.get('status')}] "
                  f"{(r.get('reason') or r.get('error') or '')[:160]}",
                  flush=True)

    agg = summarize(results)
    out = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"),
           "mode": "shadow-every-round (逐轮生成对比·原轨迹续写)",
           "keep_recent": args.keep_recent, "gen_tokens": args.gen_tokens,
           "aggregate": agg, "results": results,
           "total_s": round(time.time() - t0)}
    with open(os.path.join(args.out_dir, "shadow_report.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    render_html(out, os.path.join(args.out_dir, "shadow_report.html"))
    print(f"\n报告: {args.out_dir}/shadow_report.json + shadow_report.html "
          f"({round(time.time() - t0)}s)", flush=True)


if __name__ == "__main__":
    main()
