#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""滑动窗口删除测试：真实 agent 节奏（逐轮回放 + 边走边删）vs 终态批删。

动机：真实 agent 每轮产生新 tool_result，删除应随会话进行（滑动窗口：
存活数超过 K 就删最老的），而不是终态一次性批删。增量删除每条缝之后
都有"愈合轮"（下一轮重算尾部、注册完整新链），缺口不累积；批删的
链式传导损失（~0.4 块/段）会一次爆发。

每文件四臂（同一多轮消息形态，逐轮 max_tokens=1 回放 + 终态真生成）：
  A  基线：逐轮回放（无删除）→ 提问（原始问题）
  B  滑窗：逐轮回放 + 每轮滑窗删除（保留最近 K 个 tool_result）→ 提问
  BS 滑窗墓碑+摘要：同 B 策略，但删除走独立墓碑端点（回执标记文本
     原位替换），且**每批删除即注入摘要日志**（独立 user 消息追加在
     该轮末尾，历史只增不改——真实 agent 的记忆日志语义；摘要来自
     abstract/<同名>.jsonl，缺条目启发式兜底）→ 提问
  C  批删：复用 A 的回放链 → 提问（同 keep-K 策略，客户端修剪不手术）

核心指标：
  - B/BS 的逐轮命中率（删除轮 dip、下一轮恢复 = 愈合证据）
  - B/BS vs C 的全会话总重算（滑窗摊销 vs 批删爆发）
  - A/B/BS/C 回答四方对比（BS 应引用摘要且不编造被删明细）

用法：
  python3 sliding_window_test.py traj_folder/ --keep-recent 5 --out-dir results_sw
  python3 sliding_window_test.py error_dataset/f694.jsonl --abstract-dir abstract
  python3 sliding_window_test.py traj_folder/ --dry-run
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
from precision_test import compare_answers           # noqa: E402
from precision_test_serve import chat                 # noqa: E402
import bench_lazy_delete as BENCH                     # noqa: E402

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


def build_msgs(record, upto, drop_ids=None, tombstones=None):
    """messages[:upto] → (serve messages, labels)——委托 bench 实现。

    继承 v2 全部契约语义：occurrence 按渲染全文实际出现序（嵌套计入）、
    消息首尾空白对齐渲染、空消息壳保留、墓碑原位替换。逐轮回放时
    occurrence 在该轮消息集上重算（历史演化自然成立）。"""
    return BENCH.build_msgs(record, drop_ids=drop_ids,
                            tombstones=tombstones, upto=upto)


def delete_tomb(base, sid, ref):
    """独立墓碑删除（BS 臂）：先删拿回执标记文本，客户端下一轮才能
    把标记原位放入重发消息（内联路径拿不到回执——鸡生蛋，故必走独立
    端点）。返回 (status, body)。"""
    body = {"session_id": sid, "tombstone": True, "defer": False,
            "edits": [{"type": "delete", "cache_reference": ref}]}
    req = urllib.request.Request(
        base + "/v1/cache_edits", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=2400) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except Exception:
            return e.code, {}


def reset_cache(base):
    """清引擎前缀缓存（臂间隔离——与 bench 同语义；账本/WAL 不清，
    旧链只剩元数据，无缓存块可假命中）。"""
    req = urllib.request.Request(
        base + "/v1/cache/reset", data=b"{}",
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status == 200
    except Exception:
        return False


def apply_notes(msgs, notes):
    """把删除批次摘要日志插入消息流（每条在记录位置之后）。

    notes: [(该轮 out 末消息 idx, 文本)]——历史只增不改，前缀缓存稳定；
    从大 idx 往小插入保持坐标有效。"""
    out = list(msgs)
    for idx, text in sorted(notes, key=lambda x: -x[0]):
        out.insert(idx + 1, {"role": "user", "content": text})
    return out


def note_text(batch_no, summaries):
    return ("[已删除数据摘要·第%d批] 以下数据已按保留策略清理，摘要是其"
            "唯一合法出处；明细不可用，需要时请重新调用对应工具查询：\n"
            % batch_no + "\n".join("- " + s for s in summaries))


def extract_questions(record):
    """{msg_idx: 提问文本} —— 用户提问位置。

    规则：纯字符串 user 消息 = 提问；不含 tool_result 的 user 消息取最后
    一个非空 text 块（首条消息 skill/参考说明之后的问题文本）；含
    tool_result 的 user 消息的 text 块是回执头/技能说明/解读要求，不算
    提问。"""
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
    """话题闭环点：[(轮 i, 提问, 录制终答)]。

    轮 i 的 user 消息（msgs[2i-2]）之后紧跟的 assistant 消息
    （msgs[2i-1]）不含 tool_call = 该话题的终答。话题提问 = 该位置
    之前最近的用户提问（extract_questions 语义）。"""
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
def replay(base, record, n_turns, keep, sliding, ck, tag, mode="inline",
           summaries=None, gen=2048, closures=None, final_q=None):
    """逐轮回放（话题闭环轮做完整生成；末轮补问合并为提问轮）。

    mode 语义：
      inline（B）  滑窗内联删除（纯移除；本请求 messages 已是删除后形态）
      tomb（BS）   独立墓碑删除（先删拿回执标记，本轮消息原位含标记），
                   每批删除即注入摘要日志消息（只增不改）
      naive（C）   同滑窗策略但**从不调删除 API**——客户端纯修剪
                   （诚实的无插件基线：每轮修剪点起前缀分叉、重算累积）
      plain（A）   不删除
    closures：{轮 i: (提问, 录制终答)}——闭环轮完整生成（max_tokens=gen）
    并记录答案对比；**生成答案替换录制答案续写后续历史**（自洽 agent 流：
    下一轮前缀 = 本轮 prompt + 生成 token，逐字连续、缓存完美衔接）。
    final_q：末轮非闭环时，末轮请求 = 终态历史 + 该提问（完整生成）。
    返回 (turns, dropped, tomb_texts, notes, closure_recs)。"""
    import copy
    rec = copy.deepcopy(record)      # 本臂自有的答案轨迹（生成替换用）
    refs = record["_refs"]
    dropped, turns = set(), []
    tomb_texts, notes = {}, []
    closure_recs = []
    prev_upto = 0
    for i in range(1, n_turns + 1):
        upto = 2 * i - 1
        visible_now = [tid for tid, idx in refs if idx < upto]
        visible_prev = [tid for tid, idx in refs if idx < prev_upto]
        to_del = sliding_deletions(visible_prev, visible_now, dropped,
                                   keep) if sliding else []
        del_ms, del_toks, del_segs = 0.0, 0, 0
        if mode == "naive":
            # 客户端纯修剪：策略段直接从历史消失，不调任何删除 API
            dropped |= set(to_del)
            del_segs = len(to_del)
            to_del = []
        elif mode == "tomb" and to_del:
            # 独立墓碑删除：先删拿标记文本，本轮消息即原位含标记
            batch = []
            for t in to_del:
                st, rr = delete_tomb(base, "default", t)
                if st != 200:
                    ck and ck(f"{tag}del {t[-8:]} HTTP {st}", False)
                    continue
                for d in rr.get("deleted", []):
                    del_ms += d.get("surgery_ms", 0) or 0
                    del_toks += d.get("tokens", 0) or 0
                    if d.get("tombstone_text"):
                        tomb_texts[d["cache_reference"]] = d["tombstone_text"]
                dropped.add(t)
                batch.append(t)
                del_segs += 1
            if batch:
                notes.append((0, batch))     # 占位，下面用实际 idx 固化
            to_del = []                      # 已独立删除，不再内联
        msgs, labels = build_msgs(rec, upto,
                                  drop_ids=dropped | set(to_del),
                                  tombstones=tomb_texts or None)
        if notes:
            # 末条占位 → 固化为 (本轮末消息 idx, 摘要日志文本)
            for k, (idx, batch) in enumerate(notes):
                if idx == 0:
                    notes[k] = (len(msgs) - 1,
                                note_text(k + 1,
                                          [BENCH.seg_summary(
                                              record, t, summaries)
                                           for t in batch]))
            msgs = apply_notes(msgs, notes)
        edits = None
        if mode == "inline":
            edits = [{"type": "delete", "cache_reference": t}
                     for t in to_del] or None
        is_closure = i in (closures or {})
        is_final_ask = final_q is not None and i == n_turns
        if is_final_ask:
            msgs = msgs + [{"role": "user", "content": final_q}]
        mt = gen if (is_closure or is_final_ask) else 1
        t0 = time.time()
        st, r = chat(base, msgs, labels=labels or None, edits=edits,
                     max_tokens=mt)
        dt = round(time.time() - t0, 1)
        if st != 200:
            ck and ck(f"{tag}t{i} HTTP {st}", False)
            turns.append({"err": st})
            prev_upto = upto
            continue
        u = usage_of(r)
        if mode == "inline":
            for d in u.get("deleted", []):
                del_ms += d.get("surgery_ms", 0) or 0
            del_toks = u.get("cache_deleted_input_tokens", 0)
            del_segs = len(to_del)
            dropped |= set(to_del)
        turns.append({"turn": i, "prompt": u.get("prompt_tokens"),
                      "cached": u.get("cached_tokens") or 0,
                      "deleted": del_toks,
                      "deleted_segs": del_segs,
                      "closure": is_closure or is_final_ask,
                      "surgery_ms": round(del_ms, 1),
                      "s": dt})
        if is_final_ask:
            closure_recs.append({
                "turn": i, "question": final_q, "recorded": None,
                "reply": reply_text(r),
                "prompt": u.get("prompt_tokens"),
                "cached": u.get("cached_tokens") or 0,
                "wall_s": dt, "final": True})
        elif is_closure:
            reply = reply_text(r)
            closure_recs.append({
                "turn": i, "question": closures[i][0],
                "recorded": closures[i][1], "reply": reply,
                "prompt": u.get("prompt_tokens"),
                "cached": u.get("cached_tokens") or 0,
                "wall_s": dt})
            # 自洽续写：生成答案替换录制终答（后续轮的历史）
            rec["request"]["messages"][2 * i - 1] = {
                "role": "assistant", "content": reply}
        if ck:
            ck(f"{tag}t{i} 200", True)
        prev_upto = upto
    return turns, dropped, tomb_texts, notes, closure_recs


def ask(base, record, upto, dropped, question, gen, extra_dels=None,
        tomb_texts=None, notes=None, tail_note=None):
    """终态提问。B 臂 extra_dels 走内联删除；BS 臂全部删除（含补删）
    已独立完成（tomb_texts/notes 齐备，tail_note 为补删批次摘要）。"""
    drop_all = set(dropped) | set(extra_dels or [])
    msgs, labels = build_msgs(record, upto, drop_ids=drop_all,
                              tombstones=tomb_texts)
    if notes:
        msgs = apply_notes(msgs, notes)
    if tail_note:
        msgs = msgs + [{"role": "user", "content": tail_note}]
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
    # 末轮非闭环（录制止于工具结果）→ 补问最后话题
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
        turns, dropped, tomb_texts, notes, crecs = replay(
            base, record, n_turns, keep, sliding, ck, f"{name}-",
            mode=mode, summaries=summaries, gen=gen, closures=closures,
            final_q=(last_q if need_final_ask else None))
        miss = sum((t.get("prompt") or 0) - (t.get("cached") or 0)
                   for t in turns if "err" not in t)
        fa_miss = sum((c["prompt"] or 0) - (c["cached"] or 0)
                      for c in crecs if c.get("prompt"))
        arm_out[name] = {
            "turns": turns, "closures": crecs,
            "dropped": len(dropped),
            "note_batches": len(notes),
            "replay_recompute": miss,
            "closure_recompute": fa_miss,
            "total_recompute": miss + fa_miss,
            "surgery_ms": sum(t.get("surgery_ms", 0) for t in turns
                              if "err" not in t),
        }
        if errs:
            result["status"] = "error"
            result["error"] = f"{errs}"
            return result

    # 逐话题对比：录制答案 vs 各臂（有录制时）；vs A（始终）
    for name in ("B", "BS", "C"):
        arm_out[name]["cmp_recorded"] = [
            compare_answers(c["recorded"], c["reply"])
            for c in arm_out[name]["closures"] if c.get("recorded")]
        arm_out[name]["cmp_vs_A"] = [
            compare_answers(a["reply"], c["reply"])
            for a, c in zip(arm_out["A"]["closures"],
                            arm_out[name]["closures"])]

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
        # 逐话题提问命中（closure/final 轮）
        for arm in arms:
            hits, prs = [], []
            for r in ok:
                for c in r[arm]["closures"]:
                    if c.get("prompt"):
                        hits.append(c["cached"])
                        prs.append(c["prompt"])
            if prs:
                agg.setdefault("avg_question_hit", {})[arm] = round(
                    sum(hits) / sum(prs), 3)
        agg["sw_vs_batch_saved"] = round(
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
.ans pre{margin:0;padding:12px;max-height:340px;overflow:auto;font-size:12.5px;white-space:pre-wrap;word-break:break-word}
.meta{font-size:12.5px;color:#555;margin:4px 0}
.qbox{border:1px solid #d7dce8;border-left:4px solid #4a6cf7;background:#f4f6fd;border-radius:8px;margin-top:10px;overflow:hidden}
.qbox .qh{padding:5px 12px;font-size:12px;font-weight:600;color:#4a6cf7}
.qbox pre{margin:0;padding:10px 12px;font-size:13px;white-space:pre-wrap;word-break:break-word;background:#fff}"""


def _qh(arm):
    """逐话题命中汇总（cached总和/prompt总和）。"""
    cs = [c for c in arm["closures"] if c.get("prompt")]
    if not cs:
        return "-"
    return "%d/%d=%.0f%%" % (sum(c["cached"] for c in cs),
                             sum(c["prompt"] for c in cs),
                             100 * sum(c["cached"] for c in cs)
                             / max(1, sum(c["prompt"] for c in cs)))


def esc(s):
    return html.escape(str(s if s is not None else ""))


def _turn_rows(turns):
    rows = []
    maxp = max([t.get("prompt") or 1 for t in turns] or [1])
    for t in turns:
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
        mark = "★" if t.get("closure") else ""
        rows.append(
            f'<tr><td>{mark} t{t["turn"]}</td>'
            f'<td><span class="{cls}" style="width:{w * 3}px"></span></td>'
            f'<td>{t.get("prompt")}</td><td>{t.get("cached")} '
            f'({pct}%)</td>'
            f'<td>{del_cell}</td>'
            f'<td>{t.get("s")}</td></tr>')
    return "".join(rows)


def render_html(data, out_path):
    agg, results = data.get("aggregate", {}), data.get("results", [])
    qh = agg.get("avg_question_hit", {})
    cards = [(agg.get("files", 0), "轨迹文件"),
             (f"{agg.get('ok', 0)}/{agg.get('files', 0)}", "四臂成功"),
             (qh.get("arm_A", 0), "A 逐话题提问命中"),
             (qh.get("arm_B", 0), "B 滑窗提问命中"),
             (qh.get("arm_BS", 0), "BS 滑窗墓碑+摘要提问命中"),
             (qh.get("arm_C", 0), "C 朴素修剪提问命中"),
             (agg.get("avg_total_recompute", {}).get("arm_A", 0), "A 全程重算"),
             (agg.get("avg_total_recompute", {}).get("arm_B", 0), "B 全程重算"),
             (agg.get("avg_total_recompute", {}).get("arm_BS", 0), "BS 全程重算"),
             (agg.get("avg_total_recompute", {}).get("arm_C", 0), "C 全程重算")]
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
        # 逐话题：提问 + 录制答案 + 四臂生成答案
        topics = []
        for ci in range(len(a["closures"])):
            ca = a["closures"][ci]
            arms_html = "".join(
                f'<div class="box"><div class="hd hd-{k.lower()}">'
                f'{n} · 命中 {cxi["cached"]}/{cxi["prompt"]}'
                f'（{round(100 * cxi["cached"] / max(1, cxi["prompt"]))}%）'
                f'</div><pre>{esc(cxi["reply"])}</pre></div>'
                for n, k, cxi in (("A", "a", ca), ("B", "b", b["closures"][ci]),
                                  ("BS", "bs", bs["closures"][ci]),
                                  ("C", "c", c["closures"][ci])))
            rec_html = ""
            if ca.get("recorded"):
                rec_html = (f'<div class="qbox"><div class="qh">'
                            f'录制终答（t{ca["turn"]}，ground truth）'
                            f'</div><pre>{esc(ca["recorded"])}</pre></div>')
            topics.append(f"""
<h2 style="margin:18px 0 6px">话题 {ci + 1}（t{ca["turn"]}
{'· 末轮补问' if ca.get("final") else '· 闭环轮'}）</h2>
<div class="qbox"><div class="qh">提问</div>
<pre>{esc(ca.get("question") or "")}</pre></div>
{rec_html}
<div class="ans">{arms_html}</div>""")
        files_html.append(f"""
<div class="file"><h3>#{idx + 1} {esc(r["file"])}（{r["turns"]} 轮，
tool_result {r["tool_results_total"]} 个，话题 {len(a["closures"])} 个，
滑窗删 {b["dropped"]} 段，BS 摘要 {bs["note_batches"]} 批）</h3>
<table><tr><th></th><th>A 基线</th><th>B 滑窗</th>
<th>BS 滑窗墓碑+摘要</th><th>C 朴素修剪</th></tr>
<tr><td>全程总重算（含逐话题生成）</td>
<td>{a["total_recompute"]}</td><td>{b["total_recompute"]}</td>
<td>{bs["total_recompute"]}</td><td>{c["total_recompute"]}</td></tr>
<tr><td>手术 ms</td><td></td><td>{b["surgery_ms"]}</td>
<td>{bs["surgery_ms"]}</td><td>（无手术）</td></tr></table>
{''.join(topics)}
<h2 style="margin:18px 0 6px">B 滑窗逐轮（红条=删除轮，★=话题生成轮）</h2>
<table><tr><th>轮</th><th></th><th>prompt</th><th>命中</th>
<th>删除 tok</th><th>耗时 s</th></tr>{_turn_rows(r["turns_B"])}</table>
<h2 style="margin:14px 0 6px">BS 滑窗墓碑逐轮</h2>
<table><tr><th>轮</th><th></th><th>prompt</th><th>命中</th>
<th>删除 tok</th><th>耗时 s</th></tr>{_turn_rows(r["turns_BS"])}</table>
</div>""")
    page = f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>agent 节奏多话题测试报告</title><style>{CSS}</style></head>
<body><div class="wrap"><h1>真实 agent 节奏（逐轮滑窗删除 · 逐话题生成）</h1>
<div class="meta">策略 保留最近 {esc(data.get('keep_recent', '?'))} 个
tool_result · 话题闭环轮/末轮补问完整生成 · 生成答案自洽续写历史
· 生成上限 {('不限制' if not data.get('gen_tokens')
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
            r = run_one(args.base_url, p, args.keep_recent, args.gen_tokens,
                        abstract_dir=args.abstract_dir)
        except Exception as e:
            r = {"file": os.path.basename(p), "status": "error",
                 "error": repr(e)}
        results.append(r)
        if r.get("status") == "ok":
            a, b, bs, c = (r["arm_A"], r["arm_B"], r["arm_BS"],
                           r["arm_C"])
            nq = len(a["closures"])
            print(f"   话题 {nq} 个 | 全程重算 A={a['total_recompute']} "
                  f"B={b['total_recompute']} BS={bs['total_recompute']} "
                  f"C={c['total_recompute']}   "
                  f"逐话题命中 A={_qh(a)} B={_qh(b)} BS={_qh(bs)} "
                  f"C={_qh(c)}", flush=True)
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
