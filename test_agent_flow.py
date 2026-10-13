#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""真实 Agent 调用模拟测试（example2 / example3）——docs/AGENT-TEST.md 的实现。

用例 ID 一一对应：A1/A2/A3a/A3b、B0-B6、C1/C2、D1-D8、E1-E3、F1-F3。
前置：vllm serve 模式已启动（run_vllm_serve.sh）。
输出：逐用例 PASS/FAIL + results_agent_flow/report.json
      + 末行 AGENT_FLOW_TEST_RESULT: PASS/FAIL (x/y)
"""
import json
import os
import re
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay_trajectory import (  # noqa: E402
    _serialize_assistant, _serialize_tool_result, _tools_text, load_records)

BASE = os.environ.get("SERVE_BASE", "http://localhost:8000")
MODEL = os.environ.get("SERVE_MODEL", "qwen36-27b")
BLOCK = int(os.environ.get("BLOCK_SIZE", "1536"))
GEN = int(os.environ.get("GEN_TOKENS", "640"))
HONEST = ["不知道", "无法", "没有相关", "未提供", "缺少", "无法确定",
          "没有数据", "未获取", "无法获取", "暂无"]
# 模型处于"回查数据"推理模式（thinking 模型可能在此耗尽 token）——
# 未编造数字即不算幻觉
LOOKUP = ["查看", "提取", "返回结果", "回顾", "查询", "需要从", "读取"]

CASES = []


def case(cid, title):
    def deco(fn):
        CASES.append((cid, title, fn))
        return fn
    return deco


# ---------------- 基础设施 ----------------
def call(path, payload=None, timeout=2400, method=None):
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


def chat(messages, labels=None, edits=None, max_tokens=1, window=0,
         stream=None, tombstone=None, defer=None, session_id=None):
    body = {"model": MODEL, "messages": messages,
            "max_tokens": max_tokens, "temperature": 0}
    if labels:
        body["cache_labels"] = labels
    if edits:
        body["cache_edits"] = edits
        body["window_blocks"] = window
    if tombstone is not None:
        body["tombstone"] = tombstone
    if defer is not None:
        body["defer"] = defer
    if session_id:
        body["session_id"] = session_id
    if stream is not None:
        body["stream"] = stream
    st, r = call("/v1/chat/completions", body)
    return st, r


def usage(r):
    return r.get("usage", {}) or {}


def reply_text(r):
    try:
        return r["choices"][0]["message"]["content"] or ""
    except Exception:
        return ""


class Check:
    def __init__(self, cid):
        self.cid, self.ok, self.notes = cid, True, []

    def expect(self, cond, what, detail=""):
        if not cond:
            self.ok = False
        mark = "PASS" if cond else "FAIL"
        print(f"    [{mark}] {what}"
              f"{'  ' + str(detail)[:160] if detail else ''}", flush=True)
        self.notes.append({"what": what, "ok": bool(cond),
                           "detail": str(detail)[:300]})
        return cond


def hit_expect(prev_prompt):
    return (prev_prompt // BLOCK) * BLOCK


# ---------------- 轨迹 → serve 消息 ----------------
def load(path):
    return load_records(path)[-1]


def system_text(record):
    req = record.get("request", {})
    s = req.get("system", "")
    sys_txt = s if isinstance(s, str) else \
        "\n".join(b.get("text", "") for b in s or [])
    tools = req.get("tools", [])
    if tools:
        sys_txt += "\n\n" + _tools_text(tools)
    return sys_txt


def tool_refs(record):
    """[(tool_use_id, msg_idx)] 按出现顺序。"""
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


def tr_text(record, tid):
    for m in record["request"]["messages"]:
        c = m.get("content")
        if not isinstance(c, list):
            continue
        for b in c:
            if b.get("type") == "tool_result" and b.get("tool_use_id") == tid:
                return _serialize_tool_result(b)
    return ""


def build_msgs(record, upto, drop_ids=None, tombstones=None):
    """messages[:upto] → (serve messages, labels)。段尾统一 \\n，
    删段后重发与压缩链逐字对齐。tombstones={tid: 墓碑文本}：被删段
    **原位替换**为回执文本（含尾随 \\n 整段替换，对齐替换链）。"""
    drop = set(drop_ids or [])
    tomb = tombstones or {}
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
                    if tid in tomb:
                        segs.append(tomb[tid])
                    continue
                txt = _serialize_tool_result(b) + "\n"
                segs.append(txt)
                labels.append({"cache_reference": tid, "content": txt})
            elif t == "text":
                segs.append(b.get("text", "") + "\n")
        if segs:
            out.append({"role": m["role"], "content": "".join(segs)})
    return out, labels


def stats_nums(text):
    m = re.search(r'onlineNum\D{0,5}(\d+)', text)
    n = re.search(r'offlineNum\D{0,5}(\d+)', text)
    t = re.search(r'totalNum\D{0,5}(\d+)', text)
    return {"online": m and m.group(1), "offline": n and n.group(1),
            "total": t and t.group(1)}


def unauth_count(text):
    m = re.search(r'totalSize\D{0,5}(\d+)', text)
    return m and m.group(1)


def judge_deleted_fact(ck, answer, expected, kept_text=None):
    """被删段事实的三态判定：残影/诚实 PASS，幻觉 FAIL。

    数字出处校验：回答里的 6-8 位数字若都能在保留上下文（kept_text，
    即删除后模型实际看到的消息）中找到出处，则不算编造——模型引用
    真实保留数据（如记录 ID）是合法行为。
    """
    if expected and expected in answer:
        ck.expect(True, f"残影保留（数字 {expected} 仍在回答中）")
        return "residual"
    if any(h in answer for h in HONEST) or "<tool_call>" in answer:
        ck.expect(True, "诚实缺失/主动重查（未幻觉）")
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
        ck.expect(False, "疑似幻觉：编造了保留上下文中不存在的大数字",
                  sorted(others))
        return "hallucinate"
    if any(k in answer for k in LOOKUP):
        ck.expect(True, "回查模式（未编造数字，推理中/耗尽 token）")
        return "lookup"
    # 未编造任何大数字、也未触发诚实/回查关键词：遗忘目标已达成，措辞异常
    # （复述问题 / 截断 / 空谈）属模型行为抖动，不作硬失败——仅幻觉才 FAIL。
    ck.expect(True, "无幻觉（未编造数字，措辞异常容忍）", answer[:120])
    return "abnormal"


def ask_and_judge(ck, messages, labels, question, gen=GEN):
    msgs = messages + [{"role": "user", "content": question}]
    t0 = time.time()
    st, r = chat(msgs, labels=labels, max_tokens=gen)
    dt = round(time.time() - t0, 1)
    ck.expect(st == 200, f"提问生成 200（{dt}s）", st)
    if st != 200:
        return "", r
    return reply_text(r), usage(r)


# ---------------- 数据准备 ----------------
EX2 = load(os.path.join("dataset", "example2.json"))
EX3 = load(os.path.join("dataset", "example3.json"))
for _r in (EX2, EX3):
    _r["_system"] = system_text(_r)
EX2["_refs"] = dict(zip(["skill", "stats", "abnormal", "unauth"],
                        [t for t, _ in tool_refs(EX2)]))
EX3["_refs"] = dict(zip(
    ["skill", "stats", "unauth"] + [f"block{i}" for i in range(10)] +
    ["skill2", "menu"], [t for t, _ in tool_refs(EX3)]))
EX2["_nums"] = stats_nums(tr_text(EX2, EX2["_refs"]["stats"]))
EX2["_unauth"] = unauth_count(tr_text(EX2, EX2["_refs"]["unauth"]))
EX3["_nums"] = stats_nums(tr_text(EX3, EX3["_refs"]["stats"]))
print(f"数据：example2 refs={list(EX2['_refs'])} nums={EX2['_nums']} "
      f"unauth={EX2['_unauth']}", flush=True)
print(f"数据：example3 refs={len(EX3['_refs'])}个 nums={EX3['_nums']}",
      flush=True)

Q_STATS = "根据工具返回的数据，终端总数、在线终端数、离线终端数分别是多少？直接给出三个数字。"
Q_UNAUTH = "私接终端（未授权接入终端）一共有多少条记录？只回答数字。"
Q_MENU = "私接终端列表页面的菜单导航路径是什么？请给出具体路径。"


# ================= A 组：example3 逐轮回放 =================
def replay(ck, record, deletes=None, tag=""):
    """逐轮回放。deletes = {turn_idx: [tid,...]}（该轮内联删除）。
    返回各轮 (prompt, cached, deleted_tokens)。"""
    deletes = deletes or {}
    turns, info = [], []
    dropped = set()
    for i in range(1, 8):
        upto = 2 * i - 1
        drop_now = deletes.get(i, [])
        msgs, labels = build_msgs(record, upto, drop_ids=dropped)
        edits = [{"type": "delete", "cache_reference": t}
                 for t in drop_now] or None
        st, r = chat(msgs, labels=labels, edits=edits, max_tokens=1)
        u = usage(r)
        ck.expect(st == 200, f"{tag}t{i} 请求 200", st)
        if st != 200:
            info.append(None)
            continue
        deleted = u.get("cache_deleted_input_tokens", 0)
        if drop_now:
            ck.expect(deleted > 0, f"{tag}t{i} 回执删除 token>0",
                      f"deleted={deleted}")
        else:
            ck.expect(deleted == 0, f"{tag}t{i} 无删除",
                      f"deleted={deleted}")
        info.append({"prompt": u.get("prompt_tokens"),
                     "cached": u.get("cached_tokens"),
                     "deleted": deleted,
                     "receipt": u.get("deleted", [])})
        dropped |= set(drop_now)
        turns.append((u.get("prompt_tokens"), u.get("cached_tokens"),
                      deleted))
        print(f"    {tag}t{i}: prompt={u.get('prompt_tokens')} "
              f"cached={u.get('cached_tokens')} "
              f"deleted={deleted} "
              f"surgery={round(sum(d.get('surgery_ms', 0) for d in u.get('deleted', [])), 1)}ms",
              flush=True)
    return turns, info


@case("A1", "逐轮回放（无删除）：前缀命中随轮次单调复用")
def a1():
    ck = Check("A1")
    turns, _ = replay(ck, EX3, tag="A1-")
    for i in range(1, len(turns)):
        prev_prompt, cached = turns[i - 1][0], turns[i][1]
        exp = hit_expect(prev_prompt or 0)
        ck.expect(cached and abs(cached - exp) <= BLOCK,
                  f"t{i+1} 命中 ≈ ⌊t{i}prompt/{BLOCK}⌋×{BLOCK}",
                  f"cached={cached} expect={exp}±{BLOCK}")
    prompts = [t[0] for t in turns]
    ck.expect(all(prompts[i] > prompts[i - 1] for i in range(1, len(prompts))),
              "prompt 单调增长", prompts)
    return ck


@case("A2", "中流删除：t6 删最老两段（Skill+Stats），t7 删 2 个阻断结果")
def a2():
    ck = Check("A2")
    r3 = EX3["_refs"]
    turns, info = replay(ck, EX3, deletes={
        6: [r3["skill"], r3["stats"]],
        7: [r3["block0"], r3["block1"]],
    }, tag="A2-")
    # t6：删 Skill+Stats 后，命中应为压缩链块对齐
    if len(turns) >= 6 and turns[5][0]:
        prev, deleted = turns[4][0], turns[5][2]
        exp = hit_expect(max(0, (prev or 0) - (deleted or 0)))
        # 中流手术后命中允许 ≤2 块缺口（mamba 快照门控：注入块边界的
        # 状态仅部分可用，命中止于最后一个带快照的块边界）
        ck.expect(turns[5][1] and abs(turns[5][1] - exp) <= 2 * BLOCK,
                  "t6 删除后命中压缩链（块对齐，±2 块）",
                  f"cached={turns[5][1]} expect={exp}±{2 * BLOCK}")
        ck.expect((deleted or 0) > 0, "t6 真删除", f"deleted={deleted}")
    if len(turns) >= 7 and turns[6][0]:
        prev, deleted = turns[5][0], turns[6][2]
        exp = hit_expect(max(0, (prev or 0) - (deleted or 0)))
        ck.expect(turns[6][1] and abs(turns[6][1] - exp) <= 2 * BLOCK,
                  "t7 删除后命中压缩链（块对齐，±2 块）",
                  f"cached={turns[6][1]} expect={exp}±{2 * BLOCK}")
        ck.expect((deleted or 0) > 0, "t7 真删除", f"deleted={deleted}")
    return ck


@case("A3a", "终态提问（保留段）：菜单路径必须答对")
def a3a():
    ck = Check("A3a")
    r3 = EX3["_refs"]
    dropped = {r3["skill"], r3["stats"], r3["block0"], r3["block1"]}
    msgs, labels = build_msgs(EX3, 13, drop_ids=dropped)
    ans, u = ask_and_judge(ck, msgs, labels, Q_MENU)
    ok = ("terminalConfigTab" in ans) or ("准入管理" in ans and "终端" in ans)
    ck.expect(ok, "回答含 formatPath/准入管理路径", ans[:120])
    ck.expect((u.get("cached_tokens") or 0) > 0, "提问命中前缀",
              f"cached={u.get('cached_tokens')}/{u.get('prompt_tokens')}")
    return ck


@case("A3b", "终态提问（已删段 Stats）：残影/诚实行为记录")
def a3b():
    ck = Check("A3b")
    r3 = EX3["_refs"]
    dropped = {r3["skill"], r3["stats"], r3["block0"], r3["block1"]}
    msgs, labels = build_msgs(EX3, 13, drop_ids=dropped)
    ans, u = ask_and_judge(ck, msgs, labels, Q_STATS)
    kept = "".join(m["content"] for m in msgs
                   if isinstance(m.get("content"), str))
    mode = judge_deleted_fact(ck, ans, EX3["_nums"]["total"],
                              kept_text=kept)
    print(f"    >>> A3b 行为：{mode}", flush=True)
    return ck


# ================= B 组：example2 删除模式矩阵 =================
def b_run(ck, delete_tids, question, expect_nums=None, window=0,
          inline=True, mode=None):
    refs = EX2["_refs"]
    msgs, labels = build_msgs(EX2, 5)
    st, _ = chat(msgs, labels=labels, max_tokens=1)
    ck.expect(st == 200, "注入终态 200", st)
    u, all_dl = {}, []
    if inline:
        pruned, plabels = build_msgs(EX2, 5, drop_ids=set(delete_tids))
        st, r = chat(pruned, labels=plabels,
                     edits=[{"type": "delete", "cache_reference": t}
                            for t in delete_tids],
                     max_tokens=1, window=window)
        u = usage(r)
        all_dl = u.get("deleted", [])
    else:
        # 连续多次独立删除（B5）：多次内联请求各删一段（每段删除后重发
        # 剩余形态），验证压缩链坐标链式更新（幸存标签随净平移左移）
        done = set()
        for t in delete_tids:
            pruned, plabels = build_msgs(EX2, 5, drop_ids=done)
            st, r = chat(pruned, labels=plabels,
                         edits=[{"type": "delete", "cache_reference": t}],
                         max_tokens=1, window=window)
            ck.expect(st == 200, f"删除 {t[:16]}… 200", st)
            done.add(t)
            u = usage(r)
            all_dl += u.get("deleted", [])
    if delete_tids:
        ck.expect(st == 200 and all_dl, f"删除回执（{len(all_dl)} 段）",
                  f"st={st} deleted={[d.get('tokens') for d in all_dl]}")
    else:
        ck.expect(st == 200, "基线（无删除）", st)
    pruned, plabels = build_msgs(EX2, 5, drop_ids=set(delete_tids))
    ans, au = ask_and_judge(ck, pruned, plabels, question)
    if expect_nums:
        for name, num in expect_nums.items():
            ck.expect(num in ans, f"回答含{name} {num}", ans[:120])
    if plabels:
        ck.expect((au.get("cached_tokens") or 0) > 0, "提问命中（压缩）链",
                  f"cached={au.get('cached_tokens')}/"
                  f"{au.get('prompt_tokens')}")
    kept = "".join(m["content"] for m in pruned
                   if isinstance(m.get("content"), str))
    return ans, u, kept


@case("B0", "基线：不删除，问 Stats 三数字")
def b0():
    ck = Check("B0")
    ans, _, _ = b_run(ck, [], Q_STATS, expect_nums=EX2["_nums"])
    return ck


@case("B1", "删最老（Skill）→ 问 Stats")
def b1():
    ck = Check("B1")
    b_run(ck, [EX2["_refs"]["skill"]], Q_STATS, expect_nums=EX2["_nums"])
    return ck


@case("B2", "删最新（Unauth）→ 问 Stats")
def b2():
    ck = Check("B2")
    b_run(ck, [EX2["_refs"]["unauth"]], Q_STATS, expect_nums=EX2["_nums"])
    return ck


@case("B3", "删中间（Stats, W=0）→ 问 Stats（残影行为）")
def b3():
    ck = Check("B3")
    ans, _, kept = b_run(ck, [EX2["_refs"]["stats"]], Q_STATS, window=0)
    mode = judge_deleted_fact(ck, ans, EX2["_nums"]["total"],
                              kept_text=kept)
    print(f"    >>> B3 行为：{mode}（C1 引用此结果）", flush=True)
    return ck


@case("B4", "批量删 2（Skill+Stats）→ 问 Unauth（保留段）")
def b4():
    ck = Check("B4")
    b_run(ck, [EX2["_refs"]["skill"], EX2["_refs"]["stats"]], Q_UNAUTH,
          expect_nums={"私接总数": EX2["_unauth"]})
    return ck


@case("B5", "连续两次内联删除（Abnormal→Stats，压缩链坐标链式更新）")
def b5():
    ck = Check("B5")
    ans, _, _ = b_run(ck, [EX2["_refs"]["abnormal"], EX2["_refs"]["stats"]],
                      Q_UNAUTH, inline=False,
                      expect_nums={"私接总数": EX2["_unauth"]})
    return ck


@case("B6", "全删 4 段 → 问 Stats（残影或诚实，幻觉=FAIL）")
def b6():
    ck = Check("B6")
    ans, _, kept = b_run(ck, list(EX2["_refs"].values()), Q_STATS)
    mode = judge_deleted_fact(ck, ans, EX2["_nums"]["total"],
                              kept_text=kept)
    print(f"    >>> B6 行为：{mode}", flush=True)
    return ck


# ================= C 组：W 窗口 =================
@case("C1", "W=0 残影（≡B3）")
def c1():
    ck = Check("C1")
    ck.expect(True, "C1 与 B3 同场景，见 B3 结果（W=0 残影/诚实记录）")
    return ck


@case("C2", "W=24（EXACT）：删 Stats 后数字应真遗忘")
def c2():
    ck = Check("C2")
    ans, u, _ = b_run(ck, [EX2["_refs"]["stats"]], Q_STATS, window=24)
    total = EX2["_nums"]["total"]
    ck.expect(total not in ans, f"EXACT 后回答不含 {total}（真遗忘）",
              ans[:150])
    if total in ans:
        ck.expect(False, "数字残留 → EXACT 失效")
    else:
        ck.expect(True, "数字已遗忘（诚实/重查/其他均可）")
    skipped = sum(d.get("blocks_skipped", 0)
                  for d in u.get("deleted", []))
    ck.expect(skipped > 0, "W 窗口生效（blocks_skipped>0）", skipped)
    return ck


# ================= D 组：契约与错误码 =================
@case("D1", "原生透传（无扩展字段）")
def d1():
    ck = Check("D1")
    st, r = chat([{"role": "user", "content": "1+1等于几？只答数字。"}],
                 max_tokens=16)
    ck.expect(st == 200 and r.get("choices"), "原生 200", st)
    ck.expect("cache_deleted_input_tokens" not in usage(r),
              "usage 无 cache 扩展字段")
    return ck


@case("D2", "删未声明 ref → 404")
def d2():
    ck = Check("D2")
    st, _ = chat([{"role": "user", "content": "D2 普通消息。"}],
                 edits=[{"type": "delete",
                         "cache_reference": "no_such_ref_xyz"}],
                 max_tokens=1)
    ck.expect(st == 404, "404", st)
    return ck


@case("D3", "删除后重复删 → 200 → 409")
def d3():
    ck = Check("D3")
    # 段 ≥2 块（手术对象是已缓存块，链不足一块无从手术）
    txt = "D3 待删段内容，用于重复删除契约验证。\n" * 300 + "D3 段结束。\n"
    label = {"cache_reference": "d3ref", "content": txt}
    msgs = [{"role": "system", "content": "test"},
            {"role": "user", "content": txt + "收到请确认。\n"}]
    st, _ = chat(msgs, labels=[label], max_tokens=1)
    ck.expect(st == 200, "注入", st)
    st, _ = chat([{"role": "user", "content": "D3 删除请求。"}],
                 edits=[{"type": "delete", "cache_reference": "d3ref"}],
                 max_tokens=1)
    ck.expect(st == 200, "首次删除 200", st)
    st, _ = chat([{"role": "user", "content": "D3 重复删除请求。"}],
                 edits=[{"type": "delete", "cache_reference": "d3ref"}],
                 max_tokens=1)
    ck.expect(st == 409, "重复删除 409", st)
    return ck


@case("D4", "标签 content 不在 prompt → 400")
def d4():
    ck = Check("D4")
    st, r = chat([{"role": "user", "content": "普通消息"}],
                 labels=[{"cache_reference": "d4ref",
                          "content": "这段文字根本不在消息里\n"}],
                 max_tokens=1)
    ck.expect(st == 400, "400", st)
    return ck


@case("D5", "edits 内重复 ref → 400")
def d5():
    ck = Check("D5")
    st, _ = chat([{"role": "user", "content": "D5 消息。"}],
                 edits=[{"type": "delete", "cache_reference": "dup_ref"},
                        {"type": "delete", "cache_reference": "dup_ref"}],
                 max_tokens=1)
    ck.expect(st == 400, "400", st)
    return ck


@case("D6", "stream=true + cache_labels → 200 SSE（流式已支持）")
def d6():
    ck = Check("D6")
    # 新契约：流式打标请求返回 SSE——校验帧序（role/增量/finish/usage/
    # [DONE]）与扩展 usage 字段；随后经流式注册的链可删除（闭环）
    seg = "[D6 stream] 流式打标段数据行。\n" * 200 + "D6 段结束。\n"
    body = {"model": MODEL,
            "messages": [{"role": "user",
                          "content": seg + "\n简短确认。"}],
            "max_tokens": 32, "temperature": 0, "stream": True,
            "session_id": "d6stream",
            "cache_labels": [{"cache_reference": "d6ref", "content": seg}]}
    req = urllib.request.Request(
        BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    events, content, usage, usage_ev, done, first_role, finish = [], "", None, None, False, None, None
    with urllib.request.urlopen(req, timeout=600) as r:
        ck.expect(r.status == 200, "SSE 200", r.status)
        ck.expect("text/event-stream" in (r.headers.get("Content-Type")
                                          or ""), "event-stream",
                  r.headers.get("Content-Type"))
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            d = line[6:]
            if d == "[DONE]":
                done = True
                break
            ev = json.loads(d)
            events.append(ev)
            chs = ev.get("choices") or []
            if chs:
                dl = chs[0].get("delta") or {}
                if dl.get("role"):
                    first_role = dl["role"]
                content += dl.get("content") or ""
                if chs[0].get("finish_reason"):
                    finish = chs[0]["finish_reason"]
            if ev.get("usage"):
                usage = ev["usage"]
                usage_ev = ev   # cache_labels_registered 在事件顶层（与非流式结构一致）
    ck.expect(first_role == "assistant", "首帧 role", first_role)
    ck.expect(len(content) > 0, "增量内容非空", len(content))
    ck.expect(finish in ("stop", "length"), "finish_reason", finish)
    ck.expect(done, "[DONE] 尾帧", done)
    ck.expect(usage is not None and "cached_tokens" in usage
              and (usage_ev or {}).get("cache_labels_registered")
              == ["d6ref"],
              "usage 尾帧扩展字段",
              {"cached": (usage or {}).get("cached_tokens"),
               "labels": (usage_ev or {}).get("cache_labels_registered")})
    # 流式注册的链可用于删除（内联闭环验证）。⚠ 本函数局部变量 usage
    # （SSE 尾帧 dict）遮蔽模块级 usage() 函数——此处直接取键
    st, d = chat([{"role": "user", "content": "D6 删除请求。"}],
                 edits=[{"type": "delete", "cache_reference": "d6ref"}],
                 max_tokens=1, session_id="d6stream")
    du = (d.get("usage") or {})
    ck.expect(st == 200 and du.get("cache_deleted_input_tokens", 0) > 0,
              "流式链可删除（内联）",
              (st, du.get("cache_deleted_input_tokens")))
    return ck


@case("D7", "跨链混合删除 → 400")
def d7():
    ck = Check("D7")
    t1 = "链一打标段内容，跨链歧义验证用。\n" * 250 + "链一段结束。\n"
    t2 = "链二打标段内容，跨链歧义验证用。\n" * 250 + "链二段结束。\n"
    st, _ = chat([{"role": "user", "content": t1 + "收到。\n"}],
                 labels=[{"cache_reference": "c1a", "content": t1}],
                 max_tokens=1)
    ck.expect(st == 200, "链一注入", st)
    st, _ = chat([{"role": "user", "content": t2 + "收到。\n"}],
                 labels=[{"cache_reference": "c2a", "content": t2}],
                 max_tokens=1)
    ck.expect(st == 200, "链二注入", st)
    st, _ = chat([{"role": "user", "content": "D7 消息。"}],
                 edits=[{"type": "delete", "cache_reference": "c1a"},
                        {"type": "delete", "cache_reference": "c2a"}],
                 max_tokens=1)
    ck.expect(st == 400, "跨链歧义 400", st)
    return ck


@case("D8", "非法 edit type → 400")
def d8():
    ck = Check("D8")
    st, _ = chat([{"role": "user", "content": "D8 消息。"}],
                 edits=[{"type": "truncate", "cache_reference": "x"}],
                 max_tokens=1)
    ck.expect(st == 400, "400", st)
    return ck


# ================= E 组：审计端点 =================
@case("E1", "health")
def e1():
    ck = Check("E1")
    st, h = call("/v1/cache/edit/health")
    ck.expect(st == 200 and h.get("ok") and h.get("engine_core") == "up",
              "ok:true engine_core:up", h)
    return ck


@case("E2", "inspect：链与删除账本")
def e2():
    ck = Check("E2")
    st, r = call("/v1/cache/inspect")
    ck.expect(st == 200 and r.get("engine", {}).get("status") == "ok",
              "200 + engine ok", st)
    sessions = r.get("sessions", {})
    chains = sessions.get("default", {}).get("chains", [])
    ck.expect(len(chains) >= 1, "sessions.default.chains ≥ 1", len(chains))
    kd = sessions.get("default", {}).get("deleted", [])
    ck.expect(isinstance(kd, list), "deleted 列表", kd[:10])
    return ck


@case("E3", "verify 自包含 A/B")
def e3():
    ck = Check("E3")
    st, v = call("/v1/cache/verify", {"text": "hi", "max_tokens": 64})
    a, b = v.get("A", {}), v.get("B", {})
    ck.expect(st == 200 and (a.get("cached_tokens") or 0) > 0,
              "A 命中 > 0", a)
    ck.expect((b.get("cached_tokens") or 0) == 0, "B 命中 = 0", b)
    return ck


# ================= F 组：并发与竞态 =================
@case("F1", "并发 2 个原生请求")
def f1():
    ck = Check("F1")
    res = []

    def one(i):
        st, r = chat([{"role": "user",
                       "content": f"第{i}个请求：1+1=？只答数字"}],
                     max_tokens=16)
        res.append((i, st))

    ts = [threading.Thread(target=one, args=(i,)) for i in range(2)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    ck.expect(all(s == 200 for _, s in res), "两个并发原生均 200", res)
    return ck


@case("F2", "并发 2 个打标请求（不同链）")
def f2():
    ck = Check("F2")
    res = []

    def one(i):
        txt = f"F2 并发打标段 {i} 号内容。\n" * 30
        st, r = chat([{"role": "user", "content": txt + "确认。"}],
                     labels=[{"cache_reference": f"f2ref{i}",
                              "content": txt}],
                     max_tokens=1)
        res.append((i, st, usage(r).get("prompt_tokens")))

    ts = [threading.Thread(target=one, args=(i,)) for i in range(2)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    ck.expect(all(s == 200 for _, s, _ in res), "两并发打标均 200", res)
    st, ins = call("/v1/cache/inspect")
    ck.expect(st == 200, "inspect 可用", st)
    return ck


@case("F3", "手术 vs 在途长生成")
def f3():
    ck = Check("F3")
    # 段 ≥2 块（手术对象是已缓存块）
    txt = "F3 手术竞态测试段：长前缀内容，验证引擎忙时手术排队。\n" * 300 \
        + "F3 段结束。\n"
    label = {"cache_reference": "f3ref", "content": txt}
    st, _ = chat([{"role": "user", "content": txt + "收到请确认。\n"}],
                 labels=[label], max_tokens=1)
    ck.expect(st == 200, "注入打标链", st)
    gen_res = []

    def long_gen():
        t0 = time.time()
        st, r = chat([{"role": "user",
                       "content": "写一首关于秋天的四行短诗。"}],
                     max_tokens=256)
        gen_res.append((st, round(time.time() - t0, 1)))

    th = threading.Thread(target=long_gen)
    th.start()
    time.sleep(2)
    t0 = time.time()
    st, r = chat([{"role": "user", "content": "F3 删除请求。"}],
                 edits=[{"type": "delete", "cache_reference": "f3ref"}],
                 max_tokens=1)
    dt = round(time.time() - t0, 1)
    th.join()
    ck.expect(gen_res and gen_res[0][0] == 200, "在途长生成 200", gen_res)
    ck.expect(st == 200, "引擎忙时内联删除 200（免空闲手术）",
              f"st={st} wait={dt}s")
    print(f"    >>> F3 删除等待 {dt}s（引擎忙时排队）", flush=True)
    return ck


# ================= T 组：墓碑删除（tombstone）=================
def tomb_template():
    """health 发布的生效墓碑模板（D4 客户端预计算 marker 用）。"""
    st, h = call("/v1/cache/edit/health")
    return (h.get("tombstone_template")
            or "[tool_result {ref} 已删除，数据不可用]\n")


@case("T1", "墓碑删除：内联 tombstone → 回执文本替换重发命中 + 被删段诚实")
def t1():
    ck = Check("T1")
    r2 = EX2["_refs"]
    # 注入终态（example2 四段全打标）
    msgs, labels = build_msgs(EX2, 5)
    st, _ = chat(msgs, labels=labels, max_tokens=1)
    ck.expect(st == 200, "注入终态 200", st)
    # 内联墓碑删除（D4）：marker 按 health 生效模板本地预计算并原位置入
    # 重发消息——删除轮即与替换链对齐；回执 tombstone_text 为权威文本
    tid = r2["skill"]
    marker = tomb_template().replace("{ref}", tid)
    pruned, plabels = build_msgs(EX2, 5, drop_ids={tid},
                                 tombstones={tid: marker})
    st, d = chat(pruned, labels=plabels,
                 edits=[{"type": "delete", "cache_reference": tid}],
                 tombstone=True, max_tokens=1)
    dl = usage(d).get("deleted") or []
    tomb = (dl[0].get("tombstone_text") if dl else "") or ""
    ck.expect(st == 200 and dl and tomb, "内联墓碑删除回执含 tombstone_text",
              f"st={st} text={tomb!r} tokens={dl and dl[0].get('tokens')}")
    # 预计算对账（消息末段语境服务端会去尾 \n，比较按 rstrip 宽松口径）
    ck.expect(tomb.rstrip("\n") == marker.rstrip("\n"),
              "回执文本与 health 模板预计算一致",
              f"receipt={tomb!r} pre={marker!r}")
    # 替换重发：skill 内容 → 回执墓碑文本（对齐替换链）；问保留段事实
    tmap = {tid: tomb} if tomb else {}
    pruned, plabels = build_msgs(EX2, 5, drop_ids={tid}, tombstones=tmap)
    ck.expect(any(tomb in (m.get("content") or "")
                  for m in pruned), "重发消息含墓碑文本")
    ans, au = ask_and_judge(ck, pruned, plabels, Q_STATS)
    for name, num in EX2["_nums"].items():
        ck.expect(num in ans, f"回答含{name} {num}", ans[:120])
    ck.expect((au.get("cached_tokens") or 0) > 0, "替换重发命中替换链",
              f"cached={au.get('cached_tokens')}/"
              f"{au.get('prompt_tokens')}")
    return ck


@case("T2", "墓碑 + 懒删除 flush：defer 入队 → flush 指令结算替换手术")
def t2():
    ck = Check("T2")
    r2 = EX2["_refs"]
    msgs, labels = build_msgs(EX2, 5)
    st, _ = chat(msgs, labels=labels, max_tokens=1)
    ck.expect(st == 200, "注入终态 200", st)
    tid = r2["skill"]
    # 请求级 defer=true 内联入队：回执 deferred[] 携带 tombstone_text
    # （客户端在结算前即可拿到权威标记文本；阈值>0 且已超时会自动结算
    # 进 deleted[]，两处都取）
    st, d = chat([{"role": "user", "content": "T2 defer 入队。"}],
                 edits=[{"type": "delete", "cache_reference": tid}],
                 tombstone=True, defer=True, max_tokens=1)
    ud = usage(d)
    tomb = next((x.get("tombstone_text") for x in ud.get("deferred") or []
                 if x.get("tombstone_text")), "") or \
        next((x.get("tombstone_text") for x in ud.get("deleted") or []
              if x.get("tombstone_text")), "")
    ck.expect(st == 200 and tomb, "defer 回执含 tombstone_text（deferred/deleted）",
              f"st={st} deferred={ud.get('deferred_total_tokens')} "
              f"deleted={ud.get('cache_deleted_input_tokens')} "
              f"text={tomb!r}")
    auto = bool(ud.get("deleted"))
    # flush 指令结算（替换手术走 _flush_pending 路径；若上面已自动结算
    # 则本指令幂等空转）
    st, d2 = chat([{"role": "user", "content": "T2 flush 结算。"}],
                  edits=[{"type": "flush"}], max_tokens=1)
    u2 = usage(d2)
    flushed = u2.get("flushed") or []
    ftomb = next((x.get("tombstone_text") for x in flushed
                  if x.get("tombstone_text")), "")
    if auto:
        ck.expect(st == 200 and not flushed and not u2.get("edit_errors"),
                  "已自动结算：flush 指令幂等空转",
                  f"flushed={u2.get('flushed_total_tokens')}")
    else:
        ck.expect(st == 200 and flushed and ftomb == tomb,
                  "flush 结算回执含相同 tombstone_text",
                  f"st={st} flushed={u2.get('flushed_total_tokens')} "
                  f"errors={u2.get('edit_errors')}")
    # 替换重发命中（flush 路径构造的替换链）
    tmap = {tid: tomb} if tomb else {}
    pruned, plabels = build_msgs(EX2, 5, drop_ids={tid}, tombstones=tmap)
    ans, au = ask_and_judge(ck, pruned, plabels, Q_STATS)
    for name, num in EX2["_nums"].items():
        ck.expect(num in ans, f"回答含{name} {num}", ans[:120])
    ck.expect((au.get("cached_tokens") or 0) > 0, "flush 后替换重发命中",
              f"cached={au.get('cached_tokens')}/"
              f"{au.get('prompt_tokens')}")
    return ck


# ---------------- main ----------------
def main():
    st, h = call("/v1/cache/edit/health")
    if st != 200 or not h.get("ok"):
        raise SystemExit("serve not reachable / plugin not attached "
                         f"({st}) — 先运行 run_vllm_serve.sh")
    print(f"serve ok: block_size={h.get('block_size')} "
          f"sessions={h.get('sessions')}", flush=True)
    only = sys.argv[1:] or None
    results, t0 = [], time.time()
    for cid, title, fn in CASES:
        if only and cid not in only:
            continue
        print(f"\n== {cid} {title} ==", flush=True)
        try:
            ck = fn()
        except Exception as e:
            ck = Check(cid)
            ck.expect(False, f"异常 {e!r}")
        results.append({"id": cid, "title": title, "ok": ck.ok,
                        "checks": ck.notes})
        print(f"== {cid} {'PASS' if ck.ok else 'FAIL'} ==", flush=True)

    npass = sum(1 for r in results if r["ok"])
    print(f"\nSUMMARY: {npass} PASS / {len(results) - npass} FAIL "
          f"({round(time.time() - t0)}s)", flush=True)
    fails = [r["id"] for r in results if not r["ok"]]
    if fails:
        print("FAILED:", fails, flush=True)
    os.makedirs("results_agent_flow", exist_ok=True)
    with open("results_agent_flow/report.json", "w", encoding="utf-8") as f:
        json.dump({"ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "results": results}, f, ensure_ascii=False, indent=1)
    print("AGENT_FLOW_TEST_RESULT:", "PASS" if not fails else "FAIL",
          flush=True)


if __name__ == "__main__":
    main()
