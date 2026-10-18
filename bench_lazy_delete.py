#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T3-Bench：cache-edit 单轮三臂基准（多轨迹数据集）。

场景：终态轨迹 + 保留最近 K 条 tool_result（其余删除）后提问，
每条轨迹 × 臂（默认 A,B,B2,C；可选 BN/BT/BS；inline-only 协议——
独立编辑端点已移除，删除全部经 chat body 的 cache_edits）：
  A 原生    ：不删除，全量上下文直接提问（基线）
  B cacheedit：内联 priming 请求删除旧段（messages=修剪后形态 + 全部
               delete 指令 + max_tokens=1，墙钟=删除耗时）→ 修剪后消息
               提问（命中压缩链）
  B2 内联   ：一个请求先删后答（手术计入 TTFT）
  BN 尾部提示：同 B，ask 末条消息追加防残影幻觉提示（零手术改动）
  BT 原位墓碑：删除带 tombstone（marker 按 health 模板预计算原位置入
               priming；ask 按回执 tombstone_text 原位替换被删段）
  BS 摘要墓碑：BT 最小墓碑标记 + 摘要独立成段追加在 ask 尾部（摘要来自
               abstract/<同名>.jsonl 预生成——每行 {tool_use_id, summary}，
               应用层契约；缺条目启发式兜底；三层语义在段落头部声明）
  C 重算    ：不走插件删除，客户端修剪后消息直接提问（与缓存分叉重算）

每臂流程：准备（全量入缓存，模拟 agent 历史）→ [B: 删除] → 提问。
提问默认走流式（SSE）：TTFT=首个增量帧时刻（逐请求精确），并统计
增量口径——token 增量（usage.completion_tokens 权威 + SSE 增量帧数）
与字符增量（增量帧内容累计长度）；支持 --concurrency N 并发提问。
串行模式（concurrency=1）ask 在前台流式回显回答内容（前 2000 字符
逐字直出，之后每 2000 字符报尾部摘要；BENCH_ECHO_FULL/BENCH_ECHO_STEP
env 可调）——便于实时判断回答是否退化。
非流式回退：--no-stream（TTFT 用 /metrics 差分）。
B 臂另计删除耗时与手术时间。生成 token 数默认 2048。

用法：python3 bench_lazy_delete.py --dataset dataset --out-dir results_lazy_bench
      [--keep-recent 5] [--gen-tokens 2048] [--arms A,B,C]
      [--concurrency 1] [--no-stream]
"""
import argparse
import concurrent.futures
import glob
import json
import os
import re
import sys
import threading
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
# BN 臂（尾部提示）：防残影幻觉的固定提示文本——追加在 ask 最终 user
# 消息末尾（新 token 区，仅尾部若干 token 重算，不破坏前缀命中）。
# 记录进 report meta（可复现）。
NOTE_TEXT = ("\n[系统提示：以上对话中部分历史 tool_result 已被清理以节省"
             "空间。若问题涉及的数据不在剩余上下文中，请明确回答不知道"
             "或建议重新查询工具，不要凭记忆猜测具体数字。]\n")

# 前台流式回显（ask 串行模式）：前 ECHO_FULL 字符逐字直出，超出后每
# ECHO_STEP 字符打一行尾部摘要——长回答/温度0循环不打满屏，但原地
# 重复等退化一眼可见。env 覆盖：BENCH_ECHO_FULL / BENCH_ECHO_STEP
# （FULL 设 0 = 不打原文只报摘要；设很大 = 全程直出）。
ECHO_FULL = int(os.environ.get("BENCH_ECHO_FULL", "2000"))
ECHO_STEP = int(os.environ.get("BENCH_ECHO_STEP", "2000"))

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


# 关思考模式：Qwen 模板把 <think> 预置在 prompt（输出只有 </think>），
# 直接关闭更干净；prep/ask 同参数保证前缀一致（命中不受影响）
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}


def chat(messages, sid=None, labels=None, max_tokens=1, edits=None,
         tombstone=None):
    body = {"model": "qwen36-27b", "messages": messages,
            "temperature": 0}
    body.update(NO_THINK)
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if sid:
        body["session_id"] = sid
    if labels:
        body["cache_labels"] = labels
    if edits:
        body["cache_edits"] = edits
    if tombstone is not None:
        body["tombstone"] = tombstone
    t0 = time.time()
    st, r = call("/v1/chat/completions", body)
    return {"st": st, "wall": round(time.time() - t0, 3), "resp": r}


def usage_cached(r):
    u = r.get("usage", {}) or {}
    v = u.get("cached_tokens")
    if v is None:
        v = ((u.get("prompt_tokens_details") or {}).get("cached_tokens"))
    return int(v or 0), int(u.get("prompt_tokens") or 0)


def chat_stream(messages, sid=None, labels=None, max_tokens=1, edits=None,
                echo=False):
    """流式 chat（SSE）。**增量速度**（ms 单位，逐帧实测）：
    - inc_ms_tok：相邻增量帧间隔均值（ms/帧）→ **增量token性能**
      （引擎每步 1 token，每帧 ≈1 token，即 ms/token 的实测 TPOT）
    - inc_ms_tok_p90 / max：间隔分布（尾延迟）
    - inc_ms_char：(E2E−TTFT)/生成字符 ×1000 → **增量字符性能**
      （ms/字符，解码窗口摊到每个字符）
    计数口径：n_chunks=增量帧数（≈token 数）、chars=累计字符、
    usage.completion_tokens=token 权威值。
    TTFT = 首个非空增量帧到达时刻（逐请求精确）。"""
    body = {"model": "qwen36-27b", "messages": messages,
            "temperature": 0, "stream": True}
    body.update(NO_THINK)
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if sid:
        body["session_id"] = sid
    if labels:
        body["cache_labels"] = labels
    if edits:
        body["cache_edits"] = edits
    if not labels and not edits:
        body["stream_options"] = {"include_usage": True}
    t0 = time.time()
    ttft, n_chunks, chars, text, usage, finish = None, 0, 0, "", {}, None
    t_last, gaps = None, []

    def _summary(wall):
        inc_tok = (round(sum(gaps) / len(gaps), 2) if gaps else None)
        p90 = None
        if gaps:
            gs = sorted(gaps)
            p90 = round(gs[min(len(gs) - 1, int(len(gs) * 0.9))], 2)
        inc_char = (round((wall - ttft) * 1000 / chars, 3)
                    if ttft is not None and chars else None)
        return {"st": 200, "wall": round(wall, 3), "ttft": ttft,
                "n_chunks": n_chunks, "chars": chars, "text": text,
                "usage": usage, "finish": finish,
                "inc_ms_tok": inc_tok, "inc_ms_tok_p90": p90,
                "inc_ms_tok_max": round(max(gaps), 2) if gaps else None,
                "inc_ms_char": inc_char}

    try:
        req = urllib.request.Request(
            BASE + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=1800) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    ev = json.loads(data)
                except Exception:
                    continue
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
                    d = ch.get("delta") or {}
                    c = d.get("content")
                    if c:
                        now = time.time()
                        if ttft is None:
                            ttft = round(now - t0, 4)
                        else:
                            gaps.append((now - t_last) * 1000)  # ms
                        t_last = now
                        n_chunks += 1
                        chars += len(c)
                        text += c
                        if echo:
                            if chars <= ECHO_FULL:
                                print(c, end="", flush=True)
                            elif (chars - len(c)) < ECHO_FULL \
                                    or chars // ECHO_STEP \
                                    > (chars - len(c)) // ECHO_STEP:
                                # 超出直出额度后：首次越界与每跨一个
                                # ECHO_STEP 边界打一行尾部摘要（\n 收掉
                                # 直出留下的未闭合行）
                                print(f"\n      [已生成 {chars} 字符] "
                                      f"尾部: …{text[-60:]!r}",
                                      flush=True)
    except urllib.error.HTTPError as e:
        try:
            err = json.loads(e.read())
        except Exception:
            err = {}
        return {"st": e.code, "wall": round(time.time() - t0, 3),
                "ttft": None, "n_chunks": 0, "chars": 0, "text": "",
                "usage": {}, "finish": None, "inc_ms_tok": None,
                "inc_ms_tok_p90": None, "inc_ms_tok_max": None,
                "inc_ms_char": None, "err": err}
    except Exception as e:
        # 断流（无 [DONE]）等异常
        s = _summary(time.time() - t0)
        s["st"], s["err"] = 502, repr(e)
        return s
    return _summary(time.time() - t0)


_TOMB_TPL = None


def tomb_template():
    """health 发布的生效墓碑模板（缓存一次）。BT/BS 臂删除轮 marker
    预计算用（D4）——删除 priming 请求即与替换链对齐；回执
    tombstone_text 仍为权威文本（ask 侧回填以回执为准）。"""
    global _TOMB_TPL
    if _TOMB_TPL is None:
        st, h = call("/v1/cache/edit/health")
        _TOMB_TPL = (h.get("tombstone_template")
                     or "[tool_result {ref} 已删除，数据不可用]\n")
    return _TOMB_TPL


def delete_priming(sid, del_tids, msgs, labels, tombstone=False):
    """内联删除 priming 请求（D6 模式；inline-only 协议删除唯一入口）。

    messages = 删除/替换后形态（marker 预计算）+ cache_labels + 全部
    delete 指令一次发出 + max_tokens=1：手术在本请求内执行（墙钟 =
    删除耗时口径，含压缩链 prefill——替代原独立端点的 repair_tail
    补算），回执 usage.deleted[]。
    """
    edits = [{"type": "delete", "cache_reference": t} for t in del_tids]
    r = chat(msgs, sid=sid, labels=labels, edits=edits,
             tombstone=tombstone, max_tokens=1)
    u = (r["resp"].get("usage", {}) if r["st"] == 200 else {})
    return {"st": r["st"], "wall": r["wall"],
            "deleted": u.get("deleted", []),
            "errors": u.get("edit_errors") or []}


def reset_cache():
    st, r = call("/v1/cache/reset", {})
    ok = st == 200 and r.get("status") == "ok"
    print(f"  [reset] {'ok' if ok else f'FAIL st={st}'} "
          f"hash_map={r.get('hash_map_size')}", flush=True)
    return ok


def log(kind, traj=None, arm=None, **kw):
    """追加一条请求记录。并发模式下多线程写——traj/arm 显式传入
    避免读全局 CUR 的竞态。"""
    row = {"traj": traj or CUR["traj"], "arm": arm or CUR["arm"],
           "kind": kind, "ts": round(time.time(), 3)}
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


def ask_with_ttft(msgs, sid, labels, gen, want_cached=False, edits=None):
    """非流式提问并做逐请求差分（窗口内只有这一个请求）：
    TTFT = Δttft_sum/Δcount；cached = Δ命中计数器（可选）。"""
    m0 = _parse_metrics()
    g = chat(msgs, sid=sid, labels=labels, max_tokens=gen, edits=edits)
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


def build_msgs(record, drop_ids=None, tombstones=None, upto=None):
    """构造 serve messages + 保留段 labels——薄封装：委托
    cache_edit_plugin.materialize（单一事实源：托管路径与测试路径共用
    一套序列化，防双实现漂移；与冻结参照 _build_msgs_legacy 的位对齐由
    test_materialize_align.py 对拍守护）。

    输入适配：record["_system"]（测试侧预烘焙 system+tools 文本）作为
    首条 system 消息；drop_ids/tombstones 映射为托管替换表
    （tombstones 有文本 → tombstone，否则 pure）。"""
    from cache_edit_plugin import materialize as _M
    tomb = tombstones or {}
    subst = {r: {"mode": "tombstone" if tomb.get(r) else "pure",
                 "tombstone_text": tomb.get(r)}
             for r in (drop_ids or set())}
    src = (record["request"]["messages"][:upto]
           if upto is not None else record["request"]["messages"])
    msgs = [{"role": "system", "content": record["_system"]}] + list(src)
    return _M.materialize(msgs, tools=None, substitutions=subst)


def _build_msgs_legacy(record, drop_ids=None, tombstones=None, upto=None):
    """冻结参照实现（server-managed-context 之前的客户端序列化）——
    仅供 test_materialize_align.py 对拍，勿再修改。

    drop_ids：被删 tool_result 集合；tombstones：{tid: 墓碑文本}（BT 臂）——
    被删段**原位替换**为回执下发的精确标记文本（含被删段尾随 \\n 的整段
    替换，与手术构造的替换链逐字对齐）。无 tombstones 的 tid 走纯移除
    （B/BN/C 臂，对齐压缩链）。upto：只取 record 消息序列的前 upto 条
    （滑窗逐轮回放用——每轮 occurrence 在该轮消息集上重算）。

    occurrence 语义（v2，按渲染文本实际出现序）：occurrence = 该段自身
    位置之前，其完整标签文本在**全文**（含嵌在其他段内的出现）中的出现
    次数 + 1。覆盖两类形态——① 内容完全相同的重复段（与旧"同内容标签
    计数"等价）；② 前缀嵌套（短段全文嵌在更早段内：旧计数法不含嵌套
    出现，全部同内容段 occurrence 整体错位一格、锚进嵌套宿主 → 删除
    404 / 错靶 → 链与重发分叉）。"""
    drop = set(drop_ids or [])
    tomb = tombstones or {}
    out = [{"role": "system", "content": record["_system"]}]
    seen_tid = set()   # 同 tool_use_id 多处出现只标第一处
    seg_marks = []     # (msg_idx, 段在消息 content 内偏移, txt, tid)
    src_msgs = (record["request"]["messages"][:upto]
                if upto is not None else record["request"]["messages"])
    for m in src_msgs:
        if m["role"] == "assistant":
            out.append({"role": "assistant", "content": _serialize_assistant(m)})
            continue
        c = m.get("content")
        if isinstance(c, str):
            out.append({"role": m["role"], "content": c + "\n"})
            continue
        segs = []          # [text, tid or None]
        dropped_here = False
        for b in c or []:
            t = b.get("type")
            if t == "tool_result":
                tid = b.get("tool_use_id")
                if tid in drop:
                    dropped_here = True
                    if tid in tomb:
                        # 墓臂替换：标记文本原位占位（不追加 \n——被删
                        # span 含原文本尾随 \n，替换链此处即 marker 直连
                        # 后续内容）
                        segs.append([tomb[tid], None])
                    continue
                segs.append([_serialize_tool_result(b) + "\n", tid])
            elif t == "text":
                segs.append([b.get("text", "") + "\n", None])
        # 首尾空白对齐渲染：chat template 会 strip 整条消息 content 的
        # 首尾空白——首段 lstrip / 末段 rstrip 后再注册 label，使
        # content 与渲染文本逐字一致。否则消息首段带前导 \n 时（如
        # 录制的 "\nOutput too large..."），注册 content 的 \n 会错借
        # 模板 user\n 的换行——span 起点提前一格，手术吃掉模板换行，
        # 压缩链与重发从此处分叉（混合模型下被 mamba 门控放大为 0 命中）
        while segs and not segs[0][0].strip():
            segs.pop(0)
        if segs:
            segs[0][0] = segs[0][0].lstrip()
        while segs and not segs[-1][0].strip():
            segs.pop()
        if segs:
            segs[-1][0] = segs[-1][0].rstrip()
        if segs:
            off = 0
            for txt, tid in segs:
                if tid and tid not in seen_tid:
                    seen_tid.add(tid)
                    seg_marks.append((len(out), off, txt, tid))
                off += len(txt)
            out.append({"role": m["role"],
                        "content": "".join(txt for txt, _ in segs)})
        elif dropped_here:
            # 消息壳保留：手术只删段文本，不删 <|im_start|>user…
            # <|im_end|> 壳。客户端修剪若跳过空消息，ask 序列会在
            # 第一个被删消息处与压缩链分叉 → B 臂命中崩到 C 水平。
            # 保留空壳（content=""）使两序列逐 token 对齐（AMORTIZE
            # 语义：位置保留、内容删除）。
            out.append({"role": m["role"], "content": ""})
    # ---- occurrence：按全文实际出现序（服务端 _find_occurrence 同为
    # pos+1 步进，含重叠出现；消息边界用标签不可能匹配的分隔符，与
    # 渲染文本中模板标记隔断消息等价）----
    SEP = "\x00"
    full = SEP.join(m.get("content") or "" for m in out)
    base, acc = [], 0
    for m in out:
        base.append(acc)
        acc += len(m.get("content") or "") + len(SEP)
    labels = []
    for mi, off, txt, tid in seg_marks:
        own = base[mi] + off
        cnt, p = 0, full.find(txt)
        while 0 <= p < own:
            cnt += 1
            p = full.find(txt, p + 1)
        lb = {"cache_reference": tid, "content": txt}
        if cnt + 1 > 1:
            lb["occurrence"] = cnt + 1
        labels.append(lb)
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


# ---------------- BS 臂（摘要墓碑·摘要独立于墓碑）----------------
# 设计：墓碑保持最小标记（默认模板，链内原位替换）；摘要**不进墓碑**，
# 作为尾部独立段落追加在 ask 最后一条 user 消息末尾（新 token 区——
# 不触碰链内 marker，前缀命中不受影响；三层语义=摘要出处/边界声明/
# 重调用出口集中在段落头部声明）。
#
# 摘要来源（应用层契约）：abstract/<同名>.jsonl 预生成——数据集
# dataset/foo.jsonl 对应 abstract/foo.jsonl，每行一个 JSON 对象：
#   {"tool_use_id": "<轨迹内的 tool_use_id>", "summary": "<该 tool_result 的要点>"}
# 对每一个需要删除的 tool_result 一行；缺失的条目走启发式兜底。
ABSTRACT_DIR_DEFAULT = os.environ.get("ABSTRACT_DIR", "abstract")

SUMMARY_NOTE_HEAD = ("\n[已删除数据摘要] 以下要点来自本会话已清理的"
                     "历史工具查询结果（原文已删除，明细不可用；如需"
                     "摘要之外的数据，请重新调用对应 tool_call 获取）：\n")


def load_abstract_summaries(ds_file, abstract_dir=None):
    """加载数据集文件的同名摘要文件（abstract/<basename>.jsonl）。

    返回 {tool_use_id: summary}；文件不存在返回 None（调用方走启发式
    兜底）。格式见上方注释；tool_use_id 与 cache_reference 同值。"""
    d = abstract_dir or ABSTRACT_DIR_DEFAULT
    base = os.path.splitext(os.path.basename(ds_file))[0]
    path = os.path.join(d, base + ".jsonl")
    if not os.path.exists(path):
        return None
    out = {}
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            tid = obj.get("tool_use_id") or obj.get("cache_reference")
            s = obj.get("summary")
            if tid and s:
                out[tid] = s
    return out


def seg_summary(record, tid, abstract=None):
    """BS 臂段摘要：abstract 文件优先（应用层预生成），启发式兜底
    （查询名+结构化计数字段——仅用于 abstract 缺条目的轨迹）。"""
    if abstract and tid in abstract:
        return abstract[tid]
    txt = seg_text(record, tid)
    name = ""
    m = re.search(r'cotName["\\\']?\s*[:：]\s*["\\\']?([^"\\\n,}]{1,24})', txt)
    if m:
        name = m.group(1).strip()
    nums = []
    for k in ("totalSize", "currentPageSize"):
        mm = (re.search(k + r"['\\\"]?\s*[:：]\s*['\\\"]?(\d+)", txt))
        if mm:
            nums.append(f"{k}={mm.group(1)}")
    if name or nums:
        parts = [name or "工具查询"]
        if nums:
            parts.append("计数：" + "，".join(nums))
        parts.append("其余明细已删除")
        return "（" + "；".join(parts) + "）"
    return "工具查询结果（内容已删除，明细不可用）"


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


def strip_think(text):
    """去掉思考内容。三种形态：
    ① 成对 <think>…</think>；② 未闭合 <think>…（截断）；
    ③ Qwen3 模板把 <think> 预置在 prompt 里——输出只有闭合标签，
       丢弃开头到首个 </think> 的部分。"""
    if not text:
        return text
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    i = t.find("<think>")
    if i >= 0:
        t = t[:i]
    j = t.find("</think>")
    if j >= 0:
        t = t[j + len("</think>"):]
    return t.strip()


def orig_answer(record):
    """轨迹里真实发生的最终 assistant 回答（原 response，去 thinking）。"""
    r = record.get("response") or {}
    c = r.get("content")
    if isinstance(c, str):
        txt = c
    else:
        txt = "\n".join(b.get("text", "") for b in c or []
                        if b.get("type") == "text")
    return strip_think(txt)[:4000]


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
def run_arm(arm, record, keep, gen, out, stream=True, conc=1,
            sid=None, traj_name=None, barrier=None):
    """单轨迹单臂：准备 → [B 删除] → 提问。

    并发模式（conc>1，由 main 以多线程调用不同轨迹）：本函数是其中
    一路；prep/删除各自完成后在 barrier 对齐，N 条不同轨迹的提问
    **同时**发起（跨会话并发）。某路 prep 失败须 abort 屏障避免死等。
    A 臂命中在并发窗口内无法逐请求归因 → 该路不计量（窗口合计由
    main 差分记入 cached_window_sum）。"""
    if sid is None:
        sid = f"lzc_{arm}"
    tn = traj_name or CUR["traj"]
    tag = f"[{tn}] " if conc > 1 else ""
    all_tids = [t for t, _ in tool_refs(record)]
    keep_tids = all_tids[-keep:] if len(all_tids) > keep else all_tids
    del_tids = [t for t in all_tids if t not in set(keep_tids)]
    # 问题：轨迹自带的原始用户问题（仅用于报告展示与定位——真实 agent
    # 语义下不重问，请求以末条 tool_result 结尾，模型直接作答）
    question = get_question(record) or GEN_FALLBACK_Q

    # 1) 准备：全量入缓存（模拟 agent 历史已在缓存；三臂一致）
    full_msgs, full_labels = build_msgs(record)
    prep = chat(full_msgs, sid=sid, labels=full_labels, max_tokens=1)
    log("prep", traj=tn, arm=arm, st=prep["st"], wall=prep["wall"])
    if prep["st"] != 200:
        print(f"    {tag}!! prep st={prep['st']} "
              f"{json.dumps(prep['resp'], ensure_ascii=False)[:300]}",
              flush=True)
        out["error"] = f"prep failed st={prep['st']}"
        if barrier is not None:
            barrier.abort()   # 其余各路不再对齐死等
        return

    # 2) B/BN/BT/BS 臂：插件删除旧段（内联 priming 请求，全部删除一次
    #    发出；墙钟=删除耗时，含压缩链 prefill——替代原独立端点路径）。
    #    BN/BT/BS 与 B 删除方式相同——BN 仅 ask 追加尾部提示（新 token 区），
    #    BT 删除带 tombstone（原位替换为最小标记，marker 按 health 模板
    #    预计算，替换 priming 即命中替换链；ask 侧回填以回执文本为准），
    #    BS = BT 的最小墓碑标记 + 摘要独立成段追加在 ask 尾部（摘要来自
    #    abstract/<同名>.jsonl 预生成文件，不进墓碑/不进删除请求）。
    del_wall, surgery_ms, deleted_tokens = 0.0, 0.0, 0
    tomb_texts = {}
    bs_summ = None
    if arm in ("B", "BN", "BT", "BS"):
        if arm == "BS":
            bs_summ = {t: seg_summary(record, t, record.get("_summaries"))
                       for t in del_tids}
        pre_marks = ({t: tomb_template().replace("{ref}", t)
                      for t in del_tids} if arm in ("BT", "BS") else None)
        prime_msgs, prime_labels = build_msgs(record,
                                              drop_ids=set(del_tids),
                                              tombstones=pre_marks)
        d = delete_priming(sid, del_tids, prime_msgs, prime_labels,
                           tombstone=(arm in ("BT", "BS")))
        del_wall = d["wall"]
        rec_del = d["deleted"]
        sms = [x.get("surgery_ms", 0) for x in rec_del]
        # 合并手术（CACHE_EDIT_MERGE_SPANS=1）回执每段带**整次**手术时长
        # （全部相同）→ 取单值；逐段手术各段独立 → 求和（与 B2 口径同理）
        surgery_ms = (max(sms) if sms and len(set(sms)) == 1
                      else sum(sms))
        deleted_tokens = sum(x.get("tokens", 0) for x in rec_del)
        for x in rec_del:
            if arm in ("BT", "BS") and x.get("tombstone_text"):
                tomb_texts[x["cache_reference"]] = x["tombstone_text"]
        log("delete", traj=tn, arm=arm, refs=del_tids, st=d["st"],
            wall=d["wall"],
            deleted=[{"ref": x["cache_reference"],
                      "tokens": x["tokens"],
                      "surgery_ms": x.get("surgery_ms"),
                      **({"tombstone_text": x["tombstone_text"]}
                         if x.get("tombstone_text") else {})}
                     for x in rec_del],
            errors=d["errors"])
        if d["st"] != 200:
            print(f"    {tag}!! delete(priming) st={d['st']} "
                  f"{json.dumps(d['errors'], ensure_ascii=False)[:120]}",
                  flush=True)
        # 摘要入报告（BS 臂：abstract 文件提供的要点——应用层契约内容；
        # 缺条目时为启发式兜底文本，报告可据此核查覆盖）
        if arm == "BS":
            out["summaries"] = bs_summ

    # 3) 提问（真实 agent 语义：不重问，请求以末条 tool_result 结尾，
    #    模型直接生成对原始问题的最终回答；A 臂 ask 与 prep 同一 prompt）
    drop = set() if arm == "A" else set(del_tids)
    tomb = tomb_texts if arm in ("BT", "BS") else None
    ask_msgs, ask_labels = build_msgs(record, drop_ids=drop, tombstones=tomb)
    # BN 臂：尾部提示——追加在最后一条 user 消息末尾（生成点最近处，
    # 指令显著性最高；分歧点在 prompt 尾部，仅提示 token 重算）
    if arm == "BN" and ask_msgs:
        if ask_msgs[-1].get("role") == "user":
            ask_msgs[-1]["content"] = \
                (ask_msgs[-1].get("content") or "") + NOTE_TEXT
        else:
            ask_msgs.append({"role": "user", "content": NOTE_TEXT})
    # BS 臂：摘要独立于墓碑——墓碑为最小标记（原位替换），摘要作为
    # 尾部独立段落追加在最后一条 user 消息末尾（新 token 区，不触碰
    # 链内 marker；三层语义=出处/边界/出口集中在段落头部声明）
    if arm == "BS" and ask_msgs and bs_summ:
        note = SUMMARY_NOTE_HEAD + "\n".join(
            f"- {s}" for s in bs_summ.values())
        if ask_msgs[-1].get("role") == "user":
            ask_msgs[-1]["content"] = \
                (ask_msgs[-1].get("content") or "") + note
        else:
            ask_msgs.append({"role": "user", "content": note})
    ask_labels = None if arm == "A" else ask_labels
    ask_sid = None if arm == "A" else sid
    # B2 臂：内联删除——一个请求先删后答（合并手术计入 TTFT）
    ask_edits = ([{"type": "delete", "cache_reference": t}
                  for t in del_tids] if arm == "B2" else None)

    if stream:
        # 并发模式：各路 prep/删除完成后在此对齐，同时发起提问
        if barrier is not None:
            try:
                barrier.wait(timeout=1800)
            except threading.BrokenBarrierError:
                pass          # 某路失败已 abort，其余直接继续
            except Exception:
                pass
        # A 臂·单发：metrics 计数器差分（须在请求前快照）
        m0 = (_parse_metrics() if arm == "A" and conc == 1 else None)
        # 提问不设 max_tokens：回答自然结束（EOS）。串行模式前台流式
        # 回显回答内容——判断回答是否退化（原地重复/编造循环）只需盯
        # 前台；并发模式多路交织成乱码，不回显
        echo = (conc == 1)
        if echo:
            print(f"    {tag}回答（流式回显）:", flush=True)
            print("      ", end="", flush=True)
        r = chat_stream(ask_msgs, sid=ask_sid, labels=ask_labels,
                        max_tokens=None, edits=ask_edits, echo=echo)
        if echo:
            print(flush=True)
        if r["st"] != 200:
            print(f"    {tag}!! ask st={r['st']} "
                  f"{json.dumps(r.get('err', {}), ensure_ascii=False)[:200]}",
                  flush=True)
        u = r["usage"]
        cached, prompt, cached_src = None, 0, "usage"
        if r["st"] == 200:
            prompt = int(u.get("prompt_tokens") or 0)
            if arm == "A":
                if conc == 1:
                    a_m = _parse_metrics()
                    if m0.get("hits") and a_m.get("hits"):
                        d = a_m["hits"]["sum"] - m0["hits"]["sum"]
                        cached, cached_src = int(round(d)), "metrics"
                    else:
                        cached, cached_src = None, "unmeasured"
                else:
                    # 并发窗口多请求交叉，Δhits 无法逐请求归因
                    cached, cached_src = None, "unmeasured-conc"
            else:
                cached, cached_src = usage_cached({"usage": u})[0], "usage"
        # 回答去 thinking，只保留正文
        answer = strip_think(r["text"])[:4000] if r["st"] == 200 else ""
        # B2 内联回执（usage.deleted）：KVCache操作/删除量。
        # 注意：合并手术回执按段拆分时每段都带**整次手术**的
        # surgery_ms → 取 max 即真实值（求和会 ×N 重复计数）
        if arm == "B2":
            dels = (u.get("deleted") or [])
            sur = round(max((x.get("surgery_ms", 0) for x in dels),
                            default=0.0), 1)
            toks = sum(x.get("tokens", 0) for x in dels)
        else:
            dels, sur, toks = [], 0.0, 0
        out["ask"] = {
            "st": r["st"], "n": 1, "conc": conc, "stream": True,
            "wall": r["wall"], "ttft": r["ttft"],
            "prompt": prompt, "cached": cached, "cached_src": cached_src,
            "recomputed": (None if cached is None
                           else max(0, prompt - cached)),
            # 增量速度（ms，逐帧实测）：token=相邻帧间隔；字符=解码窗口/字符
            "inc_ms_tok": r["inc_ms_tok"],
            "inc_ms_tok_p90": r["inc_ms_tok_p90"],
            "inc_ms_tok_max": r["inc_ms_tok_max"],
            "inc_ms_char": r["inc_ms_char"],
            # 计数（仅存 JSON，报告不展示）
            "gen_tokens": int(u.get("completion_tokens") or 0),
            "gen_chars": r["chars"], "n_chunks": r["n_chunks"],
            "answer": answer}
        log("ask", traj=tn, arm=arm,
            **{k: v for k, v in out["ask"].items() if k != "answer"},
            answer=answer[:2000])
        c_disp = "—" if cached is None else cached
        print(f"    {tag}ask: st={r['st']} TTFT={r['ttft']} "
              f"E2E={r['wall']}s "
              f"cached={c_disp}/{prompt}"
              + ("（并发窗口不可逐请求归因）"
                 if cached_src == "unmeasured-conc" else "")
              + f" 增量token={r['inc_ms_tok']}ms/token"
              f"(p90 {r['inc_ms_tok_p90']})"
              f" 增量字符={r['inc_ms_char']}ms/字符"
              + (f" 删除={del_wall:.2f}s/KVCache操作{surgery_ms:.0f}ms"
                  if arm in ("B", "BN", "BT", "BS") else "")
              + (f" 删除(内联·计入TTFT)=KVCache操作{sur}ms/{toks}tok"
                 f"/{len(dels)}段"
                 if arm == "B2" else ""), flush=True)
        out["question"] = question
        out["verdict"] = "open-qa"
        out["prep_wall"] = prep["wall"]
        if arm == "B2":
            # 内联回执：删除发生在本请求内（TTFT 已含手术），
            # wall 不再单列；KVCache操作/删除量从 usage.deleted 取
            out["delete"] = {"n": len(dels), "wall": None,
                             "surgery_ms": sur, "tokens": toks,
                             "mode": "inline"}
            log("delete_inline", traj=tn, arm=arm, deleted=dels,
                surgery_ms=sur, tokens=toks)
        else:
            out["delete"] = {"n": len(del_tids), "wall": round(del_wall, 3),
                             "surgery_ms": round(surgery_ms, 1),
                             "tokens": deleted_tokens,
                             "mode": ("inline-priming" if arm in ("B", "BN", "BT", "BS") else "none")}
        return

    g, ttft, cached_m = ask_with_ttft(
        ask_msgs,
        sid=ask_sid,
        labels=ask_labels, gen=None, want_cached=(arm == "A"),
        edits=ask_edits)
    if g["st"] != 200:
        print(f"    {tag}!! ask st={g['st']} "
              f"{json.dumps(g['resp'], ensure_ascii=False)[:300]}",
              flush=True)
    answer, cached, prompt, cached_src = "", 0, 0, "usage"
    if g["st"] == 200:
        try:
            answer = g["resp"]["choices"][0]["message"]["content"] or ""
        except Exception:
            pass
        answer = strip_think(answer)[:4000]
        cached, prompt = usage_cached(g["resp"])
        if arm == "A":
            # 原生 usage 不报 cached_tokens → 用 /metrics 计数器差分
            if cached_m is not None:
                cached, cached_src = cached_m, "metrics"
            else:
                cached, cached_src = None, "unmeasured"
    # 真实 agent 语义：回答原始问题，无标准答案，判定交由人工对照
    verdict = "open-qa"
    out["ask"] = {"st": g["st"], "wall": g["wall"], "ttft": ttft,
                  "prompt": prompt, "cached": cached,
                  "cached_src": cached_src,
                  "recomputed": (None if cached is None
                                 else max(0, prompt - cached)),
                  "answer": answer[:4000]}
    out["question"] = question
    out["verdict"] = verdict
    out["prep_wall"] = prep["wall"]
    if arm == "B2":
        ru = (g["resp"].get("usage") or {})
        dels = (ru.get("deleted") or [])
        # 合并手术回执每段都带整次 surgery_ms → max 即真实值
        sur = round(max((x.get("surgery_ms", 0) for x in dels),
                        default=0.0), 1)
        toks = sum(x.get("tokens", 0) for x in dels)
        out["delete"] = {"n": len(dels), "wall": None,
                         "surgery_ms": sur, "tokens": toks,
                         "mode": "inline"}
        log("delete_inline", traj=tn, arm=arm, deleted=dels,
            surgery_ms=sur, tokens=toks)
    else:
        out["delete"] = {"n": len(del_tids), "wall": round(del_wall, 3),
                         "surgery_ms": round(surgery_ms, 1),
                         "tokens": deleted_tokens,
                         "mode": ("inline-priming" if arm in ("B", "BN", "BT", "BS") else "none")}
    log("ask", traj=tn, arm=arm, st=g["st"], wall=g["wall"], ttft=ttft,
        prompt=prompt, cached=cached, cached_src=cached_src,
        answer=answer[:2000], verdict=verdict)
    c_disp = "—" if cached is None else cached
    print(f"    {tag}ask: st={g['st']} TTFT={ttft} E2E={g['wall']}s "
          f"cached={c_disp}/{prompt} verdict={verdict}"
          + (f" 删除={del_wall:.2f}s/KVCache操作{surgery_ms:.0f}ms"
             if arm in ("B", "BN", "BT") else "")
          + (f" 删除(内联·计入TTFT)=KVCache操作"
             f"{out['delete']['surgery_ms']}ms/"
             f"{out['delete']['tokens']}tok" if arm == "B2" else ""),
          flush=True)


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
            for k in ("gen_tokens", "gen_chars", "n_chunks", "inc_ms_tok",
                      "inc_ms_tok_p90", "inc_ms_tok_max", "inc_ms_char"):
                if q.get(k) is not None:
                    acc[k] = (acc.get(k) or 0) + q[k]
            # B2 内联模式 delete.wall=None（成本在 TTFT 内，不聚合）
            if d["delete"].get("wall") is not None:
                acc["del_wall"] = (acc.get("del_wall", 0)
                                   + d["delete"]["wall"])
            acc["surgery"] = acc.get("surgery", 0) + d["delete"]["surgery_ms"]
            acc["del_tokens"] = (acc.get("del_tokens", 0)
                                 + d["delete"]["tokens"])
            if d.get("verdict") == "correct":
                correct += 1
        if not n:
            continue
        has_cached = acc.get("cached") is not None

        def _m(k, r=3):
            return round(acc[k] / n, r) if acc.get(k) is not None else None

        def _mx(k):
            vs = [(t["arms"][a]["ask"].get(k))
                  for t in trajs
                  if t["arms"].get(a) and t["arms"][a].get("ask")
                  and t["arms"][a]["ask"].get(k) is not None]
            return round(max(vs), 4) if vs else None

        out[a] = {"n": n, "e2e_mean_s": _m("e2e"),
                  "ttft_mean_s": _m("ttft", 4),
                  "ttft_max_s": _mx("ttft"),
                  "wall_max_s": _mx("wall"),
                  "prompt_mean": _m("prompt", 1),
                  "recomputed_mean": (round(acc["recomputed"] / n)
                                      if has_cached else None),
                  "hit_rate": (round(acc["cached"] / acc["prompt"], 4)
                               if has_cached and acc.get("prompt")
                               else None),
                  "gen_tokens_mean": _m("gen_tokens"),
                  "gen_chars_mean": _m("gen_chars"),
                  "n_chunks_mean": _m("n_chunks"),
                  "inc_ms_tok_mean": _m("inc_ms_tok", 2),
                  "inc_ms_tok_p90_mean": _m("inc_ms_tok_p90", 2),
                  "inc_ms_tok_max_mean": _m("inc_ms_tok_max", 2),
                  "inc_ms_char_mean": _m("inc_ms_char", 3),
                  "del_wall_mean_s": _m("del_wall"),
                  "surgery_mean_ms": _m("surgery", 1),
                  "del_tokens_mean": round(acc.get("del_tokens", 0) / n),
                  "correct_rate": round(correct / n, 3)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset",
                    help="轨迹 jsonl/json 文件或目录")
    ap.add_argument("--out-dir", default="results_lazy_bench")
    ap.add_argument("--arms", default="A,B,B2,C",
                    help="臂集合（默认 A,B,B2,C；B2=内联删除：一个请求"
                         "先删后答，手术计入 TTFT；BN=B+尾部提示：ask 末条"
                         "消息追加防幻觉提示（零手术改动）；BT=B+原位墓碑："
                         "删除段替换为服务端标记文本（替换语义手术）；"
                         "BS=BT+摘要：摘要独立于墓碑，来自 abstract/<同名>"
                         ".jsonl 预生成文件，作为尾部段落追加在 ask（见 "
                         "--abstract-dir））")
    ap.add_argument("--keep-recent", type=int, default=5)
    ap.add_argument("--gen-tokens", type=int, default=2048)
    ap.add_argument("--abstract-dir",
                    default=os.environ.get("ABSTRACT_DIR", "abstract"),
                    help="BS 臂摘要目录（默认 abstract/，ABSTRACT_DIR env 同"
                         "效）：与数据集文件同名的 jsonl——dataset/foo.jsonl 对应"
                         " abstract/foo.jsonl，每行 {\"tool_use_id\": ..., "
                         "\"summary\": ...}，对每个需要删除的 tool_result 一行；"
                         "缺条目走启发式兜底")
    ap.add_argument("--concurrency", type=int, default=1,
                    help="并发提问的路数：N 条**不同轨迹**（各自独立会话）"
                         "并行执行同臂流程，prep/删除完成后屏障对齐、"
                         "同时发起提问。需数据集轨迹数 ≥ N（不足则取全部）")
    ap.add_argument("--append", action="store_true",
                    help="追加模式：加载 out-dir 已有 report.json/requests.jsonl，"
                         "合并本次臂结果（配合按臂分次运行、臂间重启 serve："
                         "先测完 A → 重启 → B → 重启 → C）")
    ap.add_argument("--no-stream", action="store_true",
                    help="退回非流式（TTFT 用 /metrics 差分；并发不可用）")
    ap.add_argument("--port", type=int,
                    default=int(os.environ.get("BENCH_PORT", "8000")),
                    help="serve 端口（默认 8000，可 BENCH_PORT 覆盖）")
    args = ap.parse_args()
    stream = not args.no_stream
    conc = args.concurrency if stream else 1
    if args.concurrency > 1 and not stream:
        print("  [warn] 并发需要流式（非流式 TTFT 差分会被并发污染），"
              "已回退 concurrency=1", flush=True)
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
        "gen_tokens": "不设上限（回答自然结束）",
        "ttft_metrics_ok": ttft_ok,
        "cache_metrics_ok": cache_metrics_ok,
        "stream": stream, "concurrency": conc,
        **({"bn_note_text": NOTE_TEXT} if "BN" in arms else {}),
        **({"bt_note": ("BT 臂：删除带 tombstone:true，ask 按回执"
                       "tombstone_text 原位替换被删 tool_result；判读口径"
                       "——被删段数据的题从 hallucinate 转 honest/lookup"
                       " 即成功（标记不恢复数据）")}
           if "BT" in arms else {}),
         **({"bs_note": ("BS 臂（摘要墓碑·摘要独立于墓碑）：删除带 "
                        "tombstone:true（最小标记原位替换）；摘要不进墓碑/"
                        "不进删除请求——来自 abstract/<同名>.jsonl 预生成文件"
                        "（每行 {tool_use_id, summary}，应用层契约），作为尾部"
                        "独立段落追加在 ask 最后一条 user 消息（新 token 区，"
                        "不触碰链内 marker）；段落头部声明三层语义——摘要="
                        "合法出处/边界=明细不可用/出口=需要时重调用；判读"
                        "口径——摘要内的数值应被正确引用（出处合法），摘要"
                        "外的字段应触发重查建议而非编造")}
           if "BS" in arms else {}),
         **({"abstract_dir": args.abstract_dir}
            if "BS" in arms else {}),
        "conc_note": ("并发语义：N 条不同轨迹（跨会话）并行同臂流程，"
                      "屏障对齐后同时发起提问；A 臂命中在并发下不可"
                      "归因（逐请求与窗口合计口径均被交织污染），不计量"
                      if conc > 1 else "逐轨迹串行"),
        "incr_note": ("增量速度口径（ms，逐帧实测）：增量token性能="
                      "相邻 SSE 增量帧间隔均值（每帧≈1 token，即实测"
                      " ms/token TPOT），另报 p90/max；增量字符性能="
                      "(E2E−TTFT)/生成字符（ms/字符）。计数：生成 token="
                      "usage.completion_tokens（权威）、帧数≈token 数、"
                      "字符=增量帧内容累计长度（UTF-8，非 token）"),
        "tpot_note": ("流式已启用：TTFT=首个增量帧时刻（逐请求精确）"
                      if stream else
                      "非流式：TTFT 用 /metrics 逐请求差分；增量速度"
                      " 需流式，不采集")},
        "trajectories": []}

    if conc > 1:
        # 并发模式：取前 N 条轨迹，按臂组织——每臂 reset 后 N 路
        # （不同轨迹、不同会话）并行全流程，提问经屏障同时发起
        if len(files) < conc:
            print(f"  [warn] 轨迹数({len(files)}) < 并发数，已降至 "
                  f"{len(files)}", flush=True)
            conc = len(files)
        sel = files[:conc]
        report["meta"]["concurrency"] = conc
        trajs_data = []
        for f in sel:
            rec = load_records(f)[-1]
            rec["_system"] = system_text(rec)
            rec["_summaries"] = load_abstract_summaries(f, args.abstract_dir)
            tids = [t for t, _ in tool_refs(rec)]
            trajs_data.append({
                "file": os.path.basename(f), "record": rec,
                "n_segs": len(tids),
                "n_del": max(0, len(tids) - args.keep_recent),
                "orig_answer": orig_answer(rec),
                "arms": {}})
        print(f"\n########## 并发模式：{conc} 条不同轨迹 × "
              f"臂 {','.join(arms)}（保留最近 {args.keep_recent}）##########",
              flush=True)
        for arm in arms:
            print(f"\n  ======== 臂 {arm}（{conc} 路不同轨迹并发）========",
                  flush=True)
            reset_cache()
            bar = threading.Barrier(conc)

            def _run(i_td, _arm=arm, _bar=bar):
                i, td = i_td
                out = {}
                run_arm(_arm, td["record"], args.keep_recent,
                        args.gen_tokens, out, stream=stream, conc=conc,
                        sid=f"lzc_{_arm}_{i}", traj_name=td["file"],
                        barrier=_bar)
                td["arms"][_arm] = out

            with concurrent.futures.ThreadPoolExecutor(
                    max_workers=conc) as ex:
                list(ex.map(_run, list(enumerate(trajs_data))))
            # A 臂并发窗口命中不做合计：窗口若从 reset 起算会混入
            # 各路 prep 之间的公共前缀命中（>100% 的污染口径），
            # ask 阶段又无法与 prep 切分 → A 臂并发下不计量
        report["trajectories"] = [
            {k: v for k, v in td.items() if k != "record"}
            for td in trajs_data]
    else:
        for f in files:
            CUR["traj"] = os.path.basename(f)
            records = load_records(f)
            record = records[-1]
            record["_system"] = system_text(record)
            record["_summaries"] = load_abstract_summaries(f,
                                                           args.abstract_dir)
            all_tids = [t for t, _ in tool_refs(record)]
            print(f"\n########## 轨迹 {CUR['traj']} "
                  f"(段数={len(all_tids)} · 保留最近 {args.keep_recent} · "
                  f"删除 {max(0, len(all_tids) - args.keep_recent)}) ##########",
                  flush=True)
            traj = {"file": CUR["traj"], "n_segs": len(all_tids),
                    "n_del": max(0, len(all_tids) - args.keep_recent),
                    "orig_answer": orig_answer(record),
                    "arms": {}}
            for arm in arms:
                CUR["arm"] = arm
                print(f"  ======== 臂 {arm} ========", flush=True)
                reset_cache()
                arm_out = {}
                run_arm(arm, record, args.keep_recent, args.gen_tokens,
                        arm_out, stream=stream, conc=1)
                traj["arms"][arm] = arm_out
            report["trajectories"].append(traj)

    # ---- 追加模式：与已有报告合并（按臂分次运行 + 臂间重启 serve）----
    old_traj, prior_rows = [], []
    req_path = os.path.join(args.out_dir, "requests.jsonl")
    rep_path = os.path.join(args.out_dir, "report.json")
    if args.append:
        if os.path.exists(rep_path):
            try:
                with open(rep_path, encoding="utf-8") as f:
                    old = json.load(f)
                old_traj = old.get("trajectories", [])
                om = old.get("meta") or {}
                report["meta"]["arm_runs"] = om.get("arm_runs", {})
                for k in ("datasets",):
                    merged = list(om.get(k) or [])
                    for x in report["meta"].get(k) or []:
                        if x not in merged:
                            merged.append(x)
                    report["meta"][k] = merged
            except Exception as e:
                print(f"  [warn] 旧报告读取失败（覆盖重写）: {e!r}",
                      flush=True)
        if os.path.exists(req_path):
            try:
                with open(req_path, encoding="utf-8") as f:
                    prior_rows = [ln for ln in f.read().splitlines()
                                  if ln.strip()]
            except Exception:
                prior_rows = []
        if old_traj:
            new_by_file = {t["file"]: t for t in report["trajectories"]}
            for t in old_traj:
                nt = new_by_file.get(t["file"])
                if nt is None:
                    report["trajectories"].append(t)
                else:
                    merged_arms = dict(t.get("arms") or {})
                    merged_arms.update(nt.get("arms") or {})
                    nt["arms"] = merged_arms
                    if not nt.get("orig_answer"):
                        nt["orig_answer"] = t.get("orig_answer")
    # 本次运行的探针/模式信息按臂记录（多次运行各臂时保留历史）
    report["meta"].setdefault("arm_runs", {})
    report["meta"]["arm_runs"][",".join(arms)] = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ttft_metrics_ok": ttft_ok, "cache_metrics_ok": cache_metrics_ok,
        "stream": stream, "concurrency": conc}
    # 聚合臂 = 已出现过的全部臂的并集（append 分臂运行时各臂都要进总览）
    agg_arms = sorted({a for t in report["trajectories"]
                       for a in (t.get("arms") or {})})
    report["overall"] = aggregate(report["trajectories"], agg_arms)

    with open(rep_path, "w", encoding="utf-8") as fo:
        json.dump(report, fo, ensure_ascii=False, indent=1)
    with open(req_path, "w", encoding="utf-8") as fo:
        for ln in prior_rows:
            fo.write(ln + "\n")
        for r in ROWS:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n完成：{rep_path} + {req_path} "
          f"(本次 {len(ROWS)} 条记录, {len(report['trajectories'])} 条轨迹"
          + (f", 合并旧记录 {len(prior_rows)} 条" if prior_rows else "")
          + ")", flush=True)


if __name__ == "__main__":
    main()
