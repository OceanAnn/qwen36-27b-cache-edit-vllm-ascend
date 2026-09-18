#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""vLLM 服务全套测试：API 契约 / 功能场景 / W 旋钮 / 多段删除 / 并发。

先启动 vllm_service.py（端口 8000），再运行本脚本。
"""
import json
import sys
import threading
import time
import urllib.request
import urllib.error

BASE = "http://localhost:8000"
PASS, FAIL = [], []


def call(path, payload=None, method=None, timeout=600):
    url = BASE + path
    if payload is None:
        req = urllib.request.Request(url)
    else:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method=method or "POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        try:
            return e.code, json.loads(body)
        except Exception:
            return e.code, {"detail": body[:200]}


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  {'✓' if cond else '✗'} {name} {detail}", flush=True)


def filler(n, tag):
    line = f"{tag} | structured scan row with index and payload words | "
    return line * n


print("=" * 66)
print("T1. API 契约回归（与 HF 版完全对齐）")
print("=" * 66)
call("/v1/session/reset", {"system": "You are a data assistant. "
                            "Answer briefly with numbers from the data."})

# 1a. 32B 规范形态（content=text 块数组）
st, r = call("/v1/chat", {
    "content": [
        {"type": "cache_reference", "cache_reference": "probe_a",
         "content": [{"type": "text",
                      "text": "Tool result A: 42 records, all valid."}]},
        {"type": "text", "content": "Noted."}],
    "max_tokens": 32})
check("1a 32B-spec array content", st == 200 and "probe_a" in r.get("declared", []),
      f"declared={r.get('declared')}")

# 1b. tool_result 类型 + 纯字符串
st, r = call("/v1/chat", {
    "content": [
        {"type": "tool_result", "cache_reference": "probe_c",
         "content": "Tool result C: 9 rows, all valid."},
        {"type": "text", "content": "Noted."}],
    "max_tokens": 32})
check("1b tool_result type", st == 200 and "probe_c" in r.get("declared", []))

# 1c. 未知 type → 400
st, r = call("/v1/chat", {"content": [{"type": "image", "source": {}},
                                      {"type": "text", "content": "x"}],
                          "max_tokens": 4})
check("1c unknown type -> 400", st == 400)

# 2a. 批内非法 edit → 404 且零执行（原子性）
_, s0 = call("/v1/session")
tok0 = s0["num_tokens"]
st, r = call("/v1/chat", {
    "content": [
        {"type": "edit", "edits": [
            {"type": "delete", "cache_reference": "probe_a"},
            {"type": "delete", "cache_reference": "no_such"}]},
        {"type": "text", "content": "hi"}],
    "max_tokens": 8})
_, s1 = call("/v1/session")
check("2a atomicity (404, no-op)", st == 404 and s1["num_tokens"] == tok0,
      f"tokens {tok0}->{s1['num_tokens']}")

# 2b. 批内重复 → 409
st, r = call("/v1/chat", {
    "content": [
        {"type": "edit", "edits": [
            {"type": "delete", "cache_reference": "probe_a"},
            {"type": "delete", "cache_reference": "probe_a"}]},
        {"type": "text", "content": "hi"}],
    "max_tokens": 8})
check("2b in-batch dup -> 409", st == 409)

# 2c. 内联删除 + 回执字段
st, r = call("/v1/chat", {
    "content": [
        {"type": "edit", "edits": [
            {"type": "delete", "cache_reference": "probe_a"}]},
        {"type": "text", "content": "Continue."}],
    "max_tokens": 32})
check("2c inline delete receipt",
      st == 200 and r.get("cache_deleted_input_tokens", 0) > 0
      and isinstance(r.get("deleted"), list),
      f"deleted={r.get('cache_deleted_input_tokens')} tok")

print()
print("=" * 66)
print("T2. 功能场景：打标 → 多轮 → 删除 → 命中/行为（数据承载答案）")
print("=" * 66)
SYSTEM = ("你是数据分析助手。回答必须基于工具数据，引用具体数字，简短作答。")
call("/v1/session/reset", {"system": SYSTEM})

# 注入顺序：costs(首段) → sales(中段) → trends(尾锚)。
# 删除中段 sales 才有可注入后缀（A≥1 块 & 压缩流 ≥3 块）。
costs = ("[tool query_cost_db] 2026-Q3 cost detail rows follow.\n"
         + filler(250, "cost")
         + "aggregate | 2026-Q3 区域毛利率: 西南 38.5% (rank 1), "
           "华北 28.7%, 华南 25.1%; 平均 25.1%\n")
sales = ("[tool query_sales_db] 2026-Q3 region sales detail rows follow.\n"
         + filler(300, "sales")
         + "aggregate | 2026-Q3 区域总销售额: 华东 7,460.1 万 (rank 1), "
           "华南 5,830.2 万, 华北 4,905.7 万; 全国 28,662.0 万\n")
trends = ("[tool query_trend_db] 2026-Q3 trend summary rows follow.\n"
          + filler(130, "trend")
          + "summary | 2026-Q3 全国趋势: 环比 +6.2%, top 增长区域 西南 (+11.8%)\n")

st, r_costs = call("/v1/chat", {
    "content": [
        {"type": "cache_reference", "cache_reference": "toolu_costs",
         "content": costs},
        {"type": "text", "content": "成本数据已入库，稍后提问。简短确认。"}],
    "max_tokens": 64})
check("T2 inject costs", st == 200 and r_costs["declared"] == ["toolu_costs"],
      f"prompt={r_costs['prompt_tokens']} cached={r_costs['cached_tokens']}")

st, r_sales = call("/v1/chat", {
    "content": [
        {"type": "cache_reference", "cache_reference": "toolu_sales",
         "content": sales},
        {"type": "text", "content": "销售明细也存一下。简短确认。"}],
    "max_tokens": 64})
check("T2 inject sales (multi-turn prefix hit)",
      st == 200 and r_sales["cached_tokens"] > 1200
      and r_sales["declared"] == ["toolu_sales"],
      f"cached={r_sales['cached_tokens']}/{r_sales['prompt_tokens']}")

st, r_tr = call("/v1/chat", {
    "content": [
        {"type": "cache_reference", "cache_reference": "toolu_trends",
         "content": trends},
        {"type": "text", "content": "趋势摘要入库。简短确认。"}],
    "max_tokens": 64})
check("T2 inject trends (tail anchor)",
      st == 200 and r_tr["cached_tokens"] > 3000,
      f"cached={r_tr['cached_tokens']}/{r_tr['prompt_tokens']}")

Q1 = "仅根据销售数据，2026-Q3 总销售额最高的区域是哪个？大约多少金额？"
Q2 = "根据成本数据，2026-Q3 哪个区域的毛利率最高？"
st, r_q1 = call("/v1/chat", {"content": Q1, "max_tokens": 384})
check("T2 Q1 before delete", st == 200 and "华东" in r_q1["reply"]
      and ("7,460" in r_q1["reply"] or "7460" in r_q1["reply"]),
      f"reply={r_q1['reply'][:60]!r}")

# 核心：内联删除中段 sales + 重问（一次请求）
st, r_del = call("/v1/chat", {
    "content": [
        {"type": "edit", "edits": [
            {"type": "delete", "cache_reference": "toolu_sales"}]},
        {"type": "text", "content": Q1}],
    "max_tokens": 384})
hit = r_del.get("cached_tokens", 0)
check("T2 delete+re-ask: receipt & hit",
      st == 200 and r_del["cache_deleted_input_tokens"] > 3000 and hit > 3000,
      f"deleted={r_del['cache_deleted_input_tokens']} "
      f"cached={hit}/{r_del['prompt_tokens']} "
      f"surgery_ms={r_del['deleted'][0]['surgery_ms']}")
check("T2 recompute small (zero-recompute evidence)",
      r_del["recomputed_tokens"] < r_del["prompt_tokens"] * 0.5,
      f"recomputed={r_del['recomputed_tokens']}")

st, r_q2 = call("/v1/chat", {"content": Q2, "max_tokens": 384})
check("T2 Q2 after delete (unaffected segment)",
      st == 200 and "西南" in r_q2["reply"] and "38.5" in r_q2["reply"],
      f"reply={r_q2['reply'][:60]!r}")

# verify A/B（同流双算：A=手术链命中路径，B=全新无缓存路径）
st, r_ver = call("/v1/verify", {"text": Q2, "max_tokens": 96})
check("T2 verify A/B", st == 200 and r_ver["A"]["cached_tokens"] > 3000
      and r_ver["B"]["cached_tokens"] == 0,
      f"A cached={r_ver['A']['cached_tokens']} vs B cached="
      f"{r_ver['B']['cached_tokens']}, match={r_ver['token_match']}"
      f"/{r_ver['gen_len']}, tA={r_ver['A']['total_s']} tB={r_ver['B']['total_s']}")

print()
print("=" * 66)
print("T3. inspect / 多段删除 / W 窗口旋钮")
print("=" * 66)
st, r_ins = call("/v1/cache/inspect")
check("T3 inspect", st == 200 and r_ins["full_blocks"] >= 3
      and len(r_ins["session_chain_block_ids"]) == r_ins["full_blocks"],
      f"blocks={r_ins['session_chain_block_ids']} free={r_ins['free_blocks']}")

# 再注入两段，测多段原子删除（一次删两个）
st, r_d1 = call("/v1/chat", {
    "content": [
        {"type": "cache_reference", "cache_reference": "toolu_d1",
         "content": filler(130, "d1") + "payload marker D1."},
        {"type": "text", "content": "记录 D1。"}], "max_tokens": 32})
st, r_d2 = call("/v1/chat", {
    "content": [
        {"type": "cache_reference", "cache_reference": "toolu_d2",
         "content": filler(130, "d2") + "payload marker D2."},
        {"type": "text", "content": "记录 D2。"}], "max_tokens": 32})
st, r_multi = call("/v1/cache_edits", {
    "edits": [{"type": "delete", "cache_reference": "toolu_d1"},
              {"type": "delete", "cache_reference": "toolu_d2"}]})
check("T3 multi-delete atomic",
      st == 200 and len(r_multi["deleted"]) == 2
      and sum(d["tokens"] for d in r_multi["deleted"]) > 2800,
      f"deleted={[ (d['cache_reference'], d['tokens'], d['surgery_ms']) for d in r_multi['deleted']]}")
st, r_after = call("/v1/chat", {"content": Q2, "max_tokens": 384})
check("T3 post-multi-delete still hits",
      r_after["cached_tokens"] > 2500 and "西南" in r_after["reply"],
      f"cached={r_after['cached_tokens']}")

# W 窗口旋钮：先注入 w 段做大尾锚（压缩流 ≥3 块），再删首段 costs
# （A≈2.9K → start_j=1，skip 1 后仍剩 ≥1 块可注入）
st, r_winj = call("/v1/chat", {
    "content": [
        {"type": "cache_reference", "cache_reference": "toolu_w",
         "content": filler(250, "w") + "window test payload."},
        {"type": "text", "content": "W 段入库。"}], "max_tokens": 32})
st, r_wdel = call("/v1/cache_edits", {
    "edits": [{"type": "delete", "cache_reference": "toolu_costs"}],
    "window_blocks": 1})
skipped = r_wdel["deleted"][0]["blocks_skipped"] if r_wdel.get("deleted") else 0
injected = r_wdel["deleted"][0]["blocks_injected"] if r_wdel.get("deleted") else 0
check("T3 window knob (skip 1 block)",
      st == 200 and skipped == 1 and injected >= 1,
      f"skipped={skipped} injected={injected}")
st, r_wafter = call("/v1/chat", {"content": "当前会话还有哪些工具数据？简短列举。",
                                 "max_tokens": 96})
check("T3 window: suffix blocks still hit",
      r_wafter["cached_tokens"] > 1500, f"cached={r_wafter['cached_tokens']}")

print()
print("=" * 66)
print("T4. 并发安全（并发请求 + 删除竞态）")
print("=" * 66)
errs = []

def worker(i):
    try:
        st, r = call("/v1/chat", {"content": f"并发问题 {i}：确认数据仍在。",
                                  "max_tokens": 24})
        if st != 200:
            errs.append((i, st))
    except Exception as e:
        errs.append((i, repr(e)))

threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
t0 = time.time()
for t in threads:
    t.start()
for t in threads:
    t.join()
check("T4 concurrent chats (lock serialized, no corruption)",
      not errs, f"errors={errs[:3]} elapsed={time.time()-t0:.1f}s")

# 竞态：并发 chat + cache_edits（删除合法段 + chat 交错）
st, r_c1 = call("/v1/chat", {
    "content": [
        {"type": "cache_reference", "cache_reference": "toolu_race",
         "content": filler(60, "race") + "race payload."},
        {"type": "text", "content": "race 段入库。"}], "max_tokens": 32})
results = {}

def chat_worker():
    st, r = call("/v1/chat", {"content": Q2, "max_tokens": 96})
    results["chat"] = (st, r.get("reply", "")[:40])

def edit_worker():
    time.sleep(0.05)
    st, r = call("/v1/cache_edits",
                 {"edits": [{"type": "delete", "cache_reference": "toolu_race"}]})
    results["edit"] = (st, r.get("cache_deleted_input_tokens"))

ta, tb = threading.Thread(target=chat_worker), threading.Thread(target=edit_worker)
ta.start(); tb.start(); ta.join(); tb.join()
check("T4 race chat+delete both succeed",
      results.get("chat", (0,))[0] == 200 and results.get("edit", (0,))[0] == 200,
      f"chat={results.get('chat')} edit={results.get('edit')}")

# 会话仍可用（costs 已删，只验证会话健康与命中，不限定答案内容）
st, r_final = call("/v1/chat", {"content": "当前会话还有哪些工具数据？简短列举。",
                                "max_tokens": 96})
check("T4 session healthy after race",
      st == 200 and len(r_final.get("reply", "")) > 10,
      f"cached={r_final.get('cached_tokens')} reply={r_final['reply'][:50]!r}")

print()
print("=" * 66)
print(f"SUMMARY: {len(PASS)} PASS / {len(FAIL)} FAIL")
if FAIL:
    print("FAILED:", FAIL)
print("VLLM_SERVICE_TEST_RESULT:", "PASS" if not FAIL else "FAIL")
sys.exit(0 if not FAIL else 1)
