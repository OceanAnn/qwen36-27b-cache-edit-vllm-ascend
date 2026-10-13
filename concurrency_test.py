#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""多并发场景压测：验证 cache-edit 插件并发下的正确性与稳定性。

前置：bash run_vllm_serve.sh 已启动且 /v1/cache/edit/health ok。

场景（全部并发执行，判定：无 5xx、无死锁、收尾健康；inline-only 协议——
删除全部经 chat body 的 cache_edits 指令块）：
  C1 异会话并发打标 chat（8 线程，各自两轮）：全 200，二轮各自命中
  C2 同会话并发打标 chat（8 线程同 sid）：全 200，注册表/引擎一致
  C3 并发内联删除（4 会话并行删各自 ref）：全 200
  C4 同会话并发内联删同一 ref（8 线程）：恰好 1×200 + 7×409（契约：重复删 409）
  C5 删除与长生成交织（同会话）：生成不被打断、删除成功
  C6 读 op 压力（inspect/refs/health × 16 线程）与手术并发：全 200
  C7 并发流式（4 路 SSE 打标 + 2 路非流式 + 1 内联删除）：SSE 帧序合法

用法：python3 concurrency_test.py [--base-url http://localhost:8000]
期望输出：CONCURRENCY_TEST_RESULT: PASS
"""
import argparse
import json
import sys
import threading
import time
import urllib.request

BASE = "http://localhost:8000"
PASS, FAIL = [], []
LOCK = threading.Lock()


def log(msg):
    with LOCK:
        print(msg, flush=True)


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    log(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}")


def call(path, payload=None, timeout=900):
    url = BASE + path
    if payload is None:
        req = urllib.request.Request(url)
    else:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except Exception:
            return e.code, {}
    except Exception as e:
        return -1, {"error": repr(e)}


def chat(messages, sid=None, labels=None, edits=None, max_tokens=48,
         stream=False, timeout=900):
    body = {"model": "qwen36-27b", "messages": messages,
            "max_tokens": max_tokens, "temperature": 0}
    if sid:
        body["session_id"] = sid
    if labels:
        body["cache_labels"] = labels
    if edits:
        body["cache_edits"] = edits
    if stream:
        body["stream"] = True
    t0 = time.time()
    if not stream:
        st, r = call("/v1/chat/completions", body, timeout=timeout)
        return {"st": st, "resp": r, "wall": round(time.time() - t0, 2)}
    # 流式：解析 SSE
    url = BASE + "/v1/chat/completions"
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    out = {"st": -1, "ctype": "", "chunks": [], "content": "",
           "finish": None, "usage": None, "done": False,
           "first_role": False, "error": "", "wall": 0.0}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out["st"] = r.status
            out["ctype"] = r.headers.get("Content-Type", "")
            events = []
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: "):
                    continue
                data = line[len("data: "):]
                if data == "[DONE]":
                    out["done"] = True
                    break
                try:
                    events.append(json.loads(data))
                except Exception:
                    pass
            out["chunks"] = events
            for ev in events:
                chs = ev.get("choices") or []
                if chs:
                    d = chs[0].get("delta") or {}
                    if d.get("role"):
                        out["first_role"] = True
                    out["content"] += d.get("content") or ""
                    if chs[0].get("finish_reason"):
                        out["finish"] = chs[0]["finish_reason"]
                if ev.get("usage"):
                    out["usage"] = ev["usage"]
    except urllib.error.HTTPError as e:
        out["st"] = e.code
        out["error"] = str(e)[:120]
    except Exception as e:
        out["error"] = repr(e)[:120]
    out["wall"] = round(time.time() - t0, 2)
    return out


def run_parallel(fns, timeout=900):
    """并发执行（每线程带看门狗，防死锁卡死全局）。"""
    results = [None] * len(fns)
    errs = [None] * len(fns)

    def _wrap(i, fn):
        try:
            results[i] = fn()
        except Exception as e:
            errs[i] = repr(e)

    ts = [threading.Thread(target=_wrap, args=(i, fn), daemon=True)
          for i, fn in enumerate(fns)]
    t0 = time.time()
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=timeout)
    alive = [i for i, t in enumerate(ts) if t.is_alive()]
    dt = round(time.time() - t0, 1)
    return results, errs, alive, dt


def seg(seed, n=180):
    """构造 ~2K token 的打标段（每会话内容不同）。"""
    k = abs(hash(str(seed))) % 97
    body = (f"[tool result {seed}] 生产线遥测数据行，站点状态正常，"
            f"负载 {k}，队列深度 {k}。\n")
    return body * n + f"aggregate: 站点 {seed} 汇总完成（深度 {k}）\n"


def messages_with(parts, tail):
    return [{"role": "user",
             "content": "".join(parts) + tail}]


def inline_delete(sid, ref, max_tokens=8):
    """内联删除（chat body cache_edits 指令块——inline-only 唯一编辑入口）。
    返回 chat() 形态：{"st", "resp", "wall"}，回执在 resp.usage.deleted[]。"""
    return chat([{"role": "user", "content": "数据归档。简短确认。"}],
                sid=sid, max_tokens=max_tokens,
                edits=[{"type": "delete", "cache_reference": ref}])


# ---------------- 用例 ----------------
def c1_distinct_sessions():
    log("== C1 异会话并发打标（8 线程 × 两轮）==")

    def one(i):
        s = seg(f"c1_{i}")
        m1 = messages_with([s], "\n数据入库。简短确认。")
        r1 = chat(m1, sid=f"c1s{i}",
                  labels=[{"cache_reference": f"c1ref{i}", "content": s}])
        r2 = chat(m1 + [{"role": "assistant", "content": "已确认。"},
                        {"role": "user", "content": "站点状态如何？"}],
                  sid=f"c1s{i}",
                  labels=[{"cache_reference": f"c1ref{i}", "content": s}])
        return r1, r2

    res, errs, alive, dt = run_parallel([lambda i=i: one(i) for i in range(8)])
    check("C1 无死锁", not alive, f"alive={alive} wall={dt}s")
    ok200 = all(e is None and r is not None
                and r[0]["st"] == 200 and r[1]["st"] == 200
                for r, e in zip(res, errs))
    check("C1 全部 200", ok200,
          f"errs={[e for e in errs if e]}"
          f" sts={[(r[0]['st'], r[1]['st']) if r else None for r in res]}")
    hits = [r[1]["resp"].get("usage", {}).get("cached_tokens", 0)
            for r in res if r]
    check("C1 二轮各自命中", all(h > 0 for h in hits), f"cached={hits}")


def c2_same_session():
    log("== C2 同会话并发打标（8 线程同 sid）==")

    def one(i):
        s = seg(f"c2_{i}")
        r = chat(messages_with([s], "\n数据入库。简短确认。"),
                 sid="c2shared",
                 labels=[{"cache_reference": f"c2ref{i}", "content": s}])
        return r

    res, errs, alive, dt = run_parallel([lambda i=i: one(i) for i in range(8)])
    check("C2 无死锁", not alive, f"alive={alive} wall={dt}s")
    check("C2 全部 200", all(e is None and r and r["st"] == 200
                             for r, e in zip(res, errs)),
          f"errs={[e for e in errs if e]}")
    st, ins = call("/v1/cache/inspect")
    ok = st == 200 and ins.get("engine", {}).get("status") == "ok"
    n_chains = len((ins.get("sessions", {}).get("c2shared", {})
                    .get("chains", [])))
    check("C2 注册表一致", ok and 0 < n_chains <= 4,
          f"inspect_st={st} chains={n_chains}（LRU 上限 4）")


def c3_parallel_deletes():
    log("== C3 并发内联删除（4 会话并行）==")
    # 预热：每会话两段标签
    setup = []
    for i in range(4):
        s1, s2 = seg(f"c3a_{i}"), seg(f"c3b_{i}")
        r = chat(messages_with([s1, s2], "\n数据入库。简短确认。"),
                 sid=f"c3s{i}",
                 labels=[{"cache_reference": f"c3r1_{i}", "content": s1},
                         {"cache_reference": f"c3r2_{i}", "content": s2}])
        setup.append(r["st"])
    check("C3 预热 200", all(s == 200 for s in setup), f"sts={setup}")

    def one(i):
        return inline_delete(f"c3s{i}", f"c3r1_{i}")

    res, errs, alive, dt = run_parallel([lambda i=i: one(i) for i in range(4)])
    check("C3 删除无死锁", not alive, f"wall={dt}s")
    codes = [r["st"] if isinstance(r, dict) else -1
             for r, _ in zip(res, errs)]
    check("C3 删除全 200", codes == [200] * 4, f"codes={codes}")
    dls = [r.get("resp", {}).get("usage", {})
           .get("cache_deleted_input_tokens", 0)
           for r in res if isinstance(r, dict)]
    check("C3 删除回执非空（usage.deleted）", all(d > 0 for d in dls),
          f"deleted={dls}")

    # 幸存 ref 可续删（链在第一次删除后仍可用）
    r = inline_delete("c3s0", "c3r2_0")
    check("C3 幸存 ref 续删", r["st"] == 200, f"st={r['st']}")


def c4_same_ref_race():
    log("== C4 同会话并发内联删同一 ref（8 线程）==")
    s = seg("c4x")
    r = chat(messages_with([s], "\n数据入库。简短确认。"),
             sid="c4s",
             labels=[{"cache_reference": "race_ref", "content": s}])
    check("C4 预热 200", r["st"] == 200, f"st={r['st']}")

    def one(_=0):
        return inline_delete("c4s", "race_ref")

    res, errs, alive, dt = run_parallel([one] * 8)
    check("C4 无死锁", not alive, f"wall={dt}s")
    codes = sorted(r["st"] if isinstance(r, dict) else -1
                   for r, _ in zip(res, errs))
    n200, n409 = codes.count(200), codes.count(409)
    # 契约：恰好 1×200（首个），其余 409（already deleted）——claim_refs
    # 原子性在协议层，与调用形态（并发 chat+cache_edits）无关
    check("C4 恰好一次成功", n200 == 1 and n409 == 7,
          f"codes={codes}（期望 1×200 + 7×409；若多 200 = 重复删除竞态）")
    st, h = call("/v1/cache/edit/health")
    check("C4 引擎仍健康", st == 200 and h.get("ok"), f"st={st}")


def c5_delete_vs_generation():
    log("== C5 删除与长生成交织（同会话）==")
    s1, s2 = seg("c5a"), seg("c5b")
    r = chat(messages_with([s1, s2], "\n数据入库。简短确认。"),
             sid="c5s",
             labels=[{"cache_reference": "c5a", "content": s1},
                     {"cache_reference": "c5b", "content": s2}])
    check("C5 预热 200", r["st"] == 200, f"st={r['st']}")

    def long_gen():
        return chat(messages_with([s2], "\n请详细总结上述数据，分点输出。"),
                    sid="c5s", max_tokens=384,
                    labels=[{"cache_reference": "c5b", "content": s2}])

    def do_delete():
        time.sleep(2.0)   # 等长生成进入 decode 在途
        return chat(messages_with([s2], "\n数据仍在。简短确认。"),
                    sid="c5s",
                    labels=[{"cache_reference": "c5b", "content": s2}],
                    edits=[{"type": "delete",
                            "cache_reference": "c5a"}])

    res, errs, alive, dt = run_parallel([long_gen, do_delete], timeout=600)
    check("C5 无死锁", not alive, f"wall={dt}s")
    g = res[0] if res[0] else {}
    d = res[1] if res[1] else {}
    check("C5 长生成完成", g.get("st") == 200 and errs[0] is None,
          f"st={g.get('st')} err={errs[0]}")
    check("C5 在途删除成功", d.get("st") == 200 and errs[1] is None
          and d.get("resp", {}).get("usage", {})
          .get("cache_deleted_input_tokens", 0) > 0,
          f"st={d.get('st')} err={errs[1]}")
    st, h = call("/v1/cache/edit/health")
    check("C5 引擎仍健康", st == 200 and h.get("ok"), f"st={st}")


def c6_read_pressure():
    log("== C6 读 op 压力（16 线程）与手术并发 ==")
    deadline = time.time() + 25.0   # 读线程按截止时间自退（避免 join 死锁）

    def reader(i):
        n_ok, n_err = 0, 0
        while time.time() < deadline:
            op = n_ok % 3
            if op == 0:
                st, r = call("/v1/cache/inspect", timeout=60)
            elif op == 1:
                st, r = call("/v1/cache/refs?session_id=c6s0", timeout=60)
            else:
                st, r = call("/v1/cache/edit/health", timeout=60)
            if st == 200 and isinstance(r, dict):
                n_ok += 1
            else:
                n_err += 1
            time.sleep(0.05)
        return n_ok, n_err

    # 手术负载：顺序删几个会话的段（与读压力并发，内联形态）
    def surgeon():
        outs = []
        for i in range(3):
            s = seg(f"c6_{i}")
            chat(messages_with([s], "\n数据入库。简短确认。"),
                 sid=f"c6s{i}",
                 labels=[{"cache_reference": f"c6r{i}", "content": s}])
            r = inline_delete(f"c6s{i}", f"c6r{i}")
            outs.append(r["st"])
        return outs

    readers = [lambda i=i: reader(i) for i in range(16)]
    res, errs, alive, dt = run_parallel(readers + [surgeon], timeout=600)
    check("C6 无死锁", not alive, f"wall={dt}s")
    reads = res[:16]
    total_ok = sum(r[0] for r in reads if r) or 0
    total_err = sum(r[1] for r in reads if r) or 0
    surg = res[16] if len(res) > 16 and res[16] else []
    check("C6 读 op 零错误", total_err == 0 and total_ok > 30,
          f"ok={total_ok} err={total_err}")
    check("C6 手术并发完成", surg == [200] * 3, f"surgery codes={surg}")


def c7_stream_concurrency():
    log("== C7 并发流式（4 SSE + 2 非流式 + 1 删除）==")
    # 预热删除目标会话
    s = seg("c7del")
    chat(messages_with([s], "\n数据入库。简短确认。"), sid="c7del",
         labels=[{"cache_reference": "c7delref", "content": s}])

    def sstream(i):
        s2 = seg(f"c7s_{i}")
        return chat(messages_with([s2], "\n请用一句话概括数据。"),
                    sid=f"c7s{i}", max_tokens=64, stream=True,
                    labels=[{"cache_reference": f"c7r{i}", "content": s2}])

    def plain(i):
        s2 = seg(f"c7p_{i}")
        return chat(messages_with([s2], "\n简短确认。"), sid=f"c7p{i}",
                    max_tokens=16,
                    labels=[{"cache_reference": f"c7pr{i}", "content": s2}])

    def do_del():
        time.sleep(1.0)
        return inline_delete("c7del", "c7delref")

    fns = ([lambda i=i: sstream(i) for i in range(4)]
           + [lambda i=i: plain(i) for i in range(2)] + [do_del])
    res, errs, alive, dt = run_parallel(fns, timeout=600)
    check("C7 无死锁", not alive, f"wall={dt}s")

    streams = res[:4]
    sse_ok, details = True, []
    for i, sr in enumerate(streams):
        if not sr:
            sse_ok = False
            details.append(f"s{i}:none")
            continue
        good = (sr["st"] == 200
                and "text/event-stream" in sr["ctype"]
                and sr["first_role"]
                and len(sr["content"]) > 0
                and sr["finish"] in ("stop", "length")
                and sr["usage"] is not None
                and "cached_tokens" in sr["usage"]
                and sr["done"])
        sse_ok = sse_ok and good and not sr["error"]
        details.append(f"s{i}:{sr['st']},len{len(sr['content'])},"
                       f"fin={sr['finish']},done={sr['done']},"
                       f"cached={sr['usage'].get('cached_tokens') if sr['usage'] else None}"
                       f"{',' + sr['error'] if sr['error'] else ''}")
    check("C7 SSE 帧序合法（role/增量/finish/usage/[DONE]）", sse_ok,
          " | ".join(details))

    plains = res[4:6]
    check("C7 并发非流式 200", all(r and r["st"] == 200 for r in plains),
          f"sts={[r['st'] if r else None for r in plains]}")
    d = res[6]
    check("C7 并发内联删除 200", isinstance(d, dict) and d["st"] == 200,
          f"st={d['st'] if isinstance(d, dict) else d}")
    st, h = call("/v1/cache/edit/health")
    check("C7 引擎仍健康", st == 200 and h.get("ok"), f"st={st}")


def main():
    global BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=BASE)
    args = ap.parse_args()
    BASE = args.base_url.rstrip("/")

    st, h = call("/v1/cache/edit/health", timeout=30)
    if st != 200 or not h.get("ok"):
        print(f"serve not ok: {st} {h}")
        sys.exit(2)
    print(f"serve ok（block_size={h.get('block_size')}），开始并发压测\n")

    t0 = time.time()
    for fn in (c1_distinct_sessions, c2_same_session, c3_parallel_deletes,
               c4_same_ref_race, c5_delete_vs_generation, c6_read_pressure,
               c7_stream_concurrency):
        try:
            fn()
        except Exception as e:
            FAIL.append(fn.__name__)
            log(f"  FAIL  {fn.__name__}  EXCEPTION {e!r}")
    dt = round(time.time() - t0, 1)

    st, h = call("/v1/cache/edit/health", timeout=30)
    print(f"\n收尾 health: st={st} ok={h.get('ok')}")
    print(f"SUMMARY: {len(PASS)} PASS / {len(FAIL)} FAIL（{dt}s）")
    if FAIL:
        print("FAILED:", FAIL)
    print(f"CONCURRENCY_TEST_RESULT: {'PASS' if not FAIL else 'FAIL'}")
    sys.exit(0 if not FAIL else 1)


if __name__ == "__main__":
    main()
