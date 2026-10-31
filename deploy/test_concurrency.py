#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""多并发场景压测（契约 v2：session_id + cache_control 对象标记）。

前置：侵入式栈 serve 已就绪（端口 8915），/v1/cache/edit/health ok。
数据：复用 deploy/edit_bodies 的 t0/t1（7K token，≥3 块，混合架构合规）。

场景（判定口径：无 5xx、无死锁、无 edit_errors、删除不复活、收尾健康）：
  C1 异会话并发（8 sid × 注册轮 + 二轮）：全 200，二轮各自命中
  C2 同会话并发读（8 线程同 sid）：全 200，注册表/链一致
  C3 并发删除（4 会话各自删自己的 ref）：全 200，回执对账，下轮压缩
  C4 同会话并发删同一 ref（8 线程同 body）：全 200（v2 幂等，无 409），
      收尾不复活
  C5 长流式生成与删除交织（异会话）：SSE 帧序完整，删除成功
  C6 运维端点压力（16 线程 inspect/refs/health）与手术并发：全 200
  C7 并发流式混合（2 SSE + 2 非流式 + 1 删除）：SSE 合法、全 200
  C8 并发 chat + reset：chat 全 200；reset 撞忙得 500（修复语义）或
      空闲得 200；引擎存活

用法：python3 test_concurrency.py [--base-url http://localhost:8915]
期望：RESULT: N PASS / 0 FAIL（+ CONCURRENCY_TEST_RESULT: PASS）
"""
import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

BASE = "http://localhost:8915"
HERE = os.path.dirname(os.path.abspath(__file__))
BODIES = os.path.join(HERE, "edit_bodies")
PASS, FAIL = [], []
LOCK = threading.Lock()


def log(msg):
    with LOCK:
        print(msg, flush=True)


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    log(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}")


def load_body(name):
    with open(os.path.join(BODIES, name), encoding="utf-8") as f:
        return json.load(f)


def call(path, payload=None, timeout=600, method=None):
    url = BASE + path
    if payload is None:
        req = urllib.request.Request(url, method=method or "GET")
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


def chat(body, timeout=600):
    """非流式 chat → (status, resp)。"""
    b = dict(body)
    b.pop("stream", None)
    b.pop("stream_options", None)
    return call("/v1/chat/completions", b, timeout=timeout)


def chat_sse(body, timeout=600):
    """流式 chat → dict(st, content, finish, usage, done, first_role, err)。"""
    b = dict(body)
    b["stream"] = True
    url = BASE + "/v1/chat/completions"
    req = urllib.request.Request(
        url, data=json.dumps(b).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    out = {"st": -1, "content": "", "finish": None, "usage": None,
           "marks": None, "done": False, "first_role": False, "err": ""}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out["st"] = r.status
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    out["done"] = True
                    break
                try:
                    ev = json.loads(data)
                except Exception:
                    continue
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
                    out["marks"] = ev.get("cache_marks")
    except Exception as e:
        out["err"] = repr(e)[:160]
    return out


def run_parallel(fns, timeout=900):
    """并发执行（带看门狗，防死锁卡死全局）。"""
    results = [None] * len(fns)

    def wrap(i):
        try:
            results[i] = fns[i]()
        except Exception as e:
            results[i] = {"unhandled": repr(e)[:200]}

    ths = [threading.Thread(target=wrap, args=(i,), daemon=True)
           for i in range(len(fns))]
    t0 = time.time()
    for t in ths:
        t.start()
    for t in ths:
        t.join(max(1, timeout - (time.time() - t0)))
    return results


def u_of(r):
    return (r or {}).get("usage") or {}


def ptok(r):
    return u_of(r).get("prompt_tokens") or 0


def cached(r):
    return u_of(r).get("cached_tokens") or 0


def deltok(r):
    return ((u_of(r).get("prompt_tokens_details") or {})
            .get("cache_deleted_input_tokens") or 0)


def errs(r):
    return u_of(r).get("edit_errors") or []


def health_ok():
    st, r = call("/v1/cache/edit/health", timeout=30)
    return st == 200 and (r.get("ok") is True)


# ================= 场景 =================
def c1_diff_sessions():
    log("== C1 异会话并发（8 sid × 注册轮 → 并发二轮） ==")
    sids = [f"conc-c1-{i}" for i in range(8)]
    t0b = load_body("t0_register.json")

    def reg(sid):
        b = dict(t0b)
        b["session_id"] = sid
        return chat(b)

    rs = run_parallel([lambda s=s: reg(s) for s in sids])
    check("C1 注册轮全 200", all(x and x[0] == 200 for x in rs),
          str([x[0] if x else "?" for x in rs]))
    rs2 = run_parallel([lambda s=s: reg(s) for s in sids])
    check("C1 二轮全 200", all(x and x[0] == 200 for x in rs2),
          str([x[0] if x else "?" for x in rs2]))
    hits = [cached(x[1]) for x in rs2 if x and x[0] == 200]
    check("C1 二轮各自命中（cached ≥ 2 块）",
          len(hits) == 8 and all(h >= 3072 for h in hits), str(hits))


def c2_same_session_reads():
    log("== C2 同会话并发读（8 线程同 sid 同 body） ==")
    sid = "conc-c2"
    t0b = load_body("t0_register.json")
    b = dict(t0b)
    b["session_id"] = sid

    rs = run_parallel([lambda: chat(b) for _ in range(8)])
    check("C2 全 200", all(x and x[0] == 200 for x in rs),
          str([x[0] if x else "?" for x in rs]))
    st, insp = call("/v1/cache/inspect", timeout=30)
    s = (insp.get("sessions") or {}).get(sid) or {}
    check("C2 注册表一致（chain=7026）",
          s.get("chain_tokens") == 7026, str(s)[:160])


def c3_concurrent_deletes():
    log("== C3 并发删除（4 会话各删自己的 call_001） ==")
    sids = [f"conc-c3-{i}" for i in range(4)]
    t0b = load_body("t0_register.json")
    t1b = load_body("t1_delete.json")

    for s in sids:                      # 先各自注册（串行预热即可）
        b = dict(t0b)
        b["session_id"] = s
        chat(b)

    def dele(s):
        b = dict(t1b)
        b["session_id"] = s
        return chat(b)

    rs = run_parallel([lambda s=s: dele(s) for s in sids])
    check("C3 删除轮全 200", all(x and x[0] == 200 for x in rs),
          str([x[0] if x else "?" for x in rs]))
    dtoks = [deltok(x[1]) for x in rs if x and x[0] == 200]
    check("C3 各自回执 ≈ 4440（±8）",
          len(dtoks) == 4 and all(abs(d - 4440) <= 8 for d in dtoks),
          str(dtoks))
    check("C3 无 edit_errors",
          all(not errs(x[1]) for x in rs if x and x[0] == 200))
    rs2 = run_parallel([lambda s=s: dele(s) for s in sids])
    pts = [ptok(x[1]) for x in rs2 if x and x[0] == 200]
    check("C3 下轮全 200 且压缩（prompt ≈ 2606，不复活）",
          len(pts) == 4 and all(abs(p - 2606) <= 16 for p in pts), str(pts))


def c4_same_ref_concurrent():
    log("== C4 同会话并发删同一 ref（8 线程同 body，v2 幂等） ==")
    sid = "conc-c4"
    t0b = load_body("t0_register.json")
    t1b = load_body("t1_delete.json")
    b0 = dict(t0b)
    b0["session_id"] = sid
    chat(b0)

    b = dict(t1b)
    b["session_id"] = sid
    rs = run_parallel([lambda: chat(b) for _ in range(8)])
    check("C4 全 200（幂等，无 409）",
          all(x and x[0] == 200 for x in rs),
          str([x[0] if x else "?" for x in rs]))
    check("C4 无 edit_errors",
          all(not errs(x[1]) for x in rs if x and x[0] == 200))
    st, r = chat(b)
    check("C4 收尾不复活（prompt ≈ 2606）",
          st == 200 and abs(ptok(r) - 2606) <= 16, f"prompt={ptok(r)}")


def c5_longgen_vs_delete():
    log("== C5 长流式生成与删除交织（异会话） ==")
    t0b = load_body("t0_register.json")
    t1b = load_body("t1_delete.json")
    bl = dict(t0b)
    bl["session_id"] = "conc-c5-long"
    bl["max_tokens"] = 256
    bd = dict(t1b)
    bd["session_id"] = "conc-c5-del"

    r = run_parallel([lambda: chat_sse(bl), lambda: chat(bd)])
    sse, dele = r
    ok_sse = (sse and sse.get("st") == 200 and sse.get("done")
              and sse.get("finish") and sse.get("first_role")
              and not sse.get("err"))
    check("C5 长流式完整（role→…→finish→usage→DONE）", bool(ok_sse),
          str({k: sse.get(k) for k in ("st", "finish", "done", "err")})
          if sse else "no result")
    check("C5 交织删除成功（回执 > 0）",
          bool(dele) and dele[0] == 200 and deltok(dele[1]) > 0,
          str(deltok(dele[1]) if dele else "?"))


def c6_ops_pressure():
    log("== C6 运维端点压力与手术并发 ==")
    t0b = load_body("t0_register.json")
    t1b = load_body("t1_delete.json")
    sids = ["conc-c6-a", "conc-c6-b", "conc-c6-c"]
    for s in sids:
        b = dict(t0b)
        b["session_id"] = s
        chat(b)

    def op(i):
        if i % 3 == 0:
            return call("/v1/cache/inspect", timeout=60)
        if i % 3 == 1:
            return call("/v1/cache/refs?session_id=conc-c6-a", timeout=60)
        return call("/v1/cache/edit/health", timeout=60)

    def dele():
        b = dict(t1b)
        b["session_id"] = "conc-c6-surg"
        return chat(b)

    b = dict(t0b)
    b["session_id"] = "conc-c6-surg"
    chat(b)
    fns = [lambda i=i: op(i) for i in range(16)] + [dele]
    rs = run_parallel(fns)
    oks = [x and x[0] == 200 for x in rs[:16]]
    check("C6 16 路运维端点全 200", all(oks),
          str([x[0] if x else "?" for x in rs[:16]]))
    surg = rs[16]
    check("C6 并发手术成功",
          bool(surg) and surg[0] == 200 and deltok(surg[1]) > 0
          and not errs(surg[1]), str(surg[0] if surg else "?"))


def c7_mixed_streams():
    log("== C7 并发流式混合（2 SSE + 2 非流式 + 1 删除） ==")
    t0b = load_body("t0_register.json")
    t1b = load_body("t1_delete.json")

    def mk(body, sid):
        b = dict(body)
        b["session_id"] = sid
        return b

    for s in ("conc-c7-s1", "conc-c7-s2", "conc-c7-n1",
              "conc-c7-n2", "conc-c7-d"):
        chat(mk(t0b, s))

    fns = [
        lambda: chat_sse(mk(t1b, "conc-c7-s1")),
        lambda: chat_sse(mk(t1b, "conc-c7-s2")),
        lambda: chat(mk(t0b, "conc-c7-n1")),
        lambda: chat(mk(t0b, "conc-c7-n2")),
        lambda: chat(mk(t1b, "conc-c7-d")),
    ]
    rs = run_parallel(fns)
    sse_ok = all(x and x.get("st") == 200 and x.get("done")
                 and x.get("finish") and x.get("first_role")
                 and not x.get("err") for x in rs[:2])
    check("C7 两路 SSE 帧序合法", bool(sse_ok),
          str([{k: (x or {}).get(k) for k in ("st", "finish", "done", "err")}
               for x in rs[:2]]))
    ok200 = all(x and x[0] == 200 for x in rs[2:])
    check("C7 非流式 + 删除全 200", bool(ok200),
          str([x[0] if x else "?" for x in rs[2:]]))
    check("C7 删除回执 > 0", bool(rs[4]) and deltok(rs[4][1]) > 0,
          str(deltok(rs[4][1]) if rs[4] else "?"))


def c8_chat_vs_reset():
    log("== C8 并发 chat + reset（半复位修复语义） ==")
    t1b = load_body("t1_delete.json")
    sids = [f"conc-c8-{i}" for i in range(4)]
    bds = []
    for s in sids:
        b = dict(t1b)
        b["session_id"] = s
        bds.append(b)

    reset_code = {"code": None}

    def reset():
        time.sleep(1.5)               # 撞在 4 路并发生成窗口内
        st, r = call("/v1/cache/reset", method="POST", timeout=60)
        reset_code["code"] = st
        return st, r

    fns = [lambda b=b: chat(b) for b in bds] + [reset]
    rs = run_parallel(fns)
    chats = rs[:4]
    check("C8 并发 chat 全 200（reset 打扰不死）",
          all(x and x[0] == 200 for x in chats),
          str([x[0] if x else "?" for x in chats]))
    check("C8 reset 得 500（撞忙，修复语义）或 200（恰空闲）",
          reset_code["code"] in (200, 500), str(reset_code["code"]))
    check("C8 引擎仍健康", health_ok())
    # 收尾恢复：reset 无论成败，后续请求照常
    st, r = chat(dict(t1b, **{"session_id": "conc-c8-after"}))
    check("C8 reset 后新请求 200", st == 200, f"status={st}")


def main():
    global BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=BASE)
    args = ap.parse_args()
    BASE = args.base_url

    if not health_ok():
        print("PRECONDITION FAIL: /v1/cache/edit/health not ok")
        sys.exit(2)
    call("/v1/cache/reset", method="POST", timeout=60)

    t0 = time.time()
    c1_diff_sessions()
    c2_same_session_reads()
    c3_concurrent_deletes()
    c4_same_ref_concurrent()
    c5_longgen_vs_delete()
    c6_ops_pressure()
    c7_mixed_streams()
    c8_chat_vs_reset()

    alive = health_ok()
    check("收尾引擎健康", alive)
    log(f"\nwall: {round(time.time() - t0, 1)}s")
    print(f"\nRESULT: {len(PASS)} PASS / {len(FAIL)} FAIL")
    print("CONCURRENCY_TEST_RESULT: " + ("PASS" if not FAIL and alive
                                         else "FAIL"))
    sys.exit(0 if not FAIL and alive else 1)


if __name__ == "__main__":
    main()
