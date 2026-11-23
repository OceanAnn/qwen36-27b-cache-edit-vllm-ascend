#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""32 并发复现：mamba state block missing (gN)（用户内部构建报错）。

机制（2026-11-23 于 20002 v2 容器上游 0.30 源码取证）：
  手术在 FA 注入非空（源链 FA 块存活）但整条 h_orig 链上找不到任何
  mamba 状态快照时抛 RuntimeError。触发需要两个条件同时成立：
  a) 会话的旧 mamba 快照被持续块压力逐出（738 块池 ≈ 92 条 7K 链，
     32 并发稳态滚动很快触顶；快照块注册后不再被请求触碰，先于
     每轮都刷新的 FA 前缀块死亡——上游官方承认的逐出发散）；
  b) 删除请求自身的 prefill 无法重建快照：32 路并发分摊 chunked
     prefill token 预算 → 7K 链被切成多段且段起点非 896 对齐 →
     is_mamba_prefill_checkpoint_valid 恒 False（query_start%hbs!=0）
     → 重算全程零 mamba 快照注册；而 FA 块每满块无条件注册（新鲜）。
  ⇒ 手术：FA 源块全活（copies 非空）+ mamba 全链无快照 → raise。

复现结构（--delete-delay 为核心参数）：
  wave w: register 32 新会话 → 立即对 wave (w-delay) 的会话并发
  delete（跨 delay 波的块压力让旧快照老化死亡；delete 轮自身的
  32 路并发 prefill 提供非对齐分段重算条件 b）

判定（复现命中）：任一响应 edit_errors 含 "mamba"。
输出：逐波汇总 + REPRO_RESULT。

用法：python3 test_repro_mamba.py [--waves 8] [--width 32]
      [--delete-delay 2] [--gen 192] [--jitter 6] [--no-reset]
"""
import argparse
import copy as _copy
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request

BASE = "http://localhost:8915"
HERE = os.path.dirname(os.path.abspath(__file__))
BODIES = os.path.join(HERE, "edit_bodies")
TARGET = "mamba"
LOCK = threading.Lock()
HITS = []
STATS = {"req": 0, "err": 0, "edit_err": 0}


def log(msg):
    with LOCK:
        print(msg, flush=True)


def call(path, payload=None, timeout=900, method=None):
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


def chat(body, timeout=900):
    b = dict(body)
    b.pop("stream", None)
    b.pop("stream_options", None)
    return call("/v1/chat/completions", b, timeout=timeout)


def load_body(name):
    with open(os.path.join(BODIES, name), encoding="utf-8") as f:
        return json.load(f)


def vary(body, tag):
    """system 尾部注入唯一标记 + 覆盖 session_id（t0/t1 body 自带
    demo sid，不覆盖会全部撞进同一个注册表会话）。"""
    b = _copy.deepcopy(body)
    b["session_id"] = tag
    b["messages"][0]["content"] = (
        b["messages"][0]["content"] or "") + f"\n[variant:{tag}]"
    return b


def run_parallel(fns, timeout=1800):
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


def snapshot(tag):
    st, r = call("/v1/cache/inspect", timeout=60)
    if st == 200:
        keys = {k: r.get(k) for k in
                ("free_blocks", "hash_map_size", "full_blocks")
                if k in r}
        log(f"  [pool {tag}] {json.dumps(keys)[:200]} "
            f"raw={json.dumps(r, ensure_ascii=False)[:160]}")
    else:
        log(f"  [pool {tag}] inspect HTTP {st}")


def do_turn(sid, body, gen=None, jitter=0.0, label=""):
    if jitter:
        time.sleep(random.uniform(0, jitter))
    b = vary(body, sid)
    if gen:
        b["max_tokens"] = gen
    st, r = chat(b)
    with LOCK:
        STATS["req"] += 1
        u = (r or {}).get("usage") or {}
        errs = u.get("edit_errors") or (r or {}).get("edit_errors") or []
        if errs:
            STATS["edit_err"] += 1
            txt = json.dumps(errs, ensure_ascii=False)
            log(f"  !! {label}{sid} edit_errors: {txt[:400]}")
            if any(TARGET in str(e) for e in errs):
                HITS.append((sid, label, txt))
        elif st != 200:
            STATS["err"] += 1
            log(f"  !! {label}{sid} HTTP {st}: "
                f"{json.dumps(r, ensure_ascii=False)[:300]}")
    return st, r


def register_wave(w, width, t0, jitter):
    sids = [f"m32b-w{w}-{i:02d}" for i in range(width)]
    log(f"== wave {w}: register {width} 路并发 ==")
    run_parallel([lambda s=s: do_turn(s, t0, 8, jitter, "reg-")
                  for s in sids])
    snapshot(f"w{w}-reg")
    return sids


def delete_wave(w, sids, t1, gen, jitter):
    log(f"== wave {w}: delete {len(sids)} 路并发（注册于 wave {w}） ==")
    run_parallel([lambda s=s: do_turn(s, t1, gen, jitter, "del-")
                  for s in sids])
    snapshot(f"w{w}-del")


def main():
    global BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=BASE)
    ap.add_argument("--waves", type=int, default=8)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--gen", type=int, default=192)
    ap.add_argument("--jitter", type=float, default=6.0)
    ap.add_argument("--delete-delay", type=int, default=2)
    ap.add_argument("--no-reset", action="store_true")
    args = ap.parse_args()
    BASE = args.base_url

    st, r = call("/v1/cache/edit/health", timeout=30)
    if not (st == 200 and r.get("ok") is True):
        print("PRECONDITION FAIL: health not ok")
        sys.exit(2)
    if not args.no_reset:
        call("/v1/cache/reset", method="POST", timeout=120)

    t0, t1 = load_body("t0_register.json"), load_body("t1_delete.json")
    t_start = time.time()
    pending = {}                      # wave -> sids（已注册待删）
    for w in range(args.waves):
        pending[w] = register_wave(w, args.width, t0, args.jitter)
        dw = w - args.delete_delay
        if dw >= 0:
            delete_wave(dw, pending.pop(dw), t1, args.gen, args.jitter)
        if HITS:
            log(f"** wave {w} 已复现目标错误，提前收束 **")
            break

    log(f"\nwall: {round(time.time() - t_start, 1)}s  "
        f"req={STATS['req']} http_err={STATS['err']} "
        f"edit_err={STATS['edit_err']} hits={len(HITS)}")
    for sid, label, txt in HITS:
        log(f"  HIT {label}{sid}: {txt[:300]}")
    print("\nREPRO_RESULT: " + ("HIT" if HITS else "CLEAN"))
    print("(引擎侧日志佐证: grep 'mamba state block missing' "
          "/tmp/vllm_serve.log)")
    sys.exit(0 if HITS else 1)


if __name__ == "__main__":
    main()
