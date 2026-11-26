#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单实例并发竞态复现：验证"单引擎实例也会产生追平越界态"。

前提修正（2026-11-26 代码取证）：
  memory 账本的 read/append 临界区无 await，asyncio.Lock 在无让出的
  临界区下永不争用 → 单 API 进程 + memory 时"读注册表→读账本"是
  原子同步段，竞态结构性不可能（本脚本 memory 轮 = 阴性对照）。
  http/redis 账本的 read 有真 IO 让出 → 单引擎 + 单 API 进程也能
  竞态：R2 读注册表快照后让出（ledger GET 在途），R1 恰在间隙内
  完成收尾（手术→写注册表→写账本），R2 读到"账本有、本地快照无"
  → 追平候选；R2 链快照早于标记内容 → span 越界。
  账本服务只是状态存储，不是第二个引擎实例——"单实例"完全可能
  配 http/redis 账本（生产 redis 常见）。

本脚本用修复版 flow 跑：若产生滞后态，修复的 "beyond guard region"
跳过日志就会冒出来（服务器侧 grep 断言）。跳过日志本身就是滞后态
出现的证据，不需要原版 flow 报错。

场景：
  T0 注册基链（scratch 内容不在链里）
  N 路并发同会话删除请求（都携 scratch 标记，scratch 在基链之外）
  → 部分请求分类时撞上同伴已写账本 → 追平候选 → 链外 span

用法（单实例 serve 已起；竞态轮须 http/redis 账本，memory 轮为阴性对照）:
  python3 test_single_instance_race.py [--base-url ...] [--n 32]
退出码：0 = 场景跑通（滞后态是否出现由日志 grep 断言）。
"""
import argparse
import copy as _copy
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
NONCE = str(int(time.time()))
SCRATCH = (f"并发便签 {NONCE}：本段为单实例竞态复现的待删除内容，"
           "需要足够长度以保证定位坐标落在基链之外，" * 6)
LOCK = threading.Lock()
RESULTS = []


def chat(body, timeout=600):
    b = dict(body)
    b.pop("stream", None)
    b.pop("stream_options", None)
    b.setdefault("chat_template_kwargs", {"enable_thinking": False})
    req = urllib.request.Request(
        BASE + "/v1/chat/completions", data=json.dumps(b).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except Exception:
            return e.code, {}
    except Exception as e:
        return -1, {"error": repr(e)}


def health():
    try:
        with urllib.request.urlopen(
                BASE + "/v1/cache/edit/health", timeout=10) as r:
            return json.loads(r.read()).get("ok") is True
    except Exception:
        return False


def main():
    global BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=BASE)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--stagger", type=float, default=0.4,
                    help="每路请求起始错峰秒数（让收尾与分类重叠）")
    args = ap.parse_args()
    BASE = args.base_url
    if not health():
        print("PRECONDITION FAIL: serve not ready")
        sys.exit(2)
    with open(os.path.join(BODIES, "t0_register.json"),
              encoding="utf-8") as f:
        t0_body = json.load(f)

    sid = f"sirace-{NONCE}"
    body = _copy.deepcopy(t0_body)
    body["session_id"] = sid
    body["messages"][0]["content"] = (
        body["messages"][0]["content"] or "") + f"\n[variant:{sid}]"

    # T0 注册基链（scratch 不在链里）
    body["max_tokens"] = 8
    st, r = chat(body)
    print(f"[T0] HTTP {st} prompt={(r.get('usage') or {}).get('prompt_tokens')}")
    if st != 200:
        print("ABORT: T0 failed")
        sys.exit(2)

    # 并发删除体：t0 + scratch(idx5, 带标记) + 问句(idx6)
    del_body = _copy.deepcopy(body)
    del_body["messages"] = body["messages"] + [
        {"role": "user", "content": SCRATCH,
         "cache_control": {"type": "delete"}},
        {"role": "user", "content": "总结一下"}]
    del_body["max_tokens"] = 8

    def worker(i):
        if args.stagger:
            time.sleep(i * args.stagger)
        st, r = chat(del_body)
        u = r.get("usage") or {}
        errs = u.get("edit_errors") or []
        with LOCK:
            RESULTS.append((i, st, u.get("prompt_tokens"), errs))

    ths = [threading.Thread(target=worker, args=(i,))
           for i in range(args.n)]
    t0 = time.time()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    ok = sum(1 for _, st, _, _ in RESULTS if st == 200)
    nerr = sum(1 for _, _, _, e in RESULTS if e)
    print(f"[CONCURRENT x{args.n}] wall={round(time.time()-t0,1)}s "
          f"200={ok}/{args.n} edit_errors={nerr}")
    for i, st, pt, e in RESULTS:
        if st != 200 or e:
            print(f"  req{i}: HTTP {st} prompt={pt} errs={e}")
    print("\nSINGLE_INSTANCE_RACE_SCENARIO: DONE")
    print("滞后态判据: grep 'beyond guard region' /tmp/vllm_serve.log")
    print("  （修复版跳过日志出现 = 单实例并发确实产生了追平越界态）")
    sys.exit(0)


if __name__ == "__main__":
    main()
