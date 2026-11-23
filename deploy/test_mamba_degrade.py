#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mamba 逐出发散态：确定性注入 + 手术降级验证（两阶段共用）。

背景：用户内部构建 32 并发下 delete_spans 抛
RuntimeError: mamba state block missing (g1)——手术在 FA 注入非空
（源链 FA 块存活）但整条 h_orig 链上无任何 mamba 状态快照时中断。
该态为混合模型块压力下上游承认的逐出发散态（kv_cache_manager.py
get_computed_blocks_for_connector docstring：FA 尾区与 mamba 状态
逐出可发散）；且请求块按逆序释放（pop_blocks_for_free："tail
blocks are evicted first"）使同会话 mamba 快照先于 FA 块死亡。

剧本（确定性，不依赖概率性逐出）：
  1. register 会话（链完整入缓存：FA 块 + mamba 快照键）
  2. POST /v1/cache/uncache gids="mamba" → 定向弹出该链全部
     mamba 快照注册键（FA 键保留）→ 构造发散态
  3. POST /v1/cache/surgery 直调 delete_spans（无 prefill 自愈
     窗口）：
     - 原版（HEAD）  → 500 + "mamba state block missing (g1)"
       【用户报错的确定性复现】
     - 修复版        → 200 + 回执 mamba_groups_degraded >= 1
       【降级留痕，手术完成，下轮全量 prefill 后自愈】
  4. （降级路径）补一发 chat：引擎健康、无 edit_errors。

用法：python3 test_mamba_degrade.py [--expect raised|degraded]
      [--base-url http://localhost:8915]
退出码：0 = VERDICT 与 --expect 一致；2 = 环境不符（注入失败）。
"""
import argparse
import copy as _copy
import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE = "http://localhost:8915"
HERE = os.path.dirname(os.path.abspath(__file__))
BODIES = os.path.join(HERE, "edit_bodies")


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
    b = dict(body)
    b.pop("stream", None)
    b.pop("stream_options", None)
    return call("/v1/chat/completions", b, timeout=timeout)


def load_body(name):
    with open(os.path.join(BODIES, name), encoding="utf-8") as f:
        return json.load(f)


def vary(body, tag):
    """system 尾部注入唯一标记 + 覆盖 session_id（t0/t1 body 自带
    demo sid，不覆盖会撞注册表）。"""
    b = _copy.deepcopy(body)
    b["session_id"] = tag
    b["messages"][0]["content"] = (
        b["messages"][0]["content"] or "") + f"\n[variant:{tag}]"
    return b


def main():
    global BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=BASE)
    ap.add_argument("--expect", choices=["raised", "degraded"],
                    required=True)
    args = ap.parse_args()
    BASE = args.base_url

    st, r = call("/v1/cache/edit/health", timeout=30)
    if not (st == 200 and r.get("ok") is True):
        print("PRECONDITION FAIL: health not ok")
        sys.exit(2)

    sid = f"mdeg-{int(time.time())}"
    t0 = load_body("t0_register.json")
    st, r = chat(vary(t0, sid))
    print(f"[1] register: HTTP {st} prompt_tokens="
          f"{(r.get('usage') or {}).get('prompt_tokens')}")
    if st != 200:
        print("ABORT: register failed")
        sys.exit(2)

    st, r = call("/v1/cache/uncache",
                 {"session_id": sid, "gids": "mamba"})
    n = r.get("uncached_entries") if st == 200 else None
    print(f"[2] uncache mamba: HTTP {st} uncached_entries={n}")
    if st != 200 or not n:
        print("ABORT: 注入失败——链上无 mamba 快照键（环境与预期不符）")
        sys.exit(2)

    st, r = call("/v1/cache/surgery",
                 {"session_id": sid, "spans": [[1200, 4800]]})
    err = json.dumps(r, ensure_ascii=False)
    print(f"[3] surgery 直调: HTTP {st} resp={err[:400]}")
    if st == 500 and "mamba state block missing" in err:
        verdict = "raised"
    elif st == 200 and (r.get("mamba_groups_degraded") or 0) >= 1:
        verdict = "degraded"
    else:
        verdict = "unexpected"

    if verdict == "degraded":
        t1 = load_body("t1_delete.json")
        st2, r2 = chat(vary(t1, sid))
        u = (r2.get("usage") or {})
        errs = u.get("edit_errors") or []
        print(f"[4] 后续 chat 自愈验证: HTTP {st2} "
              f"prompt={u.get('prompt_tokens')} edit_errors={errs}")
        if st2 != 200 or errs:
            verdict = "unexpected"

    print(f"\nVERDICT: {verdict} (expect {args.expect})")
    print("MAMBA_DEGRADE_TEST_RESULT: " +
          ("PASS" if verdict == args.expect else "FAIL"))
    sys.exit(0 if verdict == args.expect else 1)


if __name__ == "__main__":
    main()
