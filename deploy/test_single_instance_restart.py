#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单实例确定性复现：API 进程重启 + 持久账本残留 → 追平越界。

纯单实例路径（无并发、无手工账本注入、无第二实例）：
  阶段 A（重启前）：T0 注册基链 → T1 正常 fresh 删除（手术成功，
    账本自然记入标记 M）。此时本地记录与账本一致。
  [外部重启 API 进程：注册表清空，http/redis 账本状态保留]
  阶段 C（重启后）：T0' 同 sid 重新注册基链（链里没有 M 的内容）
    → T2 再携 M → 分类：M 不在本地记录、M 在账本（重启前写入）
    → 追平候选 → M 定位在基链之外 → span 越界。
    原版 flow：ValueError: bad span；修复版：beyond guard region
    跳过留痕 + 请求 200。

这就是生产"单实例也报错"的确定性解释之一：只要账本后端是
http/redis（与引擎实例数无关），API 进程重启/发布/崩溃恢复后，
客户端携带旧标记即触发。memory 账本随进程消亡，此路径不适用。

用法（shell 编排，两阶段之间重启 serve）:
  python3 test_single_instance_restart.py --phase a --sid sir-XXX
  # ... restart serve (http/redis ledger kept) ...
  python3 test_single_instance_restart.py --phase c --sid sir-XXX
退出码：0 = 阶段跑通（越界与否由服务器日志 grep 断言）。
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
SCRATCH = ("重启便签：本段为单实例重启残留复现的待删除内容，"
           "需要足够长度以保证定位坐标落在基链之外，" * 6)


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
    ap.add_argument("--phase", choices=["a", "c"], required=True)
    ap.add_argument("--sid", required=True)
    args = ap.parse_args()
    BASE = args.base_url
    if not health():
        print("PRECONDITION FAIL: serve not ready")
        sys.exit(2)
    with open(os.path.join(BODIES, "t0_register.json"),
              encoding="utf-8") as f:
        t0_body = json.load(f)

    body = _copy.deepcopy(t0_body)
    body["session_id"] = args.sid
    body["messages"][0]["content"] = (
        body["messages"][0]["content"] or "") + f"\n[variant:{args.sid}]"
    body["max_tokens"] = 8

    # T0 / T0'：注册基链（两阶段渲染必须逐字节一致）
    st, r = chat(body)
    u = r.get("usage") or {}
    print(f"[T0 phase={args.phase}] HTTP {st} "
          f"prompt={u.get('prompt_tokens')}")
    if st != 200:
        print("ABORT: T0 failed")
        sys.exit(2)

    # T1 / T2：携 scratch 标记（idx5）+ 问句（idx6）
    del_body = _copy.deepcopy(body)
    del_body["messages"] = body["messages"] + [
        {"role": "user", "content": SCRATCH,
         "cache_control": {"type": "delete"}},
        {"role": "user", "content": "总结一下"}]
    st, r = chat(del_body)
    u = r.get("usage") or {}
    errs = u.get("edit_errors") or []
    marks = r.get("cache_marks") or {}
    tag = "T1 fresh" if args.phase == "a" else "T2 after-restart"
    print(f"[{tag}] HTTP {st} prompt={u.get('prompt_tokens')} "
          f"marks={marks} edit_errors={errs}")
    if args.phase == "a":
        if st != 200 or errs:
            print("ABORT: phase A needs a successful fresh deletion "
                  "(ledger must naturally contain the mark)")
            sys.exit(2)
        print("PHASE_A_DONE: mark in ledger; now restart serve, "
              "then run --phase c with same --sid")
    else:
        print("PHASE_C_DONE: 判据 grep 服务器日志")
        print("  原版 flow: 'bad span'；修复版: 'beyond guard region'")
    sys.exit(0)


if __name__ == "__main__":
    main()