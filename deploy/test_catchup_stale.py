#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""陈旧视图 catchup：确定性复现 bad span ValueError（多并发新报错）。

单实例复现（不依赖双实例环境）：手工向共享账本 append 标记 = 精确
模拟"另一实例已删除过该消息"（多副本下负载均衡打散同会话请求产生的
状态，与真实场景逐位一致：账本有、本地注册表无、本地链落后）。

机制：_catchup 的"坐标同源"假设（本地链 append-only 为当前渲染前缀）
在本地视图滞后时破产——客户端携带的标记（账本有、本地无）定位到
本地链之外 → 引擎 _validate_spans 拒绝：
    ValueError: bad span (S, E): expected 0 < start < end <= len(chain)

前置：serve 以 CACHE_EDIT_LEDGER_BACKEND=http 启动（URL 指向
ledger_server.py，缺省 8930）；单/双实例配方均可。

场景：
  T0 → serve 注册基链（本地视图定格；max_tokens 拉长答案制造越界余量）
  LEDGER 注入：POST /ledger/{sid}/append {"positions": ["6"]}
       （消息级标记键 = str(msg_idx)；T2 里 scratch 排第 6 位）
  T2 → serve 携完整历史 + scratch（idx 6）标记 + 新问句：
       标记 "6" 账本有、本地无 → catchup 候选；scratch 内容定位
       超出本地链（T0 链尾之后有 T0 答案 + scratch）→
       - 原版 flow：引擎 ValueError（/tmp/vllm_serve.log）+
         "catchup failed -> full prefill"，请求仍 200（正确性无损）
       - 修复 flow：链外 span 跳过留痕（"beyond guard region"），
         请求 200，无引擎报错

判定（脚本内）：T0/T2 全 200、T2 无 edit_errors。
日志断言（服务器侧 grep）：
  原版 → grep 'bad span' /tmp/vllm_serve.log ≥1 且 'catchup failed'
  修复 → grep 'beyond guard region'（无 'bad span'）

用法：
  python3 test_catchup_stale.py [--base-url http://localhost:8915]
      [--ledger http://localhost:8930]
退出码：0 = 场景跑通；2 = 前置不符。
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
LEDGER = "http://localhost:8930"
HERE = os.path.dirname(os.path.abspath(__file__))
BODIES = os.path.join(HERE, "edit_bodies")
NONCE = str(int(time.time()))
SCRATCH = (f"临时便签 {NONCE}：本段为待删除的陈旧视图追平复现内容，"
           "包含足够多的文字以保证 token 数量与链尾越界余量，" * 6)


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


def ledger_append(sid, positions):
    req = urllib.request.Request(
        f"{LEDGER}/ledger/{sid}/append",
        data=json.dumps({"positions": positions}).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read())


def health():
    try:
        with urllib.request.urlopen(
                BASE + "/v1/cache/edit/health", timeout=10) as r:
            return json.loads(r.read()).get("ok") is True
    except Exception:
        return False


def ptok(r):
    return (r.get("usage") or {}).get("prompt_tokens")


def errs(r):
    return ((r.get("usage") or {}).get("edit_errors")
            or r.get("edit_errors") or [])


def main():
    global BASE, LEDGER
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=BASE)
    ap.add_argument("--ledger", default=LEDGER)
    args = ap.parse_args()
    BASE, LEDGER = args.base_url, args.ledger

    if not health():
        print("PRECONDITION FAIL: serve not ready")
        sys.exit(2)
    with open(os.path.join(BODIES, "t0_register.json"),
              encoding="utf-8") as f:
        t0_body = json.load(f)

    sid = f"cstale-{NONCE}"
    body = _copy.deepcopy(t0_body)
    body["session_id"] = sid
    body["messages"][0]["content"] = (
        body["messages"][0]["content"] or "") + f"\n[variant:{sid}]"

    # ---- T0：注册基链（本地视图定格；max_tokens 拉长答案制造余量）----
    body["max_tokens"] = 64
    st, r = chat(body)
    ans0 = (((r.get("choices") or [{}])[0].get("message") or {})
            .get("content") or "")
    print(f"[T0] HTTP {st} prompt={ptok(r)} answer_len={len(ans0)}")
    if st != 200:
        print("ABORT: T0 failed")
        sys.exit(2)

    # ---- 账本注入：模拟他实例已删除 scratch 消息（键=消息索引 "6"）----
    try:
        rec = ledger_append(sid, ["6"])
        print(f"[LEDGER] injected positions=['6'] -> {rec}")
    except Exception as e:
        print(f"ABORT: ledger append failed: {e!r}")
        sys.exit(2)

    # ---- T2：完整历史 + scratch（idx 6）标记 + 新问句 → 陈旧视图追平 ----
    t2 = _copy.deepcopy(body)
    t2["messages"] = body["messages"] + [
        {"role": "assistant", "content": ans0},
        {"role": "user", "content": SCRATCH,
         "cache_control": {"type": "delete"}},
        {"role": "user", "content": "总结一下"}]
    t2["max_tokens"] = 8
    st, r = chat(t2)
    print(f"[T2] HTTP {st} prompt={ptok(r)} edit_errors={errs(r)}")
    if st != 200 or errs(r):
        print("\nCATCHUP_STALE_SCENARIO: UNEXPECTED")
        sys.exit(1)

    print("\nCATCHUP_STALE_SCENARIO: OK (all 200, no edit_errors)")
    print("原版判据: grep 'bad span' /tmp/vllm_serve.log → ValueError + "
          "'catchup failed'")
    print("修复判据: grep 'beyond guard region' /tmp/vllm_serve.log（无 "
          "'bad span'）")
    sys.exit(0)


if __name__ == "__main__":
    main()
