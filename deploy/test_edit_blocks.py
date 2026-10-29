# -*- coding: utf-8 -*-
"""edit 功能引擎侧物理证据：KV cache 块级前后对比（不经回执）。

观测面（GET /v1/cache/inspect → UTILITY 直通引擎 BlockPool）：
  sessions.<sid>.chain_tokens          会话链 token 数
  sessions.<sid>.engine_cached_blocks   该链当前占用的【完整块】数（物理证据）
  engine.hash_map_size                 前缀缓存哈希表项数
  engine.free_blocks                   FA 池空闲块队列长度

预期：
  edit 前（注册轮后）：链 7014 tok ≈ 4.6 块 → 引擎缓存 4 完整块
  edit 后（删除轮后）：链 ≈2590 tok ≈ 1.7 块 → 引擎缓存 1 完整块
  （旧链 4 块转为可逐出缓存条目，等 LRU 回收——free_blocks 短期不涨、
   npu-smi HBM 不动是正常现象：KV 池启动时已整池预分配）

运行（容器内；先 reset 本实例获得干净基线，只影响本实例）：
  python /workspace/invasive-cache-edit/deploy/test_edit_blocks.py \
      [--base-url http://localhost:8915]
"""
import argparse
import json
import random
import string
import urllib.request

MODEL = "qwen36-27b"
SID = "edit-blk-" + "".join(random.choices(string.ascii_lowercase, k=8))

_P = _F = 0


def check(name, ok, detail=""):
    global _P, _F
    _P, _F = _P + ok, _F + (not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}"
          + ("" if ok else f"   {detail}"))


def get(base, path):
    with urllib.request.urlopen(base + path, timeout=120) as r:
        return json.loads(r.read())


def post(base, path, body=None):
    rq = urllib.request.Request(
        base + path, method="POST",
        data=json.dumps(body or {}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(rq, timeout=120) as r:
        return json.loads(r.read())


def chat(base, body):
    body = dict(body)
    body.setdefault("chat_template_kwargs", {"enable_thinking": False})
    rq = urllib.request.Request(
        base + "/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(rq, timeout=600) as r:
        return json.loads(r.read())


def snap(base, tag):
    """引擎块级快照：本会话链 + 引擎池状态。"""
    ins = get(base, "/v1/cache/inspect")
    eng = ins.get("engine") or {}
    s = (ins.get("sessions") or {}).get(SID) or {}
    blk = s.get("engine_cached_blocks")
    ct = s.get("chain_tokens") or 0
    print(f"    [{tag}] chain={ct:>5} tok（{ct / 1536:.2f} 块）  "
          f"引擎缓存完整块={blk}  hash_map={eng.get('hash_map_size')}  "
          f"free_blocks={eng.get('free_blocks')}")
    return {"chain": ct, "blocks": blk, "hash": eng.get("hash_map_size"),
            "free": eng.get("free_blocks")}


# ---- 测试数据样本（同 test_edit_dimensions.py：删 4.4K + 存活 4.4K）----
BIG = "".join(
    f"terminal row {i:03d}: online status ok, load {'x' * 40}, "
    f"latency fine, uptime {'y' * 30}, session stable\n"
    for i in range(120))
TAIL = "".join(
    f"analysis record {i:03d}: baseline metric with indexed fields "
    f"and per-site aggregates for the operations team\n"
    for i in range(120))
msgs = [
    {"role": "system", "content": "你是简洁的测试助手。"},
    {"role": "user", "content": "查询终端状态"},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_001", "type": "function",
         "function": {"name": "query",
                      "arguments": json.dumps({"k": "vip"})}}]},
    {"role": "tool", "tool_call_id": "call_001", "content": BIG},
    {"role": "user", "content": TAIL},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8915")
    base = ap.parse_args().base_url

    print(f"== 基线：reset 本实例（引擎 prefix cache + 注册表清零；"
          f"账本不动）==  sid={SID}")
    post(base, "/v1/cache/reset")
    before = snap(base, "reset 后·干净池")

    print("== T0 注册轮（无标记，链入缓存）==")
    chat(base, {"model": MODEL, "cache_edit_id": SID, "messages": msgs,
                "max_tokens": 8, "temperature": 0})
    t0 = snap(base, "edit 前")

    print("== T1 删除轮（消息[3] 打 cache_control:\"delete\"）==")
    m1 = [dict(m) for m in msgs]
    m1[3]["cache_control"] = "delete"
    m1.append({"role": "user", "content": "总结一下"})
    r1 = chat(base, {"model": MODEL, "cache_edit_id": SID, "messages": m1,
                     "max_tokens": 8, "temperature": 0})
    d1 = r1["usage"]["prompt_tokens_details"]["cache_deleted_input_tokens"]
    t1 = snap(base, "edit 后（手术后）")

    print("== T2 下一轮（剥离生效，验证块级稳态）==")
    ans1 = r1["choices"][0]["message"]["content"]
    m2 = m1 + [{"role": "assistant", "content": ans1},
               {"role": "user", "content": "还有什么"}]
    chat(base, {"model": MODEL, "cache_edit_id": SID, "messages": m2,
                "max_tokens": 8, "temperature": 0})
    t2 = snap(base, "T2 后·稳态")

    print("\n== 引擎块级判定（物理证据，不经回执）==")
    check("B1 edit 前：链 ≥4 完整块在引擎缓存",
          (t0["blocks"] or 0) >= 4, f"blocks={t0['blocks']}")
    check("B2 edit 后：链 token 缩小 ≈ 被删原文长度",
          t0["chain"] - t1["chain"] >= 4000,
          f"{t0['chain']} -> {t1['chain']}（Δ {t0['chain'] - t1['chain']}，"
          f"删除量 {d1}）")
    check("B3 edit 后：链占用完整块数下降（4 -> 1）",
          (t1["blocks"] or 0) < (t0["blocks"] or 0),
          f"{t0['blocks']} -> {t1['blocks']}")
    check("B4 稳态不复活：T2 链不回涨",
          t2["chain"] <= t1["chain"] + 200,
          f"t1={t1['chain']} t2={t2['chain']}")
    check("B5 引擎注册了紧凑块（hash_map 增长）",
          (t1["hash"] or 0) > (t0["hash"] or 0),
          f"hash_map {t0['hash']} -> {t1['hash']}")
    print(f"  [信息] free_blocks {before['free']} -> {t0['free']} -> "
          f"{t1['free']} -> {t2['free']}（旧链块转可逐出条目等 LRU 回收，"
          "短期不涨是设计行为；npu-smi HBM 不动同理——KV 池启动时已整池预分配）")

    print(f"\nRESULT: {_P} PASS / {_F} FAIL")
    raise SystemExit(1 if _F else 0)


if __name__ == "__main__":
    main()
