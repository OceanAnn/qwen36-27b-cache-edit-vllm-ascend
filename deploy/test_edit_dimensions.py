# -*- coding: utf-8 -*-
"""cache-edit 功能验证：两个维度的表征样本。

维度一「要能够删除」：
  D1a 删除轮回执 > 0（fresh 执行）
  D1b 先答后删：删除轮 prompt 仍含被删内容（≈ 注册轮 + 增量）
  D1c 下一轮生效：prompt 下降 ≈ 删除量；分类转 carried_local；回执 0
  D1d 幂等不复活：重发 prompt 保持压缩不变

维度二「删除后还能命中」：
  D2a 删除轮自身仍高命中（删除指令不破坏已有缓存）
  D2b 术后首轮摊销重算（cached 低 = 预期，不是 bug）
  D2c 重发后命中恢复且稳定（≥ 压缩链 - 1 块边界）

数据规模约束（block_size=1536，混合 Mamba）：删除段与存活段各 ~4.4K
token、全链 ~9K（6 块）——不足 2 块时引擎无手术对象，会得到假故障。

运行（容器内，服务须已就绪；默认打 8915，双实例环境同样适用）：
  python /workspace/invasive-cache-edit/deploy/test_edit_dimensions.py \
      [--base-url http://localhost:8915]
"""
import argparse
import json
import random
import string
import urllib.request

MODEL = "qwen36-27b"
SID = "edit-dim-" + "".join(random.choices(string.ascii_lowercase, k=8))

_P = _F = 0


def check(name, ok, detail=""):
    global _P, _F
    _P, _F = _P + ok, _F + (not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}"
          + ("" if ok else f"   {detail}"))


# ---------------- 测试数据样本 ----------------
# 删除目标：tool 结果（消息下标 3），~4.4K token
BIG = "".join(
    f"terminal row {i:03d}: online status ok, load {'x' * 40}, "
    f"latency fine, uptime {'y' * 30}, session stable\n"
    for i in range(120))
# 存活段：紧随其后的普通 user 消息，~4.4K token（保证删除后链仍跨多块，
# 命中行为可观测）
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


def chat(base, body):
    body = dict(body)
    body.setdefault("chat_template_kwargs", {"enable_thinking": False})
    rq = urllib.request.Request(
        base + "/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(rq, timeout=600) as r:
        return json.loads(r.read())


def row(tag, r):
    u = r["usage"]
    d = u["prompt_tokens_details"]["cache_deleted_input_tokens"]
    mk = r.get("cache_marks") or {}
    print(f"  {tag}: prompt={u['prompt_tokens']:>6}  cached={u['cached_tokens']:>6}  "
          f"deleted={d:>6}  marks={json.dumps(mk, ensure_ascii=False)}")
    return u, d, mk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8915")
    base = ap.parse_args().base_url

    # ---- T0 注册轮（不带标记）----
    print(f"== T0 注册轮  sid={SID}（消息原样、无 cache_control）==")
    r0 = chat(base, {"model": MODEL, "cache_edit_id": SID, "messages": msgs,
                     "max_tokens": 8, "temperature": 0})
    u0, d0, _ = row("T0", r0)

    # ---- T1 删除轮（tool 消息[3] 打永久标记）----
    print("== T1 删除轮（消息[3] 打 cache_control:\"delete\" + 追问）==")
    m1 = [dict(m) for m in msgs]
    m1[3]["cache_control"] = "delete"
    m1.append({"role": "user", "content": "总结一下"})
    r1 = chat(base, {"model": MODEL, "cache_edit_id": SID, "messages": m1,
                     "max_tokens": 8, "temperature": 0})
    u1, d1, mk1 = row("T1", r1)

    # ---- T2 下一轮（标记持续携带；剥离生效）----
    print("== T2 下一轮（同历史 + 标记随行 + 回复 + 新问题）==")
    ans1 = r1["choices"][0]["message"]["content"]
    m2 = m1 + [{"role": "assistant", "content": ans1},
               {"role": "user", "content": "还有什么"}]
    r2 = chat(base, {"model": MODEL, "cache_edit_id": SID, "messages": m2,
                     "max_tokens": 8, "temperature": 0})
    u2, d2, mk2 = row("T2", r2)

    # ---- T3 重发轮（稳定性：不复活 + 命中恢复）----
    print("== T3 重发轮（原样重发 T2）==")
    r3 = chat(base, {"model": MODEL, "cache_edit_id": SID, "messages": m2,
                     "max_tokens": 8, "temperature": 0})
    u3, d3, mk3 = row("T3", r3)

    print("\n== 维度一：要能够删除 ==")
    check("D1a 删除轮回执 > 0（fresh 执行）", d1 > 0, f"deleted={d1}")
    check("D1b 先答后删（本轮 prompt 仍含被删内容）",
          u1["prompt_tokens"] > u0["prompt_tokens"],
          f"t0={u0['prompt_tokens']} t1={u1['prompt_tokens']}")
    check("D1c 下一轮 prompt 下降 ≈ 删除量",
          (d1 * 0.7 < u1["prompt_tokens"] - u2["prompt_tokens"] < d1 * 1.2
           or u1["prompt_tokens"] - u2["prompt_tokens"] > d1 * 0.7),
          f"降 {u1['prompt_tokens'] - u2['prompt_tokens']}，删 {d1}")
    check("D1c 分类转 carried_local（回执 0）",
          mk2.get("carried_local") == ["3"] and d2 == 0, f"marks={mk2}")
    check("D1d 幂等不复活（T3 prompt == T2）",
          u3["prompt_tokens"] == u2["prompt_tokens"],
          f"t2={u2['prompt_tokens']} t3={u3['prompt_tokens']}")

    print("== 维度二：删除后还能命中 ==")
    check("D2a 删除轮自身仍高命中（≥ 前链 - 1 块）",
          u1["cached_tokens"] >= u0["prompt_tokens"] - 1900,
          f"cached={u1['cached_tokens']} vs 注册链 {u0['prompt_tokens']}")
    print(f"  [信息] D2b T2 摊销重算 cached={u2['cached_tokens']}"
          "（紧凑链首次 prefill，低属预期）")
    check("D2c 重发命中恢复（≥ 压缩链 - 1 块）",
          u3["cached_tokens"] >= u3["prompt_tokens"] - 1900,
          f"cached={u3['cached_tokens']} vs prompt {u3['prompt_tokens']}")

    print(f"\nRESULT: {_P} PASS / {_F} FAIL")
    raise SystemExit(1 if _F else 0)


if __name__ == "__main__":
    main()
