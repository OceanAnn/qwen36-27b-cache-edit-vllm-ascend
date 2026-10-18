# -*- coding: utf-8 -*-
"""首字/增量影响探针：cache edit 对 TTFT 与增量速度的影响。

同一段历史（~5200 tok，两段 tool_result），流式生成，测：
  N  原生路径（无扩展字段，纯字符串消息，渲染等价）
  M0 托管首轮（物化+打标+全量计算）
  M1 托管命中轮（无删除——中间件稳态开销）
  D  托管删除轮（tombstone 手术计入 TTFT）
  R  删除后重发轮（块级替换 + 命中——替换开销）

口径：TTFT = 请求发出 → 首个含内容的增量帧；增量 = (末帧-首帧)/(帧数-1)
每形态 3 次取中位。输出对比表。

运行：BENCH_PORT=8915 python3 -X utf8 test_perf_overhead.py
"""
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request

BASE = f"http://localhost:{os.environ.get('BENCH_PORT', '8915')}"
GEN = 96
REPS = 3


def sse_chat(body, timeout=300):
    """流式 chat：返回 (st, usage, answer, ttft_s, inc_ms_per_tok, e2e_s)。"""
    body = dict(body)
    body["stream"] = True
    req = urllib.request.Request(
        BASE + "/v1/chat/completions", json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        return e.code, {}, "", 0, 0, 0
    if resp.status != 200:
        return resp.status, {}, "", 0, 0, 0
    ttft, last, chunks, answer, usage = None, None, 0, "", {}
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data: "):
            continue
        data = line[6:]
        if data == "[DONE]":
            break
        try:
            j = json.loads(data)
        except Exception:
            continue
        if j.get("usage"):
            usage = j["usage"]
        for ch in (j.get("choices") or []):
            delta = ch.get("delta") or {}
            piece = delta.get("content") or ""
            if piece:
                now = time.time() - t0          # 时延（非 epoch！）
                if ttft is None:
                    ttft = now
                last = now
                chunks += 1
                answer += piece
    e2e = time.time() - t0
    if ttft is None:
        return 502, usage, "", 0, 0, e2e
    inc = (last - ttft) * 1000 / max(1, chunks - 1)
    return 200, usage, answer, ttft, inc, e2e


def main():
    s1 = "[perf S1] 认证失败明细行，特征数字 9302571。 " * 260
    s2 = "[perf S2] 在线终端明细行，特征数字 4408135。 " * 260
    confirm = "数据入库。简短确认。"
    q = "在线终端数减去零还是多少？只回答数字。"

    # 结构化形态（托管）
    hist_struct = [
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_p1",
             "content": s1},
            {"type": "tool_result", "tool_use_id": "toolu_p2",
             "content": s2},
            {"type": "text", "text": confirm}]},
        {"role": "assistant", "content": "已确认。"},
        {"role": "user", "content": q}]
    # 字符串形态（原生；与物化渲染逐字一致：每块 + \\n）
    hist_plain = [
        {"role": "user", "content": s1 + "\n" + s2 + "\n" + confirm + "\n"},
        {"role": "assistant", "content": "已确认。"},
        {"role": "user", "content": q}]

    def run(tag, reps=REPS):
        out = []
        for _ in range(reps):
            st, u, a, ttft, inc, e2e = sse_chat(BODY(tag))
            out.append((st, ttft, inc, e2e,
                        (u.get("cached_tokens") or 0),
                        (u.get("prompt_tokens") or 0),
                        (u.get("cache_deleted_input_tokens") or 0),
                        len(a)))
            time.sleep(0.5)
        ok = [o for o in out if o[0] == 200]
        med = lambda i: statistics.median(o[i] for o in ok) if ok else 0
        print(f"  {tag:22} st={out[0][0]} n={len(ok)} "
              f"TTFT={med(1):.3f}s 增量={med(2):.1f}ms/tok "
              f"E2E={med(3):.2f}s cached={med(4):.0f}/{med(5):.0f} "
              f"del={med(6):.0f} chars={med(7):.0f}", flush=True)
        return {"ttft": med(1), "inc": med(2), "e2e": med(3),
                "cached": med(4), "prompt": med(5), "del": med(6)}

    sid_n = "pn-" + str(int(time.time()) % 100000)
    sid_m = "pm-" + str(int(time.time()) % 100000)
    sid_d = "pd-" + str(int(time.time()) % 100000)

    def BODY(tag):
        """按形态构造请求体。D/R 用独立会话（删除语义干净：
        预热注册全链 → 单次删除 → 重发替换）。"""
        if tag.startswith("N"):
            return {"model": "qwen36-27b", "messages": hist_plain,
                    "max_tokens": GEN, "temperature": 0,
                    "chat_template_kwargs": {"enable_thinking": False}}
        if tag.startswith("W"):      # D 会话预热（全链注册，无删除）
            return {"model": "qwen36-27b", "messages": hist_struct,
                    "max_tokens": GEN, "temperature": 0,
                    "session_id": sid_d,
                    "chat_template_kwargs": {"enable_thinking": False}}
        if tag.startswith("M"):
            return {"model": "qwen36-27b", "messages": hist_struct,
                    "max_tokens": GEN, "temperature": 0,
                    "session_id": sid_m,
                    "chat_template_kwargs": {"enable_thinking": False}}
        if tag.startswith("D"):
            return {"model": "qwen36-27b", "messages": hist_struct,
                    "max_tokens": GEN, "temperature": 0,
                    "session_id": sid_d, "tombstone": True,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "cache_edits": [{"type": "delete",
                                     "cache_reference": "toolu_p1",
                                     "summary": "260 行明细，失败码 20406"}]}
        # R：删除后重发（原样结构化历史，服务端替换）
        return {"model": "qwen36-27b", "messages": hist_struct,
                "max_tokens": GEN, "temperature": 0,
                "session_id": sid_d,
                "chat_template_kwargs": {"enable_thinking": False}}

    print("== TTFT/增量影响探针（流式，中位数 of %d 次）==" % REPS)
    n = run("N 原生")
    m0 = run("M0 托管首轮")
    m1 = run("M1 托管命中轮")
    m1b = run("M1 托管命中轮")           # 稳态复测
    run("W D会话预热")                   # 独立会话注册全链
    d = run("D 托管删除轮", reps=1)
    r = run("R 删除后重发轮")

    print("\n== 结论口径 ==")
    print(f"  中间件稳态开销（M1 vs N）: TTFT {m1b['ttft'] - n['ttft']:+.3f}s, "
          f"增量 {m1b['inc'] - n['inc']:+.2f}ms/tok")
    print(f"  删除手术代价（D vs M1）  : TTFT {d['ttft'] - m1b['ttft']:+.3f}s, "
          f"增量 {d['inc'] - m1b['inc']:+.2f}ms/tok")
    print(f"  替换开销（R vs M1）      : TTFT {r['ttft'] - m1b['ttft']:+.3f}s, "
          f"增量 {r['inc'] - m1b['inc']:+.2f}ms/tok")
    print(f"  命中验证: M1 cached={m1b['cached']:.0f}/{m1b['prompt']:.0f} "
          f"R cached={r['cached']:.0f}/{r['prompt']:.0f} "
          f"N cached={n['cached']:.0f}/{n['prompt']:.0f}")
    json.dump({"N": n, "M0": m0, "M1": m1, "M1b": m1b, "D": d, "R": r},
              open("results_perf_overhead.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("结果: results_perf_overhead.json")


if __name__ == "__main__":
    main()
