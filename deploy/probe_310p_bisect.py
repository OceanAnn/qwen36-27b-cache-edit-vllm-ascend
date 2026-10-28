# -*- coding: utf-8 -*-
"""310P EngineCore 崩溃二分定位（ReshapeCacheOperation 流注册错误）。

三段递进，每段独立报告；引擎一旦崩溃后续段自然失败（连接拒绝），
由死亡位置定位责任层：
  Phase 1  纯原生：无任何扩展字段，3 轮递增前缀（prefix cache append +
           新块零填充模式——与 S3 崩溃请求同型的调度器输出）
  Phase 2  会话注册：cache_edit_id 贯穿 3 轮（物化/打标/链注册/行级注入，
           无删除、无手术）
  Phase 3  完整契约：注册 2 轮 → 删除轮 → 后继轮（S2→S3 复现路径）
"""
import json
import sys
import time
import urllib.error
import urllib.request

BASE = "http://localhost:8915"
MODEL = "qwen36-27b"
BIG = ("系统运维审计日志。设备 device-%d 于时段 T%d 报告：CPU 利用率 %d%%，"
       "内存余量 %dGB，磁盘 IO %dMB/s，网络入 %dMbps 出 %dMbps，进程表 %d 项，"
       "告警等级 %d。附带上下文：集群 %d 节点在网，租户 %d 个，配额水位 %d%%。")


def chat(body, timeout=300):
    rq = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(rq, timeout=timeout) as r:
            j = json.loads(r.read())
            u = j.get("usage") or {}
            return 200, u.get("prompt_tokens"), u.get("cached_tokens"), \
                round(time.time() - t0, 1)
    except urllib.error.HTTPError as e:
        try:
            detail = e.read().decode("utf-8", "replace")[:150]
        except Exception:
            detail = ""
        return e.code, None, None, detail
    except Exception as e:
        return -1, None, None, repr(e)[:150]


def phase(name, sid=None):
    print(f"== {name} ==", flush=True)
    msgs = [{"role": "user", "content":
             " ".join(BIG % (i, i, 30 + i, 400 - i, 100 + i, 50 + i,
                             40 + i, 800 + i, i % 5, 16, i, 70)
                      for i in range(40))}]
    body = {"model": MODEL, "messages": msgs, "max_tokens": 8,
            "temperature": 0}
    if sid:
        body["cache_edit_id"] = sid
    st, pt, cached, extra = chat(body)
    print(f"  turn1: {st} pt={pt} cached={cached} {extra}", flush=True)
    if st != 200:
        return False
    msgs.append({"role": "assistant", "content": "已收到首轮审计数据。"})
    msgs.append({"role": "user", "content":
                 " ".join(BIG % (i + 50, i, 30 + i, 400 - i, 100 + i,
                                 50 + i, 40 + i, 800 + i, i % 5, 16, i, 70)
                          for i in range(40)) + " 继续汇总。"})
    st, pt, cached, extra = chat(body)
    print(f"  turn2: {st} pt={pt} cached={cached} {extra}", flush=True)
    if st != 200:
        return False
    msgs.append({"role": "assistant", "content": "汇总完成。"})
    msgs.append({"role": "user", "content": "给出最终结论。"})
    st, pt, cached, extra = chat(body)
    print(f"  turn3: {st} pt={pt} cached={cached} {extra}", flush=True)
    return st == 200


def phase3():
    print("== Phase 3: 会话 + 删除 + 后继轮 ==", flush=True)
    sid = "bisect-p3"
    tool_result = " ".join(BIG % (i, i, 30 + i, 400 - i, 100 + i, 50 + i,
                                  40 + i, 800 + i, i % 5, 16, i, 70)
                            for i in range(60))
    msgs = [
        {"role": "user", "content": "查询设备告警详情。"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_b1", "type": "function",
             "function": {"name": "query_alerts",
                          "arguments": json.dumps({"site": "all"})}}]},
        {"role": "tool", "tool_call_id": "call_b1", "content": tool_result},
        {"role": "user", "content": "总结。"},
    ]
    body = {"model": MODEL, "cache_edit_id": sid, "messages": msgs,
            "max_tokens": 8, "temperature": 0}
    st, pt, cached, extra = chat(body)
    print(f"  reg1: {st} pt={pt} cached={cached} {extra}", flush=True)
    if st != 200:
        return False
    # 删除轮（先答后删：本轮生成后执行手术）
    body["cache_edits"] = [{"type": "delete",
                            "cache_reference": "call_b1"}]
    st, pt, cached, extra = chat(body)
    print(f"  del : {st} pt={pt} cached={cached} {extra}", flush=True)
    if st != 200:
        return False
    # 后继轮（S3 型：前缀命中 + 新块 —— 崩溃复现点）
    body.pop("cache_edits", None)
    msgs.append({"role": "assistant", "content": "已删除该结果。"})
    msgs.append({"role": "user", "content": "现在还有哪些告警？重新概括。"})
    st, pt, cached, extra = chat(body)
    print(f"  next: {st} pt={pt} cached={cached} {extra}", flush=True)
    return st == 200


ok1 = phase("Phase 1: 纯原生递增前缀（无扩展字段）")
ok2 = phase("Phase 2: 会话注册 3 轮（无删除）", sid="bisect-p2") if ok1 \
    else None
ok3 = phase3() if ok2 else None
print(f"\nRESULT: P1={'OK' if ok1 else 'CRASH'} "
      f"P2={'OK' if ok2 else ('CRASH' if ok2 is not None else 'skip')} "
      f"P3={'OK' if ok3 else ('CRASH' if ok3 is not None else 'skip')}",
      flush=True)
sys.exit(0 if ok3 else 1)
