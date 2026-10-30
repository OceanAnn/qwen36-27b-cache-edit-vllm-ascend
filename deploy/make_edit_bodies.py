# -*- coding: utf-8 -*-
"""生成手工验证 cache-edit 的 4 个请求 body（纯 JSON，curl 直调，流式）。

用法：python make_edit_bodies.py  → 在本目录 edit_bodies/ 下产出：
  t0_register.json   注册轮（无标记）
  t1_delete.json     删除轮（tool 消息[3] 打 cache_control:{"type":"delete"}）
  t2_next.json       下一轮（标记随行 + 固定 assistant 回复 + 新问题）
  t3_resend.json     重发轮（与 t2 完全相同——验证幂等与命中恢复）

全部带 stream:true + stream_options.include_usage（usage 在 SSE 尾帧，
服务端本就无条件发送 usage 尾帧，include_usage 只是 OpenAI 协议声明）。
要非流式：删掉这两个字段即可（usage 数字完全相同）。
assistant 回复用固定文本（观测 KV/block 变化不需要真实生成内容）。
sid 固定 manual-edit-demo-s：重跑整个序列前先 POST /v1/cache/reset，
并把 4 个 json 的 session_id 换成新值（账本记得旧 sid 已删——
T1 会显示 caught_up 而非 fresh，那是多实例幂等的正确行为）。
"""
import json
import os

MODEL = "qwen36-27b"
SID = "manual-edit-demo-s"

# 删除目标：tool 结果 ~4.4K token（消息下标 3）
BIG = "".join(
    f"terminal row {i:03d}: online status ok, load {'x' * 40}, "
    f"latency fine, uptime {'y' * 30}, session stable\n"
    for i in range(120))
# 存活段：普通 user 消息 ~4.4K token（保证删除后链仍跨多块，命中可观测）
TAIL = "".join(
    f"analysis record {i:03d}: baseline metric with indexed fields "
    f"and per-site aggregates for the operations team\n"
    for i in range(120))

BASE_MSGS = [
    {"role": "system", "content": "你是简洁的测试助手。"},
    {"role": "user", "content": "查询终端状态"},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_001", "type": "function",
         "function": {"name": "query",
                      "arguments": json.dumps({"k": "vip"}, ensure_ascii=False)}}]},
    {"role": "tool", "tool_call_id": "call_001", "content": BIG},
    {"role": "user", "content": TAIL},
]


def body(msgs):
    return {"model": MODEL, "session_id": SID, "messages": msgs,
            "max_tokens": 8, "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}


def marked(msgs):
    out = json.loads(json.dumps(msgs))
    out[3]["cache_control"] = {"type": "delete"}      # 位置键 = "3"（消息下标）
    return out


T0 = body(BASE_MSGS)
T1 = body(marked(BASE_MSGS) + [{"role": "user", "content": "总结一下"}])
T2 = body(marked(BASE_MSGS) + [
    {"role": "user", "content": "总结一下"},
    {"role": "assistant", "content": "已总结。"},
    {"role": "user", "content": "还有什么"}])
T3 = T2

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "edit_bodies")
os.makedirs(OUT, exist_ok=True)
for name, b in (("t0_register.json", T0), ("t1_delete.json", T1),
                ("t2_next.json", T2), ("t3_resend.json", T3)):
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as fh:
        json.dump(b, fh, ensure_ascii=False, indent=1)
    print(f"wrote {name}  ({os.path.getsize(os.path.join(OUT, name))} bytes)")
print(f"\nsid = {SID}（重跑前先 POST /v1/cache/reset）")
