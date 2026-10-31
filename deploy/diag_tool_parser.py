#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""qwen3_xml parser × 两条管线的工具调用链路对照（需 serve 带
QWEN36_TOOL_PARSER=qwen3_xml 启动）。

对照问题：tool_parser 只在【输出侧】解析模型生成的文本；物化只在
【输入侧】渲染历史。开了 qwen3_xml 后——
  ① 原生管线（无 session_id）：历史被模板渲染成 XML 方言 + tools
     区块自带 XML 输出教程 → 模型输出 XML → parser 解析成功？
  ② 托管管线（带 session_id）：历史被物化渲染成 hermes JSON 方言 +
     tools 烘焙无格式指示 → 模型输出什么形态？响应里有没有 tool_calls？
     （注：托管路径的响应组装不经过 vLLM 的输出 parser——content 恒为
      原始生成文本，finish_reason 恒为 stop。）

用法（容器内，serve 已就绪）：
  python3 diag_tool_parser.py [--base-url http://localhost:8915]
"""
import argparse
import json
import urllib.request

BASE = "http://localhost:8915"
MODEL = "qwen36-27b"

TOOLS = [{"type": "function", "function": {
    "name": "query", "description": "查询终端状态",
    "parameters": {"type": "object",
                   "properties": {"k": {"type": "string"}},
                   "required": ["k"]}}}]

MSGS = [
    {"role": "system", "content": "你是测试助手，用工具查终端。"},
    {"role": "user", "content": "查询终端状态"},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_001", "type": "function",
         "function": {"name": "query",
                      "arguments": "{\"k\": \"vip\"}"}}]},
    {"role": "tool", "tool_call_id": "call_001",
     "content": "terminal row 000: online status ok, load normal, "
                "uptime 3h, session stable"},
    {"role": "user", "content": "再查一次终端状态"},
]


def post(body):
    req = urllib.request.Request(
        BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def show(tag, r):
    ch = (r.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    print(f"--- {tag} ---")
    print(f"  finish_reason : {ch.get('finish_reason')}")
    print(f"  tool_calls    : "
          f"{json.dumps(msg.get('tool_calls'), ensure_ascii=False)}")
    print(f"  content[:300] : {repr((msg.get('content') or '')[:300])}")
    u = r.get("usage") or {}
    print(f"  usage: prompt={u.get('prompt_tokens')} "
          f"completion={u.get('completion_tokens')}")
    print()


def main():
    global BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=BASE)
    args = ap.parse_args()
    BASE = args.base_url

    base = {"model": MODEL, "messages": MSGS, "tools": TOOLS,
            "max_tokens": 128, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}

    print("== ① 原生管线（无 session_id）× qwen3_xml ==")
    show("原生", post(dict(base)))

    print("== ② 托管管线（session_id=xml-managed）× qwen3_xml ==")
    r = post(dict(base, session_id="xml-managed"))
    show("托管", r)

    print("== ②b 托管管线重发（第二轮，历史同上） ==")
    show("托管2", post(dict(base, session_id="xml-managed")))


if __name__ == "__main__":
    main()
