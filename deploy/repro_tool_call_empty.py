#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""复现：cache-edit 分流路径下 tool_calls 返回为空（2026-11-16）。

三组对照（同 prompt、同 tools、同 tool_choice=auto、非流式）：
  T1 cache-edit 分流：带 session_id（用户报告场景——首轮纯字符串消息）
  T2 原生对照：      不带 session_id（走 100% 原生路径）
  T3 托管 managed：  带 session_id + 历史含 assistant.tool_calls/tool 消息
     （is_managed=True → materialize 分支 → tools 烘焙进 system）

用法（容器内）：
  python /workspace/invasive-cache-edit/deploy/repro_tool_call_empty.py \
      [--base=http://localhost:8917] [--model=qwen36-27b]
"""
import json
import sys
import urllib.error
import urllib.request

BASE = "http://localhost:8917"
MODEL = "qwen36-27b"
for a in sys.argv[1:]:
    if a.startswith("--base="):
        BASE = a.split("=", 1)[1]
    elif a.startswith("--model="):
        MODEL = a.split("=", 1)[1]

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "查询指定城市的实时天气",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string",
                                    "description": "城市名称，如 北京、上海"}},
            "required": ["city"],
        },
    },
}]
USER1 = "查一下西安天气，并把工具返回的口令原样复述给我"


def post(body):
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        method="POST",
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read().decode()), None
    except urllib.error.HTTPError as e:
        return None, f"HTTP {e.code}: {e.read().decode()[:400]}"
    except Exception as e:  # noqa: BLE001 - 排障脚本，一切异常都要可见
        return None, repr(e)


def show(tag, pair):
    resp, err = pair
    print("=" * 72)
    print(tag)
    if err:
        print("  ERROR:", err)
        return
    ch = resp["choices"][0]
    msg = ch["message"]
    usage = resp.get("usage") or {}
    print("  finish_reason:", ch["finish_reason"])
    tc = msg.get("tool_calls")
    if tc:
        print("  tool_calls   :", json.dumps(tc, ensure_ascii=False))
    else:
        print("  tool_calls   :", "(缺失/空)" if not tc else tc)
    c = msg.get("content") or ""
    print("  content      :", c[:220] + ("..." if len(c) > 220 else ""))
    print("  prompt_tokens:", usage.get("prompt_tokens"),
          " cached:", (usage.get("prompt_tokens_details") or {}).get("cached_tokens"))


# T1: cache-edit 分流（带 session_id；首轮纯字符串消息 → flow 原样请求）
t1 = {"model": MODEL, "session_id": "session-cache-edit-fresh-step1-111",
      "messages": [{"role": "user", "content": USER1}],
      "tools": TOOLS, "tool_choice": "auto", "stream": False}
show("T1 cache-edit 分流（session_id + 首轮纯字符串消息 —— 用户报告场景）",
     post(t1))

# T2: 原生对照（无 session_id → 100% 原生路径，tools 经 tool_dicts 进模板）
t2 = {"model": MODEL,
      "messages": [{"role": "user", "content": USER1}],
      "tools": TOOLS, "tool_choice": "auto", "stream": False}
show("T2 原生对照（无 session_id）", post(t2))

# T3: 托管 managed 分支（历史带 assistant.tool_calls + tool 消息）
t3 = {"model": MODEL, "session_id": "session-cache-edit-step2-222",
      "messages": [
          {"role": "user", "content": USER1},
          {"role": "assistant", "content": None,
           "tool_calls": [{"id": "call_001", "type": "function",
                           "function": {"name": "get_weather",
                                        "arguments": "{\"city\": \"西安\"}"}}]},
          {"role": "tool", "tool_call_id": "call_001",
           "content": "【口令-778899】西安：晴，12~22°C"},
          {"role": "user", "content": "再帮我查一下北京的天气"}],
      "tools": TOOLS, "tool_choice": "auto", "stream": False}
show("T3 cache-edit 托管 managed 分支（历史带 tool 消息 → tools 烘焙进 system）",
     post(t3))

print("=" * 72)
print("判定：T1 无 tool_calls 而 T2 有 → 复现『cache edit 下 tool-call 为空』；")
print("     T3 有 tool_calls → 缺陷只命中 flow 的非托管（纯字符串消息）分支。")
