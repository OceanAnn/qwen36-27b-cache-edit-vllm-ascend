#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""静态诊断：flow.py `_effective_prompt` 非托管分支的 tools 丢失（CPU 即可跑）。

flow.py 的非托管分支等价于：
    tok.apply_chat_template(messages, tokenize=False,
                            add_generation_prompt=True, **ctk)   # ← 无 tools！
原生路径等价于额外传 tools=tool_dicts（renderers/online_renderer.py::render_chat
→ preprocess_chat(tool_dicts=...) → chat_template_kwargs["tools"]）。

本脚本在 CPU 层面直接渲染两种口径并对比 token 数，证明：
  - 非托管分支渲染结果不含 "# Tools" 前言（模型看不到工具定义 → 不会发起调用）
  - 原生口径渲染含 "# Tools" 前言

用法（容器内）：
  python /workspace/invasive-cache-edit/deploy/diag_render_tools.py \
      [--model=/models/Qwen3.6-27B]
"""
import sys

from transformers import AutoTokenizer

MODEL = "/models/Qwen3.6-27B"
for a in sys.argv[1:]:
    if a.startswith("--model="):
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
MSGS = [{"role": "user",
         "content": "查一下西安天气，并把工具返回的口令原样复述给我"}]

tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)

raw = tok.apply_chat_template(MSGS, tokenize=False,
                              add_generation_prompt=True)
wt = tok.apply_chat_template(MSGS, tokenize=False,
                             add_generation_prompt=True, tools=TOOLS)

raw_ids = tok.encode(raw, add_special_tokens=False)
wt_ids = tok.encode(wt, add_special_tokens=False)

print("非托管分支等价渲染（flow.py raw 分支，无 tools kwarg）:")
print("  tokens =", len(raw_ids), " 含 '# Tools' 前言:", "# Tools" in raw)
print("原生等价渲染（apply_chat_template(..., tools=TOOLS)）:")
print("  tokens =", len(wt_ids), " 含 '# Tools' 前言:", "# Tools" in wt)
print("差值（被丢掉的 tools 前言）=", len(wt_ids) - len(raw_ids), "tokens")
print()
print("raw 渲染前 300 字符：")
print(repr(raw[:300]))
print()
print("with-tools 渲染前 300 字符：")
print(repr(wt[:300]))
