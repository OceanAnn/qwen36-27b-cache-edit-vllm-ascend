#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""检查：0.25 tools pydantic 的 model_dump() 与 exclude_none 是否产生相同模板输入。"""
import json

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

body = {
    "model": "m",
    "messages": [{"role": "user", "content": "hi"}],
    "tools": [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询指定城市的实时天气",
            "parameters": {"type": "object",
                           "properties": {"city": {"type": "string",
                                                   "description": "城市名称"}},
                           "required": ["city"]},
        },
    }],
    "tool_choice": "auto",
}
req = ChatCompletionRequest.model_validate(body)
md = [t.model_dump() for t in req.tools]
en = [t.model_dump(exclude_none=True) for t in req.tools]
print("model_dump    :", json.dumps(md, ensure_ascii=False))
print("exclude_none  :", json.dumps(en, ensure_ascii=False))
print("identical     :", md == en)
