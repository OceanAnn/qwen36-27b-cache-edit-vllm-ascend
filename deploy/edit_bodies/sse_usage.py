#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SSE 观测小工具：管道在 curl 后面。

打印内容增量（原样流出）+ usage 尾帧观测行（prompt/cached/deleted/marks）。
用法：
    curl -sN http://localhost:8915/v1/chat/completions \
      -H 'Content-Type: application/json' \
      -d @t0_register.json | python3 sse_usage.py
"""
import json
import sys

buf = ""
for line in sys.stdin:
    line = line.strip()
    if not line.startswith("data: ") or line == "data: [DONE]":
        continue
    d = json.loads(line[6:])
    ch = (d.get("choices") or [{}])[0]
    c = (ch.get("delta") or {}).get("content")
    if c:
        buf += c
        print(c, end="", flush=True)
    if d.get("usage"):
        u = d["usage"]
        pd = u.get("prompt_tokens_details") or {}
        print()
        print("usage: prompt=%s cached=%s deleted=%s marks=%s" % (
            u.get("prompt_tokens"), u.get("cached_tokens"),
            pd.get("cache_deleted_input_tokens"),
            {k: v for k, v in (d.get("cache_marks") or {}).items() if v}))
        print("reply:", repr(buf))
