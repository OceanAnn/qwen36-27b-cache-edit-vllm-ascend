# -*- coding: utf-8 -*-
"""Qwen3.6 chat template 的 enable_thinking 行为探针。"""
from transformers import AutoTokenizer

TOK = AutoTokenizer.from_pretrained(
    "/models/Qwen3.6-27B", trust_remote_code=True)
msgs = [{"role": "user", "content": "hi"}]

for kwargs in ({}, {"enable_thinking": False}, {"enable_thinking": True}):
    t = TOK.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, **kwargs)
    tail = t[-90:]
    print(f"kwargs={kwargs}: tail={tail!r}")
