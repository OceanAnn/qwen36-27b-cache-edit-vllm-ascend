# SPDX-License-Identifier: Apache-2.0
"""compare_answers / parse_calls：A/B 回答对比（tool_call 闭合格式/未闭合
格式/参数归一化/文本相似度）。"""
from precision_test import compare_answers, parse_calls


class TestParseCalls:
    def test_closed_tool_call(self):
        text = '<tool_call>{"name": "f", "arguments": {"a": 1}}</tool_call>'
        calls = parse_calls(text)
        assert len(calls) == 1
        assert calls[0]["name"] == "f"
        assert calls[0]["arguments"] == {"a": 1}

    def test_unclosed_tool_call(self):
        # 实测 Qwen3.6 工具调用响应常以 EOS 结束、无 </tool_call>
        text = '<tool_call>{"name": "f", "arguments": {"a": 1}}'
        calls = parse_calls(text)
        assert len(calls) == 1
        assert calls[0]["name"] == "f"

    def test_multiple_calls(self):
        text = ('<tool_call>{"name": "f1", "arguments": {}}</tool_call>'
                '<tool_call>{"name": "f2", "arguments": {}}</tool_call>')
        assert [c["name"] for c in parse_calls(text)] == ["f1", "f2"]

    def test_no_call(self):
        assert parse_calls("普通文本回答") == []
        assert parse_calls("") == []

    def test_malformed_json_falls_back_raw(self):
        # JSON 解析失败：保留原始片段
        calls = parse_calls('<tool_call>{not json}</tool_call>')
        assert len(calls) == 1
        assert calls[0]["name"] is None


class TestCompareAnswers:
    def test_tool_call_match(self):
        a = '<tool_call>{"name": "f", "arguments": {"x": 1}}</tool_call>'
        b = '<tool_call>{"name": "f", "arguments": {"x": 1}}</tool_call>'
        r = compare_answers(a, b)
        assert r["kind"] == "tool_call"
        assert r["names_match"] and r["args_match"]

    def test_tool_call_name_mismatch(self):
        a = '<tool_call>{"name": "f1", "arguments": {}}</tool_call>'
        b = '<tool_call>{"name": "f2", "arguments": {}}</tool_call>'
        r = compare_answers(a, b)
        assert not r["names_match"]
        assert not r["args_match"]

    def test_args_key_order_normalized(self):
        # 参数键序无关（sort_keys 归一化）
        a = '<tool_call>{"name": "f", "arguments": {"x": 1, "y": 2}}</tool_call>'
        b = '<tool_call>{"name": "f", "arguments": {"y": 2, "x": 1}}</tool_call>'
        r = compare_answers(a, b)
        assert r["args_match"]

    def test_text_similarity_identical(self):
        r = compare_answers("回答内容一致", "回答内容一致")
        assert r["kind"] == "text"
        assert r["similarity"] == 1.0

    def test_text_similarity_partial(self):
        r = compare_answers("华东 7460.1 万", "华东 7460.2 万")
        assert r["kind"] == "text"
        assert 0.5 < r["similarity"] < 1.0

    def test_mixed_call_vs_text(self):
        # 一方 tool_call 一方纯文本：kind=tool_call，names 不匹配
        a = '<tool_call>{"name": "f", "arguments": {}}</tool_call>'
        r = compare_answers(a, "文本回答")
        assert r["kind"] == "tool_call"
        assert not r["names_match"]
