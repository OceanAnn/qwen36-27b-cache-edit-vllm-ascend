# [RETIRED 2026-10-30] v1 契约（cache_labels/自动标签/内部块形态）测试——契约 v2（plugin-port-v2）下已退役。
替换：test_materialize_v2_parity.py（v2 vs 侵入式 + v1 git 基线对拍）。
# ——以下原内容保留作历史参考，勿在 v2 部署上运行。
# SPDX-License-Identifier: Apache-2.0
"""materialize OpenAI 原生分支对拍单测（cache-edit-openai-native）。

核心不变量：OpenAI 原生形态（role:"tool" / assistant.tool_calls / text_id
块级与消息级）经 normalize_openai 归一化后，与等价内部块形态经 materialize
产生**逐字节一致**的序列化输出与标签——两种客户端形态共享同一渲染链与
缓存链（对拍口径与 test_materialize_align.py 同级，防双实现漂移）。

运行：python test_materialize_openai.py（或 pytest test_materialize_openai.py）
"""
import json

from cache_edit_plugin.materialize import (
    is_managed, materialize, normalize_openai, normalize_tools)


def _anthropic_conv():
    """内部块形态基线（与 OpenAI 形态内容等价）。"""
    return [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "list vip users"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "checking"},
            {"type": "tool_use", "id": "call_001", "name": "query",
             "input": {"k": "vip"}},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call_001",
             "content": "RESULT_ROW_1\nRESULT_ROW_2"},
            {"type": "text", "text": "also check note"},
        ]},
        {"role": "assistant", "content": "done"},
    ]


def _openai_conv():
    """OpenAI 原生形态（内容等价）。"""
    return [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "list vip users"},
        {"role": "assistant", "content": "checking", "tool_calls": [
            {"id": "call_001", "type": "function",
             "function": {"name": "query",
                          "arguments": json.dumps({"k": "vip"})}},
        ]},
        {"role": "tool", "tool_call_id": "call_001",
         "content": "RESULT_ROW_1\nRESULT_ROW_2"},
        {"role": "user", "content": "also check note"},
        {"role": "assistant", "content": "done"},
    ]


def _mat(conv, **kw):
    return materialize(conv, **kw)


def _assert_eq(a, o, what):
    assert a == o, (
        f"{what} MISMATCH\n"
        f"  anthropic: {json.dumps(a, ensure_ascii=False, default=str)}\n"
        f"  openai   : {json.dumps(o, ensure_ascii=False, default=str)}")


def test_parity_basic():
    _assert_eq(_mat(_anthropic_conv()), _mat(_openai_conv()), "basic out")
    a_out, a_lb = _mat(_anthropic_conv())
    o_out, o_lb = _mat(_openai_conv())
    assert a_lb == o_lb, f"labels MISMATCH: {a_lb} vs {o_lb}"
    assert [lb["cache_reference"] for lb in o_lb] == ["call_001"]
    assert o_lb[0]["content"] == "RESULT_ROW_1\nRESULT_ROW_2\n"


def test_parity_subst_pure():
    subst = {"call_001": {"mode": "pure"}}
    a = _mat(_anthropic_conv(), substitutions=subst)
    o = _mat(_openai_conv(), substitutions=subst)
    _assert_eq(a, o, "subst-pure")
    out, _ = a
    merged = [m for m in out if m.get("role") == "user"][-1]
    assert merged["content"] == "also check note"


def test_parity_subst_tombstone():
    subst = {"call_001": {"mode": "tombstone",
                          "tombstone_text": "[deleted call_001]\n"}}
    a = _mat(_anthropic_conv(), substitutions=subst)
    o = _mat(_openai_conv(), substitutions=subst)
    _assert_eq(a, o, "subst-tombstone")
    out, _ = a
    merged = [m for m in out if m.get("role") == "user"][-1]
    assert merged["content"].startswith("[deleted call_001]\n")


def test_parity_assistant_content_none():
    a = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "c2", "name": "f", "input": {}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "c2", "content": "R2"}]},
        {"role": "assistant", "content": "ok"},
    ]
    o = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c2", "type": "function",
             "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c2", "content": "R2"},
        {"role": "assistant", "content": "ok"},
    ]
    _assert_eq(_mat(a), _mat(o), "content-none")
    # tool 消息后继为 assistant：独立成 user 消息
    o_out, _ = _mat(o)
    assert any(m.get("role") == "user" and m.get("content") == "R2"
              for m in o_out)


def test_parity_multi_tool_merge():
    a = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "c3", "name": "f", "input": {}},
            {"type": "tool_use", "id": "c4", "name": "g", "input": {}},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "c3", "content": "R3"},
            {"type": "tool_result", "tool_use_id": "c4", "content": "R4"},
            {"type": "text", "text": "next"},
        ]},
        {"role": "assistant", "content": "ok"},
    ]
    o = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c3", "type": "function",
             "function": {"name": "f", "arguments": "{}"}},
            {"id": "c4", "type": "function",
             "function": {"name": "g", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "c3", "content": "R3"},
        {"role": "tool", "tool_call_id": "c4", "content": "R4"},
        {"role": "user", "content": "next"},
        {"role": "assistant", "content": "ok"},
    ]
    _assert_eq(_mat(a), _mat(o), "multi-tool-merge")


def test_text_id_block_level():
    oai = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [
            {"type": "text", "text_id": "note_01", "text": "IMPORTANT NOTE"},
            {"type": "text", "text": "rest"},
        ]},
    ]
    internal = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "note_01",
             "content": "IMPORTANT NOTE"},
            {"type": "text", "text": "rest"},
        ]},
    ]
    _assert_eq(_mat(internal), _mat(oai), "text_id-block")
    out, lb = _mat(oai)
    assert [l["cache_reference"] for l in lb] == ["note_01"]
    assert lb[0]["content"] == "IMPORTANT NOTE\n"
    assert out[-1]["content"] == "IMPORTANT NOTE\nrest"


def test_text_id_message_level():
    oai = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "FULL TEXT", "text_id": "note_02"},
    ]
    internal = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "note_02",
             "content": "FULL TEXT"}]},
    ]
    _assert_eq(_mat(internal), _mat(oai), "text_id-message")


def test_text_id_subst():
    oai = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [
            {"type": "text", "text_id": "note_01", "text": "IMPORTANT NOTE"},
            {"type": "text", "text": "rest"},
        ]},
    ]
    out, _ = _mat(oai, substitutions={"note_01": {"mode": "pure"}})
    assert out[-1]["content"] == "rest"
    out, _ = _mat(oai, substitutions={
        "note_01": {"mode": "tombstone", "tombstone_text": "[gone]\n"}})
    assert out[-1]["content"] == "[gone]\nrest"


def test_tools_parity():
    claude = [{"name": "query", "description": "q",
               "input_schema": {"type": "object", "properties": {}}}]
    openai = [{"type": "function", "function": {
        "name": "query", "description": "q",
        "parameters": {"type": "object", "properties": {}}}}]
    a = _mat(_anthropic_conv(), tools=claude)
    o = _mat(_openai_conv(), tools=openai)
    _assert_eq(a, o, "tools-parity")
    assert normalize_tools(claude) == claude


def test_gates_and_idempotence():
    plain = [{"role": "user", "content": "hi"},
             {"role": "assistant", "content": "yo"}]
    assert not is_managed(plain)
    assert normalize_openai(plain) is plain
    assert is_managed(_openai_conv())
    n1 = normalize_openai(_openai_conv())
    assert normalize_openai(n1) == n1
    assert is_managed([{"role": "user", "content": "x", "text_id": "n"}])


def _expect_value_error(fn, what):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"expected ValueError for {what}")


def test_errors():
    _expect_value_error(
        lambda: _mat([{"role": "tool", "content": "x"}]),
        "tool without tool_call_id")
    _expect_value_error(
        lambda: _mat([{"role": "assistant", "tool_calls": [
            {"type": "function", "function": {"name": "f"}}]}]),
        "tool_calls entry missing id")
    _expect_value_error(
        lambda: _mat([{"role": "user", "content": [{"type": "text",
                                                   "text": "a"}],
                       "text_id": "n"}]),
        "message-level text_id with parts content")
    _expect_value_error(
        lambda: _mat([{"role": "user", "content": [
            {"type": "text", "text_id": "", "text": "a"}]}]),
        "empty text_id")
    _expect_value_error(
        lambda: _mat([{"role": "user", "content": [
            {"type": "image_url"}]}]),
        "non-text part")


def main():
    fns = [v for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
