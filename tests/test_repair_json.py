# SPDX-License-Identifier: Apache-2.0
"""_repair_json / lenient_loads：伪 JSON 修复状态机（未转义引号/裸反斜杠/
内嵌 JSON guard/有界回溯）。"""
import json

from replay_trajectory import _repair_json, lenient_loads


def test_valid_json_untouched():
    line = '{"k": "v", "n": 3}'
    out, reals = _repair_json(line)
    assert out == line
    json.loads(out)


def test_unescaped_quote_in_value():
    # 字符串值内未转义引号（后跟汉字 → 判定字面量，转义）
    bad = '{"msg": "他说"你好"然后离开", "n": 1}'
    out, _ = _repair_json(bad)
    d = json.loads(out)
    assert d["msg"] == '他说"你好"然后离开'
    assert d["n"] == 1


def test_bare_backslash_escaped():
    # 非法转义（\z、\q 非 JSON escape）→ 双写转义，解析后保留字面反斜杠
    bad = '{"path": "C:\\znew\\qtable", "n": 1}'
    out, _ = _repair_json(bad)
    d = json.loads(out)
    assert d["path"] == "C:\\znew\\qtable"


def test_valid_escape_sequences_passthrough():
    # 合法 JSON escape（\n、\t）原样保留（按 JSON 语义解析）
    line = '{"path": "a\\nb\\tc", "n": 1}'
    out, _ = _repair_json(line)
    assert json.loads(out)["path"] == "a\nb\tc"


def test_normal_escapes_preserved():
    line = '{"k": "a\\"b\\\\c\\nd"}'
    out, _ = _repair_json(line)
    assert out == line


def test_embedded_json_guard():
    # 内嵌未闭合 JSON 的字符串体：'","key":"' 模式不得伪装成真终止符
    bad = ('{"content": "{"a": 1, "b": "x", "c": [1,2]}", "next": 2}')
    out, _ = _repair_json(bad)
    d = json.loads(out)
    assert d["next"] == 2
    assert '"a": 1' in d["content"]


def test_lenient_loads_valid_line():
    assert lenient_loads('{"a": 1}') == {"a": 1}


def test_lenient_loads_repairs():
    bad = '{"name": "张三"同学", "score": 9}'
    d = lenient_loads(bad)
    assert d["score"] == 9


def test_lenient_loads_bounded_backtrack():
    # 未知伪 JSON 模式：有界回溯后要么解析成功、要么抛异常（不无限循环）
    bad = '{"a": "x"y"z", "b": "p"q"}'
    try:
        d = lenient_loads(bad)
        assert isinstance(d, dict)
    except (json.JSONDecodeError, ValueError):
        pass  # 有界失败也是合法结果（100 次内退出）


def test_keyish_termination():
    # 真终止符判定：'"key":' 模式的 key 形字符串体
    line = '{"key": "value"}'
    out, reals = _repair_json(line)
    assert out == line
    assert len(reals) >= 2  # key 与 value 的终止符
