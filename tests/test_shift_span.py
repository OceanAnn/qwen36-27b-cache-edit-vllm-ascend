# SPDX-License-Identifier: Apache-2.0
"""shift_span：删除 spans 后幸存 span 的坐标平移（作废三态/多段/紧邻边界/
同源断言）。"""
from cache_edit_plugin.session_state import shift_span
from cache_edit_plugin import textutil
from cache_edit_plugin.textutil import shift_span as shift_span_single


def test_survivor_shifted_left():
    # 删除 [10,20) 后，[30,40) 左移 10
    assert shift_span(30, 40, [(10, 20)]) == (20, 30)


def test_untouched_before_deletion():
    # 删除段之前的 span 坐标不变
    assert shift_span(0, 5, [(10, 20)]) == (0, 5)


def test_inside_deleted_is_void():
    # 完全落入被删段 → None
    assert shift_span(12, 18, [(10, 20)]) is None
    assert shift_span(10, 20, [(10, 20)]) is None


def test_straddling_boundary_is_void():
    # 跨删除边界（前跨/后跨）→ None
    assert shift_span(5, 15, [(10, 20)]) is None
    assert shift_span(15, 25, [(10, 20)]) is None


def test_adjacent_boundary_survives():
    # 紧邻边界（b == A 或 a == B）不属于跨越 → 幸存
    assert shift_span(20, 30, [(10, 20)]) == (10, 20)
    assert shift_span(0, 10, [(10, 20)]) == (0, 10)


def test_multi_span_cumulative_shift():
    # 多段：按 a 之前累计删除量左移
    assert shift_span(50, 60, [(10, 20), (30, 35)]) == (35, 45)
    # 中段幸存（只受前一段影响）
    assert shift_span(22, 28, [(10, 20), (30, 35)]) == (12, 18)
    # 跨第二段 → None
    assert shift_span(28, 40, [(10, 20), (30, 35)]) is None


def test_empty_spans_identity():
    assert shift_span(3, 7, []) == (3, 7)


def test_single_source_no_fork():
    # 同源断言：registry 与 textutil 必须是同一实现对象（无双实现分叉）
    import cache_edit_plugin.serving as serving_mod
    assert shift_span_single is textutil.shift_span
    assert shift_span is shift_span_single
    assert serving_mod.shift_span is shift_span_single
