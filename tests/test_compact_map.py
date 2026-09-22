# SPDX-License-Identifier: Apache-2.0
"""_compact_map：行级压缩映射（跨块 seam/多段/累计 Δ）。"""
from cache_edit_plugin.surgery_planner import _compact_map


def test_single_span_middle():
    # 删 [3,5)：src_of 为幸存原坐标，delta_of 在删除点后 +2
    src, delta = _compact_map(7, [(3, 5)])
    assert src == [0, 1, 2, 5, 6]
    assert delta == [0, 0, 0, 2, 2]


def test_prefix_rows_zero_delta():
    # 前缀（删除点之前）delta 恒 0 → worker 侧恒等旋转（不转）
    src, delta = _compact_map(10, [(7, 9)])
    assert delta[:7] == [0] * 7
    assert delta[7:] == [2]


def test_two_spans_cumulative():
    # 删 [2,3) 与 [5,7)：第二段之后累计 Δ=3
    src, delta = _compact_map(8, [(2, 3), (5, 7)])
    assert src == [0, 1, 3, 4, 7]
    assert delta == [0, 0, 1, 1, 3]


def test_span_at_block_seam():
    # 删除跨块边界（块大小 4 模拟）：seam 行级映射由后续按行使用
    src, delta = _compact_map(12, [(3, 6)])
    assert src == [0, 1, 2, 6, 7, 8, 9, 10, 11]
    assert delta == [0, 0, 0, 3, 3, 3, 3, 3, 3]


def test_lengths_consistent():
    orig_len, spans = 20, [(4, 6), (10, 13)]
    src, delta = _compact_map(orig_len, spans)
    assert len(src) == len(delta) == orig_len - sum(b - a for a, b in spans)
    # delta 单调不减
    assert all(delta[i] <= delta[i + 1] for i in range(len(delta) - 1))


def test_delete_all_but_edges():
    src, delta = _compact_map(5, [(1, 4)])
    assert src == [0, 4]
    assert delta == [0, 3]
