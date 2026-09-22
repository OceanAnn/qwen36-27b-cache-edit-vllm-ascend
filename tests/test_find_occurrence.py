# SPDX-License-Identifier: Apache-2.0
"""find_occurrence：标签 content 第 n 次出现定位（越界/重叠/rstrip 语义）；
span_from_offsets：offset mapping 的 token 边界定位（跨界 token 计入）。"""
from cache_edit_plugin.textutil import find_occurrence, span_from_offsets


class TestFindOccurrence:
    def test_first_occurrence(self):
        assert find_occurrence("abcXdefXghi", "X", 1) == 3

    def test_nth_occurrence(self):
        assert find_occurrence("abcXdefXghiX", "X", 2) == 7
        assert find_occurrence("abcXdefXghiX", "X", 3) == 11

    def test_not_enough_occurrences(self):
        assert find_occurrence("abcXdefX", "X", 3) == -1
        assert find_occurrence("abc", "X", 1) == -1

    def test_overlapping_content_advances_by_one(self):
        # 重叠匹配逐字符推进：n=2 的 "aa" 在 "aaa" 中起点为 1
        assert find_occurrence("aaa", "aa", 1) == 0
        assert find_occurrence("aaa", "aa", 2) == 1
        assert find_occurrence("aaa", "aa", 3) == -1

    def test_multiline_content(self):
        text = "pre\n<body>\nmid\n<body>\npost"
        assert find_occurrence(text, "<body>\n", 2) == 15

    def test_occurrence_zero_and_negative_not_found(self):
        # n=0/负数：循环不执行 → -1（与实现一致，协议层应由校验拦截）
        assert find_occurrence("aaa", "a", 0) == -1
        assert find_occurrence("aaa", "a", -1) == -1


class TestSpanFromOffsets:
    # 模拟 offsets：4 个 token，字符区间 [(0,2),(2,5),(5,8),(8,10)]
    OFFS = [(0, 2), (2, 5), (5, 8), (8, 10)]

    def test_clean_boundaries(self):
        # 标签 [2,8)：恰为 token 1..2
        assert span_from_offsets(self.OFFS, 2, 8) == (1, 3)

    def test_straddle_start_included(self):
        # 标签起点落在 token 0 内部（pos=1）：跨界 token 0 计入 span
        assert span_from_offsets(self.OFFS, 1, 8) == (0, 3)

    def test_straddle_end_included(self):
        # 标签终点落在 token 2 内部（end=7）：跨界 token 2 计入 span
        assert span_from_offsets(self.OFFS, 2, 7) == (1, 3)

    def test_label_covers_all(self):
        assert span_from_offsets(self.OFFS, 0, 10) == (0, 4)

    def test_label_at_tail(self):
        assert span_from_offsets(self.OFFS, 8, 10) == (3, 4)

    def test_label_beyond_end(self):
        # 越过全文末尾：clamp 到末尾
        assert span_from_offsets(self.OFFS, 9, 99) == (3, 4)

    def test_zero_width_defensive(self):
        # 零宽标签防御：b 不小于 a
        a, b = span_from_offsets(self.OFFS, 5, 5)
        assert b >= a
