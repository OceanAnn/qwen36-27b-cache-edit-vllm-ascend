# SPDX-License-Identifier: Apache-2.0
"""纯文本/坐标工具（零三方依赖，可独立单测）。

serving 与 session_state 共用的纯函数集中于此，消除双实现漂移：
  - find_occurrence：标签 content 第 n 次出现的字符定位
  - shift_span：删除 spans 后幸存 span 的坐标平移（链注册表与懒删除
    队列共用，语义 MUST 单一来源）
  - span_from_offsets：offset mapping 单次编码定位标签 token 边界
    （O(n) 标签定位；跨界 token 计入标签 span——整 token 删除更安全）
"""


def find_occurrence(text, content, n):
    """content 第 n 次出现（1-based）的起始下标；不足返回 -1。"""
    pos = -1
    for _ in range(n):
        pos = text.find(content, pos + 1)
        if pos < 0:
            return -1
    return pos


def shift_span(a, b, spans):
    """删除 spans（升序 [(A,B),...]）后，span (a,b) 的新坐标。

    完全落入被删段或跨删除边界 → None（作废）；否则按 a 之前累计删除量
    左移。链标签平移（serving）与懒删除 pending 队列平移
    （session_state）共用本实现。
    """
    for A, B in spans:
        if a < B and b > A:
            return None
    before = sum(B - A for A, B in spans if B <= a)
    return (a - before, b - before)


def span_from_offsets(offsets, pos, end):
    """字符区间 [pos, end) → 全文编码的 token 下标区间 (a, b)。

    offsets: [(tok_start, tok_end), ...]（与全文编码逐 token 对齐）。
    语义：完全位于 pos 之前的 token 为前缀；起于 end 之后的 token 为
    后缀；跨界 token（横跨 pos 或 end）计入标签 span——删除手术以整
    token 为单位，跨界 token 整体入删更安全。
    """
    a = b = None
    for i, (s, e) in enumerate(offsets):
        if a is None and e > pos:
            a = i
        if s >= end:
            b = i
            break
    if a is None:
        a = len(offsets)
    if b is None:
        b = len(offsets)
    if b < a:  # 零宽标签（end <= pos）防御
        b = a
    return (a, b)
