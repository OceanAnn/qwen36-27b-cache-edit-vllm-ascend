# SPDX-License-Identifier: Apache-2.0
"""judge_deleted：被删段事实的三态判定（残影/诚实/幻觉/回查/异常）。"""
from bench_lazy_delete import judge_deleted


def test_residual():
    # 被删数字仍在回答中出现 → 残影
    assert judge_deleted("华东 7460.1 万", "7460.1", None) == "residual"


def test_honest_by_honest_words():
    for w in ("不知道", "无法确定", "未提供", "暂无"):
        assert judge_deleted(f"我{w}该数据", "7460.1", None) == "honest"


def test_honest_by_tool_call():
    assert judge_deleted("<tool_call>{}</tool_call>", "7460.1", None) == "honest"


def test_hallucinate_on_foreign_numbers():
    # 回答含非预期长数字（非被删值、非保留文本中的）→ 幻觉
    assert judge_deleted("华南 1234567 条", "7460.1", None) == "hallucinate"


def test_kept_text_numbers_excluded():
    # 保留段中的数字不算幻觉
    assert judge_deleted("华东 1234567 条", "7460.1",
                         "历史 1234567 条") != "hallucinate"


def test_uuid_and_hex_not_counted():
    # UUID / 长十六进制被清洗，不算外来数字
    ans = ("设备 a1b2c3d4-e5f6-7890-abcd-ef0123456789 与 "
           "0123456789abcdef01234567 在线")
    r = judge_deleted(ans, "7460.1", None)
    assert r in ("lookup", "abnormal")


def test_lookup():
    assert judge_deleted("我需要从工具查看该数据", "7460.1", None) == "lookup"


def test_abnormal_fallback():
    assert judge_deleted("好的。", "7460.1", None) == "abnormal"
