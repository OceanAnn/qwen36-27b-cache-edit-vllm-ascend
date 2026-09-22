# SPDX-License-Identifier: Apache-2.0
"""DeletePolicy：keep-recent/age/size 删除策略的到期判定。"""
import pytest

from replay_trajectory import DeletePolicy


def test_none_policy_never_due():
    p = DeletePolicy("none")
    assert p.due(10, {"r1": 0, "r2": 5}, 99999) == []


def test_age_policy():
    p = DeletePolicy("age:3")
    declared = {"r1": 0, "r2": 5, "r3": 8}
    # turn 8：r1 注入于 0（差 8≥3 删）、r2 差 3≥3 删、r3 差 0 不删
    due = p.due(8, declared, 0)
    assert set(due) == {"r1", "r2"}
    # turn 2：无人到期
    assert p.due(2, declared, 0) == []


def test_size_policy_under_cap_no_delete():
    p = DeletePolicy("size:1000")
    assert p.due(1, {"r1": 0}, 999) == []


def test_size_policy_deletes_oldest_only():
    p = DeletePolicy("size:1000")
    declared = {"r1": 0, "r2": 3, "r3": 7}
    # 超阈值 → 只删最老一个（保守逐次）
    assert p.due(9, declared, 1200) == ["r1"]


def test_size_policy_empty_declared():
    p = DeletePolicy("size:1000")
    assert p.due(9, {}, 1200) == []


def test_unknown_policy_raises():
    p = DeletePolicy("bogus:1")
    with pytest.raises(ValueError):
        p.due(0, {}, 0)


def test_empty_spec_defaults_to_none():
    p = DeletePolicy("")
    assert p.kind == "none"
    assert p.due(5, {"r": 0}, 0) == []
