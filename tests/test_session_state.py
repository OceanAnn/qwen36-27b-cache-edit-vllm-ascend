# SPDX-License-Identifier: Apache-2.0
"""SessionRegistry：WAL 压缩与重放等价 / TTL 惰性清扫 / 链单调 cid /
旧格式兼容 / 同 tick 双链。每个用例独立 STATE_DIR + 模块重载。"""
import importlib
import json
import os
import time

import pytest


def _fresh(tmp_path, monkeypatch, **env):
    """独立环境的 session_state 模块 + 新 registry。"""
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("CACHE_EDIT_STATE_DIR", str(tmp_path / "state"))
    import cache_edit_plugin.session_state as ss
    mod = importlib.reload(ss)
    return mod, mod.SessionRegistry()


def test_cid_monotonic_and_pinned(tmp_path, monkeypatch):
    mod, reg = _fresh(tmp_path, monkeypatch)
    reg.register_chain("s1", [1, 2, 3], {"r1": (0, 2)})
    reg.register_chain("s1", [4, 5, 6], {"r2": (1, 3)})
    chains = reg.chains("s1")
    assert chains[0]["cid"] < chains[1]["cid"]
    # cid 为整数（非浮点时间戳）
    assert isinstance(chains[0]["cid"], int)


def test_same_tick_two_chains_distinguishable(tmp_path, monkeypatch):
    mod, reg = _fresh(tmp_path, monkeypatch)
    # 冻结时间 → 两条链同 ts（旧 float== 匹配会二义）
    monkeypatch.setattr(mod.time, "time", lambda: 12345.678)
    reg.register_chain("s1", [1] * 10, {"a": (0, 2)})
    reg.register_chain("s1", [2] * 10, {"b": (0, 2)})
    ch1, ch2 = reg.chains("s1")
    assert ch1["ts"] == ch2["ts"]
    assert ch1["cid"] != ch2["cid"]
    # pending 绑定链 2：flush 分组按 cid 精确命中
    reg.enqueue_pending("s1", [{"ref": "b", "chain_cid": ch2["cid"],
                                "A": 0, "B": 2}])
    # 链 1 立即手术 → 链 2 的 pending 不受影响（cid 隔离）
    kept, removed = reg.shift_pending("s1", ch1["cid"], [(0, 2)])
    assert (kept, removed) == (1, 0)
    # 链 2 手术 → pending 平移/移除
    kept, removed = reg.shift_pending("s1", ch2["cid"], [(0, 2)])
    assert (kept, removed) == (0, 1)


def test_wal_compact_threshold_and_replay_equivalence(tmp_path, monkeypatch):
    mod, reg = _fresh(tmp_path, monkeypatch,
                      CACHE_EDIT_WAL_COMPACT_LINES="5")
    # 制造 >5 次变更（注册/删除交替）
    for i in range(6):
        reg.register_chain("s1", [i] * 8, {f"r{i}": (0, 2)})
        reg.mark_deleted("s1", f"r{i}")
    wal = os.path.join(str(tmp_path / "state"), "wal.jsonl")
    lines = open(wal).read().strip().splitlines()
    # 压缩后 = 每存活会话一条 snapshot
    assert len(lines) <= 5
    assert reg._wal_lines == len(lines)
    # 重放等价：新 registry 从压缩后的 WAL 重建
    _, reg2 = _fresh(tmp_path, monkeypatch,
                     CACHE_EDIT_WAL_COMPACT_LINES="5")
    assert reg2.is_deleted("s1", "r3")
    chains = reg2.chains("s1")
    assert chains and "cid" in chains[0]


def test_wal_compact_failure_keeps_old(tmp_path, monkeypatch):
    mod, reg = _fresh(tmp_path, monkeypatch,
                      CACHE_EDIT_WAL_COMPACT_LINES="2")
    reg.register_chain("s1", [1, 2], {})
    wal = os.path.join(str(tmp_path / "state"), "wal.jsonl")
    before = open(wal).read()
    # 压缩原子替换失败 → 保留旧 WAL 继续 append（降级不阻断）
    import builtins
    real_replace = os.replace

    def _boom(*a, **k):
        raise OSError("simulated crash during compact")

    monkeypatch.setattr(os, "replace", _boom)
    reg.register_chain("s1", [3, 4], {})   # 触发压缩路径 → 失败降级
    monkeypatch.setattr(os, "replace", real_replace)
    after = open(wal).read()
    assert after.startswith(before)        # 旧内容完整，新事件继续追加


def test_ttl_swept_by_other_session_write(tmp_path, monkeypatch):
    # TTL=1.5s → 清扫间隔 min(TTL/8, 600)=0.1875s
    mod, reg = _fresh(tmp_path, monkeypatch, CACHE_EDIT_REF_TTL="1.5")
    reg.register_chain("sA", [1, 2], {})
    reg.mark_deleted("sA", "old_ref")
    assert reg.is_deleted("sA", "old_ref")
    time.sleep(1.6)                        # 超过 TTL，会话 A 自身静默
    # 会话 B 的写操作触发全量清扫 → A 的过期 ref 被移除
    reg.register_chain("sB", [3, 4], {})
    assert not reg.is_deleted("sA", "old_ref")


def test_legacy_wal_backfills_cid(tmp_path, monkeypatch):
    state = tmp_path / "state"
    state.mkdir(parents=True)
    ts = 1111111.111
    # 旧格式：链无 cid、pending 存 chain_ts（唯一匹配）
    legacy = {"op": "snapshot", "session": "s1",
              "chains": [{"ids": [1, 2, 3], "labels": {"a": (0, 1)},
                          "ts": ts}],
              "deleted": {"gone": ts},
              "pending": [{"ref": "a", "chain_ts": ts, "A": 0, "B": 1}],
              "ts": ts}
    (state / "wal.jsonl").write_text(json.dumps(legacy) + "\n",
                                     encoding="utf-8")
    mod, reg = _fresh(tmp_path, monkeypatch)
    ch = reg.chains("s1")[0]
    assert ch["cid"] >= 1                                  # 补 cid
    assert reg.pending("s1")[0]["chain_cid"] == ch["cid"]  # pending 换算
    # 新注册链 cid 与恢复值单调衔接（不回退）
    reg.register_chain("s1", [4, 5], {})
    assert reg.chains("s1")[-1]["cid"] > ch["cid"]


def test_legacy_wal_ambiguous_pending_dropped(tmp_path, monkeypatch):
    state = tmp_path / "state"
    state.mkdir(parents=True)
    ts = 2222222.222   # 同 tick 两条链
    legacy = {"op": "snapshot", "session": "s1",
              "chains": [{"ids": [1], "labels": {}, "ts": ts},
                         {"ids": [2], "labels": {}, "ts": ts}],
              "deleted": {},
              "pending": [{"ref": "x", "chain_ts": ts, "A": 0, "B": 1}],
              "ts": ts}
    (state / "wal.jsonl").write_text(json.dumps(legacy) + "\n",
                                     encoding="utf-8")
    mod, reg = _fresh(tmp_path, monkeypatch)
    assert reg.pending("s1") == []          # 二义 → 作废（重放不中断）
    assert len(reg.chains("s1")) == 2       # 链本身保留


def test_pop_pending_and_flush_grouping(tmp_path, monkeypatch):
    mod, reg = _fresh(tmp_path, monkeypatch)
    reg.register_chain("s1", [1] * 10, {"a": (0, 2)})
    reg.register_chain("s1", [2] * 10, {"b": (0, 2)})
    ch_a, ch_b = reg.chains("s1")
    reg.enqueue_pending("s1", [
        {"ref": "a", "chain_cid": ch_a["cid"], "A": 0, "B": 2},
        {"ref": "b", "chain_cid": ch_b["cid"], "A": 0, "B": 2}])
    pend = reg.pop_pending("s1")
    groups = {}
    for p in pend:
        groups.setdefault(p["chain_cid"], []).append(p)
    assert set(groups) == {ch_a["cid"], ch_b["cid"]}   # 按链分组精确
    assert reg.pending("s1") == []
