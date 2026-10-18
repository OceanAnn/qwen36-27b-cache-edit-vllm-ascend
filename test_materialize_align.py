#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""物化层位对齐单测（无 NPU）：cache_edit_plugin.materialize 与
bench_lazy_delete.build_msgs（legacy 实现）对拍。

守护红线：两份序列化实现必须逐字节一致——托管链与测试链分叉 = 前缀
命中崩 0。覆盖：
  U1 全轨迹对拍：每条轨迹 × {无删除, 纯删最老N, 墓碑N, 混合, 全删,
     逐轮 upto 切片} 的 messages + labels 逐项相等
  U2 text-only 块数组 vs 等价纯字符串：渲染等价（strip 口径，模板会
     strip 消息首尾空白）
  U3 未知块类型明确报错（不静默丢弃）
  U4 替换幂等：被删 ref 块不存在时（客户端自修剪）跳过无错

用法：python3 -X utf8 test_materialize_align.py [数据目录...]
  缺省目录 error_dataset + dataset（容器内路径）；本地传绝对路径。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay_trajectory import load_records          # noqa: E402
import bench_lazy_delete as BENCH                    # noqa: E402
from cache_edit_plugin import materialize as M       # noqa: E402

TOMB = "[tool_result {ref} 已删除，数据不可用]\n"
PASS, FAIL = [], []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{'  ' + str(detail)[:160] if detail else ''}", flush=True)


def _subst(drop_ids, tombstones):
    tomb = tombstones or {}
    return {r: {"mode": "tombstone" if tomb.get(r) else "pure",
                "tombstone_text": tomb.get(r)}
            for r in (drop_ids or set())}


def _run_record(path, tag):
    records = load_records(path)
    if not records:
        check(f"{tag} 解析", False, "空文件")
        return
    rec = records[-1]
    rec["_system"] = BENCH.system_text(rec)
    refs = [t for t, _ in BENCH.tool_refs(rec)]
    n = len(refs)
    base_msgs = ([{"role": "system", "content": rec["_system"]}]
                 + rec["request"]["messages"])
    combos = [
        ("无删除", set(), {}),
        ("纯删最老2", set(refs[:2]) if n > 2 else set(), {}),
        ("墓碑最老2", set(refs[:2]) if n > 2 else set(),
         {t: TOMB.replace("{ref}", t) for t in refs[:2]} if n > 2 else {}),
        ("混合(纯删1+墓碑1)", {refs[0]} if n > 1 else set(),
         {refs[1]: TOMB.replace("{ref}", refs[1])} if n > 1 else {}),
        ("全删", set(refs), {t: TOMB.replace("{ref}", t) for t in refs}),
    ]
    for name, drop, tomb in combos:
        exp_m, exp_l = BENCH._build_msgs_legacy(rec, drop_ids=drop,
                                                tombstones=tomb)
        got_m, got_l = M.materialize(base_msgs, None,
                                     _subst(drop, tomb))
        ok = got_m == exp_m and got_l == exp_l
        check(f"{tag} {name}", ok,
              "" if ok else f"msgs_eq={got_m == exp_m} "
                            f"labels_eq={got_l == exp_l}")
    # 原始形态对拍（零契约客户端真实输入）：raw system + body.tools
    # → materialize 烘焙 ≡ 测试侧预烘焙 _system 的 build_msgs 输出
    raw_sys = rec["request"].get("system")
    raw_sys = raw_sys if isinstance(raw_sys, str) else raw_sys
    raw_tools = rec["request"].get("tools") or None
    msgs_raw = [{"role": "system", "content": raw_sys}] \
        + rec["request"]["messages"]
    exp_m, exp_l = BENCH.build_msgs(rec)
    got_m, got_l = M.materialize(msgs_raw, tools=raw_tools)
    ok = got_m == exp_m and got_l == exp_l
    check(f"{tag} 原始system+tools形态", ok,
          "" if ok else f"msgs_eq={got_m == exp_m} labels_eq={got_l == exp_l}")
    # 逐轮 upto 切片（滑窗逐轮回放形态）
    n_msgs = len(rec["request"]["messages"])
    slice_ok, checked = True, 0
    for upto in range(1, n_msgs + 1, max(1, n_msgs // 7)):
        drop = set(refs[:max(0, upto // 3)])
        tomb = {t: TOMB.replace("{ref}", t) for t in refs[:max(0, upto // 4)]}
        exp_m, exp_l = BENCH._build_msgs_legacy(rec, drop_ids=drop,
                                                tombstones=tomb, upto=upto)
        got_m, got_l = M.materialize(base_msgs[:1 + upto], None,
                                     _subst(drop, tomb))
        checked += 1
        if got_m != exp_m or got_l != exp_l:
            slice_ok = False
            break
    check(f"{tag} 逐轮upto切片×{checked}", slice_ok)


def main():
    dirs = sys.argv[1:] or ["error_dataset", "dataset"]
    files = []
    for d in dirs:
        if not os.path.isdir(d):
            continue
        files += sorted(f for f in os.listdir(d)
                        if f.endswith((".json", ".jsonl")))
    if not files:
        raise SystemExit(f"no trajectory files under {dirs}")
    for f in files:
        for d in dirs:
            p = os.path.join(d, f)
            if os.path.exists(p):
                print(f"== {f}", flush=True)
                _run_record(p, f)
                break

    print("== U2 text-only 块数组 vs 等价纯字符串（渲染等价，strip 口径）==")
    m_blocks, l_blocks = M.materialize(
        [{"role": "user", "content": [
            {"type": "text", "text": "第一段说明。"},
            {"type": "text", "text": "第二段数据。"},
            {"type": "text", "text": "请确认。"}]}])
    m_plain, _ = M.materialize(
        [{"role": "user", "content": "第一段说明。\n第二段数据。\n请确认。"}])
    ok = (len(m_blocks) == len(m_plain) == 1 and not l_blocks
          and m_blocks[0]["content"].strip()
          == m_plain[0]["content"].strip()
          and m_blocks[0]["role"] == m_plain[0]["role"])
    check("U2 text-only 块数组渲染等价", ok,
          f"blocks={m_blocks!r} plain={m_plain!r}")

    print("== U3 未知块类型报错 ==")
    try:
        M.materialize([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "x"}}]}])
        check("U3 未知块类型报错", False, "no exception")
    except ValueError as e:
        check("U3 未知块类型报错", "unsupported block type" in str(e), e)

    print("== U4 替换幂等（被删 ref 块不存在）==")
    try:
        m, l = M.materialize(
            [{"role": "user", "content": [
                {"type": "text", "text": "普通消息。"}]}],
            None, {"ghost_ref": {"mode": "pure"}})
        check("U4 替换幂等", m == [{"role": "user", "content": "普通消息。"}]
              and l == [], m)
    except Exception as e:
        check("U4 替换幂等", False, repr(e))

    print("== U5 显式/自动标签合并 ==")
    auto = [{"cache_reference": "a", "content": "x"},
            {"cache_reference": "b", "content": "y", "occurrence": 2}]
    explicit = [{"cache_reference": "a", "content": "覆盖"},
                {"cache_reference": "z", "content": "追加"}]
    merged = M.merge_labels(auto, explicit)
    got = {lb["cache_reference"]: lb for lb in merged}
    ok = (got["a"]["content"] == "覆盖"          # 显式覆盖
          and got["b"]["occurrence"] == 2         # 自动保留
          and got["z"]["content"] == "追加")      # 显式追加
    check("U5 标签合并（显式覆盖/自动保留/显式追加）", ok, got)

    print(f"\nALIGN: {len(PASS)} PASS / {len(FAIL)} FAIL")
    if FAIL:
        print("FAILED:", FAIL)
    sys.exit(0 if not FAIL else 1)


if __name__ == "__main__":
    main()
