# [RETIRED 2026-10-30] v1 墓碑/替换/WAL/pending 机器测试——契约 v2（plugin-port-v2）下机器整体移除，本文件仅作历史参考。
# ——以下原内容保留作历史参考，勿在 v2 部署上运行。
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""cache-edit-tombstone 本地单元测试（无 NPU / 无 serve 依赖）。

覆盖（openspec/changes/cache-edit-tombstone）：
  U1 _compact_map 替换映射：L=0 与旧纯删除语义逐位一致（回归）
  U2 _compact_map 替换语义：marker 位置 None、净平移 = 累计删 − 累计插
  U3 _build_compact 与 _compact_map 游走一致性
  U4 shift_span 推广（serving._shift_span 与 session_state.shift_span
     双实现对拍 + L=0 回归 + 2 元组兼容）
  U5 SessionRegistry：墓碑 pending 入队 / 立即手术净平移 / WAL 重放
     （marker 链 ids / 携带 marker 的 pending 恢复）

运行：python test_tombstone_unit.py（期望 UNIT: ALL PASS）
"""
import os
import random
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cache_edit_plugin.surgery_planner import (  # noqa: E402
    _build_compact, _compact_map)
from cache_edit_plugin import session_state as ss  # noqa: E402

PASS, FAIL = [], []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


# ---------------- 旧实现（纯删除）参照 ----------------
def _old_compact_map(orig_len, spans):
    is_del = [False] * orig_len
    for A, B in spans:
        for i in range(A, B):
            is_del[i] = True
    src_of, delta_of = [], []
    cumdel = 0
    for i in range(orig_len):
        if is_del[i]:
            cumdel += 1
        else:
            src_of.append(i)
            delta_of.append(cumdel)
    return src_of, delta_of


def old_shift_span(a, b, spans):
    for A, B in spans:
        if a < B and b > A:
            return None
    before = sum(B - A for A, B in spans if B <= a)
    return (a - before, b - before)


def u1_regress_pure_delete():
    rng = random.Random(42)
    for _ in range(300):
        n = rng.randint(10, 400)
        spans = []
        pos = 1
        while pos < n - 2 and rng.random() < 0.5:
            A = rng.randint(pos, n - 2)
            B = rng.randint(A + 1, min(n, A + rng.randint(1, 60)))
            spans.append((A, B))
            pos = B
        if not spans:
            spans = [(n // 2, n // 2 + 1)]
        old = _old_compact_map(n, spans)
        new = _compact_map(n, [(A, B, []) for A, B in spans])
        if old != new:
            check("U1 纯删除回归", False, f"n={n} spans={spans}")
            return
    check("U1 纯删除回归（300 随机用例）", True)


def u2_substitution_semantics():
    # 单段：删 [50,200)（Δ=150），marker 长 L=20 → 后缀净平移 = 130
    src_of, delta_of = _compact_map(500, [(50, 200, list(range(100, 120)))])
    C = _build_compact(list(range(500)), [(50, 200, list(range(100, 120)))])
    ok_len = len(C) == 500 - 150 + 20 == 370 and len(src_of) == 370
    # marker 位置 [50,70)：src None、delta 0
    ok_marker = all(src_of[p] is None and delta_of[p] == 0
                    for p in range(50, 70))
    # 前缀行：src=p、delta=0
    ok_pre = all(src_of[p] == p and delta_of[p] == 0 for p in range(50))
    # 后缀行：src = p + 150 − 20 = p+130 的逆映射；净平移 = 130
    ok_suf = all(src_of[p] == (p - 70) + 200 and delta_of[p] == 130
                 for p in range(70, 370, 7))
    # marker token 就位
    ok_tok = C[50:70] == list(range(100, 120)) and C[49] == 49 and C[70] == 200
    check("U2 单段替换语义", ok_len and ok_marker and ok_pre and ok_suf
          and ok_tok,
          f"len={len(C)} pre={ok_pre} suf={ok_suf} marker={ok_marker}")

    # 多段复合：[(10,60,[m1 x5]), (100,260,[m2 x8]), (400,450,[])]
    # C' 布局：[0,10)前缀 + [10,15)m1 + [15,55)保留60..99 + [55,63)m2
    #          + [63,203)保留260..399 + [203,253)保留450..499（共 253）
    m1, m2 = [7] * 5, [9] * 8
    edits = [(10, 60, m1), (100, 260, m2), (400, 450, [])]
    src_of, delta_of = _compact_map(500, edits)
    C = _build_compact(list(range(500)), edits)

    def seg(a, b):  # C[a:b] 的源应连续
        return [src_of[p] for p in range(a, b)]

    ok = (C[10:15] == m1 and C[55:63] == m2
          and seg(0, 10) == list(range(10))
          and seg(15, 55) == list(range(60, 100))
          and seg(63, 203) == list(range(260, 400))
          and seg(203, 253) == list(range(450, 500))
          and len(C) == 253)
    # 净平移：m1 后 = 50−5=45；m2 后 = 210−13=197；末段 = 260−13=247
    d1 = delta_of[15]
    d2 = delta_of[63]
    d3 = delta_of[203]
    check("U2 多段替换复合", ok and (d1, d2, d3) == (45, 197, 247),
          f"len={len(C)} regions={ok} deltas=({d1},{d2},{d3})")

    # 数学不变量：净平移恒等于 (源位置 − 新位置)
    ok_inv = all(
        (src_of[p] is None) or (delta_of[p] == src_of[p] - p)
        for p in range(len(C)))
    check("U2 净平移不变量 delta=src−p（全位置）", ok_inv)


def u3_walk_consistency():
    rng = random.Random(7)
    for _ in range(200):
        n = rng.randint(20, 300)
        edits, pos = [], 1
        while pos < n - 3 and rng.random() < 0.6:
            A = rng.randint(pos, n - 3)
            B = rng.randint(A + 1, min(n, A + rng.randint(1, 50)))
            mk = [rng.randint(0, 99999) for _ in range(rng.randint(0, 30))]
            edits.append((A, B, mk))
            pos = B
        if not edits:
            continue
        src_of, delta_of = _compact_map(n, edits)
        C = _build_compact(list(range(n)), edits)
        if len(C) != len(src_of):
            check("U3 游走一致性", False, f"edits={edits}")
            return
        for p, s in enumerate(src_of):
            if s is not None and C[p] != s:
                check("U3 游走一致性", False, f"p={p} src={s}")
                return
    check("U3 游走一致性（200 随机用例）", True)


def u4_shift_span():
    # L=0 回归
    rng = random.Random(3)
    ok = True
    for _ in range(300):
        spans, pos = [], 1
        while pos <= 370 and rng.random() < 0.5:
            A = rng.randint(pos, 380)
            B = rng.randint(A + 1, min(400, A + 80))
            spans.append((A, B))
            pos = B
        a = rng.randint(0, 420)
        b = rng.randint(a + 1, a + 50)
        want = old_shift_span(a, b, spans)
        got = ss.shift_span(a, b, [(A, B, 0) for A, B in spans])
        got2 = ss.shift_span(a, b, spans)  # 2 元组兼容
        if want != got or want != got2:
            ok = False
            break
    check("U4 L=0 回归 + 2 元组兼容（300 随机）", ok,
          "" if ok else f"spans={spans} a={a} b={b}")

    # 双实现对拍（含 L>0）—— serving 侧经 registry 模块复用同一实现？
    # 不——两份独立实现，此处硬对拍
    import importlib
    serving = importlib.import_module("cache_edit_plugin.serving")
    ok = True
    for _ in range(500):
        edits, pos = [], 1
        while pos <= 370 and rng.random() < 0.5:
            A = rng.randint(pos, 380)
            B = rng.randint(A + 1, min(400, A + 80))
            L = rng.choice([0, 0, 3, 12, 40])
            edits.append((A, B, L))
            pos = B
        a = rng.randint(0, 420)
        b = rng.randint(a + 1, a + 50)
        if ss.shift_span(a, b, edits) != serving._shift_span(a, b, edits):
            ok = False
            break
    check("U4 双实现对拍（500 随机含 L>0）", ok)

    # 替换语义手算：edits [(50,200,20)] → a=250 → new = 250−(150−20)=120
    got = ss.shift_span(250, 260, [(50, 200, 20)])
    # 跨被删段 / 落入段 → None
    none1 = ss.shift_span(180, 260, [(50, 200, 20)])
    none2 = ss.shift_span(60, 90, [(50, 200, 20)])
    check("U4 替换净平移手算", got == (120, 130) and none1 is None
          and none2 is None, f"got={got} none1={none1} none2={none2}")


def u5_registry_wal():
    tmp = tempfile.mkdtemp(prefix="ce_tomb_ut_")
    os.environ["CACHE_EDIT_STATE_DIR"] = tmp
    import importlib
    ss2 = importlib.reload(importlib.import_module(
        "cache_edit_plugin.session_state"))
    try:
        reg = ss2.SessionRegistry()
        # 注册链（ids 含 marker token 只是普通 id，WAL 天然兼容）
        ids = list(range(1000, 1400))
        reg.register_chain("s1", ids,
                           {"r1": (50, 200), "r2": (250, 330), "r3": (350, 380)})
        ts = reg.chains("s1")[0]["ts"]
        # 墓碑 pending：r3 入队（marker 30 tok）
        reg.enqueue_pending("s1", [
            {"ref": "r3", "chain_ts": ts, "A": 350, "B": 380,
             "marker": "[tool_result r3 已删除，数据不可用]",
             "marker_tokens": 30}])
        # 模拟 r2 的墓碑立即手术（Δ=80, L=6）→ r3 pending 净平移：
        # 350 → 350−(80−6)=276
        kept, removed = reg.shift_pending("s1", ts, [(250, 330, 6)])
        p = reg.pending("s1")[0]
        ok_shift = (kept == 1 and removed == 0
                    and (p["A"], p["B"]) == (276, 306)
                    and p.get("marker", "").startswith("[tool_result"))
        # 再入队 r1，模拟 (60,90) 纯删除 → r1 pending 落入被删段 → 移除；
        # r3 pending（276,306）在编辑之后 → 再平移 30 → (246,276)
        reg.enqueue_pending("s1", [
            {"ref": "r1", "chain_ts": ts, "A": 50, "B": 200}])
        kept, removed = reg.shift_pending("s1", ts, [(60, 90, 0)])
        pend = {x["ref"]: x for x in reg.pending("s1")}
        ok_shift2 = (kept == 1 and removed == 1 and "r1" not in pend
                     and (pend["r3"]["A"], pend["r3"]["B"]) == (246, 276))
        # 重启重放：新实例从 WAL 恢复（净平移后的 marker pending + 账本）
        reg2 = ss2.SessionRegistry()
        pend2 = {x["ref"]: x for x in reg2.pending("s1")}
        lab = reg2.chains("s1")[0]["labels"]
        ok_replay = ("r3" in pend2
                     and (pend2["r3"]["A"], pend2["r3"]["B"]) == (246, 276)
                     and pend2["r3"].get("marker", "")
                     .startswith("[tool_result")
                     # WAL JSON 往返后 span 为 list（既有行为，serving 的
                     # 序列解包天然兼容）
                     and lab == {"r1": [50, 200], "r2": [250, 330],
                                 "r3": [350, 380]})
        check("U5 墓碑 pending 入队/净平移/WAL 重放",
              ok_shift and ok_shift2 and ok_replay,
              f"shift={ok_shift} shift2={ok_shift2} replay={ok_replay}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def u6_preflight():
    """worker 预检 + 布局自适应：两代布局通吃，不支持/越界 → RuntimeError。"""
    import torch
    from cache_edit_plugin import worker_ops as wo

    class MR:  # meta 张量模拟 worker 布局（.shape/.dtype 可读，零显存）
        def __init__(self, fa_shape, mamba_slots):
            K = torch.empty(fa_shape, dtype=torch.bfloat16, device="meta")
            V = torch.empty(fa_shape, dtype=torch.bfloat16, device="meta")
            conv = torch.empty((mamba_slots, 3, 2560), dtype=torch.bfloat16,
                               device="meta")
            ssm = torch.empty((mamba_slots, 12, 128, 128),
                              dtype=torch.float32, device="meta")
            self.kv_caches = {3: [K, V], 0: [conv, ssm]}

    bs = 1536
    src_blocks = list(range(40))
    spec = {
        "full_attn": {"layer_indices": [3], "copies": [
            {"dst_block": 40, "src_abs": list(range(0, 1536)),
             "dst_rows": list(range(1536)), "deltas": [0] * 1536}]},
        "mamba": {"groups": [{"layer_indices": [0], "src_slot": 3,
                              "dst_slot": 44}]}}
    spec439 = {
        "full_attn": {"layer_indices": [3], "copies": [
            {"dst_block": 439, "src_abs": list(range(0, 1536)),
             "dst_rows": list(range(1536)), "deltas": [0] * 1536}]}}

    # ① 我方布局 [600,128,1,256]：12 子页 → dst 页 480..491，合法
    mr1 = MR((600, 128, 1, 256), 444)
    pr, ppb = wo._fa_layout(mr1, spec["full_attn"], bs)
    d1 = wo._preflight(mr1, spec, src_blocks, bs, pr, ppb)
    ok1 = (pr, ppb) == (128, 12) and d1["fa_max_dst_page"] == 40 * 12 + 11

    # ② 页越界（我方布局，K 只有 60 页）
    try:
        wo._preflight(MR((60, 128, 1, 256), 444), spec, src_blocks, bs,
                      128, 12)
        ok2 = False
    except RuntimeError as e:
        ok2 = "page OOB" in str(e) and "diag=" in str(e)

    # ③ 自适应布局（用户机构建：[num_blocks, 1536, 1, 256] 整块一行，
    #    无 12× 子页展开——dst_block 439 在旧公式下越界 5273，自适应后合法）
    mr3 = MR((5273, 1536, 1, 256), 444)
    pr3, ppb3 = wo._fa_layout(mr3, spec439["full_attn"], bs)
    d3 = wo._preflight(mr3, spec439, src_blocks, bs, pr3, ppb3)
    ok3 = (pr3, ppb3) == (1536, 1) and d3["fa_max_dst_page"] == 439

    # ④ 不支持的形状（5 维）→ 明确报错
    try:
        wo._fa_layout(MR((5273, 12, 128, 1, 256), 444),
                      spec["full_attn"], bs)
        ok4 = False
    except RuntimeError as e:
        ok4 = "unsupported K layout" in str(e)

    # ⑤ block_size 不被每页行数整除（未知 kernel 页粒度）→ 明确报错
    try:
        wo._fa_layout(MR((600, 100, 1, 256), 444), spec["full_attn"], bs)
        ok5 = False
    except RuntimeError as e:
        ok5 = "not divisible" in str(e)

    # ⑥ dim2≠1（多头打包布局，本插件不支持）→ 明确报错
    try:
        wo._fa_layout(MR((600, 128, 2, 256), 444), spec["full_attn"], bs)
        ok6 = False
    except RuntimeError as e:
        ok6 = "unsupported K layout" in str(e)

    # ⑦ mamba 槽越界 → 报错
    try:
        wo._preflight(MR((600, 128, 1, 256), 40),
                      {"mamba": {"groups": [{"layer_indices": [0],
                                             "src_slot": 3,
                                             "dst_slot": 44}]}},
                      src_blocks, bs, 128, 12)
        ok7 = False
    except RuntimeError as e:
        ok7 = "mamba slot OOB" in str(e)

    # ⑧ 空手术（无 copies）→ 直接过
    ok8 = wo._preflight(mr1, {"full_attn": {"layer_indices": [3],
                                            "copies": []}},
                        src_blocks, bs, 128, 12)["pages_per_block"] == 12

    # ⑨ _iter_kv 展开 [K,V] 对（probe 形状采集：dict-of-pairs / list-of-pairs）
    ents = sorted(str(n) for n, _ in wo._iter_kv(mr1))
    ok9a = ents == ["0[0]", "0[1]", "3[0]", "3[1]"]
    mr9 = MR((600, 128, 1, 256), 444)
    mr9.kv_caches = [mr1.kv_caches[3], mr1.kv_caches[0]]  # list-of-pairs
    ents9 = sorted(str(n) for n, _ in wo._iter_kv(mr9))
    ok9b = ents9 == ["0[0]", "0[1]", "1[0]", "1[1]"]
    check("U6 预检+布局自适应（两代布局/越界/形状/槽位/空手术/probe展开）",
          all([ok1, ok2, ok3, ok4, ok5, ok6, ok7, ok8, ok9a, ok9b]),
          f"ours={ok1} oob={ok2} adaptive439={ok3} 5d={ok4} "
          f"div={ok5} dim2={ok6} slot={ok7} empty={ok8} "
          f"probe_dict={ok9a} probe_list={ok9b}")


def u7_summary_markers():
    """三层摘要墓碑：_tombstone_markers 的 summaries 分支。

    验证：{summary}/{ref} 双占位符替换、尾 \n 硬约束、混用回退（有摘要
    用摘要模板/无摘要用默认模板）、token 序列与文本一致（stub tokenizer）。
    """
    from cache_edit_plugin import serving as sv

    class _FakeTok:
        @staticmethod
        def encode(text, add_special_tokens=False):
            return [0] * len(text)          # 逐字符 stub，仅验证管线

    real_get_tok = sv._get_tokenizer
    sv._get_tokenizer = lambda model=None: _FakeTok()
    try:
        # 1) 摘要模板：双占位符 + 三层文本要素
        m = sv._tombstone_markers(
            ["refX"], {"refX": "查询haca002认证失败：共109条，主因密码错误"})
        t = m["refX"][0]
        ok1 = ("refX" in t and "109" in t
               and "摘要" in t and "不可用" in t and "tool_call" in t)
        ok2 = t.endswith("\n") and len(m["refX"][1]) == len(t)
        # 2) 混用：一个带摘要一个不带 → 各用各的模板
        m2 = sv._tombstone_markers(
            ["a", "b"], {"a": "要点A"})
        ok3 = ("摘要" in m2["a"][0] and "摘要" not in m2["b"][0]
               and "已删除" in m2["b"][0])
        # 3) 无 summaries → 与旧模板逐字一致（向后兼容）
        m3 = sv._tombstone_markers(["a", "b"])
        ok4 = all(m3[r][0] == sv._TOMBSTONE_TEMPLATE.replace("{ref}", r)
                  for r in ("a", "b"))
        # 4) 摘要首尾空白剥除（strip）后入模板
        m4 = sv._tombstone_markers(["s"], {"s": "  padded  "})
        ok5 = "padded" in m4["s"][0] and "  padded  " not in m4["s"][0]
    finally:
        sv._get_tokenizer = real_get_tok
    check("U7 摘要墓碑（双占位符/三层文本/混用回退/兼容旧模板/strip）",
          all([ok1, ok2, ok3, ok4, ok5]),
          f"tpl={ok1} tok={ok2} mix={ok3} compat={ok4} strip={ok5}")


def u8_substitution_registry():
    """托管替换表（server-managed-context）：roundtrip / TTL 不淘汰 /
    WAL 新旧格式互读 / 会话 LRU 淘汰随会话消失。"""
    import json
    import time as _t
    import importlib
    tmp = tempfile.mkdtemp(prefix="ce_subst_ut_")
    saved = {k: os.environ.get(k) for k in
             ("CACHE_EDIT_STATE_DIR", "CACHE_EDIT_REF_TTL",
              "CACHE_EDIT_MAX_SESSIONS")}
    os.environ["CACHE_EDIT_STATE_DIR"] = tmp
    os.environ["CACHE_EDIT_REF_TTL"] = "0.2"
    os.environ["CACHE_EDIT_MAX_SESSIONS"] = "2"
    ss2 = importlib.reload(importlib.import_module(
        "cache_edit_plugin.session_state"))
    try:
        reg = ss2.SessionRegistry()
        reg.register_chain("s1", list(range(100)), {"r1": (5, 50)})
        reg.mark_deleted("s1", "r1")
        reg.record_substitution("s1", "r1", "tombstone",
                                "[tool_result r1 已删除，数据不可用]\n")
        reg.record_substitution("s1", "r2", "pure")
        # 1) 读写 roundtrip
        sub = reg.deleted_substitutions("s1")
        ok1 = (sub["r1"]["mode"] == "tombstone"
               and sub["r1"]["tombstone_text"].startswith("[tool_result r1")
               and sub["r2"] == {"mode": "pure", "tombstone_text": None})
        # 2) TTL 过期：deleted（409 重复删除判定）清掉，替换记录保留
        _t.sleep(0.35)
        reg.mark_deleted("s1", "rx")            # 触发 s1 的 _expire_deleted
        ok2 = (not reg.is_deleted("s1", "r1")
               and "r1" in reg.deleted_substitutions("s1"))
        # 3) WAL 重放：新格式（含 subst）恢复
        reg2 = ss2.SessionRegistry()
        ok3 = (reg2.deleted_substitutions("s1").get("r1", {})
               .get("mode") == "tombstone")
        # 4) 旧格式 WAL（无 subst 键）重放 → 空表不报错
        with open(os.path.join(tmp, "wal.jsonl"), "a") as f:
            f.write(json.dumps({"op": "snapshot", "session": "s_legacy",
                                "chains": [], "deleted": {"old_ref": 1.0},
                                "pending": [], "ts": 1.0}) + "\n")
        reg3 = ss2.SessionRegistry()
        ok4 = reg3.deleted_substitutions("s_legacy") == {}
        # 5) 会话 LRU 淘汰（cap=2）：s_legacy → s1 依次淘汰，subst 随会话消失
        reg3.register_chain("sx1", [1], {})
        reg3.register_chain("sx2", [1], {})
        ok5 = ("s1" not in reg3.all_sessions()
               and reg3.deleted_substitutions("s1") == {}
               and "sx2" in reg3.all_sessions())
        check("U8 托管替换表（roundtrip/TTL不淘汰/WAL新旧互读/LRU随会话）",
              all([ok1, ok2, ok3, ok4, ok5]),
              f"rt={ok1} ttl={ok2} wal={ok3} legacy={ok4} lru={ok5}")
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        importlib.reload(importlib.import_module(
            "cache_edit_plugin.session_state"))


def main():
    print("== U1 纯删除回归 ==")
    u1_regress_pure_delete()
    print("== U2 替换语义 ==")
    u2_substitution_semantics()
    print("== U3 游走一致性 ==")
    u3_walk_consistency()
    print("== U4 shift_span ==")
    u4_shift_span()
    print("== U5 registry/WAL ==")
    u5_registry_wal()
    print("== U6 worker 预检 ==")
    u6_preflight()
    print("== U7 摘要墓碑 ==")
    u7_summary_markers()
    print("== U8 托管替换表 ==")
    u8_substitution_registry()
    print(f"\nUNIT: {len(PASS)} PASS / {len(FAIL)} FAIL")
    if FAIL:
        print("FAILED:", FAIL)
    sys.exit(0 if not FAIL else 1)


if __name__ == "__main__":
    main()
