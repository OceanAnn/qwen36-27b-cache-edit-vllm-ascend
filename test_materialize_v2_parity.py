# -*- coding: utf-8 -*-
"""materialize 双对拍（plugin-port-v2 / 任务 1.2）。

臂 A：插件 v2 vs 侵入式 v2 —— 同语料（对象标记）双算，out 渲染与
     segments 必须逐项相等（两份实现应逐字节一致；漂移 = 移植事故）。
臂 B：插件 v1（git 基线 f9247b7）vs 插件 v2 —— 无标记语料渲染对拍
     （v1 返回 (msgs_eff, auto_labels)，v2 返回 (out, segments)；
     msgs_eff == out——前缀缓存跨版本连续性，与侵入式侧 v1↔v2
     对拍同口径）。

运行（本地，无 vllm 依赖）：python test_materialize_v2_parity.py
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
INVASIVE = os.path.join(os.path.dirname(HERE), "invasive-cache-edit")

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    PASS, FAIL = PASS + bool(cond), FAIL + (not cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}"
          f"{('  ' + str(detail)[:300]) if (detail and not cond) else ''}",
          flush=True)


def load_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- 受测三方 ----
sys.path.insert(0, HERE)
from cache_edit_plugin import materialize as p2   # noqa: E402  插件 v2

inv2 = load_path("inv_materialize_v2", os.path.join(
    INVASIVE, "overlay", "vllm", "vllm", "entrypoints", "openai",
    "cache_edit", "materialize.py"))

corpus = load_path("corpus", os.path.join(
    INVASIVE, "deploy", "materialize_corpus.py"))

# 插件 v1 从 git 基线提取（f9247b7 = plugin-port-v2 移植前 checkpoint）
_v1_src = subprocess.run(
    ["git", "-C", HERE, "show", "f9247b7:cache_edit_plugin/materialize.py"],
    capture_output=True).stdout.decode("utf-8")
assert _v1_src.strip(), "git show f9247b7:...materialize.py 为空（基线丢失？）"
_p1_file = os.path.join(tempfile.mkdtemp(prefix="ce-v1-"), "materialize_v1.py")
with open(_p1_file, "w", encoding="utf-8", newline="") as f:
    f.write(_v1_src)
p1 = load_path("plugin_materialize_v1", _p1_file)

MARK = {"type": "delete"}

print("== 臂 A：插件 v2 vs 侵入式 v2（全语料，对象标记）==")
for case in corpus.CASES:
    msgs, tools, strip = corpus.concretize(case, MARK)
    out_p, segs_p = p2.materialize(msgs, tools=tools,
                                   strip_positions=set(strip))
    out_i, segs_i = inv2.materialize(msgs, tools=tools,
                                     strip_positions=set(strip))
    check(f"A {case['name']} · out 逐项相等", out_p == out_i,
          f"plugin={out_p[:2]} invasive={out_i[:2]}")
    check(f"A {case['name']} · segments 逐项相等", segs_p == segs_i,
          f"diff at {[i for i, (a, b) in enumerate(zip(segs_p, segs_i)) if a != b][:2]}")

print("== 臂 B：插件 v1（git 基线）vs 插件 v2（无标记渲染）==")


def _nomark(case):
    msgs, tools, _ = corpus.concretize(case, None)
    out = []
    for m in msgs:
        m = dict(m)
        if m.get("cache_control") is None:
            m.pop("cache_control", None)
        c = m.get("content")
        if isinstance(c, list):
            m["content"] = [dict({k: v for k, v in b.items()
                                  if k != "cache_control"})
                            if b.get("cache_control") is None else b
                            for b in c]
        out.append(m)
    return out, tools


for case in corpus.CASES:
    msgs, tools = _nomark(case)
    out_v2, segs_v2 = p2.materialize(msgs, tools=tools)
    check(f"B {case['name']} · v2 无标记 → 零段", segs_v2 == [], segs_v2)
    try:
        msgs_eff, _labels = p1.materialize(msgs, tools=tools)
        err = None
    except Exception as e:
        msgs_eff, err = None, repr(e)
    check(f"B {case['name']} · v1 渲染 == v2 渲染",
          err is None and msgs_eff == out_v2,
          f"v1_err={err} v1={str(msgs_eff)[:200]} v2={str(out_v2)[:200]}")

print(f"\nRESULT: {PASS} PASS / {FAIL} FAIL", flush=True)
sys.exit(1 if FAIL else 0)
