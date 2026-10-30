# -*- coding: utf-8 -*-
"""materialize 新旧对拍（purge-legacy-contract / 任务 3.6）。

验收设计决策 D4：契约 v2 重写后，物化渲染与段注册必须与契约 v1 实现
**逐字节 / 逐字段一致**（同一 OpenAI 输入；旧实现打裸常量 "delete"，
新实现打对象 {"type": "delete"}，其余参数完全相同）。

对拍口径：
  out 消息列表       —— dict 相等（content 字符串逐字节）
  segments 段清单    —— dict 相等（pos/ref/mi/off/text/occurrence 逐字段）

运行：python deploy/test_materialize_parity.py（无 vllm 依赖，任意机器）
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..", "overlay", "vllm", "vllm", "entrypoints",
                   "openai", "cache_edit")

PASS = FAIL = 0


def load_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check(name, cond, detail=""):
    global PASS, FAIL
    PASS, FAIL = PASS + bool(cond), FAIL + (not cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}"
          f"{('  ' + str(detail)[:300]) if (detail and not cond) else ''}",
          flush=True)


def first_diff(a, b):
    """定位两列表的首个差异（诊断输出用）。"""
    for k in range(max(len(a), len(b))):
        xa = a[k] if k < len(a) else "<missing>"
        xb = b[k] if k < len(b) else "<missing>"
        if xa != xb:
            return f"[{k}] new={xa!r} old={xb!r}"
    return "identical"


legacy = load_path("legacy_materialize_v1",
                   os.path.join(HERE, "legacy_materialize_v1.py"))
mat_v2 = load_path("materialize_v2",
                   os.path.join(PKG, "materialize.py"))
corpus = load_path("materialize_corpus",
                   os.path.join(HERE, "materialize_corpus.py"))

print("== materialize 新旧对拍（渲染字节 + 段注册）==")
for case in corpus.CASES:
    name = case["name"]
    msgs_old, tools, strip = corpus.concretize(case, "delete")
    msgs_new, _, _ = corpus.concretize(case, {"type": "delete"})
    try:
        out_old, segs_old = legacy.materialize(
            msgs_old, tools=tools, strip_positions=strip)
        old_err = None
    except Exception as e:
        out_old, segs_old, old_err = None, None, repr(e)
    try:
        out_new, segs_new = mat_v2.materialize(
            msgs_new, tools=tools, strip_positions=strip)
        new_err = None
    except Exception as e:
        out_new, segs_new, new_err = None, None, repr(e)

    if old_err or new_err:
        check(f"{name}（异常口径一致）",
              (old_err is None) == (new_err is None),
              f"old={old_err} new={new_err}")
        continue
    check(f"{name} · out 渲染逐字节一致",
          out_new == out_old, first_diff(out_new, out_old))
    check(f"{name} · segments 逐字段一致",
          segs_new == segs_old, first_diff(segs_new, segs_old))

print(f"\nRESULT: {PASS} PASS / {FAIL} FAIL")
sys.exit(1 if FAIL else 0)
