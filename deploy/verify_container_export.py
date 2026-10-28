# -*- coding: utf-8 -*-
"""核对容器导出 vs 本地 overlay + 插入行数对账。

① 容器导出（container-export-20261027/）的 14 个 .py 与本地 overlay
   逐字节比对——证明"容器里跑的 == overlay 源码"。
② 对 7 个 tracked 修改文件：overlay vs overlay-pristine 的插入行数，
   与容器 git diff --stat 对账（讲解/README 里的 +N 行数字核查）。
"""
import difflib
import os

ROOT = r"D:\Desktop\全局自适应"
EXP = os.path.join(ROOT, "container-export-20261027")
OV = os.path.join(ROOT, "invasive-cache-edit", "overlay")
PRIS = os.path.join(ROOT, "invasive-cache-edit", "overlay-pristine")


def read(p):
    with open(p, "rb") as fh:
        return fh.read()


def lines_of(repo, path):
    for base in (os.path.join(OV, repo), os.path.join(PRIS, repo)):
        p = os.path.join(base, path.replace("/", os.sep))
        if os.path.exists(p):
            return p
    return None


print("== ① 容器导出 vs 本地 overlay（逐字节） ==")
match = mismatch = missing = 0
rows = []
for repo in ("vllm", "vllm-ascend"):
    with open(os.path.join(EXP, f"{repo}-files.txt"), encoding="utf-8") as fh:
        files = [l.strip() for l in fh if l.strip()]
    for f in files:
        exp_p = os.path.join(EXP, repo, f.replace("/", os.sep))
        ov_p = os.path.join(OV, repo, f.replace("/", os.sep))
        if not os.path.exists(ov_p):
            print(f"  [MISSING-LOCAL] {repo}/{f}")
            missing += 1
            continue
        same = read(exp_p) == read(ov_p)
        rows.append((repo, f, same))
        match += same
        mismatch += not same
        if not same:
            print(f"  [DIFF] {repo}/{f}")
print(f"  byte-identical: {match}/{match + mismatch + missing}"
      f"  (mismatch={mismatch}, missing-local={missing})")

print("\n== ② 插入行数对账（git diff --stat vs overlay↔pristine） ==")
# git diff --stat 的容器侧数字（vllm-diff-stat.txt / vllm-ascend-diff-stat.txt）
git_stat = {}
for repo in ("vllm", "vllm-ascend"):
    with open(os.path.join(EXP, f"{repo}-diff-stat.txt"),
              encoding="utf-8") as fh:
        for line in fh:
            parts = line.split("|")
            if len(parts) == 2:
                path = parts[0].strip()
                ins = parts[1].strip().split("+")[0].strip()
                try:
                    git_stat[(repo, path)] = int(ins)
                except ValueError:
                    pass

tracked = [
    ("vllm", "vllm/entrypoints/openai/api_server.py"),
    ("vllm", "vllm/entrypoints/openai/chat_completion/api_router.py"),
    ("vllm", "vllm/entrypoints/openai/chat_completion/protocol.py"),
    ("vllm", "vllm/v1/engine/async_llm.py"),
    ("vllm", "vllm/v1/engine/core.py"),
    ("vllm", "vllm/v1/engine/core_client.py"),
    ("vllm-ascend", "vllm_ascend/worker/worker.py"),
]
print(f"  {'file':<58} {'git':>5} {'pris':>5}  verdict")
tot_git = tot_pris = 0
for repo, f in tracked:
    ov_p = lines_of(repo, f)
    pr_p = os.path.join(PRIS, repo, f.replace("/", os.sep))
    if not os.path.exists(pr_p):
        # ascend pristine 的目录结构无 vllm-ascend 层（overlay-pristine/vllm_ascend/...）
        alt = os.path.join(PRIS, f.replace("/", os.sep))
        pr_p = alt if os.path.exists(alt) else pr_p
    g = git_stat.get((repo, f), "?")
    if os.path.exists(pr_p) and ov_p:
        a = read(pr_p).decode("utf-8").splitlines()
        b = read(ov_p).decode("utf-8").splitlines()
        added = sum(1 for l in difflib.unified_diff(a, b, n=0)
                    if l.startswith("+") and not l.startswith("+++"))
        removed = sum(1 for l in difflib.unified_diff(a, b, n=0)
                      if l.startswith("-") and not l.startswith("---"))
        tot_pris += added
        ok = "OK" if added == g else "MISMATCH"
        print(f"  {f:<58} {g!s:>5} {added:>5}  {ok}"
              f"{'  (-%d)' % removed if removed else ''}")
        if isinstance(g, int):
            tot_git += g
    else:
        print(f"  {f:<58} {g!s:>5}    ?  pristine 缺失: {pr_p}")
print(f"  {'TOTAL(tracked 7)':<58} {tot_git:>5} {tot_pris:>5}")

print("\n== 容器侧 git 证据（status 摘要） ==")
for repo in ("vllm", "vllm-ascend"):
    with open(os.path.join(EXP, f"{repo}-status.txt"), encoding="utf-8") as fh:
        st = [l.rstrip() for l in fh if l.strip()]
    print(f"  {repo}: {len(st)} entries; non-py: "
          f"{[l for l in st if not l.rstrip().endswith('.py')] or '无'}")
