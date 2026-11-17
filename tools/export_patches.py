# -*- coding: utf-8 -*-
"""重导出 diffs/*.patch（purge-legacy-contract / 任务 7.2）。

口径与历史 patch 一致：
  - git diff（a/ b/ 前缀、index 行、new file mode 100755 for 新文件）
  - vllm 仓库路径前缀 vllm/（= 容器内 /vllm-workspace/vllm 仓库根）
  - vllm-ascend 仓库路径前缀 vllm_ascend/
  - 旧树 = overlay-pristine（被改文件的上游原版）；新树 = overlay（当前）

用法：python tools/export_patches.py
"""
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (patch 名, 旧树根, 新树根, 文件清单[(repo 相对路径, 是否新文件)])
JOBS = [
    ("vllm-cache-edit.patch",
     os.path.join(ROOT, "overlay-pristine"),       # 无 wrapper：vllm/ 即仓库根
     os.path.join(ROOT, "overlay", "vllm"),
     [
         ("vllm/entrypoints/openai/api_server.py", False),
         ("vllm/entrypoints/openai/chat_completion/api_router.py", False),
         ("vllm/entrypoints/openai/chat_completion/protocol.py", False),
         ("vllm/v1/engine/async_llm.py", False),
         ("vllm/v1/engine/core.py", False),
         ("vllm/v1/engine/core_client.py", False),
         ("vllm/entrypoints/openai/cache_edit/__init__.py", True),
         ("vllm/entrypoints/openai/cache_edit/api.py", True),
         ("vllm/entrypoints/openai/cache_edit/flow.py", True),
         ("vllm/entrypoints/openai/cache_edit/ledger.py", True),
         ("vllm/entrypoints/openai/cache_edit/materialize.py", True),
         ("vllm/entrypoints/openai/cache_edit/state.py", True),
         ("vllm/v1/core/kv_cache_editor.py", True),
     ]),
    ("vllm-ascend-cache-edit.patch",
     os.path.join(ROOT, "overlay-pristine"),       # 无 wrapper
     os.path.join(ROOT, "overlay", "vllm-ascend"),
     [
         ("vllm_ascend/worker/worker.py", False),
         ("vllm_ascend/worker/cache_edit_ops.py", True),
     ]),
]

# 0.30 基线（overlay-030）：旧树 = findings/030-port/orig030（0.30 上游
# 原版快照）。与 0.25 口径的差异：api_server.py 挂载点迁
# launchers/api_server/routers.py；protocol.py 退役（0.30 上游原生
# session_id）；其余 4 改 + 7 新 + ascend 2 同款。
JOBS_030 = [
    ("vllm-cache-edit-030.patch",
     os.path.join(ROOT, "findings", "030-port", "orig030", "vllm"),
     os.path.join(ROOT, "overlay-030", "vllm"),
     [
         ("vllm/entrypoints/launchers/api_server/routers.py", False),
         ("vllm/entrypoints/openai/chat_completion/api_router.py", False),
         ("vllm/v1/engine/async_llm.py", False),
         ("vllm/v1/engine/core.py", False),
         ("vllm/v1/engine/core_client.py", False),
         ("vllm/entrypoints/openai/cache_edit/__init__.py", True),
         ("vllm/entrypoints/openai/cache_edit/api.py", True),
         ("vllm/entrypoints/openai/cache_edit/flow.py", True),
         ("vllm/entrypoints/openai/cache_edit/ledger.py", True),
         ("vllm/entrypoints/openai/cache_edit/materialize.py", True),
         ("vllm/entrypoints/openai/cache_edit/state.py", True),
         ("vllm/v1/core/kv_cache_editor.py", True),
     ]),
    ("vllm-ascend-cache-edit-030.patch",
     os.path.join(ROOT, "findings", "030-port", "orig030", "vllm-ascend"),
     os.path.join(ROOT, "overlay-030", "vllm-ascend"),
     [
         ("vllm_ascend/worker/worker.py", False),
         ("vllm_ascend/worker/cache_edit_ops.py", True),
     ]),
]


def run(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True,
                       encoding="utf-8", errors="replace",
                       shell=(os.name == "nt"))
    if r.returncode != 0:
        raise RuntimeError(f"{cmd} -> {r.returncode}\n{r.stdout}\n{r.stderr}")
    return r.stdout


def export(patch_name, old_root, new_root, files):
    tmp = tempfile.mkdtemp(prefix="patchexp-")
    repo = os.path.join(tmp, "repo")
    os.makedirs(repo)
    run(["git", "init", "-q"], repo)
    run(["git", "config", "user.email", "export@local"], repo)
    run(["git", "config", "user.name", "patch-export"], repo)
    run(["git", "config", "core.autocrlf", "false"], repo)
    run(["git", "config", "core.fileMode", "true"], repo)

    def put(rel, src):
        dst = os.path.join(repo, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)

    # ---- 旧树（基线提交）----
    for rel, is_new in files:
        if not is_new:
            put(rel, os.path.join(old_root, rel))
    run(["git", "add", "-A"], repo)
    run(["git", "commit", "-q", "-m", "base"], repo)

    # ---- 新树（当前 overlay）----
    for rel, is_new in files:
        put(rel, os.path.join(new_root, rel))
    run(["git", "add", "-A"], repo)
    for rel, is_new in files:
        if is_new:  # 历史口径：新文件 100755
            run(["git", "update-index", "--chmod=+x", rel], repo)
    run(["git", "commit", "-q", "-m", "cache-edit"], repo)

    diff = run(["git", "diff", "HEAD~1", "HEAD"], repo)
    out_path = os.path.join(ROOT, "diffs", patch_name)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(diff)
    nfiles = diff.count("diff --git ")
    nminus = sum(1 for l in diff.splitlines() if l.startswith("-")
                 and not l.startswith("---"))
    nplus = sum(1 for l in diff.splitlines() if l.startswith("+")
                and not l.startswith("+++"))
    print(f"{patch_name}: {nfiles} files, patch 口径 -{nminus}/+{nplus} 行")
    shutil.rmtree(tmp, ignore_errors=True)


def main():
    suite = sys.argv[1] if len(sys.argv) > 1 else "025"
    jobs = JOBS if suite in ("025", "") else JOBS_030
    if suite not in ("025", "030", ""):
        sys.exit(f"unknown suite {suite!r} (use 025|030)")
    for patch_name, old_root, new_root, files in jobs:
        for rel, is_new in files:
            src = os.path.join(new_root, rel)
            if not os.path.exists(src):
                sys.exit(f"missing new-tree file: {src}")
            if not is_new and not os.path.exists(os.path.join(old_root, rel)):
                sys.exit(f"missing pristine file for {rel}")
        export(patch_name, old_root, new_root, files)


if __name__ == "__main__":
    main()
