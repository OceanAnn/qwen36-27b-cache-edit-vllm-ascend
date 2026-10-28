#!/bin/bash
# 导出容器内两棵源码树的侵入式修改状态（核对用）。
# 输出（容器内 /workspace = 宿主机 /root/cache-edit-invasive）：
#   container-export-<date>/vllm/...          修改/新增文件副本（保留仓库内相对路径）
#   container-export-<date>/vllm-ascend/...
#   container-export-<date>/*-head.txt        基线 commit（改动打在哪个上游版本上）
#   container-export-<date>/*-status.txt      git status --short（改动全清单）
#   container-export-<date>/*-diff-stat.txt  git diff --stat HEAD（tracked 部分）
#   container-export-<date>/*-files.txt       导出文件清单
#   container-export-<date>/*-sha256.txt       容器内文件 sha256（核对锚点）
# 用法（容器内）: bash /workspace/invasive-cache-edit/deploy/export_container_state.sh
set -e
OUT=/workspace/container-export-$(date +%Y%m%d)
rm -rf "$OUT"
mkdir -p "$OUT/vllm" "$OUT/vllm-ascend"

export_repo () {
    repo="$1"; name="$2"
    cd "$repo"
    git rev-parse HEAD > "$OUT/$name-head.txt"
    git log -1 --oneline >> "$OUT/$name-head.txt"
    git status --short > "$OUT/$name-status.txt"
    git diff --stat HEAD > "$OUT/$name-diff-stat.txt"
    # 改动全清单：tracked（staged+unstaged，均相对 HEAD）+ untracked，
    # 只导 .py（overlay 全部是 .py；若 status 里出现非 .py 改动会在
    # status.txt 里可见，属核对线索）
    { git diff --name-only HEAD; git ls-files --others --exclude-standard; } \
        | sort -u | grep '\.py$' > "$OUT/$name-files.txt" || true
    : > "$OUT/$name-sha256.txt"
    while read -r f; do
        [ -f "$repo/$f" ] || { echo "SKIP(missing): $f"; continue; }
        mkdir -p "$OUT/$name/$(dirname "$f")"
        cp "$repo/$f" "$OUT/$name/$f"
        sha256sum "$f" >> "$OUT/$name-sha256.txt"
        echo "  exported $name/$f"
    done < "$OUT/$name-files.txt"
}

export_repo /vllm-workspace/vllm vllm
export_repo /vllm-workspace/vllm-ascend vllm-ascend

echo "=== exported to $OUT ==="
echo "py files: $(find "$OUT" -type f -name '*.py' | wc -l)"
