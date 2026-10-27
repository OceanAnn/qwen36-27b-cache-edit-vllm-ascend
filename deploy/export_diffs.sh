#!/bin/bash
# 导出改动 diff 存档（容器内执行 → /workspace/invasive-cache-edit/diffs/）
# 用法: bash /workspace/invasive-cache-edit/deploy/export_diffs.sh
set -e
OUT=/workspace/invasive-cache-edit/diffs
mkdir -p "$OUT"

cd /vllm-workspace/vllm
git add -A vllm/entrypoints/openai/cache_edit vllm/v1/core/kv_cache_editor.py 2>/dev/null || true
git diff HEAD > "$OUT/vllm-cache-edit.patch"
echo "vllm: $(grep -c '^diff --git' $OUT/vllm-cache-edit.patch) files, $(wc -l < $OUT/vllm-cache-edit.patch) lines"

cd /vllm-workspace/vllm-ascend
git add -A vllm_ascend/worker/cache_edit_ops.py 2>/dev/null || true
git diff HEAD > "$OUT/vllm-ascend-cache-edit.patch"
echo "vllm-ascend: $(grep -c '^diff --git' $OUT/vllm-ascend-cache-edit.patch) files, $(wc -l < $OUT/vllm-ascend-cache-edit.patch) lines"
echo "diffs exported to $OUT"
