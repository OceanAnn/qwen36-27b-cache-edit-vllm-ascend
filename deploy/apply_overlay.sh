#!/bin/bash
# 应用本地 overlay 到容器内源码树（/vllm-workspace/{vllm,vllm-ascend}）
# 用法（容器内）: bash /workspace/invasive-cache-edit/deploy/apply_overlay.sh
#   --revert 可回滚（git checkout 恢复被改文件）
set -e
# OVERLAY_DIR：默认 overlay/（0.25.1 基线，910B3/B4）；
# 310P（vllm 0.26 树）用 /workspace/invasive-cache-edit/overlay-026
OV="${OVERLAY_DIR:-/workspace/invasive-cache-edit/overlay}"

if [ "${1:-}" = "--revert" ]; then
    echo "=== revert overlay changes (git) ==="
    (cd /vllm-workspace/vllm && git checkout -- . && git clean -fd vllm/entrypoints/openai/cache_edit 2>/dev/null || true)
    (cd /vllm-workspace/vllm-ascend && git checkout -- .)
    echo "reverted."
    exit 0
fi

echo "=== apply overlay → /vllm-workspace ==="
# vllm core（mkdir -p：新包目录 cache_edit/ 首次应用时不存在）
(cd "$OV/vllm" && find vllm -name "*.py" -type f | while read -r f; do
    mkdir -p "$(dirname "/vllm-workspace/vllm/$f")"
    echo "  vllm/$f"
    cp "$OV/vllm/$f" "/vllm-workspace/vllm/$f"
done)
# vllm-ascend
(cd "$OV/vllm-ascend" && find vllm_ascend -name "*.py" -type f | while read -r f; do
    mkdir -p "$(dirname "/vllm-workspace/vllm-ascend/$f")"
    echo "  vllm-ascend/$f"
    cp "$OV/vllm-ascend/$f" "/vllm-workspace/vllm-ascend/$f"
done)

echo "=== git status（改动清单）==="
(cd /vllm-workspace/vllm && git status --short | head -20)
(cd /vllm-workspace/vllm-ascend && git status --short | head -10)

echo "=== 编译检查（import 级）==="
python -c "import ast; import glob
for p in glob.glob('/vllm-workspace/vllm/vllm/entrypoints/openai/cache_edit/*.py'):
    ast.parse(open(p).read())
print('cache_edit pkg syntax OK')"
echo "APPLIED"
