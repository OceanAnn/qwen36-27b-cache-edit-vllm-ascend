#!/bin/bash
# ============ 三臂基准一体化：起 serve(8915) → 测试 → 报告 → 释放卡 ============
# 用法：bash bench_all.sh [dataset目录或文件]
#   可配置：PORT / MODEL_PATH / CARDS / KEEP / GEN / OUT
set -u
DS=${1:-dataset}
cd "$(dirname "$0")" || exit 1

echo "======== [1/4] 启动 serve ========"
bash start_bench_serve.sh || exit 1

echo "======== [2/4] 三臂基准 ========"
OUT=${OUT:-results_lazy_bench}
BENCH_PORT=${PORT:-8915} python3 -u bench_lazy_delete.py \
  --dataset "$DS" --out-dir "$OUT" \
  --keep-recent "${KEEP:-5}" --gen-tokens "${GEN:-2048}"

echo "======== [3/4] 报告 ========"
python3 visualize_bench.py "$OUT"
python3 check_report_html.py "$OUT/report.html" || true

echo "======== [4/4] 停 serve 释放卡 ========"
pkill -9 -f "vllm serve" 2>/dev/null; pkill -9 -f "VLLM::" 2>/dev/null
pkill -9 -f spawn_main 2>/dev/null; sleep 5
echo "残留进程: $(ps aux | grep -E 'vllm serve|spawn_main' | grep -v grep | wc -l)"
npu-smi info 2>/dev/null | grep "0000:" || true

echo ""
echo "完成。报告：$OUT/report.html（浏览器打开）"
echo "BENCH_ALL_DONE"