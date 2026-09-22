#!/bin/bash
# ============ 三臂基准测试（serve 需已运行，默认端口 8915）============
# 用法：bash run_bench.sh [dataset目录或文件]
#   可配置：PORT（须与 serve 一致）/ OUT（结果目录）/ KEEP（保留段数）/ GEN（生成token）
set -u
PORT=${PORT:-8915}
DS=${1:-dataset}
OUT=${OUT:-results_lazy_bench}
cd "$(dirname "$0")" || exit 1

BENCH_PORT=$PORT python3 -u bench_lazy_delete.py \
  --dataset "$DS" --out-dir "$OUT" \
  --keep-recent "${KEEP:-5}" --gen-tokens "${GEN:-2048}"
st=$?
echo ""
echo "原始数据：$OUT/report.json + $OUT/requests.jsonl"
echo "出报告：bash make_report.sh $OUT"
exit $st