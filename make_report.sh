#!/bin/bash
# ============ 基准报告可视化（离线，只读 report.json）============
# 用法：bash make_report.sh [结果目录，默认 results_lazy_bench]
set -u
OUT=${1:-results_lazy_bench}
cd "$(dirname "$0")" || exit 1

python3 visualize_bench.py "$OUT" || exit 1
python3 check_report_html.py "$OUT/report.html" || true
echo ""
echo "浏览器打开查看：$OUT/report.html"