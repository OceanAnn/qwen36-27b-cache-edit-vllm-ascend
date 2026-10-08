#!/bin/bash
# T3-Bench 顺序按臂运行：测完 A → 重启 serve → B → 重启 serve → C。
# 每臂内部：每条轨迹 reset → 注入 prep → [B: 删除] → 提问（不设
# max_tokens，回答自然结束）。各臂结果 --append 合并进同一份报告。
# 用法：bash run_t3_seq.sh [dataset] [out_dir] [concurrency]
#   例：bash run_t3_seq.sh dataset results_t3_seq 1
#   臂序列可用 ARMS env 覆盖（默认 "A B B2 C"；墓碑对比：ARMS="B BN BT"）
set -e
DS=${1:-dataset}
OUT=${2:-results_t3_seq}
CONC=${3:-1}
ARMS=${ARMS:-A B B2 C}
cd "$(dirname "$0")" || exit 1

FIRST=1
for ARM in $ARMS; do
  echo ""
  echo "############ 臂 $ARM：启动 serve（冷启动，端口 8915）############"
  python3 serve_ctl.py start
  if [ "$FIRST" = "1" ]; then
    APPEND=""
    FIRST=0
  else
    APPEND="--append"
  fi
  echo "------------ 臂 $ARM：测试（$DS · 保留最近 5）------------"
  python3 -u bench_lazy_delete.py \
    --port 8915 --dataset "$DS" --out-dir "$OUT" --arms "$ARM" \
    --concurrency "$CONC" $APPEND
  echo "------------ 臂 $ARM：停止 serve（释放卡）------------"
  python3 serve_ctl.py stop
done

echo ""
echo "############ 报告 ############"
python3 visualize_bench.py "$OUT"
python3 check_report_html.py "$OUT/report.html" || true
echo "T3_SEQ_DONE: $OUT/report.html"