#!/bin/bash
# 精度测试请求发送器（需服务已启动：run_precision_service.sh）
# 用法: bash run_precision_test.sh <轨迹目录或jsonl...> [结果目录]
#   KEEP_RECENT=5   保留最近 K 个 tool_result（代用删除策略）
#   GEN_TOKENS=512  生成上限
#   WINDOW=0        W 窗口（0=纯 AMORTIZE）
cd "$(dirname "$(readlink -f "$0")")" || exit 1

DATA=${1:-dataset}
OUT=${2:-results}
mkdir -p "$OUT"

python3 -u precision_test.py "$DATA" \
  --keep-recent "${KEEP_RECENT:-5}" \
  --gen-tokens "${GEN_TOKENS:-512}" \
  --window "${WINDOW:-0}" \
  --out-dir "$OUT" 2>&1 | tee "$OUT/run_$(date +%H%M%S).log"
