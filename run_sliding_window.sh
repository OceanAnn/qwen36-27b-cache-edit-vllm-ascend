#!/bin/bash
# 滑动窗口删除测试：真实 agent 节奏（逐轮边走边删）vs 终态批删 三臂对比
# 用法: bash run_sliding_window.sh [轨迹文件夹] [结果目录]
#   KEEP_RECENT=5   滑窗保留最近 K 个 tool_result
#   GEN_TOKENS=2048 终态提问生成上限
cd "$(dirname "$(readlink -f "$0")")" || exit 1

DATA=${1:-dataset}
OUT=${2:-results_sw}
KEEP=${KEEP_RECENT:-5}
GEN=${GEN_TOKENS:-2048}
PORT=${VLLM_PORT:-8000}
mkdir -p "$OUT"

HEALTH="http://localhost:$PORT/v1/cache/edit/health"
if ! curl -s -m 3 "$HEALTH" | grep -q '"ok":true'; then
  echo "== serve 未运行，启动中..."
  bash run_vllm_serve.sh
  ok=""
  for i in $(seq 1 100); do
    if curl -s -m 3 "$HEALTH" | grep -q '"ok":true'; then ok=1; break; fi
    sleep 5
  done
  [ -z "$ok" ] && { echo "ERROR: serve 启动超时"; exit 1; }
fi
echo "== serve 就绪"

python3 -u sliding_window_test.py "$DATA" \
    --base-url "http://localhost:$PORT" \
    --keep-recent "$KEEP" --gen-tokens "$GEN" \
    --out-dir "$OUT" 2>&1 | tee "$OUT/run.log"
st=${PIPESTATUS[0]}
[ "$st" != "0" ] && { echo "ERROR: 测试失败"; exit "$st"; }

echo
echo "============================================================"
echo "  完成：$OUT/sw_report.html（三臂对比 + 逐轮命中/删除标记）"
echo "============================================================"
