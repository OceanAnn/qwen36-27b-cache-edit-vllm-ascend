#!/bin/bash
# ============ 三臂基准 serve 启动器（默认端口 8915）============
# 可配置（环境变量覆盖）：PORT / MODEL_PATH / CARDS / RPC_PORT
#   例：PORT=9000 MODEL_PATH=/data/Qwen3.6-27B bash start_bench_serve.sh
set -u
PORT=${PORT:-8915}
MODEL_PATH=${MODEL_PATH:-/models/Qwen3.6-27B}
CARDS=${CARDS:-4,5,6,7}
cd "$(dirname "$0")" || exit 1

export CACHE_EDIT_PLUGIN=1
export ASCEND_RT_VISIBLE_DEVICES=$CARDS
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export CACHE_EDIT_RPC_PORT=${RPC_PORT:-25890}
export QWEN36_MAX_LEN=32768
export CACHE_EDIT_MERGE_SPANS=1

echo "== 卡状态（应均为基线占用）=="
npu-smi info 2>/dev/null | grep "0000:" || true

echo "== 清理残留 =="
pkill -9 -f "vllm serve" 2>/dev/null; pkill -9 -f "VLLM::" 2>/dev/null
pkill -9 -f spawn_main 2>/dev/null; sleep 3

echo "== 启动 serve: port=$PORT model=$MODEL_PATH cards=$CARDS =="
setsid nohup vllm serve "$MODEL_PATH" \
  --served-model-name qwen36-27b \
  --tensor-parallel-size 4 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.78 \
  --enable-prefix-caching \
  --trust-remote-code \
  --port "$PORT" \
  > /tmp/vllm_serve.log 2>&1 < /dev/null &
echo "launched pid $!（模型加载约 5-8 分钟）"

for i in $(seq 1 120); do
  if curl -s -m 3 "http://localhost:$PORT/v1/cache/edit/health" \
      | grep -q '"ok":true'; then
    echo "READY: http://localhost:$PORT"
    exit 0
  fi
  sleep 5
done
echo "ERROR: serve 500s 未就绪，查 /tmp/vllm_serve.log"
exit 1