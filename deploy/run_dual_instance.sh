#!/bin/bash
# 双实例多实例测试环境（multi-instance-cache-edit）：
#   两个 TP=2 vLLM 实例（卡 0-1 / 卡 2-3，端口 8915/8916）+ mini 共享账本（8930）
# 用法（容器内）: bash /workspace/invasive-cache-edit/deploy/run_dual_instance.sh
#   QWEN36_MAX_LEN=65536   上下文长度（默认 65536——TP=2 显存平衡点）
# ⚠ 共享机器：只在容器内执行；卡 4-7 他人占用，禁止改动。
set -u
cd /workspace 2>/dev/null || true

MODEL=${QWEN36_MODEL:-/models/Qwen3.6-27B}
MAXLEN=${QWEN36_MAX_LEN:-65536}
LEDGER_PORT=${LEDGER_PORT:-8930}

export CACHE_EDIT_PLUGIN=${CACHE_EDIT_PLUGIN:-0}   # 插件版双实例：置 1
export CACHE_EDIT_API=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# ---- 1) 清理本容器全部旧服务（双实例每次从干净状态起）----
pkill -9 -f "VLLM::" 2>/dev/null && echo "killed old VLLM workers/engine"
pkill -9 -f "vllm.entrypoints" 2>/dev/null && echo "killed old serve (module)"
pkill -9 -f "vllm serve" 2>/dev/null && echo "killed old serve (cli)"
pkill -9 -f "ledger_server" 2>/dev/null && echo "killed old ledger"
sleep 3

# ---- 2) 等卡 0-3 HBM 释放（基线 ~3.4GB）----
echo "waiting NPU release (cards 0-3)..."
for i in $(seq 1 36); do
    USED=$(npu-smi info 2>/dev/null | grep -oE '[0-9]+ */ *[0-9]+' \
        | awk -F'/' '{gsub(/ /, "", $1); print $1 + 0}' \
        | sort -rn | head -1)
    [ -z "$USED" ] && USED=99999
    if [ "$USED" -lt 5000 ]; then
        echo "NPU clear (max used ${USED}MB) after ~$((i*5))s"
        break
    fi
    [ "$i" = "36" ] && echo "WARN: HBM still held (${USED}MB), starting anyway"
    sleep 5
done

# ---- 3) mini 共享账本 ----
export CACHE_EDIT_LEDGER_BACKEND=http
export CACHE_EDIT_LEDGER_URL="http://localhost:${LEDGER_PORT}"
nohup python /workspace/invasive-cache-edit/deploy/ledger_server.py \
    --port "$LEDGER_PORT" > /tmp/ledger_server.log 2>&1 &
echo "ledger server starting pid $! (port $LEDGER_PORT)"

# ---- 4) 实例 A：卡 0-1，端口 8915，rpc 25890 ----
( export ASCEND_RT_VISIBLE_DEVICES=0,1
  export CACHE_EDIT_RPC_PORT=25890
  nohup vllm serve "$MODEL" \
    --served-model-name qwen36-27b \
    --tensor-parallel-size 2 \
    --max-model-len "$MAXLEN" \
    --gpu-memory-utilization 0.85 \
    --enable-prefix-caching \
    --trust-remote-code \
    --port 8915 \
    > /tmp/vllm_a.log 2>&1 &
  echo "instance A starting pid $! (port 8915, cards 0-1)" )

# ---- 5) 实例 B：卡 2-3，端口 8916，rpc 25891 ----
( export ASCEND_RT_VISIBLE_DEVICES=2,3
  export CACHE_EDIT_RPC_PORT=25891
  nohup vllm serve "$MODEL" \
    --served-model-name qwen36-27b \
    --tensor-parallel-size 2 \
    --max-model-len "$MAXLEN" \
    --gpu-memory-utilization 0.85 \
    --enable-prefix-caching \
    --trust-remote-code \
    --port 8916 \
    > /tmp/vllm_b.log 2>&1 &
  echo "instance B starting pid $! (port 8916, cards 2-3)" )

echo ""
echo "watch A: grep -c 'Application startup complete' /tmp/vllm_a.log"
echo "watch B: grep -c 'Application startup complete' /tmp/vllm_b.log"
echo "ledger: curl -s http://localhost:${LEDGER_PORT}/stats"
echo "tests:  python /workspace/invasive-cache-edit/deploy/test_multi_instance.py"
