#!/bin/bash
# 容器内启动 vllm serve（cache-edit 实验服务）
# 用法（容器内）: bash /workspace/invasive-cache-edit/deploy/run_vllm_serve.sh
#   QWEN36_MAX_LEN=32768   上下文长度
#   QWEN36_EAGER=1         回 eager（默认 0 = 入图）
#   VLLM_PORT=8915         服务端口
#   CACHE_EDIT_PLUGIN=1    非侵入插件开关（Phase 0.5 探测期使用；
#                          Phase 3+ 侵入式生效后置 0 回归原生）
#   CACHE_EDIT_FRESH=1     （默认 1）启动前清 WAL（冒烟确定性）；
#                          置 0 保留 /tmp/cache_edit_state（重启恢复测试用）
# ⚠ 只在容器内执行——共享机器，宿主机禁止全局 pkill。
set -u
cd /workspace 2>/dev/null || true

MODEL=${QWEN36_MODEL:-/models/Qwen3.6-27B}
PORT=${VLLM_PORT:-8915}
# ⚠ 侵入式栈（overlay 生效）运行时必须置 0：插件仍 pip 装在容器里，
# 置 1 会两套系统并行挂载（重复路由 + ZMQ/UTILITY 双通道）。
# 插件版调试（对拍基线）才置 1。
export CACHE_EDIT_PLUGIN=${CACHE_EDIT_PLUGIN:-0}
# 共享机器：固定用卡 0-3（TP=4）。卡 6-7 他人在用，禁止改动这里。
export ASCEND_RT_VISIBLE_DEVICES=${QWEN36_DEVICES:-0,1,2,3}
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export CACHE_EDIT_RPC_PORT=${CACHE_EDIT_RPC_PORT:-25890}

# ---- 1) 清理本容器旧服务（含 vllm serve 主进程——它的 cmdline 不含
#         vllm.entrypoints，必须单列模式；从文件上下文执行不会自匹配）----
pkill -9 -f "VLLM::" 2>/dev/null && echo "killed old VLLM workers/engine"
pkill -9 -f "vllm.entrypoints" 2>/dev/null && echo "killed old serve (module)"
pkill -9 -f "vllm serve" 2>/dev/null && echo "killed old serve (cli)"
sleep 3

# ---- 2) 等卡 0-3 HBM 释放（SIGKILL 后驱动异步回收；基线 ~3.4GB）----
# npu-smi 行内有两对 "X / Y"（hugepages 与 HBM），取各行分子最大值
#（HBM 恒 ≥ hugepages；尾部 | 等噪声被 -oE 滤掉）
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

# ---- 3) WAL：默认清空（冒烟确定性）；CACHE_EDIT_FRESH=0 保留 ----
if [ "${CACHE_EDIT_FRESH:-1}" = "1" ]; then
    rm -rf /tmp/cache_edit_state && echo "WAL cleared (fresh state)"
fi

EAGER_FLAG=""
if [ "${QWEN36_EAGER:-0}" = "1" ]; then EAGER_FLAG="--enforce-eager"; fi

nohup vllm serve "$MODEL" \
  --served-model-name qwen36-27b \
  --tensor-parallel-size 4 \
  --max-model-len "${QWEN36_MAX_LEN:-32768}" \
  --gpu-memory-utilization 0.85 \
  --enable-prefix-caching \
  --trust-remote-code \
  $EAGER_FLAG \
  --port "$PORT" \
  > /tmp/vllm_serve.log 2>&1 &

echo "vllm serve starting pid $! (port $PORT, rpc $CACHE_EDIT_RPC_PORT)"
echo "watch: tail -f /tmp/vllm_serve.log    # 等 'Application startup complete'"
echo "health: curl -s http://localhost:$PORT/v1/cache/edit/health"
