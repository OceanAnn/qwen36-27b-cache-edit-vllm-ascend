#!/bin/bash
# vllm serve 模式启动（lmcache 风格：标准 vllm serve + 插件自动加载）
# 用法: bash run_vllm_serve.sh
#   QWEN36_MAX_LEN=32768   上下文长度（按最大轨迹调）
#   QWEN36_EAGER=1         回 eager（默认 0 = 入图，decode ~5x）
#   CACHE_EDIT_RPC_PORT=25890  API↔EngineCore 命令通道端口
cd "$(dirname "$(readlink -f "$0")")" || exit 1

MODEL=${QWEN36_MODEL:-/models/Qwen3.6-27B}
PORT=${VLLM_PORT:-8000}

# 清旧服务与孤儿 worker
# ⚠ vLLM setproctitle 会把 worker 进程改名为 VLLM::Worker_TPx /
#   VLLM::EngineCore——spawn_main 模式匹配不到，必须单列
pkill -9 -f "VLLM::Worker" 2>/dev/null && echo "killed VLLM workers"
pkill -9 -f "VLLM::EngineCore" 2>/dev/null && echo "killed VLLM engine core"
pkill -9 -f "vllm.entrypoints.openai.api_server" 2>/dev/null && echo "killed old serve (module)"
pkill -9 -f "vllm_service.py" 2>/dev/null && echo "killed old service"
# vllm serve CLI 主进程（容器专用环境，模式足够特异）
pkill -9 -f "vllm serve" 2>/dev/null && echo "killed old serve (cli)"
sleep 3
for pid in $(ps aux | grep -E "python3|vllm" | grep -vE "grep" | awk '{print $2}'); do
  cmdline=$(cat /proc/$pid/cmdline 2>/dev/null | tr '\0' ' ')
  case "$cmdline" in
    *spawn_main*|*multiprocessing*|*resource_tracker*|*VLLM::*|*"vllm serve"*)
      kill -9 $pid 2>/dev/null && echo "killed $pid";;
  esac
done
# 等 NPU 显存释放完（SIGKILL 后驱动异步回收）。
# ⚠ 共享机器：npu-smi 会列出其他容器的进程——只数**本容器**的 vLLM
#   相关进程（bash 脚本/tail 不会误匹配），本容器干净后额外等 15s 给驱动
for i in $(seq 1 36); do
  N=$(ps aux | grep -E "spawn_main|resource_tracker|VLLM::|vllm\.entrypoints|vllm serve|vllm_service\.py" \
      | grep -v grep | wc -l)
  if [ "${N:-0}" = "0" ]; then
    sleep 15
    echo "npu clear (本容器)"
    break
  fi
  echo "waiting npu release (${N} procs)..."
  sleep 5
done

export CACHE_EDIT_PLUGIN=1
# 默认后四卡（0-3 已被其他租户占用；改卡用 QWEN36_DEVICES=0,1,2,3）
export ASCEND_RT_VISIBLE_DEVICES=${QWEN36_DEVICES:-4,5,6,7}
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export CACHE_EDIT_RPC_PORT=${CACHE_EDIT_RPC_PORT:-25890}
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
echo "ready 检查: curl -s http://localhost:$PORT/v1/cache/edit/health"
