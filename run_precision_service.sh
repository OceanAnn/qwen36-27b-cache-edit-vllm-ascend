#!/bin/bash
# 精度测试服务启动（长上下文 + 图模式默认开）
# 用法: bash run_precision_service.sh
#   QWEN36_MAX_LEN=65536 bash run_precision_service.sh   # 按最大轨迹长度调
#   QWEN36_EAGER=1 bash run_precision_service.sh         # 回 eager 模式
cd "$(dirname "$(readlink -f "$0")")" || exit 1

export QWEN36_MAX_LEN=${QWEN36_MAX_LEN:-32768}
export QWEN36_EAGER=${QWEN36_EAGER:-0}
echo "starting service: QWEN36_MAX_LEN=$QWEN36_MAX_LEN QWEN36_EAGER=$QWEN36_EAGER"

# 1) 杀掉旧服务与孤儿 worker
pkill -9 -f "vllm_service.py" 2>/dev/null && echo "killed old service"
sleep 3
for pid in $(ps aux | grep -E "python3" | grep -vE "grep" | awk '{print $2}'); do
  cmdline=$(cat /proc/$pid/cmdline 2>/dev/null | tr '\0' ' ')
  case "$cmdline" in
    *spawn_main*|*multiprocessing*|*test_surgery*|*resource_tracker*|*test_vllm*|*test_perf*|*precision_test*|*replay_trajectory*)
      kill -9 $pid 2>/dev/null && echo "killed $pid";;
  esac
done
sleep 10
npu-smi info 2>/dev/null | sed -n '/Process id/,$p' | grep -cE "python" \
  | xargs -I{} echo "npu python procs left: {}"

# 2) 启动（日志 /tmp/vllm_service.log；就绪标志 engine ready，约 1-8 分钟）
export CACHE_EDIT_PLUGIN=1
export ASCEND_RT_VISIBLE_DEVICES=${QWEN36_DEVICES:-0,1,2,3}
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENABLE_V1_MULTIPROCESSING=0
nohup python3 -u vllm_service.py > /tmp/vllm_service.log 2>&1 &
echo "service starting pid $!"
echo "watch: tail -f /tmp/vllm_service.log   # 等 'engine ready'"
