#!/bin/bash
# 启动 vLLM cache edit 服务（后台；先彻底清掉旧服务与孤儿 worker）
cd "$(dirname "$(readlink -f "$0")")" || exit 1

# 1) 杀掉 vllm_service 主进程（含其 nohup/bash 包装）
pkill -9 -f "vllm_service.py" 2>/dev/null && echo "killed old service" 
sleep 3
# 2) 杀孤儿（spawn worker / 资源追踪 / 旧测试）
for pid in $(ps aux | grep -E "python3" | grep -vE "grep" | awk '{print $2}'); do
  cmdline=$(cat /proc/$pid/cmdline 2>/dev/null | tr '\0' ' ')
  case "$cmdline" in
    *spawn_main*|*multiprocessing*|*probe_engine*|*test_surgery*|*diag_*|*resource_tracker*|*test_vllm*|*test_perf*)
      kill -9 $pid 2>/dev/null && echo "killed $pid";;
  esac
done
sleep 10
npu-smi info 2>/dev/null | sed -n '/Process id/,$p' | grep -cE "python" | xargs -I{} echo "npu python procs left: {}"

export CACHE_EDIT_PLUGIN=1
export ASCEND_RT_VISIBLE_DEVICES=${QWEN36_DEVICES:-0,1,2,3}
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENABLE_V1_MULTIPROCESSING=0
# QWEN36_EAGER=1（默认，eager 已验证）/ 0（入图：FULL+PIECEWISE ACLGraph）
export QWEN36_EAGER=${QWEN36_EAGER:-1}
nohup python3 -u vllm_service.py > /tmp/vllm_service.log 2>&1 &
echo "service starting pid $! (QWEN36_EAGER=$QWEN36_EAGER)"
