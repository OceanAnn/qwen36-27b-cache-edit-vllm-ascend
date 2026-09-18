#!/bin/bash
# 通用后台 runner：环境变量 TARGET 指定脚本名（默认 test_surgery_e2e）
cd "$(dirname "$(readlink -f "$0")")" || exit 1
TARGET=${TARGET:-test_surgery_e2e}

for pid in $(ps aux | grep -E "python3" | grep -vE "grep|service\.py" | awk '{print $2}'); do
  cmdline=$(cat /proc/$pid/cmdline 2>/dev/null | tr '\0' ' ')
  case "$cmdline" in
    *spawn_main*|*multiprocessing*|*probe_engine*|*test_surgery*|*diag_*|*resource_tracker*)
      kill -9 $pid 2>/dev/null && echo "killed $pid";;
  esac
done
sleep 8

export CACHE_EDIT_PLUGIN=1
export ASCEND_RT_VISIBLE_DEVICES=${QWEN36_DEVICES:-0,1,2,3}
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENABLE_V1_MULTIPROCESSING=0
nohup python3 -u $TARGET.py > /tmp/surgery_e2e.log 2>&1 &
echo "started $TARGET pid $!"
