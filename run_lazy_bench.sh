#!/bin/bash
# 懒删除基准一键运行：起 serve（后四卡 4-7）→ 多轨迹四臂基准 → 可视化
# → 保存结果 → 停 serve 释放卡。用法：bash run_lazy_bench.sh [dataset目录或文件]
set -u
DS=${1:-dataset}
OUT=results_lazy_bench
cd /workspace/qwen36-27b-cache-edit/vllm_plugin || exit 1
export CACHE_EDIT_PLUGIN=1
export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export CACHE_EDIT_RPC_PORT=25890
export QWEN36_MAX_LEN=32768
export CACHE_EDIT_MERGE_SPANS=1
export CACHE_EDIT_LAZY_DELETE=4096

echo "==== [1/6] 测试前卡状态 ===="
npu-smi info 2>/dev/null | grep "0000:" || true

echo "==== [2/6] 启动 serve（后四卡，lazy=4096）===="
pkill -9 -f "vllm serve" 2>/dev/null; pkill -9 -f "VLLM::" 2>/dev/null
pkill -9 -f "spawn_main" 2>/dev/null; sleep 3
setsid nohup vllm serve /models/Qwen3.6-27B \
  --served-model-name qwen36-27b \
  --tensor-parallel-size 4 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.78 \
  --enable-prefix-caching \
  --trust-remote-code \
  --port 8000 \
  > /tmp/vllm_serve.log 2>&1 < /dev/null &
echo "launched pid $!"
ok=""
for i in $(seq 1 100); do
  if curl -s -m 3 http://localhost:8000/v1/cache/edit/health | grep -q '"ok":true'; then
    ok=1; break; fi
  sleep 5
done
[ -z "$ok" ] && { echo "ERROR: serve 启动超时，查 /tmp/vllm_serve.log"; exit 1; }
echo "serve ready"

echo "==== [3/6] 四臂基准 ===="
python3 -u bench_lazy_delete.py --dataset "$DS" --out-dir "$OUT" 2>&1 | tee "$OUT/run.log"
st=$?
[ "$st" != "0" ] && echo "WARN: bench exit=$st（继续出报告）"

echo "==== [4/6] 可视化 ===="
python3 visualize_bench.py "$OUT"

echo "==== [5/6] 停 serve 释放卡 ===="
pkill -9 -f "vllm serve" 2>/dev/null; pkill -9 -f "VLLM::" 2>/dev/null
pkill -9 -f "spawn_main" 2>/dev/null; sleep 5
echo "remaining vllm: $(ps aux | grep -E 'vllm serve|spawn_main' | grep -v grep | wc -l)"
npu-smi info 2>/dev/null | grep "0000:" || true

echo "==== [6/6] 完成 ===="
echo "结果：$OUT/{report.html, report.json, requests.jsonl, run.log}"
echo "BENCH_DONE"