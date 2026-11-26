#!/bin/bash
# 容器内编排：单实例（单引擎+单 API 进程）http 账本两条路径实证。
# 前提：修复版 flow 已部署；本脚本由宿主机 docker exec 调入。
# 路径 R：并发竞态（http read IO 让出）→ 预期 beyond guard region
# 路径 S：重启残留（确定性）→ 预期 beyond guard region
# memory 对照轮已另行跑过（预期零跳过）。
cd /workspace/invasive-cache-edit/deploy || exit 2

echo ===ENSURE_LEDGER_SERVER===
if ! curl -s -m 3 -o /dev/null http://localhost:8930/ledger/__probe; then
  nohup python3 ledger_server.py --port 8930 >/tmp/ledger_server.log 2>&1 &
  sleep 3
fi
curl -s -m 3 -o /dev/null -w "ledger_server http=%{http_code}\n" \
  http://localhost:8930/ledger/__probe

wait_ready() {
  for i in $(seq 1 90); do
    code=$(curl -s -m 5 -o /dev/null -w %{http_code} \
      http://localhost:8915/v1/cache/edit/health 2>/dev/null)
    if [ "$code" = "200" ]; then echo "ready after ~$((i*15))s"; return 0; fi
    sleep 15
  done
  echo "READY TIMEOUT"; tail -5 /tmp/vllm_serve.log; return 1
}

start_http() {
  # 幂等：已是 http 且健康 → 复用（force 参数强制重启，供路径 S 用）
  if [ "${1:-}" != "force" ]; then
    b=$(curl -s -m 5 http://localhost:8915/v1/cache/edit/health 2>/dev/null \
      | grep -oE 'http\([^)]*\)')
    if [ -n "$b" ]; then echo "REUSE_HTTP_SERVE $b"; return 0; fi
  fi
  # 顺序关键：先杀旧 serve，再等显存回收，最后启动。
  # （若先等显存再杀旧进程，旧 serve 占着 25GB 永远等不到空闲。）
  pkill -9 -f "VLLM::" 2>/dev/null
  pkill -9 -f "vllm.entrypoints" 2>/dev/null
  pkill -9 -f "vllm serve" 2>/dev/null
  # 驱动显存回收极慢：npu-smi 回基线 ≠ 进程口径回收完成。
  # 以 torch mem_get_info 为准，等真实空闲 >=26GiB 再启动。
  for i in $(seq 1 120); do
    free=$(ASCEND_RT_VISIBLE_DEVICES=0 python3 -c "import torch,torch_npu;torch.npu.set_device(0);f,t=torch.npu.mem_get_info(0);print(int(f/2**30))" 2>/dev/null | tail -1)
    if [ "${free:-0}" -ge 26 ]; then echo "torch_free=${free}GiB ok"; break; fi
    sleep 10
  done
  VLLM_PORT=8915 QWEN36_TP=4 VLLM_USE_V2_MODEL_RUNNER=1 \
  CACHE_EDIT_LEDGER_BACKEND=http CACHE_EDIT_LEDGER_URL=http://localhost:8930 \
    bash run_vllm_serve.sh
  sleep 20
  wait_ready || exit 3
  echo ===BACKEND===
  curl -s -m 5 http://localhost:8915/v1/cache/edit/health \
    | grep -oE 'memory\([^)]*\)|http\([^)]*\)|redis[^,}]*'
}

echo ===PATH_R_START_HTTP_SERVE===
start_http
echo ===PATH_R_RACE_ROUNDS===
for r in 1 2 3; do
  echo "ROUND_$r stagger=0.4"
  python3 test_single_instance_race.py --n 40 --stagger 0.4 2>&1 \
    | grep -E "T0|CONCURRENT|DONE"
done
for r in 4 5; do
  echo "ROUND_$r stagger=0.15"
  python3 test_single_instance_race.py --n 40 --stagger 0.15 2>&1 \
    | grep -E "T0|CONCURRENT|DONE"
done
echo ===PATH_R_GREP===
echo -n "beyond_guard_region="; grep -c "beyond guard region" /tmp/vllm_serve.log
echo -n "bad_span="; grep -c "bad span" /tmp/vllm_serve.log
grep -m3 "beyond guard region" /tmp/vllm_serve.log

echo ===PATH_S_RESTART_RESIDUE===
SID="sir-$(date +%s)"
echo "SID=$SID"
python3 test_single_instance_restart.py --phase a --sid "$SID" || exit 4
echo ===PATH_S_RESTART_SERVE===
start_http force
python3 test_single_instance_restart.py --phase c --sid "$SID"
echo ===PATH_S_GREP===
echo -n "beyond_guard_region="; grep -c "beyond guard region" /tmp/vllm_serve.log
echo -n "bad_span="; grep -c "bad span" /tmp/vllm_serve.log
grep -m3 "beyond guard region" /tmp/vllm_serve.log
echo ===ALL_DONE===