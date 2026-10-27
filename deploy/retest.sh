#!/bin/bash
# 重启 serve（吃入插件代码更新）→ 就绪 → 依次跑三路径复现 + 22 项冒烟
set -u
LOG=/workspace/retest.log
{
echo "=== restart serve @ $(date) ==="
bash /workspace/invasive-cache-edit/deploy/run_vllm_serve.sh

for i in $(seq 1 90); do
    H=$(curl -s --max-time 3 http://localhost:8915/v1/cache/edit/health 2>/dev/null)
    if echo "$H" | grep -q '"ok":true'; then
        echo "server ready (health ok, ~$((i*10))s)"; break
    fi
    [ "$i" = "90" ] && { echo "TIMEOUT waiting ready"; exit 1; }
    sleep 10
done

echo "=== 三路径复现 ==="
bash /workspace/invasive-cache-edit/deploy/repro_paths.sh

echo "=== 22 项冒烟 ==="
bash /workspace/invasive-cache-edit/deploy/run_smoke.sh
echo "=== ALL DONE ==="
} > "$LOG" 2>&1
tail -30 "$LOG"
