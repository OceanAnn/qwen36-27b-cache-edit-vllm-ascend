#!/bin/bash
# 侵入式栈全链路测试：CACHE_EDIT_PLUGIN=0（插件全关）+ overlay 生效
# 流程：应用 overlay → 重启 serve（原生侵入式）→ 等就绪 → 22 项冒烟
# 用法（容器内）: bash /workspace/invasive-cache-edit/deploy/test_invasive.sh
set -u
LOG=/workspace/invasive-test.log
{
echo "=== [1/4] apply overlay @ $(date) ==="
bash /workspace/invasive-cache-edit/deploy/apply_overlay.sh \
    || { echo "APPLY FAILED — aborting"; exit 1; }

echo "=== [2/4] restart serve（native invasive，插件关）==="
export CACHE_EDIT_PLUGIN=0        # 插件 entry point 静默（register 早退）
export CACHE_EDIT_FRESH=1         # 清 WAL（固定 ref 冒烟确定性）
bash /workspace/invasive-cache-edit/deploy/run_vllm_serve.sh

echo "=== [3/4] 等就绪 ==="
for i in $(seq 1 90); do
    H=$(curl -s --max-time 3 http://localhost:8915/v1/cache/edit/health 2>/dev/null)
    if echo "$H" | grep -q '"ok":true'; then
        echo "server ready (health ok, ~$((i*10))s)"
        echo "health: $H" | head -c 600; echo
        break
    fi
    [ "$i" = "90" ] && { echo "TIMEOUT waiting ready"; tail -40 /tmp/vllm_serve.log; exit 1; }
    sleep 10
done

echo "=== [4/4] 22 项冒烟（对插件版对拍）==="
bash /workspace/invasive-cache-edit/deploy/run_smoke.sh
echo "=== INVASIVE TEST DONE @ $(date) ==="
} > "$LOG" 2>&1
tail -25 "$LOG"
