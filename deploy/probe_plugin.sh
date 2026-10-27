#!/bin/bash
# Phase 0.5：非侵入插件（api-optimize 原样）在 0.25 镜像上的兼容性探测
# 用法（容器内）: bash /workspace/invasive-cache-edit/deploy/probe_plugin.sh
# 产出: /workspace/invasive-cache-edit/findings/compat-0.25.md（本地 pull 回来）
set -u
PORT=${VLLM_PORT:-8915}
OUT=/workspace/invasive-cache-edit/findings
mkdir -p "$OUT"

echo "=== [1/5] 安装插件（entry point 注册，零依赖） ==="
# --no-build-isolation：容器内不联网拉构建依赖，用已装 setuptools
pip install -e /workspace/api-optimize --no-deps --no-build-isolation 2>&1 | tail -3
pip show cache-edit-plugin 2>/dev/null | head -3

echo "=== [2/5] 启动 serve（插件模式，卡 0-3） ==="
export CACHE_EDIT_PLUGIN=1
bash /workspace/invasive-cache-edit/deploy/run_vllm_serve.sh

echo "=== [3/5] 等待就绪（最长 20 分钟） ==="
for i in $(seq 1 120); do
    if curl -s --max-time 3 "http://localhost:$PORT/v1/models" >/dev/null 2>&1; then
        echo "server ready after ~$((i*10))s"; break
    fi
    if [ "$i" = "120" ]; then echo "TIMEOUT waiting server"; exit 1; fi
    sleep 10
done

echo "=== [4/5] 采集兼容性探测报告 ==="
{
    echo "# compat 探测（$(date '+%F %T')，镜像 nightly-releases-v0.25.1rc-openeuler）"
    echo
    echo "## /v1/cache/edit/health"
    echo '```json'
    curl -s --max-time 15 "http://localhost:$PORT/v1/cache/edit/health"
    echo
    echo '```'
    echo
    echo "## 启动日志中的 compat probe（每进程）"
    echo '```'
    grep -A 12 "compat probe" /tmp/vllm_serve.log | head -80
    echo '```'
    echo
    echo "## serving/core 挂载状态"
    echo '```'
    grep -E "cache-edit" /tmp/vllm_serve.log | head -30
    echo '```'
} > "$OUT/compat-0.25.md" 2>&1
cat "$OUT/compat-0.25.md"

echo "=== [5/5] 原生请求冒烟（无扩展字段 100% 透传路径） ==="
curl -s --max-time 120 "http://localhost:$PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen36-27b","messages":[{"role":"user","content":"你好，一句话自我介绍"}],"max_tokens":64,"temperature":0}' \
  | head -c 1500
echo
echo "DONE. 报告已写入 $OUT/compat-0.25.md"
