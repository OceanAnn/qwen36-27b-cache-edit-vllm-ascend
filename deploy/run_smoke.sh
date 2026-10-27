#!/bin/bash
# 功能级漂移验证：插件 22 项 serve 冒烟（真实手术→压缩链命中）
# 前置：probe_plugin.sh 已起服务（端口 8915，插件模式）
# 日志自带重定向（规避 ssh 引号剥离问题）：/workspace/smoke025.log
set -u
LOG=/workspace/smoke025.log
{
cd /workspace/api-optimize
export BENCH_PORT=8915
python3 test_serve_mode.py 2>&1
echo "EXIT_CODE=$?"
} > "$LOG" 2>&1
