#!/bin/bash
# 杀掉本容器内正在跑的测试脚本与 serve（从文件上下文执行，防 pkill 自匹配）
set -u
pkill -9 -f test_invasive.sh 2>/dev/null && echo "killed test_invasive"
pkill -9 -f retest.sh 2>/dev/null && echo "killed retest"
pkill -9 -f run_smoke.sh 2>/dev/null && echo "killed smoke"
pkill -9 -f test_serve_mode 2>/dev/null && echo "killed smoke py"
pkill -9 -f "VLLM::" 2>/dev/null && echo "killed workers"
pkill -9 -f "vllm serve" 2>/dev/null && echo "killed serve"
sleep 2
echo "cleaned"
