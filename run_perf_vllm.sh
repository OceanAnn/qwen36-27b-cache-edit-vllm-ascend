#!/bin/bash
# 性能压测：AMORTIZE（W=0）vs EXACT（W=99）同删除双策略 A/B
# 先启动 vllm_service.py（run_service_bg.sh），再运行本脚本
cd "$(dirname "$(readlink -f "$0")")" || exit 1
python3 -u test_perf_vllm.py
