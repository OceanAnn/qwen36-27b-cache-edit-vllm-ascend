#!/bin/bash
# 并发压测 C1-C7（异/同会话并发、删除竞态、读压力、生成交织、流式 SSE）
# 前置：侵入式栈 serve 已就绪（端口 8915）
set -u
LOG=/workspace/concurrency.log
{
cd /workspace/api-optimize
python3 concurrency_test.py --base-url http://localhost:8915 2>&1
echo "EXIT_CODE=$?"
} > "$LOG" 2>&1
tail -30 "$LOG"
