#!/bin/bash
cd /workspace/qwen36-27b-cache-edit/vllm_plugin
if ! curl -s -m 3 http://localhost:8000/v1/cache/edit/health | grep -q '"ok":true'; then
  echo "ERROR: serve not reachable (先运行 run_vllm_serve.sh)"; exit 1
fi
nohup python3 -u test_agent_flow.py > /tmp/agent_flow_test.log 2>&1 &
echo "agent flow test started pid $!"
echo "watch: tail -f /tmp/agent_flow_test.log"
