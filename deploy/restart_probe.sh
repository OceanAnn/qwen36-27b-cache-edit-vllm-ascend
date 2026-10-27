#!/bin/bash
# 杀掉旧探测 + serve，重新以插件模式启动探测（容器内执行）
# 从文件上下文运行，pkill 模式不会匹配到自身 cmdline。
set -u

# 杀旧探测脚本与 serve（本容器命名空间内）
pkill -9 -f probe_plugin.sh 2>/dev/null && echo "killed old probe"
pkill -9 -f "vllm.entrypoints" 2>/dev/null && echo "killed old serve"
pkill -9 -f "VLLM::" 2>/dev/null && echo "killed old workers"
sleep 3

# 清理可能的残留 python 进程（模型加载中的）
pgrep -f "vllm serve" | xargs -r kill -9 2>/dev/null && echo "killed loaders"
sleep 2

# 重新启动探测（后台）
nohup bash /workspace/invasive-cache-edit/deploy/probe_plugin.sh \
    > /workspace/probe025.log 2>&1 &
echo "probe relaunched pid $!"
