#!/bin/bash
# 容器内启动 vllm serve（cache-edit 实验服务）
# 用法（容器内）: bash /workspace/invasive-cache-edit/deploy/run_vllm_serve.sh
#   QWEN36_MAX_LEN=32768   上下文长度
#   QWEN36_EAGER=1         回 eager（默认 0 = 入图）
#   VLLM_PORT=8915         服务端口
#   CACHE_EDIT_PLUGIN=1    非侵入插件开关（Phase 0.5 探测期使用；
#                          Phase 3+ 侵入式生效后置 0 回归原生）
#   CACHE_EDIT_API=1       （内部部署默认 1）cache-edit 接口总开关
#                          （internal-only）：0 时扩展字段 400 拒绝、
#                          调试端点不挂载、普通请求 100% 原生
#   CACHE_EDIT_LEDGER_BACKEND   共享删除账本后端（memory|http|redis，
#                          默认 memory=单实例）；多实例用 http/redis
#   CACHE_EDIT_LEDGER_URL       http 后端的 mini 账本服务地址
#   CACHE_EDIT_LEDGER_TTL       账本会话 TTL 秒（默认 7 天，滑动续期）
#   QWEN36_TP=4            张量并行度（默认 4；双实例测试用 2 ×2）
# ⚠ 只在容器内执行——共享机器，宿主机禁止全局 pkill。
set -u
cd /workspace 2>/dev/null || true

MODEL=${QWEN36_MODEL:-/models/Qwen3.6-27B}
PORT=${VLLM_PORT:-8915}
TP=${QWEN36_TP:-4}
# ⚠ 侵入式栈（overlay 生效）运行时必须置 0：插件仍 pip 装在容器里，
# 置 1 会两套系统并行挂载（重复路由 + ZMQ/UTILITY 双通道）。
# 插件版调试（对拍基线）才置 1。
export CACHE_EDIT_PLUGIN=${CACHE_EDIT_PLUGIN:-0}
# internal-only 总开关：内部部署默认开启；外部暴露的部署必须置 0/不设
# （cache-edit 接口仅用于内部调试与通信，暂不开放给外部）。
export CACHE_EDIT_API=${CACHE_EDIT_API:-1}
# 共享删除账本（multi-instance-cache-edit）：默认 memory（单实例）；
# 多实例部署置 http（+CACHE_EDIT_LEDGER_URL）或 redis（+REDIS_URL）。
export CACHE_EDIT_LEDGER_BACKEND=${CACHE_EDIT_LEDGER_BACKEND:-memory}
export CACHE_EDIT_LEDGER_URL=${CACHE_EDIT_LEDGER_URL:-}
export CACHE_EDIT_LEDGER_REDIS_URL=${CACHE_EDIT_LEDGER_REDIS_URL:-}
export CACHE_EDIT_LEDGER_TTL=${CACHE_EDIT_LEDGER_TTL:-604800}
# 共享机器：默认卡 0-3（TP=4）。双实例测试：0,1 + 2,3（QWEN36_TP=2）。
# 卡 6-7 他人在用，禁止改动。
export ASCEND_RT_VISIBLE_DEVICES=${QWEN36_DEVICES:-0,1,2,3}
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export CACHE_EDIT_RPC_PORT=${CACHE_EDIT_RPC_PORT:-25890}

# ---- 1) 清理本容器旧服务（含 vllm serve 主进程——它的 cmdline 不含
#         vllm.entrypoints，必须单列模式；从文件上下文执行不会自匹配）----
pkill -9 -f "VLLM::" 2>/dev/null && echo "killed old VLLM workers/engine"
pkill -9 -f "vllm.entrypoints" 2>/dev/null && echo "killed old serve (module)"
pkill -9 -f "vllm serve" 2>/dev/null && echo "killed old serve (cli)"
sleep 3

# ---- 2) 等卡 0-3 HBM 释放（SIGKILL 后驱动异步回收；基线 ~3.4GB）----
# npu-smi 行内有两对 "X / Y"（hugepages 与 HBM），取各行分子最大值
#（HBM 恒 ≥ hugepages；尾部 | 等噪声被 -oE 滤掉）
echo "waiting NPU release (cards 0-3)..."
for i in $(seq 1 36); do
    USED=$(npu-smi info 2>/dev/null | grep -oE '[0-9]+ */ *[0-9]+' \
        | awk -F'/' '{gsub(/ /, "", $1); print $1 + 0}' \
        | sort -rn | head -1)
    [ -z "$USED" ] && USED=99999
    if [ "$USED" -lt 5000 ]; then
        echo "NPU clear (max used ${USED}MB) after ~$((i*5))s"
        break
    fi
    [ "$i" = "36" ] && echo "WARN: HBM still held (${USED}MB), starting anyway"
    sleep 5
done

# ---- 3) WAL 已退役（multi-instance-cache-edit）：删除状态由共享账本
#         接管，链与 KV 同生命周期（重启即冷、正确性无损）——无需清理 ----

EAGER_FLAG=""
if [ "${QWEN36_EAGER:-0}" = "1" ]; then EAGER_FLAG="--enforce-eager"; fi

# dtype：310P3 不支持 BF16（aclnnInplaceNormal EZ1001），须显式 float16；
# 910B3/B4 原生 BF16，缺省不传（跟随模型 config）。
DTYPE_FLAG=""
if [ -n "${QWEN36_DTYPE:-}" ]; then DTYPE_FLAG="--dtype ${QWEN36_DTYPE}"; fi

# quant：310P W8A8（modelslim ascend 量化）必须显式 ascend——否则量化层
# bias 被整体 FP16 化，aclnnQuantMatmul 报 "Bias dtype should be INT32"。
# 配方出处：20003 机 dspark 任务的 kit/serve.sh（已验证固定配置）。
QUANT_FLAG=""
if [ -n "${QWEN36_QUANT:-}" ]; then QUANT_FLAG="--quantization ${QWEN36_QUANT}"; fi

# language-model-only：多模态模型只起文本塔（BF16 崩溃点在视觉塔
# embedding；纯文本服务也省显存）。310P 配方同上。
LM_ONLY_FLAG=""
if [ "${QWEN36_LM_ONLY:-0}" = "1" ]; then LM_ONLY_FLAG="--language-model-only"; fi

# tool parser（可选）：QWEN36_TOOL_PARSER=qwen3_xml 时开自动工具调用
# 解析（输出侧 parser；对 cache-edit 输入侧物化无影响——见
# deploy/diag_tool_parser.py 的管线对照实验）
TOOL_FLAGS=""
if [ -n "${QWEN36_TOOL_PARSER:-}" ]; then
  TOOL_FLAGS="--enable-auto-tool-choice --tool-call-parser ${QWEN36_TOOL_PARSER}"
fi

nohup vllm serve "$MODEL" \
  --served-model-name qwen36-27b \
  --tensor-parallel-size "$TP" \
  --max-model-len "${QWEN36_MAX_LEN:-32768}" \
  --gpu-memory-utilization 0.85 \
  --enable-prefix-caching \
  --trust-remote-code \
  $EAGER_FLAG \
  $DTYPE_FLAG \
  $QUANT_FLAG \
  $LM_ONLY_FLAG \
  $TOOL_FLAGS \
  --port "$PORT" \
  > /tmp/vllm_serve.log 2>&1 &

echo "vllm serve starting pid $! (port $PORT, rpc $CACHE_EDIT_RPC_PORT)"
echo "watch: tail -f /tmp/vllm_serve.log    # 等 'Application startup complete'"
echo "health: curl -s http://localhost:$PORT/v1/cache/edit/health"
