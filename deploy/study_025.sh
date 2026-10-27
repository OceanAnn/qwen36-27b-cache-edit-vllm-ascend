#!/bin/bash
# 0.25 源码情报采集（容器内执行）——五个 compat 依赖点 + 侵入式落点侦察
# 用法: bash /workspace/invasive-cache-edit/deploy/study_025.sh
# 产出: /workspace/invasive-cache-edit/findings/source-025.md
set -u
V=/vllm-workspace/vllm
A=/vllm-workspace/vllm-ascend
OUT=/workspace/invasive-cache-edit/findings
mkdir -p "$OUT"
R="$OUT/source-025.md"

cd /vllm-workspace/vllm
{
echo "# vLLM v0.25.1 / vllm-ascend 0.25.1rc2 源码情报（$(date '+%F %T')）"
echo
echo "## 1. EngineCoreRequestType 成员"
grep -rn "class EngineCoreRequestType" -A 20 vllm/v1/engine/*.py | head -30
echo
echo "## 2. RequestBlockHasher 调用形状"
grep -n "class RequestBlockHasher" -A 12 vllm/v1/core/kv_cache_utils.py
grep -n "def __call__" -A 10 vllm/v1/core/kv_cache_utils.py | head -16
echo
echo "## 3. BlockPool 关键方法"
grep -n "def get_new_blocks\|def get_cached_block\|def free_blocks\|def reset_prefix_cache\|def touch\|def register_cached_block\|def cache_full_blocks" vllm/v1/core/block_pool.py
echo
echo "## 4. KVCacheBlock 哈希字段"
grep -n "block_hash\|def reset_hash" vllm/v1/core/kv_cache_utils.py | head -15
echo
echo "## 5. EngineCore 关键方法（0.25 结构）"
grep -n "def get_supported_tasks\|def __init__\|def run\|def handle_client_request\|async def run\|input_queue\|output_handler\|_idle_state_callbacks\|def post_step" vllm/v1/engine/core.py | head -40
echo
echo "## 6. 插件入口组（general_plugins 在 0.25 的名字）"
grep -rn "general_plugins\|vllm.platform_plugins" vllm/__init__.py vllm/entrypoints/ 2>/dev/null | head -8
grep -rn "general_plugins" vllm/*.py 2>/dev/null | head -8
echo
echo "## 7. build_app / 路由结构"
grep -n "def build_app" vllm/entrypoints/openai/api_server.py vllm/entrypoints/api_server.py 2>/dev/null
grep -n "include_router\|app.middleware\|user_middleware" vllm/entrypoints/openai/api_server.py | head -20
echo
echo "## 8. ChatCompletionRequest（protocol）"
grep -n "class ChatCompletionRequest" vllm/protocol.py
grep -n "cache_labels\|cache_edits\|session_id" vllm/protocol.py | head -5
echo
echo "## 9. serving_chat 扩展点"
grep -n "class OpenAIServingChat\|async def create_chat_completion\|def _build_metrics\|engine_client" vllm/entrypoints/openai/serving_chat.py | head -15
echo
echo "## 10. config.py 扩展点"
grep -n "class CacheEditConfig\|@dataclass\|class EngineArgs" vllm/config.py | head -10
grep -n "class EngineArgs" vllm/engine/arg_utils.py | head -3
echo
echo "## 11. vllm-ascend NPUWorker"
cd /vllm-workspace/vllm-ascend
grep -n "class NPUWorker\|def execute_method\|collective_rpc\|def init_device\|model_runner" vllm_ascend/worker/worker.py | head -20
echo
echo "## 12. vllm-ascend kv_caches 布局（attn_utils / 子页展开）"
grep -rn "kernel_block_size\|num_blocks \*\=" vllm_ascend/worker/*.py 2>/dev/null | head -10
ls vllm_ascend/worker/ | head -20
echo
echo "## 13. collective_rpc 派发（MultiprocExecutor）"
cd /vllm-workspace/vllm
grep -rn "def collective_rpc" vllm/v1/executor/*.py vllm/v1/worker/*.py 2>/dev/null | head -5
echo
echo "## 14. RESET_PREFIX_CACHE / COLLECTIVE_RPC 的引擎侧处理（CACHE_EDIT 消息的样板）"
grep -rn "RESET_PREFIX_CACHE\|COLLECTIVE_RPC" vllm/v1/engine/core.py vllm/v1/engine/core_client.py 2>/dev/null | head -20
} > "$R" 2>&1
echo "report written: $R ($(wc -l < "$R") lines)"
