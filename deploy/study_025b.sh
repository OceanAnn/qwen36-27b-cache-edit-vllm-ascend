#!/bin/bash
# 0.25 源码情报第二轮（容器内执行）——UTILITY 消息机制 / hasher 新位置 / API 层新布局
# 用法: bash /workspace/invasive-cache-edit/deploy/study_025b.sh
set -u
OUT=/workspace/invasive-cache-edit/findings
mkdir -p "$OUT"
R="$OUT/source-025b.md"
cd /vllm-workspace/vllm

{
echo "# 0.25 源码情报 II（$(date '+%F %T')）"
echo
echo "## 1. 插件组机制（0.25 是否还有 general_plugins）"
grep -rn "general_plugins" vllm/ --include="*.py" -l | head -5
grep -rn "general_plugins" vllm/plugins/*.py vllm/__init__.py 2>/dev/null | head -8
ls vllm/plugins/ 2>/dev/null
echo
echo "## 2. UTILITY 请求定义与处理"
grep -rn "UTILITY" vllm/v1/engine/__init__.py | head -5
grep -rln "UtilityRequest\|utility_request" vllm/v1/engine/*.py vllm/v1/engine/output_processor.py 2>/dev/null
grep -n "class UtilityRequest" -A 25 vllm/v1/engine/__init__.py 2>/dev/null | head -40
echo
echo "## 3. EngineCoreProc 侧 UTILITY 分发"
grep -n "UTILITY\|UtilityRequest" vllm/v1/engine/core.py | head -15
echo
echo "## 4. 客户端侧 UTILITY 发送（collective_rpc/reset 样板）"
grep -n "UTILITY\|UtilityRequest\|def collective_rpc\|def reset_prefix_cache" vllm/v1/engine/core_client.py | head -20
echo
echo "## 5. RequestBlockHasher 的位置"
grep -rln "class RequestBlockHasher\|request_block_hasher" vllm/v1/core/*.py | head -5
grep -rn "class RequestBlockHasher" -A 10 vllm/v1/core/*.py | head -20
echo
echo "## 6. hasher 的 __call__ 形状（垫片字段核对）"
grep -rn "def __call__" -A 20 vllm/v1/core/scheduler/*.py vllm/v1/core/*.py 2>/dev/null | grep -A 20 "RequestBlockHasher" | head -30
grep -rln "all_token_ids" vllm/v1/core/ | head -5
echo
echo "## 7. OpenAI API 层新布局"
ls vllm/entrypoints/openai/ | head -25
ls vllm/entrypoints/ | head -15
echo
echo "## 8. ChatCompletionRequest 位置与结构尾部（加字段处）"
grep -rln "class ChatCompletionRequest" vllm/ | head -3
echo
echo "## 9. serving_chat 位置"
ls vllm/entrypoints/openai/serving/ 2>/dev/null | head -15
grep -rln "class OpenAIServingChat" vllm/ | head -3
echo
echo "## 10. config 位置与 CacheEdit 扩展点"
ls vllm/config/ 2>/dev/null | head -20
ls vllm/config.py 2>/dev/null || echo "config.py 已移走"
grep -rln "class EngineArgs" vllm/ | head -3
echo
echo "## 11. KVCacheBlock.reset_hash 是否还在"
grep -n "def reset_hash\|def set_block_hash" vllm/v1/core/kv_cache_utils.py
echo
echo "## 12. EngineCore（in-proc）构造与 UTILITY/杂项处理"
sed -n "99,140p" vllm/v1/engine/core.py
echo
echo "## 13. core_client UTILITY 发送完整样板"
grep -n "class InprocClient\|class AsyncEngineClient\|def send_" vllm/v1/engine/core_client.py | head -20
} > "$R" 2>&1
echo "written: $R ($(wc -l < $R) lines)"
head -100 "$R"
