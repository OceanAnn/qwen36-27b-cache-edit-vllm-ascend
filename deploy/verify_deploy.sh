#!/bin/bash
# 部署一致性校验：容器 vllm 树内 overlay 文件 vs /workspace overlay（应逐一 md5 一致）
set -u
cd /vllm-workspace
FILES="vllm/vllm/v1/core/kv_cache_editor.py
vllm/vllm/v1/engine/core.py
vllm/vllm/v1/engine/core_client.py
vllm/vllm/v1/engine/async_llm.py
vllm/vllm/entrypoints/openai/api_server.py
vllm/vllm/entrypoints/openai/chat_completion/protocol.py
vllm/vllm/entrypoints/openai/chat_completion/api_router.py
vllm/vllm/entrypoints/openai/cache_edit/__init__.py
vllm/vllm/entrypoints/openai/cache_edit/state.py
vllm/vllm/entrypoints/openai/cache_edit/materialize.py
vllm/vllm/entrypoints/openai/cache_edit/flow.py
vllm/vllm/entrypoints/openai/cache_edit/api.py
vllm_ascend/vllm_ascend/worker/worker.py
vllm_ascend/vllm_ascend/worker/cache_edit_ops.py"
BAD=0
for f in $FILES; do
    case "$f" in
        vllm/*)      OV="/workspace/invasive-cache-edit/overlay/$f" ;;
        vllm_ascend/*) OV="/workspace/invasive-cache-edit/overlay/vllm-ascend/$f" ;;
    esac
    A=$(md5sum "$f" 2>/dev/null | cut -d" " -f1)
    B=$(md5sum "$OV" 2>/dev/null | cut -d" " -f1)
    if [ "$A" != "$B" ]; then
        echo "MISMATCH: $f (tree=${A:-missing} overlay=${B:-missing})"
        BAD=1
    fi
done
[ "$BAD" = "0" ] && echo "ALL 14 FILES MATCH" || echo "MISMATCHES FOUND"
