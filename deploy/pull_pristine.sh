#!/bin/bash
# 拉取 0.25 原始文件到 overlay-pristine（本地修改基底）
set -u
P=/workspace/invasive-cache-edit/overlay-pristine
mkdir -p $P/vllm/v1/engine $P/vllm/v1/core $P/vllm/entrypoints/openai/chat_completion \
         $P/vllm/config $P/vllm/engine $P/vllm_ascend/worke

cd /vllm-workspace/vllm
cp vllm/v1/engine/core.py                  $P/vllm/v1/engine/
cp vllm/v1/engine/core_client.py           $P/vllm/v1/engine/
cp vllm/v1/engine/__init__.py              $P/vllm/v1/engine/
cp vllm/v1/core/kv_cache_utils.py          $P/vllm/v1/core/
cp vllm/v1/core/block_pool.py              $P/vllm/v1/core/
cp vllm/entrypoints/openai/api_server.py   $P/vllm/entrypoints/openai/
cp vllm/entrypoints/openai/chat_completion/protocol.py  $P/vllm/entrypoints/openai/chat_completion/
cp vllm/entrypoints/openai/chat_completion/serving.py   $P/vllm/entrypoints/openai/chat_completion/
cp vllm/config/__init__.py                 $P/vllm/config/
cp vllm/config/cache.py                    $P/vllm/config/
cp vllm/engine/arg_utils.py                $P/vllm/engine/

cd /vllm-workspace/vllm-ascend
cp vllm_ascend/worker/worker.py            $P/vllm_ascend/worker/

wc -l $P/vllm/v1/engine/*.py $P/vllm/v1/core/*.py \
      $P/vllm/entrypoints/openai/*.py $P/vllm/entrypoints/openai/chat_completion/*.py \
      $P/vllm/config/*.py $P/vllm/engine/*.py $P/vllm_ascend/worker/*.py
echo PULLED
