#!/bin/bash
# 0.25 set_block_hash / 部分块哈希语义侦察（决定侵入式注册的正确写法）
set -u
R=/workspace/invasive-cache-edit/findings/sethash-025.md
cd /vllm-workspace/vllm
{
echo "# set_block_hash / block_hash_num_tokens 语义（$(date '+%F %T')）"
echo
echo "## KVCacheBlock 定义（120-200 行）"
sed -n "120,200p" vllm/v1/core/kv_cache_utils.py
echo
echo "## BlockPool.cache_full_blocks（0.25 原生注册路径）"
sed -n "226,330p" vllm/v1/core/block_pool.py
echo
echo "## block_hash_num_tokens 的消费方（partial-block 匹配?）"
grep -rn "block_hash_num_tokens" vllm/v1/core/*.py vllm/v1/core/sched/*.py | head -20
} > "$R" 2>&1
echo "written $R"
head -150 "$R"
