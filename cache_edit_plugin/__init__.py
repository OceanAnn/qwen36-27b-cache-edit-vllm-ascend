# SPDX-License-Identifier: Apache-2.0
"""Cache Edit plugin for vLLM-Ascend (Qwen3.6-27B, qwen3_5 hybrid).

以 vLLM 插件形式加载（pip install -e + vllm.general_plugins entry point，
所有进程含 worker 均加载），对 vLLM / vllm-ascend 零源码修改：

  engine-core 侧（in-proc，服务进程内）
    - surgery_planner.py  哈希链复算 + block 分配 + 行级手术计划 +
      哈希注册 + W 窗口 + uncache（block_pool 直连）
  worker 侧（每个 TP rank，经 MultiprocExecutor.collective_rpc 触发）
    - worker_ops.py  NPUWorker.cache_edit_probe / surgery / snapshot /
      compare / sample 五个 RPC 方法（对 kv_caches / mamba bufs 做
      旋转+拷贝手术）

AMORTIZE 语义与 HF 版一致：
  - 16 层 full attention：后缀 K 的 rotary 维（64/256，NeoX half-split）
    δ-rotation（R(-Δ)）校准到删除后的新位置；K/V 行按块拷贝到新块
  - 48 层 GDN linear：状态快照整块复用（保留对被删段的记忆 = 残影）
  - 哈希链注入：压缩后序列的块哈希 → 新物理块（full attn）+ 末块 mamba
    状态槽 → 下一次请求按正常 prefix-cache 路径命中（含 mamba 右到左
    搜索），后缀零重算
"""

import os

_ENABLED = os.environ.get("CACHE_EDIT_PLUGIN") == "1"


def register():
    """vllm.general_plugins entry point —— 在每个进程的 vllm import 时调用。"""
    if not _ENABLED:
        return
    # 1) vllm serve 集成（lmcache 风格）：API 进程挂路由/chat 中间件，
    #    EngineCore 子进程起 ZMQ 命令通道。离线 LLM() 用法下两者均不生效。
    try:
        from . import serving
        serving.register_serving()
    except Exception as e:
        print(f"[cache-edit-plugin] serving patch skipped: {e}", flush=True)
    # 2) worker 侧补丁（NPUWorker.cache_edit_* RPC 方法）
    try:
        from vllm_ascend.worker import worker as npu_worker_mod
    except Exception as e:  # pragma: no cover
        print(f"[cache-edit-plugin] skip worker patch (no vllm_ascend): {e}",
              flush=True)
        return
    cls = getattr(npu_worker_mod, "NPUWorker", None)
    if cls is None:  # pragma: no cover
        return
    if getattr(cls, "_cache_edit_patched", False):
        return
    from . import worker_ops

    cls.cache_edit_probe = worker_ops.cache_edit_probe
    cls.cache_edit_surgery = worker_ops.cache_edit_surgery
    cls.cache_edit_snapshot = worker_ops.cache_edit_snapshot
    cls.cache_edit_compare = worker_ops.cache_edit_compare
    cls.cache_edit_sample = worker_ops.cache_edit_sample
    cls._cache_edit_patched = True
    pid = os.getpid()
    print(f"[cache-edit-plugin] NPUWorker patched (pid={pid})", flush=True)
