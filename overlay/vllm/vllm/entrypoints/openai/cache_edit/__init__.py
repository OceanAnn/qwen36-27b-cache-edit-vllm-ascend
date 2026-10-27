# SPDX-License-Identifier: Apache-2.0
"""Cache Edit —— 服务端会话状态与托管物化（vLLM 原生包）。

本包是 cache-edit 插件（api-optimize，vLLM 0.23 验证基线）的侵入式移植：

  state.py        会话键控链注册表 + WAL 持久化 + 懒删除队列
                  （原 cache_edit_plugin/session_state.py，逐行移植）
  materialize.py  托管上下文物化（server-managed-context）
                  （原 cache_edit_plugin/materialize.py，逐行移植）
  flow.py         chat 扩展流程（cache_labels/cache_edits 内联协议）
                  （原 cache_edit_plugin/serving.py 聊天路径移植；
                   ZMQ 侧信道 → EngineCoreRequestType.UTILITY 原生通道）
  api.py          运维/调试端点（inspect/verify/health/reset/refs + 410 桩）

调用拓扑（vllm serve）：

   API server 进程                          EngineCore 子进程
   ┌────────────────────────────┐          ┌──────────────────────────────┐
   │ chat_completion/api_router │ UTILITY  │ EngineCore.cache_edit()      │
   │  └ cache_edit.flow         │ ───────→ │  └ v1/core/kv_cache_editor   │
   │ api.py（ops 端点）          │  IPC     │      └ collective_rpc        │
   │ state.py（注册表+WAL）      │ ←─────── │        └ NPUWorker.cache_edit│
   └────────────────────────────┘  Future  │           _surgery（各 rank） │
                                           └──────────────────────────────┘
"""
