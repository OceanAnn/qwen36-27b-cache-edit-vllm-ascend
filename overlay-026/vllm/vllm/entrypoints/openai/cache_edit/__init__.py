# SPDX-License-Identifier: Apache-2.0
"""Cache Edit —— 服务端会话状态与托管物化（vLLM 原生包）。

multi-instance-cache-edit 契约（多实例正确性零依赖路由）：

  契约      删除指令 = 消息上的在位标记 cache_control: "delete"
           （裸常量，设一次、永久携带于全量重发；退役字段显式 400）
  state.py  实例内注册表（纯内存）：会话链（追平原料）+ 本地记录
           （链反映的删除位置）——不变式 chain == materialize(msgs, deleted)
  ledger.py 共享删除账本（跨实例真相）：每会话已删位置集合，只增日志、
           执行者响应前写透、TTL 滑动续期、降级阶梯（memory/http/redis）
  materialize.py  托管物化：标记解析/剥离（保壳）+ 段定位（装配偏移 +
           occurrence 内部消歧）
  flow.py   chat 托管流程：三态分类（fresh / carried-missing / carried-local）
           → 追平手术（prefill 前，作用于本地旧链）→ 生成（先答后删）
           → fresh 手术（生成后，作用于当前请求链）→ 账本写透 → 回执
  api.py    运维/调试端点（实例局部视图 + 账本对账 + 410 桩）

开放范围（internal-only）
------------------------
本包暴露的全部接口——消息上的 cache_control 标记、请求扩展字段
（cache_edit_id / session_id）与运维/调试端点（/v1/cache/*）——仅用于
内部调试与通信，暂不开放给外部部署。
统一由总开关 CACHE_EDIT_API 门禁（API_ENABLED，默认关闭）：

  - 未开启：携带扩展字段的请求 400 显式拒绝（不静默忽略——客户端误
    以为会话/删除已生效是最危险状态）；调试端点不挂载（404）；其余
    请求 100% 原生路径（与上游 vLLM 行为一致）。
  - 开启（CACHE_EDIT_API=1，内部部署默认）：完整行为。

多实例部署账本环境变量：CACHE_EDIT_LEDGER_BACKEND（memory/http/redis）、
CACHE_EDIT_LEDGER_URL、CACHE_EDIT_LEDGER_REDIS_URL、CACHE_EDIT_LEDGER_TTL。

调用拓扑（vllm serve）：

   API server 进程                          EngineCore 子进程
   ┌────────────────────────────┐          ┌──────────────────────────────┐
   │ chat_completion/api_router │ UTILITY  │ EngineCore.cache_edit()      │
   │  └ cache_edit.flow         │ ───────→ │  └ v1/core/kv_cache_editor   │
   │ api.py（ops 端点）          │  IPC     │      └ collective_rpc        │
   │ state.py（链+本地记录）      │ ←─────── │        └ NPUWorker.cache_edit│
   │ ledger.py（共享账本客户端）   │  Future  │           _surgery（各 rank） │
   └────────────────────────────┘          └──────────────────────────────┘
"""

import os

# internal-only 总开关（单一来源；flow.handle_chat 与 api_server 挂载
# 均读此处）。默认关闭——见模块 docstring「开放范围」。
API_ENABLED = os.environ.get("CACHE_EDIT_API", "0") == "1"
