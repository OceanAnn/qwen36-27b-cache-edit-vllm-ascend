# SPDX-License-Identifier: Apache-2.0
"""实例内会话注册表（契约 v2：plugin-port-v2 自侵入式 state.py 同构）。

每会话一条：
    {"chain": [...token ids...],   # 本实例最后服务轮的最终链（追平原料）
     "deleted": set(pos_key),      # 本地记录 = 链反映的删除位置集合
     "ts": float}                  # LRU 时间戳

不变式（追平正确性的根基）：chain == materialize(该轮消息, deleted)
的 token 序列——所有路径（无删除 / fresh 手术成功 / 手术失败回退 ids /
追平失败退全量）都在每轮结束时以 record() 原子更新两者来维持。

相对插件 v1 退役（职责迁移，与侵入式 purge-legacy-contract 同口径）：
    WAL 持久化       → 共享账本（ledger.py）接管跨重启/跨实例的删除状态；
                       链与 KV 同生命周期（重启即冷），无需落盘
    subst 表         → 在位标记（cache_control）随请求携带
    pending 懒删除   → 多实例下语义不成立，禁用
    多链 LRU + 标签  → 仅最新链必要（追平作用于最新链；旧链无用）

线程：API 进程事件循环内单线程访问。
"""

import os
import time

_MAX_SESSIONS = int(os.environ.get("CACHE_EDIT_MAX_SESSIONS", "64"))


class SessionRegistry:
    def __init__(self):
        self._s = {}      # sid -> {"chain", "deleted", "ts"}

    def get(self, sid):
        """→ (chain_ids 或 None, deleted 集合)。"""
        e = self._s.get(sid)
        if e is None:
            return None, set()
        e["ts"] = time.time()
        return list(e["chain"]), set(e["deleted"])

    def chain(self, sid):
        e = self._s.get(sid)
        return list(e["chain"]) if e else None

    def deleted(self, sid):
        e = self._s.get(sid)
        return set(e["deleted"]) if e else set()

    def record(self, sid, chain_ids, deleted):
        """轮末原子更新（链 + 本地记录）。chain_ids 为空时不注册。"""
        if not chain_ids:
            return
        self._s[sid] = {"chain": list(chain_ids),
                        "deleted": set(deleted),
                        "ts": time.time()}
        self._cap()

    def _cap(self):
        while len(self._s) > _MAX_SESSIONS:
            oldest = min(self._s, key=lambda k: self._s[k]["ts"])
            self._s.pop(oldest, None)

    def drop(self, sid):
        self._s.pop(sid, None)

    def clear(self):
        """全量清空（reset 端点：单实例冷启动模拟——链丢弃，删除真相在账本）。"""
        self._s.clear()

    def all_sessions(self):
        return {k: {"chain_tokens": len(v["chain"]),
                    "deleted": sorted(v["deleted"])}
                for k, v in self._s.items()}
