# SPDX-License-Identifier: Apache-2.0
"""会话键控链注册表 + WAL 持久化（cache-edit-prod-hardening D4）。

数据模型：{session_id: {"chains": [...], "deleted": {ref: ts},
                        "pending": [...], "subst": {...}, "ts": float}}
  - chains：该会话的链（每链 = {"ids": [...], "labels": {ref:(A,B)}, "ts"}），
    会话内 LRU（CACHE_EDIT_MAX_CHAINS，默认 4）
  - deleted：该会话已删 ref → 删除时间（CACHE_EDIT_REF_TTL 过期清理，默认 24h；
    仅管 409 重复删除判定）
  - pending：懒删除队列（CACHE_EDIT_LAZY_DELETE>0 时独立端点的删除先入队，
    累计达阈值或显式 flush 才合并手术）。每项
    {"ref", "chain_ts", "A", "B"}——坐标锁定入队时的链快照，立即手术压缩
    同链后由 shift_pending 平移。
  - subst：托管替换表（server-managed-context）{ref: {"mode":
    "tombstone"|"pure", "tombstone_text": str}}——已删 ref 在托管路径
    请求中的块级替换依据。**随会话存活**（会话 LRU 淘汰即停止替换），
    不随 CACHE_EDIT_REF_TTL 过期（淘汰即复活会撕裂删除语义）。

持久化：每次会话变更（注册链 / 删除 / 入队 / flush）追加写全量快照到 JSONL
WAL（CACHE_EDIT_STATE_DIR / wal.jsonl），启动重放重建；会话淘汰追加 evict
事件。ids 内嵌（恢复链必需），单链 32K token ≈ 218KB，32 会话峰值 ~7MB。
WAL 兼容：旧格式快照无 subst 键 → 重放为空表。

线程：注册表在 API 进程事件循环内单线程访问，WAL 追加用锁保护（进程内
可能经 to_thread 触及）。
"""

import json
import os
import threading
import time

_MAX_SESSIONS = int(os.environ.get("CACHE_EDIT_MAX_SESSIONS", "32"))
_MAX_CHAINS = int(os.environ.get("CACHE_EDIT_MAX_CHAINS", "4"))
_REF_TTL = float(os.environ.get("CACHE_EDIT_REF_TTL", "86400.0"))
_STATE_DIR = os.environ.get("CACHE_EDIT_STATE_DIR", "/tmp/cache_edit_state")


def shift_span(a, b, edits):
    """删除/替换 edits 后 span (a,b) 的新坐标（替换感知）。

    edits = [(A, B, L), ...]（升序；L = 该缝插入的 marker token 数，可为 0，
    兼容旧 2 元组 (A,B) 视为 L=0 纯删除）。完全落入被删段或跨删除边界 →
    None（作废）；否则按 a 之前的净平移左移（净平移 = 累计删除 − 累计插入）。
    纯删除 L=0 与旧实现逐位一致。serving 侧同名函数与此保持同构
    （懒删除平移用）。
    """
    eds = [(ed[0], ed[1], ed[2] if len(ed) > 2 else 0) for ed in edits]
    for A, B, L in eds:
        if a < B and b > A:
            return None
    shift = sum((B - A) - L for A, B, L in eds if B <= a)
    return (a - shift, b - shift)


class SessionRegistry:
    def __init__(self):
        self._sessions = {}      # sid -> {chains, deleted, pending, ts}
        self._lock = threading.Lock()
        self._wal_path = os.path.join(_STATE_DIR, "wal.jsonl")
        self._replay()

    # ---------------- WAL ----------------
    def _append(self, event):
        try:
            os.makedirs(_STATE_DIR, exist_ok=True)
            with self._lock:
                with open(self._wal_path, "a") as f:
                    f.write(json.dumps(event) + "\n")
        except Exception as e:  # 持久化失败降级为纯内存，不阻断请求
            print(f"[cache-edit] WAL append failed: {e}", flush=True)

    def _replay(self):
        if not os.path.exists(self._wal_path):
            return
        try:
            with open(self._wal_path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                    except Exception:
                        continue
                    op = ev.get("op")
                    sid = ev.get("session")
                    if op == "snapshot" and sid:
                        self._sessions[sid] = {
                            "chains": ev.get("chains", []),
                            "deleted": ev.get("deleted", {}),
                            "pending": ev.get("pending", []),
                            # WAL 兼容：旧格式无 subst → 空表
                            "subst": ev.get("subst", {}),
                            "ts": ev.get("ts", time.time()),
                        }
                    elif op == "evict" and sid:
                        self._sessions.pop(sid, None)
        except Exception as e:
            print(f"[cache-edit] WAL replay failed: {e}", flush=True)
        self._enforce_cap(persist=False)

    def _enforce_cap(self, persist=True):
        while len(self._sessions) > _MAX_SESSIONS:
            oldest = min(self._sessions, key=lambda s: self._sessions[s]["ts"])
            self._sessions.pop(oldest, None)
            if persist:
                self._append({"op": "evict", "session": oldest,
                              "ts": time.time()})

    def _persist(self, sid):
        s = self._sessions.get(sid)
        if s is None:
            return
        self._append({"op": "snapshot", "session": sid,
                      "chains": s["chains"], "deleted": s["deleted"],
                      "pending": s["pending"], "subst": s.get("subst", {}),
                      "ts": s["ts"]})

    def persist(self, sid):
        """公开持久化入口（serving 侧在直接原地改链后调用）。"""
        self._persist(sid)

    # ---------------- 访问 ----------------
    def _touch(self, sid):
        s = self._sessions.get(sid)
        if s is None:
            s = {"chains": [], "deleted": {}, "pending": [],
                 "subst": {}, "ts": time.time()}
            self._sessions[sid] = s
            self._enforce_cap()
        else:
            s["ts"] = time.time()
        return s

    def register_chain(self, sid, ids, labels):
        s = self._touch(sid)
        s["chains"].append({"ids": list(ids), "labels": dict(labels),
                            "ts": time.time()})
        while len(s["chains"]) > _MAX_CHAINS:
            s["chains"].pop(0)
        self._persist(sid)
        return s

    def chains(self, sid):
        s = self._sessions.get(sid)
        return s["chains"] if s else []

    def resolve_refs(self, sid, refs):
        chains = self.chains(sid)
        out = {}
        for r in refs:
            found = None
            for ci in range(len(chains) - 1, -1, -1):
                span = chains[ci]["labels"].get(r)
                if span:
                    found = (ci, span[0], span[1])
                    break
            if not found:
                raise KeyError(r)
            out[r] = found
        if len({v[0] for v in out.values()}) > 1:
            raise ValueError("edits span multiple chains; ambiguous")
        return out

    def claim_refs(self, sid, refs):
        """原子 resolve + 占用（并发删除互斥的关键路径）。

        每轮打标 chat 会在最新链重复注册仍在使用的 ref，旧链上的同名
        标签即成陈旧副本（坐标已过期）——claim 时从**全部链**移除该
        标签（与旧 remove_label 语义一致），坐标取最新链上的出现。
        标签仍在 → 返回 {ref: (chain_idx, A, B)} 并记入 deleted（生命
        周期消费前移到手术前——与懒删除路径同语义）；任一 ref 不在 →
        回滚本批全部占用并抛 KeyError（批内原子）；跨链 → 回滚 +
        ValueError。同步无 await：事件循环内天然原子，并发重复删除的
        后来者在此处即失败（409 already deleted），不会双双进入手术。
        """
        s = self._sessions.get(sid)
        if s is None:
            raise KeyError(refs[0])
        out = {}       # ref -> (最新链 idx, A, B)
        removed = []   # [(ref, ci, span)] 全部被移除的标签（含旧链陈旧副本）

        def _rollback():
            for r2, ci2, span2 in removed:
                s["chains"][ci2]["labels"][r2] = span2
            for r2 in out:
                s["deleted"].pop(r2, None)

        for r in refs:
            found = None
            for ci in range(len(s["chains"]) - 1, -1, -1):
                span = s["chains"][ci]["labels"].pop(r, None)
                if span is not None:
                    removed.append((r, ci, span))
                    if found is None:      # 最新的出现提供坐标
                        found = (ci, span[0], span[1])
            if found is None:
                _rollback()
                raise KeyError(r)
            s["deleted"][r] = time.time()
            out[r] = found
        if len({v[0] for v in out.values()}) > 1:
            _rollback()
            raise ValueError("edits span multiple chains; ambiguous")
        self._persist(sid)
        return out

    def update_chain_after_delete(self, sid, ci, compact_ids, labels_after):
        s = self._sessions.get(sid)
        if s is None or ci >= len(s["chains"]):
            return
        ch = s["chains"][ci]
        ch["ids"] = list(compact_ids)
        ch["labels"] = dict(labels_after)
        ch["ts"] = time.time()
        self._persist(sid)

    def mark_deleted(self, sid, ref):
        s = self._touch(sid)
        s["deleted"][ref] = time.time()
        self._expire_deleted(sid)
        self._persist(sid)

    def is_deleted(self, sid, ref):
        s = self._sessions.get(sid)
        return ref in (s["deleted"] if s else {})

    # ---------------- 托管替换表（server-managed-context）----------------
    def record_substitution(self, sid, ref, mode, tombstone_text=None):
        """记录已删 ref 的托管替换依据（块级按 tool_use_id）。

        删除指令消费 ref 时调用（立即/defer 路径都在 claim 后记录——
        defer 未手术期间替换即生效，与旧契约"客户端立即修剪"语义对齐）。
        tombstone_text 为删除回执的标记文本（与客户端回填口径一致）。
        替换记录随会话存活，不随 CACHE_EDIT_REF_TTL 过期。
        """
        s = self._touch(sid)
        s.setdefault("subst", {})[ref] = {
            "mode": mode or "pure",
            "tombstone_text": tombstone_text}
        self._persist(sid)

    def deleted_substitutions(self, sid):
        """{ref: {"mode": ..., "tombstone_text": ...}}——托管路径物化时的
        已删块替换表。会话 LRU 淘汰后本表随会话消失（替换停止）。"""
        s = self._sessions.get(sid)
        if not s:
            return {}
        return dict(s.get("subst") or {})

    def _expire_deleted(self, sid):
        s = self._sessions.get(sid)
        if not s:
            return
        now = time.time()
        for ref in list(s["deleted"]):
            if now - s["deleted"][ref] > _REF_TTL:
                s["deleted"].pop(ref, None)

    def remove_label(self, sid, ref):
        s = self._sessions.get(sid)
        if not s:
            return
        for ch in s["chains"]:
            ch["labels"].pop(ref, None)

    def list_refs(self, sid):
        s = self._sessions.get(sid)
        if not s:
            return {"registered": {}, "deleted": {}}
        registered = {}
        for ch in s["chains"]:
            registered.update(ch["labels"])
        return {"registered": registered, "deleted": dict(s["deleted"])}

    def all_sessions(self):
        return dict(self._sessions)

    # ---------------- 懒删除 pending 队列 ----------------
    def enqueue_pending(self, sid, items):
        """删除请求入队（坐标锁定当前链快照）。items: [{ref,chain_ts,A,B}]。"""
        s = self._touch(sid)
        s["pending"].extend(items)
        self._persist(sid)
        return list(s["pending"])

    def pending(self, sid):
        s = self._sessions.get(sid)
        return list(s["pending"]) if s else []

    def pending_tokens(self, sid):
        s = self._sessions.get(sid)
        return sum(p["B"] - p["A"] for p in s["pending"]) if s else 0

    def pop_pending(self, sid):
        """取出并清空队列（flush 用；失败组由调用方决定去留）。"""
        s = self._sessions.get(sid)
        if not s:
            return []
        out = s["pending"]
        s["pending"] = []
        self._persist(sid)
        return out

    def chain_by_ts(self, sid, ts):
        s = self._sessions.get(sid)
        if not s:
            return None
        for ch in s["chains"]:
            if ch.get("ts") == ts:
                return ch
        return None

    def shift_pending(self, sid, chain_ts, edits):
        """链 chain_ts 被立即手术删除/替换 edits 后，平移该链上的 pending 坐标。

        edits = [(A, B, L), ...]（L = 该缝 marker token 数；纯删除 L=0）。
        pending 项落入被删区间 → 移除（目标内容已随手术删除）；跨链的
        pending 不受影响。返回 (保留数, 移除数)。
        """
        s = self._sessions.get(sid)
        if not s:
            return 0, 0
        kept, removed = [], 0
        for p in s["pending"]:
            if p.get("chain_ts") != chain_ts:
                kept.append(p)
                continue
            ns = shift_span(p["A"], p["B"], edits)
            if ns is None:
                removed += 1
            else:
                p["A"], p["B"] = ns
                kept.append(p)
        s["pending"] = kept
        if kept or removed:
            self._persist(sid)
        return len(kept), removed