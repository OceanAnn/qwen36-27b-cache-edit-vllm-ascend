# SPDX-License-Identifier: Apache-2.0
"""会话键控链注册表 + WAL 持久化（cache-edit-prod-hardening D4；
hardening-v2：WAL 有界压缩 / TTL 惰性全量清扫 / 链单调 cid）。

数据模型：{session_id: {"chains": [...], "deleted": {ref: ts},
                        "pending": [...], "ts": float}}
  - chains：该会话的链（每链 = {"ids": [...], "labels": {ref:(A,B)},
    "ts": float, "cid": int}），会话内 LRU（CACHE_EDIT_MAX_CHAINS，默认 4）。
    cid 为进程内单调递增整数（从 WAL 重放恢复，重启不回退）——链身份
    匹配（懒删除 pending 归属/平移）一律用 cid，杜绝同 tick float== 二义
  - deleted：该会话已删 ref → 删除时间（CACHE_EDIT_REF_TTL 过期，默认
    24h；任意写路径上的惰性全量清扫，间隔 min(TTL/8, 600s)）
  - pending：懒删除队列（CACHE_EDIT_LAZY_DELETE>0 时独立端点的删除先入
    队，累计达阈值或显式 flush 才合并手术）。每项
    {"ref", "chain_cid", "A", "B"}——坐标锁定入队时的链快照，立即手术
    压缩同链后由 shift_pending 平移。

持久化：每次会话变更（注册链 / 删除 / 入队 / flush）追加写全量快照到
JSONL WAL（CACHE_EDIT_STATE_DIR / wal.jsonl），启动重放重建；会话淘汰
追加 evict 事件。ids 内嵌（恢复链必需），单链 32K token ≈ 218KB，
32 会话峰值 ~7MB。
WAL 有界：行数（CACHE_EDIT_WAL_COMPACT_LINES，默认 512）或字节数
（32MB）超阈值 → 全量快照重写临时文件 + os.replace 原子替换；压缩失败
降级保留旧文件继续追加。事件格式（snapshot/evict 流）不变，重放逻辑
零改动。

旧格式兼容（hardening-v2 前）：链无 cid、pending 存 chain_ts —— 重放时
按 ts 兜底匹配补 cid；无法唯一匹配的 pending 作废弃弃并告警。
（示例：wal.jsonl 同一 tick 两条链 → float== 匹配二义，故 cid 化。）

线程：注册表在 API 进程事件循环内单线程访问，WAL 追加用锁保护（进程内
可能经 to_thread 触及）。
"""

import json
import os
import threading
import time

from .textutil import shift_span

_MAX_SESSIONS = int(os.environ.get("CACHE_EDIT_MAX_SESSIONS", "32"))
_MAX_CHAINS = int(os.environ.get("CACHE_EDIT_MAX_CHAINS", "4"))
_REF_TTL = float(os.environ.get("CACHE_EDIT_REF_TTL", "86400.0"))
_STATE_DIR = os.environ.get("CACHE_EDIT_STATE_DIR", "/tmp/cache_edit_state")
_WAL_COMPACT_LINES = int(os.environ.get("CACHE_EDIT_WAL_COMPACT_LINES",
                                        "512"))
_WAL_COMPACT_BYTES = 32 * 1024 * 1024
# TTL 惰性全量清扫间隔（写路径触发；上限 10min，短 TTL 自动收紧）
_SWEEP_INTERVAL = min(_REF_TTL / 8.0, 600.0)


def _new_chain_obj(ids, labels, cid, ts=None):
    return {"ids": list(ids), "labels": dict(labels),
            "ts": ts if ts is not None else time.time(), "cid": int(cid)}


class SessionRegistry:
    def __init__(self):
        self._sessions = {}      # sid -> {chains, deleted, pending, ts}
        self._lock = threading.Lock()
        self._wal_path = os.path.join(_STATE_DIR, "wal.jsonl")
        self._next_cid = 1       # 链单调 id（重放恢复，重启不回退）
        self._wal_lines = 0      # 当前 WAL 行数（压缩阈值判据）
        self._last_sweep = time.time()
        self._replay()

    # ---------------- WAL ----------------
    def _append(self, event):
        try:
            os.makedirs(_STATE_DIR, exist_ok=True)
            with self._lock:
                with open(self._wal_path, "a") as f:
                    f.write(json.dumps(event) + "\n")
                self._wal_lines += 1
                self._maybe_compact_locked()
        except Exception as e:  # 持久化失败降级为纯内存，不阻断请求
            print(f"[cache-edit] WAL append failed: {e}", flush=True)

    def _maybe_compact_locked(self):
        """WAL 有界压缩（须持锁）：阈值 → 全量快照重写 + 原子替换。

        重写后文件 = 每存活会话一条 snapshot（重放语义与追加流一致）；
        失败降级保留旧文件继续追加。
        """
        if self._wal_lines < _WAL_COMPACT_LINES:
            try:
                if os.path.getsize(self._wal_path) < _WAL_COMPACT_BYTES:
                    return
            except OSError:
                return
        try:
            tmp = self._wal_path + ".compact"
            with open(tmp, "w") as f:
                for sid, s in self._sessions.items():
                    f.write(json.dumps(
                        {"op": "snapshot", "session": sid,
                         "chains": s["chains"], "deleted": s["deleted"],
                         "pending": s["pending"], "ts": s["ts"]}) + "\n")
                    f.flush()
            os.replace(tmp, self._wal_path)
            self._wal_lines = len(self._sessions)
        except Exception as e:
            print(f"[cache-edit] WAL compact failed (old WAL kept): {e}",
                  flush=True)

    def _replay(self):
        if not os.path.exists(self._wal_path):
            return
        try:
            with open(self._wal_path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    self._wal_lines += 1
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
                            "ts": ev.get("ts", time.time()),
                        }
                    elif op == "evict" and sid:
                        self._sessions.pop(sid, None)
        except Exception as e:
            print(f"[cache-edit] WAL replay failed: {e}", flush=True)
        self._normalize_legacy()
        self._enforce_cap(persist=False)

    def _normalize_legacy(self):
        """旧格式兼容：无 cid 的链补 cid；pending 的 chain_ts 兜底换算。

        ts 唯一匹配 → 补 chain_cid；无法唯一匹配（同 tick 多链 / 链已被
        LRU 淘汰）→ 该 pending 作废并告警（重放不中断）。
        """
        max_cid = 0
        for sid, s in self._sessions.items():
            for ch in s["chains"]:
                if ch.get("cid") is None:
                    ch["cid"] = self._next_cid
                    self._next_cid += 1
                max_cid = max(max_cid, ch["cid"])
            kept = []
            for p in s["pending"]:
                if p.get("chain_cid") is not None:
                    kept.append(p)
                    continue
                cts = p.get("chain_ts")
                matches = [c for c in s["chains"] if c.get("ts") == cts]
                if len(matches) == 1:
                    p["chain_cid"] = matches[0]["cid"]
                    p.pop("chain_ts", None)
                    kept.append(p)
                else:
                    print(f"[cache-edit] WAL legacy pending dropped "
                          f"(session={sid!r} ref={p.get('ref')!r} "
                          f"chain_ts={cts} matches={len(matches)})",
                          flush=True)
            s["pending"] = kept
        self._next_cid = max(self._next_cid, max_cid + 1)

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
                      "pending": s["pending"], "ts": s["ts"]})

    def persist(self, sid):
        """公开持久化入口（serving 侧在直接原地改链后调用）。"""
        self._persist(sid)

    # ---------------- 访问 ----------------
    def _touch(self, sid):
        self._maybe_sweep()
        s = self._sessions.get(sid)
        if s is None:
            s = {"chains": [], "deleted": {}, "pending": [],
                 "ts": time.time()}
            self._sessions[sid] = s
            self._enforce_cap()
        else:
            s["ts"] = time.time()
        return s

    def _maybe_sweep(self):
        """TTL 惰性全量清扫：任意写路径触发，间隔有界。

        不再仅在 mark_deleted 触发——静默会话的过期 ref 由其他会话的写
        操作顺带清扫。
        """
        now = time.time()
        if now - self._last_sweep < _SWEEP_INTERVAL:
            return
        self._last_sweep = now
        for sid, s in list(self._sessions.items()):
            before = len(s["deleted"])
            self._expire_deleted(sid)
            if len(s["deleted"]) != before:
                self._persist(sid)

    def register_chain(self, sid, ids, labels):
        s = self._touch(sid)
        ch = _new_chain_obj(ids, labels, self._next_cid)
        self._next_cid += 1
        s["chains"].append(ch)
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
        """删除请求入队（坐标锁定当前链快照）。items: [{ref,chain_cid,A,B}]。"""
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
        self._maybe_sweep()
        s = self._sessions.get(sid)
        if not s:
            return []
        out = s["pending"]
        s["pending"] = []
        self._persist(sid)
        return out

    def chain_by_id(self, sid, cid):
        """按单调 cid 查链（取代旧 chain_by_ts 的 float== 匹配）。"""
        s = self._sessions.get(sid)
        if not s:
            return None
        for ch in s["chains"]:
            if ch.get("cid") == cid:
                return ch
        return None

    def shift_pending(self, sid, chain_cid, spans):
        """链 chain_cid 被立即手术删除 spans 后，平移该链上的 pending 坐标。

        pending 项落入被删区间 → 移除（目标内容已随手术删除）；跨链的
        pending 不受影响。返回 (保留数, 移除数)。
        """
        self._maybe_sweep()
        s = self._sessions.get(sid)
        if not s:
            return 0, 0
        kept, removed = [], 0
        for p in s["pending"]:
            if p.get("chain_cid") != chain_cid:
                kept.append(p)
                continue
            ns = shift_span(p["A"], p["B"], spans)
            if ns is None:
                removed += 1
            else:
                p["A"], p["B"] = ns
                kept.append(p)
        s["pending"] = kept
        if kept or removed:
            self._persist(sid)
        return len(kept), removed
