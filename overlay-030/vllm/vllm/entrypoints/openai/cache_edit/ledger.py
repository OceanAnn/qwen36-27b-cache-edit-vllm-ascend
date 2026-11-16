# SPDX-License-Identifier: Apache-2.0
"""共享删除账本（multi-instance-cache-edit）——跨实例会话删除状态的唯一真相。

数据模型（只增日志，永不覆写）：
    key:   cache_edit:<session_id>
    value: executed 位置键集合（结构坐标 "<msg_idx>"[."<part_idx>"]）
    TTL:   滑动续期（每次读写刷新；活跃会话不得中途过期——过期会使全部
           标记被判 fresh、已删内容同轮复活并可能撞 max_model_len）

写权限跟"执行"走：仅 fresh 删除的请求在生成完成后（响应前）追加自己
执行的位置；普通轮与追平轮零写（追平执行的是旧删除，账本已有）。

读模式：仅"本地记录中没有的候选标记"读一次分类；carried-local 判定
本地自证零读（集合只增，本地条目必为全局真）。

后端（CACHE_EDIT_LEDGER_BACKEND）：
    memory  进程内字典（默认；单实例部署 / 测试 / 降级兜底）
    http    指向 mini 账本服务 CACHE_EDIT_LEDGER_URL（多实例测试；
            aiohttp 客户端，vLLM 自带依赖）
    redis   redis-py 异步客户端 CACHE_EDIT_LEDGER_REDIS_URL（生产）；
            导入失败降级 memory + 告警

降级契约：read 返回 None = 不可达（调用方按决策 2.5 把候选当 fresh：
渲染一轮 + 幂等重删，账本恢复后自愈）；append 失败仅告警不阻断响应。
"""

import asyncio
import os
import time

_LEDGER_BACKEND = os.environ.get("CACHE_EDIT_LEDGER_BACKEND", "memory")
_LEDGER_URL = os.environ.get("CACHE_EDIT_LEDGER_URL", "")
_LEDGER_REDIS_URL = os.environ.get("CACHE_EDIT_LEDGER_REDIS_URL", "")
# TTL 秒（滑动续期；默认 7 天——会话级，活跃会话永不过期）
_LEDGER_TTL = float(os.environ.get("CACHE_EDIT_LEDGER_TTL", "604800"))


def _warn(msg):
    print(f"[cache-edit-ledger] {msg}", flush=True)


class _MemoryLedger:
    """进程内字典后端（单实例部署 / 测试 / 降级兜底）。

    永远可达（read 不返回 None）。TTL：滑动续期 + 惰性清理。
    线程/并发：API 进程事件循环内调用（async 接口，无真 IO）。
    """

    def __init__(self):
        self._s = {}          # sid -> {"pos": set, "ts": float}
        self._lock = asyncio.Lock()

    async def append(self, sid, positions):
        if not positions:
            return
        async with self._lock:
            e = self._s.setdefault(sid, {"pos": set(), "ts": time.time()})
            e["pos"] |= set(positions)
            e["ts"] = time.time()

    async def read(self, sid):
        async with self._lock:
            e = self._s.get(sid)
            if e is None:
                return set()
            e["ts"] = time.time()
            return set(e["pos"])

    def describe(self):
        return f"memory(sessions={len(self._s)})"

    def sweep(self):
        """死会话清理（TTL 内无任何读写的会话）。"""
        now = time.time()
        for sid in list(self._s):
            if now - self._s[sid]["ts"] > _LEDGER_TTL:
                self._s.pop(sid, None)


class _HttpLedger:
    """mini 账本服务后端（多实例测试：双进程 + 共享 HTTP 服务）。

    协议：POST {url}/ledger/<sid>/append  {"positions": [...]}
          GET  {url}/ledger/<sid>         → {"positions": [...]}
    TTL 由服务端滑动管理。不可达 → read 返回 None（调用方降级）。
    """

    def __init__(self, url):
        self._url = url.rstrip("/")
        self._sess = None

    async def _session(self):
        if self._sess is None:
            import aiohttp
            self._sess = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=2.0))
        return self._sess

    async def append(self, sid, positions):
        if not positions:
            return
        try:
            sess = await self._session()
            async with sess.post(
                    f"{self._url}/ledger/{sid}/append",
                    json={"positions": sorted(positions)}) as r:
                if r.status != 200:
                    _warn(f"append HTTP {r.status} (sid={sid})")
        except Exception as e:
            _warn(f"append unreachable ({e!r}); positions not recorded "
                  f"(self-heals via fresh re-execute on other instances)")

    async def read(self, sid):
        try:
            sess = await self._session()
            async with sess.get(f"{self._url}/ledger/{sid}") as r:
                if r.status != 200:
                    _warn(f"read HTTP {r.status} (sid={sid}) -> degrade")
                    return None
                body = await r.json()
                return set(body.get("positions") or [])
        except Exception as e:
            _warn(f"read unreachable ({e!r}) -> degrade to fresh")
            return None

    def describe(self):
        return f"http({self._url})"


class _RedisLedger:
    """redis-py 异步后端（生产多实例）。导入失败 → 降级 memory。"""

    def __init__(self, url):
        self._url = url
        self._r = None
        try:
            import redis.asyncio as aioredis     # 延迟导入
            self._r = aioredis.from_url(
                url, socket_timeout=2.0, socket_connect_timeout=2.0)
        except Exception as e:
            _warn(f"redis backend unavailable ({e!r}) -> memory fallback")
            self._r = None

    @staticmethod
    def _k(sid):
        return f"cache_edit:{sid}"

    async def append(self, sid, positions):
        if not positions or self._r is None:
            return
        try:
            k = self._k(sid)
            async with self._r.pipeline(transaction=False) as p:
                p.sadd(k, *sorted(positions))
                p.expire(k, int(_LEDGER_TTL))
                await p.execute()
        except Exception as e:
            _warn(f"append failed ({e!r}); positions not recorded")

    async def read(self, sid):
        if self._r is None:
            return None
        try:
            k = self._k(sid)
            async with self._r.pipeline(transaction=False) as p:
                p.smembers(k)
                p.expire(k, int(_LEDGER_TTL))   # 滑动续期
                rs = await p.execute()
            return set(x.decode() if isinstance(x, bytes) else x
                       for x in (rs[0] or set()))
        except Exception as e:
            _warn(f"read failed ({e!r}) -> degrade to fresh")
            return None

    def describe(self):
        return f"redis({self._url})" if self._r else "redis->memory"


class _FallbackLedger:
    """redis/http 构造失败时的降级壳（memory + 告警）。"""

    def __init__(self, inner, why):
        self._inner = inner
        _warn(why)

    async def append(self, sid, positions):
        await self._inner.append(sid, positions)

    async def read(self, sid):
        return await self._inner.read(sid)

    def describe(self):
        return self._inner.describe()


def get_ledger():
    """按环境变量构造账本单例（API 进程启动时调用一次）。"""
    if _LEDGER_BACKEND == "http":
        if not _LEDGER_URL:
            _warn("CACHE_EDIT_LEDGER_URL not set -> memory fallback")
            return _MemoryLedger()
        return _HttpLedger(_LEDGER_URL)
    if _LEDGER_BACKEND == "redis":
        if not _LEDGER_REDIS_URL:
            _warn("CACHE_EDIT_LEDGER_REDIS_URL not set -> memory fallback")
            return _MemoryLedger()
        rl = _RedisLedger(_LEDGER_REDIS_URL)
        if rl._r is None:
            return _MemoryLedger()
        return rl
    return _MemoryLedger()
