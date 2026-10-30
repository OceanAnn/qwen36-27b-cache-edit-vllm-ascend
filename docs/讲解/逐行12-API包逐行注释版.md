# 逐行 12：API 包逐行注释版 —— 每行代码后面就是讲解

> **格式约定**（本文档全部如此）：
> - 一行代码 → 同行行尾 `# ←` 就是这行的讲解；讲不下的在下一行
>   `#   ` 续写（仍紧跟该行代码）。
> - 变量第一次出现：标注**类型 + 用途**；函数第一次出现：标注
>   **参数含义 + 返回什么**。
> - 超长 docstring（纯散文）压缩成一行占位并指向第 10 讲——本文档
>   专注代码行本身。
> - 按文件顺序读：§1 门禁 → §2 注册表 → §3 账本 → §4 物化 →
>   §5 主管线 → §6 运维端点。

---

## §1 `__init__.py` —— 包入口 + internal-only 总开关

```python
import os                                       # ← 标准库；读环境变量用

API_ENABLED = os.environ.get("CACHE_EDIT_API", "0") == "1"
# ← 全包唯一一行有效逻辑。读环境变量 CACHE_EDIT_API：等于 "1" 才开启（True），否则 False
# ← 默认 "0" = 关：internal-only 是部署红线——cache-edit 接口只用于内部调试/通信，
#   外部部署必须默认拒绝（携带扩展字段的请求会得到显式 400，而不是被静默暴露）
# ← 放在 __init__.py 而不是 flow.py 的原因：flow（聊天路径）和 api_server（端点挂载）
#   两处都要读它，放包根 = 单一来源，永不出现"聊天拒了但端点还挂着"的分裂态
# ← 进程启动时求值一次，之后不变（改环境变量要重启才生效）
```

其余为模块 docstring：架构图（API 进程 ←UTILITY→ EngineCore → workers 的
调用拓扑）+ 开放范围声明 + 账本环境变量清单（运维留底，内容见第 10 讲）。

---

## §2 `state.py` —— 实例内注册表（每会话：链 + 本地记录）

```python
import os                                       # ← 读环境变量（LRU 上限）
import time                                     # # ← time.time() 做 LRU 时间戳

_MAX_SESSIONS = int(os.environ.get("CACHE_EDIT_MAX_SESSIONS", "64"))
# ← 注册表容量上限，环境变量可调，默认 64
# ← 64 的含义：按"活跃调试会话数"定的；超限淘汰最不活跃的会话——被淘汰的会话
#   正确性不依赖本地记录（标记随请求重发 + 账本是真相），最多下次多一次全量重算


class SessionRegistry:                          # ← 整个实例的会话态就这一个类，API 进程内单例
    def __init__(self):
        self._s = {}                            # ← dict[str, dict]：sid → {"chain": list[int], "deleted": set[str], "ts": float}
                                                #   chain    = 本实例最后服务轮的最终链（token id 列表）→ 追平手术的原料
                                                #   deleted  = 本地记录 = 这条链里已消失的删除位置键（"3"、"4.0" 这种）
                                                #   ts       = LRU 时间戳，读/写都刷新

    def get(self, sid):                         # ← 读会话态。参数 sid = 会话 id 字符串
                                                #   返回 (chain 或 None, deleted 集合)
        e = self._s.get(sid)                    # ← e = 该会话的条目 dict；没有则是 None
        if e is None:
            return None, set()                  # ← 未知会话 → (None, 空集)。注意：不报错！冷启动/漂移/重启统一
                                                #   走同一条分类路径（flow 里所有标记会进 candidates 查账本）
        e["ts"] = time.time()                   # ← 读即活跃：刷新 LRU 时间戳
        return list(e["chain"]), set(e["deleted"])
        # ← 防御性拷贝（list()/set()）：返回内部对象的副本，调用方怎么改都不会
        #   绕过 record() 的原子更新——不变式（chain == 物化(msgs, deleted)）守得住

    def chain(self, sid):                      # ← 只读链（inspect 端点用）。返回 list[int] 或 None
        e = self._s.get(sid)
        return list(e["chain"]) if e else None

    def deleted(self, sid):                    # ← 只读本地记录（refs 端点对账用）。返回 set[str] 或空集
        e = self._s.get(sid)
        return set(e["deleted"]) if e else set()

    def record(self, sid, chain_ids, deleted): # ← 轮末唯一写入口（所有路径都调这一处）。
                                                #   参数 chain_ids = list[int] 最终链；deleted = set[str] 链反映的删除位置
        if not chain_ids:                       # ← 空链不注册（渲染失败/消息为空）——注册空链会污染下次守卫
            return
        self._s[sid] = {"chain": list(chain_ids),
                        "deleted": set(deleted),
                        "ts": time.time()}
        # ← 链和本地记录【同一次赋值】更新 = "原子"的含义：结构上杜绝"只改一半"
        #   （链还是全量、记录却说删了）这种谎报状态
        self._cap()                             # ← 超容量则 LRU 淘汰

    def _cap(self):                             # ← 内部方法：容量控制
        while len(self._s) > _MAX_SESSIONS:
            oldest = min(self._s, key=lambda k: self._s[k]["ts"])
                                                # ← 找时间戳最老（最不活跃）的 sid
            self._s.pop(oldest, None)           # ← 淘汰它。pop 的第二个参数 None = 不存在也不报错

    def drop(self, sid):                        # ← 删除一个会话（reset 端点用）
        self._s.pop(sid, None)

    def all_sessions(self):                     # ← 全量只读视图（inspect 端点展示用）
                                                #   返回 {sid: {"chain_tokens": int, "deleted": sorted list}}
        return {k: {"chain_tokens": len(v["chain"]),
                    "deleted": sorted(v["deleted"])}
                for k, v in self._s.items()}
```

---

## §3 `ledger.py` —— 共享删除账本（三后端 + 降级）

```python
import asyncio                                   # ← 锁（memory 后端的并发保护）+ wait_for
import os                                        # ← 读环境变量
import time                                      # ← TTL 时间戳

_LEDGER_BACKEND = os.environ.get("CACHE_EDIT_LEDGER_BACKEND", "memory")
# ← 后端选择：memory（单实例，默认）/ http（mini 服务）/ redis（生产）
# ← 模块级读一次 = 全系统唯一的【部署期】分叉（之后的代码全部只认 read/append 两个方法）
_LEDGER_URL = os.environ.get("CACHE_EDIT_LEDGER_URL", "")
# ← http 后端的账本服务地址（如 http://localhost:8930）
_LEDGER_REDIS_URL = os.environ.get("CACHE_EDIT_LEDGER_REDIS_URL", "")
# ← redis 后端的连接串（如 redis://host:6379/0）
_LEDGER_TTL = float(os.environ.get("CACHE_EDIT_LEDGER_TTL", "604800"))
# ← 会话 TTL 秒数，默认 7 天。滑动续期：每次读/写都刷新——活跃会话永不过期
#   （一旦活跃会话中途过期：它所有标记被判 fresh → 已删内容同轮复活 + 可能撞
#   max_model_len，所以 TTL 语义是"只清死会话"）


def _warn(msg):                                  # ← 统一告警格式，前缀 [cache-edit-ledger] 便于日志过滤
    print(f"[cache-edit-ledger] {msg}", flush=True)


class _MemoryLedger:                             # ← 进程内字典后端（单实例部署 / 降级兜底）
    def __init__(self):
        self._s = {}                            # ← dict[str, dict]：sid → {"pos": set[str], "ts": float}
                                                #   pos = 已执行删除的位置键集合；ts = TTL 时间戳
        self._lock = asyncio.Lock()             # ← asyncio 锁：API 是单进程事件循环，锁防协程间交错

    async def append(self, sid, positions):     # ← 写：追加位置键。positions = set[str]
        if not positions:                       # ← 空集合直接返回（零写铁律的最内层兜底）
            return
        async with self._lock:
            e = self._s.setdefault(sid, {"pos": set(), "ts": time.time()})
                                                # ← setdefault：会话不存在则建空条目，存在则取现条目
            e["pos"] |= set(positions)           # ← 集合并 = 【只增不覆写】的物理实现：重复写同一键是 no-op（幂等）
            e["ts"] = time.time()               # ← 写即续期（TTL 滑动）

    async def read(self, sid):                  # ← 读：返回该会话的位置键集合 set[str]
        async with self._lock:
            e = self._s.get(sid)
            if e is None:
                return set()                    # ← 未知会话返回【空集】而不是 None！
                                                #   契约：空集 = "账本可达且无记录"；None = "不可达"（降级专用）
            e["ts"] = time.time()               # ← 读即续期
            return set(e["pos"])                # ← 防御性拷贝

    def describe(self):                         # ← 自我描述（health 端点显示后端用）
        return f"memory(sessions={len(self._s)})"

    def sweep(self):                            # ← 死会话清理（TTL 内无任何读写的会话）
        now = time.time()
        for sid in list(self._s):
            if now - self._s[sid]["ts"] > _LEDGER_TTL:
                self._s.pop(sid, None)


class _HttpLedger:                               # ← mini 账本服务后端（多实例测试）
    def __init__(self, url):
        self._url = url.rstrip("/")             # ← 去尾斜杠，拼接路径才不会出 //
        self._sess = None                       # ← aiohttp 会话，惰性创建

    async def _session(self):                   # ← 内部方法：拿到（或创建）aiohttp 会话
        if self._sess is None:
            import aiohttp                     # ← vllm 自带依赖，函数内 import 不拖慢启动
            self._sess = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=2.0))
                                                # ← 2 秒总超时：账本在请求热路径上（分类段要同步等它），
                                                #   账本挂掉时 TTFT 最多多 2 秒就降级，不会吊死请求
        return self._sess

    async def append(self, sid, positions):     # ← 写：POST {url}/ledger/{sid}/append
        if not positions:
            return
        try:
            sess = await self._session()
            async with sess.post(
                    f"{self._url}/ledger/{sid}/append",
                    json={"positions": sorted(positions)}) as r:
                                                # ← sorted()：让请求体确定性（排障时 diff 友好）
                if r.status != 200:
                    _warn(f"append HTTP {r.status} (sid={sid})")
        except Exception as e:
            _warn(f"append unreachable ({e!r}); positions not recorded "
                  f"(self-heals via fresh re-execute on other instances)")
            # ← 【append 失败不抛异常】：写透发生在响应返回前，抛了会把已成功的
            #   删除变成 5xx。丢记录的后果 = 其它实例下次把它当 fresh 幂等重删一次
            #   ——告警里直接写明这条自愈路径，值班不用查文档

    async def read(self, sid):                  # ← 读：GET {url}/ledger/{sid}
        try:
            sess = await self._session()
            async with sess.get(f"{self._url}/ledger/{sid}") as r:
                if r.status != 200:
                    _warn(f"read HTTP {r.status} (sid={sid}) -> degrade")
                    return None                 # ← None = 不可达/异常 → flow 按降级处理（候选当 fresh）
                body = await r.json()
                return set(body.get("positions") or [])
                                                # ← or []：positions 字段缺失时当空集（可达且无记录）
        except Exception as e:
            _warn(f"read unreachable ({e!r}) -> degrade to fresh")
            return None                         # ← 网络异常（连接拒绝/超时）同样 None

    def describe(self):
        return f"http({self._url})"


class _RedisLedger:                              # ← redis 后端（生产多实例）
    def __init__(self, url):
        self._url = url
        self._r = None                          # ← redis 客户端实例；None = 客户端不可用
        try:
            import redis.asyncio as aioredis   # ← redis-py 的异步客户端，函数内【惰性 import】：
                                                #   redis-py 不是 vllm 依赖（有的容器装不上），导入失败不能炸服务
            self._r = aioredis.from_url(
                url, socket_timeout=2.0, socket_connect_timeout=2.0)
                                                # ← 读写各 2 秒超时（与 http 后端对齐）
        except Exception as e:
            _warn(f"redis backend unavailable ({e!r}) -> memory fallback")
            self._r = None                     # ← 置 None → get_ledger() 看到 None 会换 memory 后端

    @staticmethod
    def _k(sid):                                # ← 内部方法：会话 id → redis 键名（静态方法，不依赖 self）
        return f"cache_edit:{sid}"

    async def append(self, sid, positions):     # ← 写：SADD + EXPIRE 一个 pipeline
        if not positions or self._r is None:    # ← 客户端不可用时静默跳过（构造时已告警过）
            return
        try:
            k = self._k(sid)
            async with self._r.pipeline(transaction=False) as p:
                                                # ← transaction=False：不需要 MULTI/EXEC 事务性，省开销
                p.sadd(k, *sorted(positions))  # ← SADD 一次塞多个成员；redis 集合语义 = 天然幂等"只增"
                p.expire(k, int(_LEDGER_TTL)) # ← 写即续期
                await p.execute()              # ← 两条命令一次往返
        except Exception as e:
            _warn(f"append failed ({e!r}); positions not recorded")

    async def read(self, sid):                  # ← 读：SMEMBERS + EXPIRE（读即续期）
        if self._r is None:
            return None                         # ← 客户端不可用按"不可达"降级
        try:
            k = self._k(sid)
            async with self._r.pipeline(transaction=False) as p:
                p.smembers(k)                   # ← 读集合全部成员
                p.expire(k, int(_LEDGER_TTL))
                rs = await p.execute()          # ← rs = [结果1, 结果2]，按命令顺序
            return set(x.decode() if isinstance(x, bytes) else x
                       for x in (rs[0] or set()))
                                                # ← redis 客户端返回 bytes（除非配了 decode_responses），
                                                #   位置键是 str → 逐个 decode 归一；or set() 防 None
        except Exception as e:
            _warn(f"read failed ({e!r}) -> degrade to fresh")
            return None

    def describe(self):
        return f"redis({self._url})" if self._r else "redis->memory"


def get_ledger():                                # ← 工厂：进程启动时调一次（flow.py 模块级）
    if _LEDGER_BACKEND == "http":
        if not _LEDGER_URL:
            _warn("CACHE_EDIT_LEDGER_URL not set -> memory fallback")
            return _MemoryLedger()              # ← 配错 URL → 降级 memory + 告警（不让服务起不来）
        return _HttpLedger(_LEDGER_URL)
    if _LEDGER_BACKEND == "redis":
        if not _LEDGER_REDIS_URL:
            _warn("CACHE_EDIT_LEDGER_REDIS_URL not set -> memory fallback")
            return _MemoryLedger()
        rl = _RedisLedger(_LEDGER_REDIS_URL)
        if rl._r is None:
            return _MemoryLedger()              # ← redis 客户端导入失败（构造时 _r=None）→ 换 memory
        return rl
    return _MemoryLedger()                      # ← 默认（不设后端）= memory = 单实例最优
```

---

## §4 `materialize.py` —— 契约解析层（标记扫描 / 归一化 / 物化 / 段定位）

### §4.1 序列化三兄弟（渲染机器，与旧版逐字一致）

```python
def _serialize_tool_result(b):                   # ← 内部块（tool_result 形态）→ 纯文本。
                                                 #   参数 b = 内部块 dict（content 字段可能三种形态）
    c = b.get("content")
    if isinstance(c, str):                        # ← 形态一：字符串 → 原样返回
        return c
    if isinstance(c, list):                      # ← 形态二：块数组 → 取全部 text 块的文本拼接
        return "".join(x.get("text", "") for x in c
                       if x.get("type") == "text")
    return json.dumps(c, ensure_ascii=False)     # ← 形态三：其它（dict 等）→ JSON 化
    # ← 三个分支与旧版逐字一致：这些输出直接进模板渲染，动一个字节 = 前缀命中崩 0
    #   （字节对齐红线——本地单测"渲染不变式"断言守的就是这一族函数）
```

`_serialize_assistant(msg_or_blocks)`（hermes 风格 tool_call 文本化）与
`_tools_text(tools)`（工具 schema 烘焙文本）同属"渲染机器"，逐行讲解见
逐行 08 §2（仍在服役、逐字未动）。

### §4.2 标记读取：`_mark_value` / `scan_marks` / 两个探测

```python
def _mark_value(m):                              # ← 读一个"块或消息"上的 cache_control 值。
                                                 #   参数 m = dict（消息 dict 或 content part dict 通用）
                                                 #   返回 "delete" / None / 抛 ValueError
    v = m.get("cache_control")                   # ← 取字段；没有则 None
    if v is None:
        return None                              # ← 无标记：这条消息/块与删除无关
    if v != "delete":                            # ← 有字段但不是裸常量 "delete"（如 "deleted"/"pending"/"delete@42"）
        raise ValueError(
            'cache_control must be the bare constant "delete" '
            f"(got {v!r}); set it once and carry it forever")
        # ← 抛错 → flow 转 400。值不给扩展空间的原因：值若承载"状态"就需要跨实例
        #   同步值的协议；裸常量让消息值【永远不需要同步】（线缆契约核心决策）
    return v                                     # ← 返回 "delete"（真值）


def scan_marks(messages):                        # ← 扫描整个消息列表 → 返回 {位置键: True}。
                                                 #   位置键 = "3"（消息级，原始消息下标）或 "4.0"（块级，下标.下标）
    out = {}                                     # ← 结果 dict（用 dict 而非 set：保留顺序 + 后续 sorted 方便）
    for i, m in enumerate(messages or []):      # ← i = 原始消息下标（位置键的第一种形态；enumerate 带 下标遍历）
        if not isinstance(m, dict):
            continue                             # ← 非 dict 消息防御性跳过（pydantic 已保证，深度防御）
        if m.get("text_id") is not None:         # ← 退役字段 text_id 优先报错（在标记检查之前！）——
            raise ValueError(                    #   迁移期客户端"旧+新字段齐发"要引导到旧契约的错误提示
                "text_id is retired; mark deletable content with "
                'cache_control: "delete" instead')
        role = m.get("role")                     # ← 角色决定挂法白名单
        if _mark_value(m) is not None:           # ← 消息级标记存在（值非法会在 _mark_value 里抛）
            if role == "tool":
                out[str(i)] = True              # ← 挂法一：tool 消息整条是一个可删段（生产 99% 的删除对象）
                continue
            if role == "user":
                if isinstance(m.get("content"), list):
                    raise ValueError(            # ← user + 块数组 + 消息级标记 = 歧义（删哪个 part？）→ 显式 400
                        "message-level cache_control on list-content user "
                        "message is unsupported; mark individual text parts")
                out[str(i)] = True              # ← 挂法三：user + 字符串 content = 整条消息一个可删段
                continue
            raise ValueError(                    # ← assistant/system 挂标记 = 篡改对话历史，入口就拒
                'cache_control "delete" is only supported on tool messages,'
                f" user messages (string content) and user text parts "
                f"(got role {role!r})")
        c = m.get("content")
        if isinstance(c, list):                  # ← 消息级没挂 → 检查块级（content 是数组才有块）
            for j, b in enumerate(c):            # ← j = part 下标（位置键第二种形态 "i.j"）
                if isinstance(b, dict) and _mark_value(b) is not None:
                    if b.get("type") != "text":
                        raise ValueError(       # ← 块级只允许 text part（image_url 等的"删除"没有 KV 语义）
                            f"cache_control on unsupported part type "
                            f"{b.get('type')!r} (text parts only)")
                    out[f"{i}.{j}"] = True      # ← 挂法二：只删被标记的 part
    return out


def has_marks(messages):                         # ← 分流判据用的【宽松探测】：只看字段存在性，不校验值。
                                                 #   返回 True/False，永不抛错（非法值留给 scan_marks 报精确错误）
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        if m.get("cache_control") is not None:   # ← 消息级
            return True
        c = m.get("content")
        if isinstance(c, list):
            for b in c:
                if isinstance(b, dict) \
                        and b.get("cache_control") is not None:
                    return True                 # ← 块级
    return False


def has_retired_text_id(messages):               # ← 同上的宽松探测，对象是退役字段 text_id
                                                 #   （只带 text_id 的请求也要进托管路径显式 400，不能漏进原生被吞）
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        if m.get("text_id") is not None:
            return True
        c = m.get("content")
        if isinstance(c, list):
            for b in c:
                if isinstance(b, dict) and b.get("text_id") is not None:
                    return True
    return False
```

### §4.3 `_check_blocks`（角色感知的未知块报错）

```python
def _check_blocks(m):                            # ← 校验一条消息的 content 块类型是否全在白名单内
    role = m.get("role")
    known = (("text", "tool_use", "thinking") if role == "assistant"
             else ("text", "tool_result"))
    # ← 按角色分白名单：assistant 的合法块（文本/工具调用/思考）≠ user 的合法块
    #   （文本/工具结果）——本地单测首跑 FAIL 的 bug 就在第一版共用了 assistant 白名单
    for b in m.get("content") or []:
        if isinstance(b, dict) and b.get("type") not in known:
            raise ValueError(
                f"unsupported block type {b.get('type')!r} in {role} "
                "message (managed path is text/tool_result/tool_use only)")
    # ← vision 块等静默丢弃是不可接受的（用户以为图进了上下文实际没有）→ 显式 400
```

### §4.4 `normalize_openai`（OpenAI → 内部块形态翻译器）

（触发判据 `is_openai_native`、`_tc_input`、`normalize_tools` 与旧版
逐字一致，见逐行 08 §2；这里讲标记相关的新增规则。）

```python
    def _tool_blocks():                          # ← 内嵌函数：把"攒着的 tool 消息"翻译成 tool_result 块列表
        blocks = []
        for t in pending:                        # ← pending = 连续 role:"tool" 消息的暂存列表
            b = {"type": "tool_result",
                 "tool_use_id": t.get("tool_call_id"),   # ← 对应哪个工具调用（工具结果的身份）
                 "content": t.get("content") or ""}      # ← or ""：content 为 None 时置空串
            if t.get("cache_control") is not None:
                b["_mark"] = t["_mark_pos"]      # ← 【标记的翻译】：从 wire 字段 cache_control 变成内部属性
                                                #   _mark，值 = _mark_pos = 原始消息下标 str（在 role=="tool"
                                                #   分支里赋的）。下划线前缀 = "内部属性，非协议字段"
                                                # ← 借 tool_result 的壳 = 打标/剥离/occurrence/手术坐标全套
                                                #   机器零新增（text part 的标记同样合成 tool_result）
            blocks.append(b)
        return blocks

    for mi, m in enumerate(messages or []):     # ← mi = 原始消息下标（位置键的来源！翻译后仍用原始下标）
        ...
        if role == "tool":
            if not m.get("tool_call_id"):
                raise ValueError("role:tool message missing tool_call_id")
            t = dict(m)                          # ← 浅拷贝暂存（不改客户端原数据）
            if t.get("cache_control") is not None:
                t["_mark_pos"] = str(mi)         # ← 把原始下标存进 _mark_pos，等合成块时取用
            pending.append(t)
            continue                             # ← tool 消息不立即输出，攒着合并进下一条 user 消息
        ...
        if role == "user":
            mark = _mark_value(m)                # ← 消息级标记（值校验在此发生）
            c = m.get("content")
            if mark is not None:
                if not isinstance(c, str):
                    raise ValueError(...)        # ← scan_marks 已拒过 list；这里二次防御（归一化可独立调用）
                blocks = (_tool_blocks() if pending else []) + \
                    [{"type": "tool_result", "_mark": str(mi),
                      "tool_use_id": None, "content": c}]
                # ← 消息级简写的翻译：整条字符串消息 → 一个带 _mark 的合成 tool_result
                #   （tool_use_id=None——它不属于任何工具调用，纯文本段）
                # ← 排在 _tool_blocks() 之后 = 保持文档序（工具结果在前、新内容在后）
                pending = []
                out.append({"role": "user", "content": blocks})
                continue
            has_mark_part = isinstance(c, list) and any(
                isinstance(b, dict) and b.get("cache_control") is not None
                for b in c)                      # ← 块级标记探测
            if has_mark_part:
                blocks = _tool_blocks() if pending else []
                pending = []
                for j, b in enumerate(c):        # ← j = part 下标 → 位置键 "mi.j"
                    if not isinstance(b, dict) or b.get("type") != "text":
                        raise ValueError(...)   # ← 块级标记只允许 text part
                    if b.get("cache_control") is not None:
                        if b["cache_control"] != "delete":
                            raise ValueError(...)   # ← 值二次校验
                        blocks.append({"type": "tool_result",
                                       "_mark": f"{mi}.{j}",
                                       "tool_use_id": None,
                                       "content": b.get("text", "")})
                                                # ← 被标记的 text part → 合成 tool_result 块
                    else:
                        blocks.append({"type": "text",
                                       "text": b.get("text", "")})
                                                # ← 未标记 part 保持 text 块（正常渲染）
                out.append({"role": "user", "content": blocks})
                continue
```

### §4.5 `materialize`（物化主入口）

签名：`materialize(messages, tools=None, strip_positions=None)` →
`(out_messages, segments)`

```python
    strip = strip_positions or set()             # ← strip = 要剥离的位置键集合（None → 空集）
                                                #   语义：strip 里的段从渲染中消失，消息壳保留
    msgs = normalize_openai(
        [m for m in (messages or []) if isinstance(m, dict)])
                                                # ← 先归一化（OpenAI → 内部块形态），物化只面对内部形态
    tools = normalize_tools(tools)               # ← 工具 schema → 烘焙文本形态

    out = []                                     # ← 输出1：物化后的消息列表（喂给 chat template）
    segments = []                                # ← 输出2：标记段记录列表（每个 = {"pos","ref","mi","off","text","occurrence"}）

    rest = msgs
    sys_txt = None
    if msgs and msgs[0].get("role") == "system": # ← 首条是 system 则提取其文本
        c = msgs[0].get("content")
        sys_txt = c if isinstance(c, str) else \
            "\n".join(b.get("text", "") for b in c or []
                      if isinstance(b, dict))
        rest = msgs[1:]                          # ← rest = system 之后的消息（主循环的输入）
    if tools:
        t = _tools_text(tools)
        sys_txt = (sys_txt + "\n\n" + t) if sys_txt else t
                                                # ← tools 烘焙进 system 文本（与生产轨迹逐字一致——
                                                #   烘焙文本的任何字节差异 = 渲染分叉）
    if sys_txt is not None:
        out.append({"role": "system", "content": sys_txt})

    for m in rest:                               # ← 主循环：逐消息物化
        if m.get("role") == "assistant":
            out.append({"role": "assistant",
                        "content": _serialize_assistant(m)})
            continue                             # ← assistant 消息：整体序列化为文本（含 tool_calls 渲染）

        c = m.get("content")
        if isinstance(c, str):                   # ← 字符串 content 消息：直通（+"\n" 与旧版逐字一致）
            out.append({"role": m.get("role") or "user", "content": c + "\n"})
            continue

        _check_blocks(m)                         # ← 块消息先过白名单校验
        segs, dropped_here = [], False           # ← segs = 本消息的段列表 [文本, 位置键或None, ref] 三元组
                                                 #   dropped_here = 本消息是否发生过剥离（决定要不要留空壳）
        for b in c or []:
            t = b.get("type")
            if t == "tool_result":
                pos = b.get("_mark")             # ← pos = 该块的标记位置键（无标记则 None）
                if pos is not None:
                    if pos in strip:             # ← 【剥离判据就这一行】：位置键在 strip 集合里 → 不渲染
                        dropped_here = True     # ← 记录"本消息发生过剥离"
                        continue                # ← continue = 这个块从渲染中消失（消息壳后面对齐）
                    segs.append([_serialize_tool_result(b) + "\n", pos,
                                 b.get("tool_use_id") or pos])
                    continue                    # ← 有标记但【不在 strip】= fresh：照常渲染 + 记入段列表
                                                 #   （先答后删：fresh 内容本轮在场；ref 字段给回执显示身份）
                segs.append([_serialize_tool_result(b) + "\n", None, None])
                                                # ← 无标记的 tool_result 块：普通段（渲染但不可删）
            elif t == "text":
                segs.append([b.get("text", "") + "\n", None, None])
                                                # ← text 块：普通段

        # 首尾空白对齐渲染（chat template strip 整条消息 content 首尾空白——
        # 与旧版逐字一致，前缀对齐红线）
        while segs and not segs[0][0].strip():   # ← 弹掉开头纯空白段
            segs.pop(0)
        if segs:
            segs[0][0] = segs[0][0].lstrip()     # ← 首段去左空白
        while segs and not segs[-1][0].strip():  # ← 弹掉结尾纯空白段
            segs.pop()
        if segs:
            segs[-1][0] = segs[-1][0].rstrip()   # ← 末段去右空白（模板 strip 语义的镜像——
                                                #   span 定位与剥离对齐都依赖"消息 content == 渲染文本"）

        if segs:
            off = 0                              # ← off = 段在消息 content 内的字符偏移（装配偏移）
            for txt, pos, ref in segs:
                if pos is not None:
                    segments.append({"pos": pos, "ref": ref,
                                     "mi": len(out), "off": off,
                                     "text": txt})
                    # ← 段记录：pos=位置键 / ref=身份（tool_call_id 或 pos）/
                    #   mi=【输出】消息下标 / off=消息内偏移 / text=段文本
                    #   mi+off 是下游（flow 定位）在渲染文本里找它的坐标——
                    #   注意是相对物化产物，不是原始消息（所以叫"装配"偏移）
                off += len(txt)
            out.append({"role": m.get("role") or "user",
                        "content": "".join(txt for txt, _, _ in segs)})
                                                # ← 消息内容 = 段文本拼接
        elif dropped_here:
            out.append({"role": m.get("role") or "user", "content": ""})
            # ← 【空壳保留】：整条消息的可删段全被剥离时输出 content=""。
            #   为什么不能跳过：跳过会少一个 <|im_start|>user\n<|im_end|> 壳 →
            #   与手术紧凑链分叉（手术删段文本但保壳）→ 命中崩到全重算。
            #   保壳是手术语义的物化对偶——两边必须逐字节一致

    # ---- occurrence 内部消歧 ----
    SEP = "\x00"                                 # ← SEP = 消息分隔符（防跨消息误匹配），\x00 不会出现在正常文本
    full = SEP.join(m.get("content") or "" for m in out)
                                                # ← full = 全部消息内容拼成的比对底稿
    base, acc = [], 0                            # ← base = 每条消息在 full 里的起始偏移；acc = 游标
    for m in out:
        base.append(acc)
        acc += len(m.get("content") or "") + len(SEP)
    for seg in segments:
        own = base[seg["mi"]] + seg["off"]       # ← own = 本段在 full 里的起始位置
        cnt, p = 0, full.find(seg["text"])       # ← cnt = 本段之前出现过的次数
        while 0 <= p < own:                      # ← 统计"起始位置 < 自己"的同文本出现
            cnt += 1
            p = full.find(seg["text"], p + 1)
        seg["occurrence"] = cnt + 1             # ← occurrence = 我是第几次出现（1-based）——
                                                #   同内容重复段定位时的消歧参数（不进 wire，纯内部）
    return out, segments
```

---

## §5 `flow.py` —— 主管线（分类 → 追平 → 先答后删 → 写透）

### §5.1 进程级单例与引擎工具（L35-89）

```python
_REGISTRY = SessionRegistry()   # ← 实例内注册表（§2 的类）——API 进程一份，所有请求共享
_LEDGER = get_ledger()          # ← 共享账本（§3 工厂选出 memory/http/redis），进程启动时定死
_BLOCK_SIZE = None             # ← 块大小缓存（910 上 1536）；首次 probe 后填充
_TOKENIZER = None              # ← 分词器缓存；首次请求从 serving_chat 里抠出来


def _log(msg):                                 # ← 统一日志格式：前缀 [cache-edit]，flush=True 立刻落盘
    print(f"[cache-edit] {msg}", flush=True)


def _get_tokenizer(serving_chat=None):         # ← 拿分词器。参数 serving_chat = vLLM 的聊天服务对象
                                                #   返回 tokenizer 实例或 None
    global _TOKENIZER                          # ← 声明写全局变量
    if _TOKENIZER is None:                     # ← 还没缓存过
        if serving_chat is not None:           # ← 调用方带了对像（首次请求会带）
            tok = getattr(getattr(serving_chat, "renderer", None),
                          "tokenizer", None)
                                                # ← 两级 getattr：serving_chat.renderer.tokenizer——
                                                #   与原生路径用【同一个实例】，编码口径不可能漂移（字节对齐保险）
            if tok is not None:
                _TOKENIZER = tok               # ← 缓存住
    return _TOKENIZER                          # ← 之前缓存过则直接返回


async def _rpc_async(eng, cmd, timeout=None):  # ← 引擎命令的薄封装。
                                                #   参数 eng = engine_client；cmd = 纯 dict（如 {"op": "probe"}）
                                                #   返回引擎回执 dict
    import asyncio                             # ← 函数内 import（模块顶部已有其它引用，这里保险）
    if timeout is not None:
        return await asyncio.wait_for(eng.cache_edit_async(cmd), timeout)
                                                # ← 带超时版：ops 端点用（宁可超时报错也不吊死 HTTP 请求）
    return await eng.cache_edit_async(cmd)     # ← 不带超时：聊天路径用（手术在响应关键路径上，等它完成）


async def _get_bs(eng):                        # ← 拿块大小（惰性 probe 一次）
    global _BLOCK_SIZE
    if _BLOCK_SIZE is None:
        r = await _rpc_async(eng, {"op": "probe"})   # ← 引擎探针：返回块大小/空闲块/哈希表规模等
        _BLOCK_SIZE = r.get("block_size", 1536)      # ← 兜底 1536（910 混合架构的标准值）
    return _BLOCK_SIZE


async def _mini_prefill(eng, ids):             # ← 洞块重算的原语：对 ids 做一次真实 prefill。
                                                #   参数 ids = list[int]（前缀 token）
    async for _ in eng.generate({"prompt_token_ids": list(ids)},
                                SamplingParams(temperature=0, max_tokens=1),
                                f"ce-mini-{uuid.uuid4().hex[:8]}"):
        pass
    # ← 真发一个 generate 请求（max_tokens=1、贪心）：prefill 期间引擎会按块哈希
    #   把前缀块写进缓存。为什么用 generate 不直接写张量：mamba 状态只能由
    #   前向计算产生（行拷贝拼不出来）——复用引擎自己的 prefill 是唯一正确来源
    # ← 请求名 ce-mini- 前缀 = 日志可辨识；async for 消费完流即等待完成


async def _fill_holes(eng, compact, hole_blocks):  # ← 补洞：逐洞块 mini-prefill 到该块右边界。
                                                    #   compact = 紧凑链 list[int]；hole_blocks = 洞块下标列表
    if not compact or not hole_blocks:          # ← 无洞直返（纯删除场景恒无洞：洞只来自墓碑 marker）
        return
    bs = await _get_bs(eng)                    # ← 块大小
    for j in sorted(hole_blocks):               # ← 升序补：浅洞的结果被深洞的 prefill 白拿（前缀缓存复用）
        end = min((j + 1) * bs, len(compact))  # ← 该洞块右边界（不超过链长）
        if end > 0:
            await _mini_prefill(eng, compact[:end])   # ← prefill 前缀到边界 → 该块被计算+缓存
```

### §5.2 段定位（L93-155）

```python
def _find_occurrence(text, content, n):         # ← 找 content 在 text 里第 n 次出现的起始下标（1-based）。
                                                #   找不到返回 -1
    pos = -1                                    # ← pos = 当前找到的下标（-1 起步使第一次 find 从 0 开始）
    for _ in range(n):                          # ← 迭代 n 次 = 跳过前 n-1 次出现
        pos = text.find(content, pos + 1)       # ← 从上次找到的位置+1 继续找
        if pos < 0:
            return -1                           # ← 不足 n 次出现
    return pos


class _TokenIndexer:                             # ← 字符位置 → token 边界转换器（一次构造，多次查询）
    def __init__(self, tok, text):              #   tok = 分词器；text = 全渲染文本
        self.tok, self.text = tok, text         # ← 存成员供降级路径用
        self._starts = None                     # ← _starts = 每 token 起始字符位列表；False = 不支持 offsets
        try:
            enc = tok(text, add_special_tokens=False,
                      return_offsets_mapping=True)
                                                # ← 一次编码全文并要求 offset_mapping（每 token 的字符区间）
            self._starts = [o[0] for o in enc["offset_mapping"]]
                                                # ← 只留起始位（终点不需要）
        except Exception:
            self._starts = False                # ← slow tokenizer 不支持 offsets → 走逐次编码降级

    def __call__(self, char_pos):               # ← 调用即转换：字符位置 → 其前的完整 token 数（= token 下标）
        if self._starts is False:
            return len(self.tok.encode(self.text[:char_pos],
                                       add_special_tokens=False))
            # ← 降级路径：直接编码前缀数长度（O(N²) 但保正确）
        import bisect
        return bisect.bisect_left(self._starts, char_pos)
        # ← 快路径：二分找第一个起点 ≥ char_pos 的 token 下标
        #   = 严格在 char_pos 之前完成的 token 数。段文本来自模板渲染的
        #   完整段，天然 token 对齐，bisect_left 的"边界右收"无副作用


def _locate_segments(segments, wanted, text, tok):   # ← 段定位主函数。
                                                      #   segments = materialize 的段记录列表（文档序）
                                                      #   wanted = 需要坐标的位置键集合（fresh 或追平目标）
                                                      #   text = 【与 segments 同源】的渲染文本
                                                      #   返回 {位置键: (tokA, tokB)}——token 闭开区间
    idx = _TokenIndexer(tok, text)              # ← 构造转换器（全文编码一次，多段共享）
    want = set(wanted)                          # ← want = 待定位键集合（in 判断 O(1)）
    out = {}                                    # ← out = 结果 {pos: (A, B)}
    for seg in segments:                        # ← 按文档序遍历段
        if seg["pos"] not in want:              # ← 不是我要的段
            continue
        content = seg["text"]                   # ← content = 段文本（物化时记下的渲染字节）
        occurrence = int(seg.get("occurrence") or 1)   # ← 消歧序号（默认 1）
        pos = _find_occurrence(text, content, occurrence)   # ← 字符级定位
        if pos < 0:                             # ← 逐字找不到（可能末段尾空白变化）
            stripped = content.rstrip()         # ← 用 rstrip 版再试一次
            if stripped and stripped != content:
                pos = _find_occurrence(text, stripped, occurrence)
                if pos >= 0:
                    content = stripped          # ← 找到了就按收窄后的段算 span
                                                #   （span 少删尾空白 = 剥离侧多删，两侧仍对齐）
        if pos < 0:                             # ← 彻底找不到 = 消息结构与标记不一致（客户端 bug）
            raise ValueError(
                f"marked content at position {seg['pos']} not found "
                f"verbatim in rendered prompt")   # ← flow 转 400
        out[seg["pos"]] = (idx(pos), idx(pos + len(content)))
        # ← 字符区间 [pos, pos+len) → token 区间 (tokA, tokB)——
        #   delete_spans 直接吃这个坐标
    missing = want - set(out)                   # ← 有 wanted 键没定位到（段列表里根本没有该段）
    if missing:
        raise ValueError(f"marked positions not renderable: {sorted(missing)}")
    return out
```

### §5.3 分流与错误（L159-202）

```python
def _err(code, msg):                             # ← 统一错误包。参数 code = HTTP 状态码；msg = 错误文本
    return {"error": {"message": msg, "type": "cache_edit_error",
                      "code": code},
            "status_code": code}
    # ← api_router 认 "status_code" 键 → 转 JSONResponse(status_code=...)；
    #   type 固定 "cache_edit_error" 便于客户端程序化过滤


def is_cache_edit_request(request) -> bool:      # ← 分流判据（api_router 每个聊天请求都调）。
                                                 #   True = 进托管路径；False = 100% 原生
    if any(getattr(request, f, None)
           for f in ("cache_labels", "session_id", "cache_edit_id",
                     "cache_edits", "window_blocks", "tombstone", "defer")):
        return True
        # ← 七个顶层字段全查：四个活跃/兼容字段（正常进托管处理）
        #   + 三个退役字段 + cache_labels —— 退役字段也必须进托管显式 400！
        #   这是门禁负向验收抓出的真 bug：第一版只查活跃字段，只带 cache_edits
        #   的请求漏进原生被 pydantic 静默吞（客户端以为删除生效=最危险状态）
        # ← getattr(request, f, None)：字段不存在返回 None（假值）——
        #   判据与 protocol.py 的哨兵默认值精确配合（None/0/False = 未使用）
    try:
        msgs = [m if isinstance(m, dict) else dict(m)
                for m in (request.messages or [])]
    except Exception:
        return False                             # ← 消息体异常（理论边界）→ 不劫持，交原生报错
    return materialize.has_marks(msgs) or materialize.has_retired_text_id(msgs)
        # ← 消息层宽松探测：cache_control 存在 或 text_id 存在 → 进托管
        #   （非法值不在这里报——留给 scan_marks 报精确错误）


def _tools_to_dicts(tools):                      # ← pydantic 工具对象列表 → list[dict]（物化层只吃 dict）
    if not tools:
        return tools                             # ← 空/None 原样返回
    return [t if isinstance(t, dict) else t.model_dump(exclude_none=True)
            for t in tools]                      # ← model_dump = pydantic 序列化；exclude_none 不塞空字段


def _warn_dropped(sid, local, marks, n_msgs):   # ← 漏带标记告警。
                                                 #   local = 本地记录；marks = 本请求携带的标记；n_msgs = 消息数
    for p in sorted(local):                      # ← 逐个检查"本地已删的位置键"
        if p not in marks:                       # ← 本请求没带这个标记 → 已删内容即将复活！
            try:
                mi = int(p.split(".")[0])        # ← 从位置键解析消息下标（"4.0" → 4）
            except ValueError:
                continue                         # ← 解析不了的键放过（防御）
            if mi < n_msgs:                      # ← 对应消息还在请求里（否则是合法的历史收缩，不告警）
                _log(f"WARNING session={sid}: position {p} deleted locally "
                     f"but unmarked in this request — deleted content may "
                     f"resurrect (client dropped the mark)")
                # ← 只告警不拒绝：服务端无从判断客户端是故意还是漏带
```

### §5.4 追平手术 `_catchup`（L206-251）

```python
async def _catchup(eng, tok, sid, request, messages, chain, local,
                   carried_local, catchup):
    # ← 参数：eng = 引擎客户端；tok = 分词器；sid = 会话 id
    #         request = 原始请求对象（要取 chat_template_kwargs/tools）
    #         messages = 消息列表；chain = 本地旧链（list[int]）
    #         local = 本地记录；carried_local = 本地已删的标记（物化时剥离）
    #         catchup = 账本说已删、本地没有的标记（追平目标）
    # ← 返回 True=追平成功（注册表已更新）；False=守卫拒绝（调用方退全量）
    #   抛异常=手术失败（调用方 except 退全量）
    ctk = getattr(request, "chat_template_kwargs", None) or {}
                                                # ← ctk = 客户端透传的模板参数（如 enable_thinking）
    msgs_local, segs_local = materialize.materialize(
        messages, tools=_tools_to_dicts(request.tools),
        strip_positions=set(carried_local))
    # ← 【同步前本地态】物化：只剥本地已删的（carried_local），
    #   不剥 catchup！因为追平目标段必须【在场】才能定位——
    #   共享态渲染里它不存在，无从表达。
    #   append-only 下本地态渲染的前缀恰是旧链（这是追平机制成立的支点）
    text_local = tok.apply_chat_template(
        msgs_local, tokenize=False, add_generation_prompt=True, **ctk)
                                                # ← 渲染文本（tokenize=False 只要字符串）；**ctk 透传模板参数
    T_local = tok.encode(text_local, add_special_tokens=False)
                                                # ← T_local = list[int] 全文 token 序列

    text_nogen = tok.apply_chat_template(
        msgs_local, tokenize=False, add_generation_prompt=False, **ctk)
                                                # ← 第二次渲染：不带生成提示（add_generation_prompt=False）
    n_gen = len(T_local) - len(
        tok.encode(text_nogen, add_special_tokens=False))
    # ← n_gen = 生成提示后缀的 token 数 = 两次渲染的长度差
    #   为什么需要它：Qwen3.6 的生成提示恒带 mdat 脚手架（enable_thinking=False
    #   也只是空块）——链尾脚手架与后续历史轮的 assistant 渲染【必然分叉】，
    #   守卫比较前必须从链尾剥掉等长后缀，否则每次正常追加历史都被误判
    #   "历史被改写"（M1 实测踩出的真 bug）
    #   两次渲染差分而非硬编码脚手架文本 = 跨模板自适应 + 天然的 cTk 一致性
    #   探测器（客户端改 kwargs → n_gen 错位 → 比对失败 → 安全方向失败）
    hist_len = max(0, len(chain) - n_gen)       # ← hist_len = 链的历史部分长度（剥掉生成提示后缀）
    if hist_len <= 0:                           # ← 链比生成提示还短 = 没有历史可比
        _log(f"catchup guard: chain shorter than generation prompt "
              f"session={sid}; nothing to catch up -> full prefill")
        return False
    if list(T_local[:hist_len]) != list(chain[:hist_len]):
        # ← 【重渲染比对守卫】本体：当前历史渲染的前 hist_len 个 token
        #   vs 旧链前 hist_len 个 token，逐位比对
        _log(f"catchup guard: re-render mismatch session={sid} "
             f"(history rewritten?); skipping catchup -> full prefill")
        return False
        # ← 历史被改写 → 旧链上所有 span 坐标失效 → 在错位坐标做手术 = 损坏 KV。
        #   宁可全量重算（秒级）不冒险（错 KV = 精度损坏且不可检测）
        # ← 返回 False 且【不动注册表】：下轮客户端修正后重试

    spans = _locate_segments(segs_local, catchup, text_local, tok)
                                                # ← 在本地态渲染里定位追平目标段的 token 区间
                                                #   （与守卫同一渲染——坐标同源）
    span_list = sorted(spans[p] for p in catchup)   # ← 按 token 起点升序（引擎要求；多段右到左物理执行）
    rec = await _rpc_async(eng, {"op": "delete_spans", "ids": list(chain),
                                 "spans": span_list, "skip_blocks": 0})
    # ← 手术对象是【旧链】（不是本轮 prompt！）——追平修的是本实例的滞后 KV
    #   skip_blocks=0 = 纯 AMORTIZE（W 窗口旋钮已退役）
    if rec.get("status") != "ok":
        raise RuntimeError(f"catchup surgery failed: {rec.get('error')}")
    compact = rec.get("compact_ids") or []       # ← compact = 手术后的紧凑链
    await _fill_holes(eng, compact, rec.get("hole_blocks"))
                                                # ← 补洞（纯删除恒无洞，保接口完整）
    _REGISTRY.record(sid, compact, set(local) | set(catchup))
    # ← 【sync 严格在追平成功之后】：本地记录吸收追平的删除
    #   （此后这些标记对本地 = carried-local，零账本读）
    #   失败路径不吸收 → 下轮账本仍说 missing → 重试（自愈闭环）
    _log(f"catchup session={sid}: spans={sorted(catchup)} "
         f"chain {len(chain)} -> {len(compact)} tokens, "
         f"surgery {rec.get('surgery_ms', 0):.1f}ms")
    return True
```

### §5.5 fresh 手术 `_execute_fresh`（L255-283）

```python
async def _execute_fresh(eng, ids, fresh_spans, segments):
    # ← 参数：ids = 本轮请求的 prompt（list[int]）；fresh_spans = {pos:(A,B)}
    #         segments = 段记录（取 ref 做回执）
    # ← 返回 (deleted 回执列表, edit_errors 列表, compact 或 None)
    #   compact=None 专指"手术没做成"——调用方据此决定注册什么链
    if not fresh_spans:                         # ← 无 fresh（普通轮/carried 轮/追平轮）零开销直返
        return [], [], None
    refs = {s["pos"]: s["ref"] for s in segments}
                                                # ← refs = {位置键: 显示身份}——回执里 tool 块显示
                                                #   tool_call_id、文本块显示位置键（运维可读）
    span_list = sorted(fresh_spans.values())     # ← token 区间升序
    try:
        rec = await _rpc_async(eng, {"op": "delete_spans", "ids": list(ids),
                                     "spans": span_list, "skip_blocks": 0})
                                                # ← 手术对象 = 本轮刚渲染的链（与追平的"旧链"相对）
        if rec.get("status") != "ok":
            raise RuntimeError(f"surgery failed: {rec.get('error')}")
        compact = rec.get("compact_ids") or []
        await _fill_holes(eng, compact, rec.get("hole_blocks"))
        deleted = [{"ref": refs.get(p, p),
                    "tokens": B - A,
                    "surgery_ms": rec.get("surgery_ms", 0.0),
                    "blocks_injected": rec.get("blocks_injected", 0),
                    "blocks_skipped": rec.get("blocks_skipped", 0)}
                   for p, (A, B) in sorted(fresh_spans.items())]
        # ← 回执逐段构造：ref=身份 / tokens=B-A（span 坐标差=被删原文 token 数）/
        #   surgery_ms=引擎耗时 / blocks_injected=行级注入块数
        return deleted, [], compact             # ← 成功：errors 空
    except Exception as e:                      # ← 宽捕获：引擎异常形态不可枚举
        _log(f"fresh surgery failed ({e!r}); ledger still records the "
             f"deletion (next-turn catchup heals the KV)")
        return [], [{"error": str(e)}], None
        # ← 【生成后失败不得 5xx】（回答已生成好，报错=客户端白等一轮）：
        #   契约是 200 + edit_errors；compact=None → 调用方注册 full ids 且
        #   fresh 不进 local（但账本仍写——claim 语义，见主入口 L402）
```

### §5.6 主入口 `handle_chat`（L287-426）

```python
async def handle_chat(serving_chat, request, raw_request=None):
    # ← 托管路径总入口。返回三种形态：dict=完整响应/错误包；StreamingResponse=SSE
    if not API_ENABLED:                         # ← 第一道门：门禁关闭 = 显式 400（附开启指引）
        return _err(400, "cache-edit API is internal-only and disabled ...")
                                                #   ——在所有逻辑之前，连 tokenizer 都不碰

    eng = serving_chat.engine_client            # ← 引擎客户端（发 UTILITY 命令用）
    tok = _get_tokenizer(serving_chat)          # ← 分词器（缓存）
    if tok is None:
        return _err(500, "tokenizer unavailable (cache_edit init failed)")

    sid = request.cache_edit_id or request.session_id or "default"
    # ← 会话 id：cache_edit_id 优先（session_id 兼容并存）；
    #   都没有 → "default"：纯标记请求也能用（纪律见契约文档）
    model = request.model or "default"          # ← 回显用
    if request.cache_labels:                    # ← 兼容字段：接受并忽略，但打一条告警（不是静默）
        _log("cache_labels is deprecated and ignored (in-place "
             "cache_control marks are the contract now)")

    messages = [m if isinstance(m, dict) else dict(m)
                for m in (request.messages or [])]
                                                # ← 消息归一为 dict 列表（pydantic 可能给对象）
    body_max_tokens = (request.max_completion_tokens
                       if request.max_completion_tokens is not None
                       else request.max_tokens)
    # ← 两个官方字段取一个（新客户端用 max_completion_tokens）
    max_tokens = int(body_max_tokens) if body_max_tokens else None   # ← None=vLLM 默认
    temperature = float(request.temperature
                        if request.temperature is not None else 0.0)  # ← 默认贪心

    # ---- 1) 契约校验 ----
    for f, hint in (
            ("cache_edits", 'in-place marks: cache_control: "delete"'),
            ("window_blocks", "not supported by the mark contract"),
            ("tombstone", "summaries are ordinary client messages now"),
            ("defer", "lazy deletion is retired; deletes are immediate")):
        if getattr(request, f, None):          # ← 字段非默认值 = 客户端用了退役字段
            return _err(400, f"{f} is retired; use {hint}")
            # ← 四连拒：hint 是迁移指引——报错即文档
    try:
        marks = materialize.scan_marks(messages)   # ← 扫描标记（非法值/挂法在这里抛 ValueError）
    except ValueError as e:
        return _err(400, str(e))                # ← 所有确定性校验都在【生成前】——答完再 400 最差体验

    # ---- 2) 三态分类 ----
    chain, local = _REGISTRY.get(sid)           # ← chain=本实例旧链或 None；local=本地记录
    carried_local = sorted(p for p in marks if p in local)
                                                # ← 态一 carried-local：标记 ∩ 本地记录。
                                                #   本地自证零读：集合只增 → 本地有 = 全局必然有
    candidates = sorted(p for p in marks if p not in local)
                                                # ← candidates = "本地没有的标记"（待查账本）
    catchup, fresh = [], []                     # ← 态二/态三容器
    if candidates:                              # ← 【零读优化的门】：全 carried-local 时根本不碰账本
        shared = await _LEDGER.read(sid)        # ← 读一次共享账本。None = 不可达
        if shared is None:
            _log(f"ledger unreachable; treating {len(candidates)} "
                 f"candidate mark(s) as fresh (degraded, self-healing)")
            fresh = candidates                  # ← 态三'（降级）：候选全当 fresh——渲染一轮+幂等重删自愈
        else:
            catchup = [p for p in candidates if p in shared]
                                                # ← 态二 carried-missing：账本有 = 别的实例删过 → 追平
            fresh = [p for p in candidates if p not in shared]
                                                # ← 态三 fresh：没人删过 → 本轮删除（先答后删）
    _warn_dropped(sid, local, marks, len(messages))   # ← 漏带标记告警（先知道 local 才知道谁被漏）

    # ---- 3) 追平 ----
    if catchup and chain:                       # ← 双条件：有追平目标 且 本地有旧链
                                                #   （冷实例无链 → 无可追平，剥离就是它的"追平"）
        try:
            await _catchup(eng, tok, sid, request, messages, chain, local,
                           carried_local, catchup)
        except Exception as e:
            _log(f"catchup failed -> full prefill: {e!r}")
            # ← 失败降级：守卫不过/手术异常 → 全量 prefill（正确性恒真）

    # ---- 4) 有效 prompt ----
    strip_all = set(carried_local) | set(catchup)
    # ← 【汇合点】：本地删的 + 别处删的 → 同一个剥离集合。
    #   物化对"删除是谁执行的"完全不敏感——两种来源一视同仁
    ctk = getattr(request, "chat_template_kwargs", None) or {}
    if materialize.is_managed(messages):        # ← 托管形态（有块数组/tool_calls/标记）才走物化
        try:
            msgs_eff, segments = materialize.materialize(
                messages, tools=_tools_to_dicts(request.tools),
                strip_positions=strip_all)      # ← 共享态物化：carried 剥离、fresh 保留渲染
        except ValueError as e:
            return _err(400, str(e))
        text = tok.apply_chat_template(
            msgs_eff, tokenize=False, add_generation_prompt=True, **ctk)
    else:                                       # ← 纯字符串消息直通模板（segments 空——无事可定位）
        segments = []
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **ctk)
    ids = tok.encode(text, add_special_tokens=False)
                                                # ← 有效 prompt 的 token 序列（fresh 内容在场=先答后删）
    try:
        fresh_spans = _locate_segments(segments, fresh, text, tok)
                                                # ← fresh 段的 token 坐标——生成【前】就算好：
                                                #   手术参数与渲染同源，生成后不再依赖任何渲染状态
    except ValueError as e:
        return _err(400, str(e))

    # ---- 5/6) 生成 ----
    rid = f"chatce-{uuid.uuid4().hex[:12]}"     # ← 请求 id（日志/响应回显）
    sampling = SamplingParams(temperature=temperature, max_tokens=max_tokens)

    if request.stream:                          # ← 流式 → 生成器函数（§5.7）
        return _stream_chat_response(eng, rid, ids, fresh_spans, segments,
                                     sid, model, sampling, strip_all,
                                     sorted(fresh), carried_local)

    out_text, cached, n_gen = "", 0, 0          # ← out_text=回复文本；cached=命中数峰值；n_gen=生成 token 数
    async for out in eng.generate({"prompt_token_ids": ids}, sampling, rid):
        # ← prompt_token_ids 直传（我们已自己渲染——同款 tokenizer 同款模板）
        if out.outputs:                         # ← 有输出块（None=纯进度帧）
            out_text = out.outputs[0].text      # ← 累计文本（vLLM 每次 yield 全文）
            n_gen = len(out.outputs[0].token_ids)
        cached = max(cached, _read_cached(out))   # ← 命中数单调涨，取峰值

    # ---- 7) 术后：fresh 手术 + 注册 + 账本写透 ----
    deleted, edit_errors, compact = await _execute_fresh(
        eng, ids, fresh_spans, segments)
    new_local = set(strip_all) | (set(fresh) if compact is not None else set())
    # ← 新本地记录 = 剥离集 ∪（fresh——【仅当手术成功】）
    #   手术失败则 fresh 不进 local：本地记录必须如实反映链（不变式
    #   chain==物化(msgs,local)）；失败时链=full ids，吸收 fresh 就是谎报
    _REGISTRY.record(sid, compact if compact is not None else list(ids),
                     new_local)
    # ← 注册最终链：手术成功=紧凑链；失败=本轮 full ids
    if fresh:
        await _LEDGER.append(sid, set(fresh))   # ← 写透（claim 语义）——响应返回前完成：
                                                #   不看手术成败！账本记"此删除已被声明执行"。
                                                #   失败也写的收益链：失败实例下轮 fresh 重现→账本说已删→
                                                #   走追平→旧链上补做→KV 自愈

    del_tok = sum(d["tokens"] for d in deleted)   # ← 回执：只计 fresh（carried 剥离/追平不计）
    return {
        "id": rid, "object": "chat.completion",
        "created": int(time.time()), "model": model,
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant",
                                 "content": out_text}}],
        "usage": {"prompt_tokens": len(ids),          # ← 本轮有效 prompt 长度
                  "completion_tokens": n_gen,
                  "total_tokens": len(ids) + n_gen,
                  "cached_tokens": cached,              # ← 前缀命中数
                  "recomputed_tokens": len(ids) - cached,
                  "prompt_tokens_details": {
                      "cached_tokens": cached,
                      "cache_deleted_input_tokens": del_tok},
                      # ← 嵌套字段挂在 OpenAI 官方既有容器里=零新增顶层键
                  "cache_deleted_input_tokens": del_tok,
                      # ← 兼容顶层（与嵌套值恒等）
                  "deleted": deleted,                   # ← 逐段回执（ref/tokens/surgery_ms/...）
                  "edit_errors": edit_errors},          # ← 运行期失败（200+回执，不 5xx）
        "cache_marks": {"fresh": sorted(fresh),
                        "carried_local": sorted(carried_local),
                        "caught_up": sorted(catchup)}}
                        # ← 三态分类回执（调试性——冒烟断言的口径）
```

### §5.7 流式路径 `_stream_chat_response`（L430-512）

```python
def _stream_chat_response(eng, rid, ids, fresh_spans, segments, sid, model,
                          sampling, strip_all, fresh, carried_local):
    # ← 进入本函数时【分类/追平/有效 prompt 已完成】——签名就是完成态清单
    from starlette.responses import StreamingResponse   # ← 函数内 import（流式才需要）

    async def gen():                            # ← SSE 异步生成器（每 yield 一帧）
        base = {"id": rid, "object": "chat.completion.chunk",
                "created": int(time.time()), "model": model}
                                                # ← base = 每帧共有的字段
        out_text, cached, n_gen, finish = "", 0, 0, None
                                                # ← 累计文本/命中峰值/生成数/结束原因
        registered = False                      # ← 哨兵：区分"正常完成已注册"与"异常断开需兜底"

        def sse(obj):
            return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"
            # ← SSE 帧格式：data: <json>\n\n（ensure_ascii=False 保留中文原文）

        yield sse({**base, "choices": [{"index": 0,
                   "delta": {"role": "assistant", "content": ""},
                   "finish_reason": None}]})
        # ← 首帧 role delta：OpenAI 流式惯例（客户端框架按它初始化会话）

        try:
            async for out in eng.generate({"prompt_token_ids": ids},
                                           sampling, rid):
                cached = max(cached, _read_cached(out))
                if not out.outputs:
                    continue                     # ← 进度帧跳过
                o = out.outputs[0]
                n_gen = len(o.token_ids)
                if o.text.startswith(out_text):
                    delta = o.text[len(out_text):]   # ← 累计文本→增量（正常路径）
                else:
                    delta = o.text                    # ← 理论上的重排：整帧替代
                out_text = o.text
                if delta:                            # ← 空增量不发（省帧）
                    yield sse({**base, "choices": [{"index": 0,
                               "delta": {"content": delta},
                               "finish_reason": None}]})
                if o.finish_reason:
                    finish = o.finish_reason          # ← 记下结束原因
                    break
            if finish is None:
                finish = "stop"                       # ← 引擎没给就按正常停止
            deleted, edit_errors, compact = await _execute_fresh(
                eng, ids, fresh_spans, segments)      # ← 先答后删的"删"半场（正常完成后）
            new_local = set(strip_all) | \
                (set(fresh) if compact is not None else set())
            _REGISTRY.record(sid, compact if compact is not None else list(ids),
                             new_local)
            registered = True                        # ← 标记已注册（finally 不再兜底）
            if fresh:
                await _LEDGER.append(sid, set(fresh)) # ← 写透（同非流式）
            del_tok = sum(d["tokens"] for d in deleted)
            yield sse({**base, "choices": [{"index": 0, "delta": {},
                       "finish_reason": finish}]})    # ← finish 帧
            yield sse({**base, "choices": [], "usage": {   # ← usage 尾帧（回执全在这）+ cache_marks
                ...同非流式逐字段...},
                "cache_marks": {...}})
            yield "data: [DONE]\n\n"                  # ← 终止标记
        except Exception as e:
            _log(f"stream {rid} aborted: {e!r}")
            # 不发 [DONE]：客户端以流异常终止感知错误
        finally:
            if not registered:
                _REGISTRY.record(sid, list(ids), set(strip_all))
                # ← 客户端提前断开的兜底：注册（full ids, strip_all）——
                #   fresh 未执行未记账（手术没跑就不写账本：断开的生成没有
                #   "答完"，claim 只在完整执行路径发出）。下轮这些标记按
                #   fresh 重来（幂等）。local 只吸收 strip_all = 如实反映
                #   "什么都没删"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})
    # ← 响应体（Content-Type: text/event-stream + 禁缓存）


def _read_cached(out):                          # ← 从 RequestOutput 读前缀命中数。
                                                #   参数 out = 引擎输出对象
    v = getattr(out, "num_cached_tokens", None)   # ← 口径一：顶层属性
    if v:
        return int(v)
    m = getattr(out, "metrics", None)             # ← 口径二：metrics 子对象（不同 vLLM 版本字段位置不同）
    v = getattr(m, "num_cached_tokens", None)
    return int(v) if v else 0
```

---

## §6 `api.py` —— 运维/调试端点

（每个端点走 `flow._rpc_async` = 同一条 UTILITY 通道；`_eng/_tok` 两个
小工具函数从 request.app.state 取引擎客户端/tokenizer——FastAPI 应用
级状态，vllm serve 启动时挂载。）

```python
@router.post("/v1/cache_edits")
async def cache_edits_gone():
    return JSONResponse(status_code=410, content={
        "error": {"type": "cache_edit_removed",
                  "message": "POST /v1/cache_edits has been removed; edits "
                             "are in-place now: mark deletable content with "
                             'cache_control: "delete" ...'}})
# ← 410 Gone 过渡桩：老客户端调独立删除端点得到 410+迁移指引（404 会让人
#   以为是 URL 打错）。门禁关闭态整个 router 不挂载（404）
```

```python
@router.post("/v1/cache/reset")
async def cache_reset(request: Request):
    rec = await _rpc_async(_eng(request), {"op": "reset_cache"}, timeout=60)
# ← 清引擎 prefix cache + 本实例注册表；【账本不动】——单实例冷启动模拟：
#   KV 冷、链丢弃，删除真相在共享账本保住（下一请求按账本剥离，零复活）
#   测试隔离就靠它（timeout=60：重操作给足时间）
```

```python
@router.get("/v1/cache/inspect")
async def cache_inspect(request: Request):
    core = await _rpc_async(eng, {"op": "inspect"})      # ← 引擎池级：hash_map_size/free_blocks
    ...
    for sid, info in flow._REGISTRY.all_sessions().items():
        out = {"chain_tokens": info["chain_tokens"],
               "deleted_local": info["deleted"], ...}
        if chain:
            rec = await _rpc_async(eng, {"op": "inspect", "ids": chain})
            out["engine_cached_blocks"] = rec.get("full_blocks")
                # ← 该链当前占用的完整块数——edit 前后对比的核心观测量
            out["chain_block_ids"] = rec.get("chain_block_ids")
                # ← 链的物理块号列表——肉眼看到"块少了/换新了"
    return {"block_size": ..., "engine": core,
            "ledger": flow._LEDGER.describe(),
            "note": "instance-local view; the deletion truth is the shared ledger ...",
            "sessions": sessions}
                # ← 响应明写"实例局部视图"：多实例下真相在账本（见 refs）
```

```python
@router.get("/v1/cache/refs")
async def cache_refs(request: Request):
    sid = request.query_params.get("session_id") or "default"
    chain, local = flow._REGISTRY.get(sid)          # ← 本地记录
    ledger = await flow._LEDGER.read(sid)           # ← 共享账本
    return {"session_id": sid, "chain_tokens": ...,
            "deleted_local": sorted(local),
            "deleted_ledger": (sorted(ledger) if ledger is not None
                               else "UNREACHABLE"),
            "missing_locally": (sorted(set(ledger or set()) - local)
                                if ledger is not None else None)}
# ← 两级账本对账：missing_locally = 账本有本地无 = "此刻漂来请求会触发
#   追平的位置"——多实例排障第一入口；UNREACHABLE 与 None 分开呈现
```

`/v1/cache/verify`（自包含 A/B：种子前缀入缓存→A 命中续算→uncache→B 全
重算→逐字符比对——验证命中路径与重算路径数值一致性，独立于 cache-edit）
与 `/v1/cache/edit/health`（probe 引擎 + `ledger` 字段显示后端——部署后
第一条确认命令）。

---

## §7 `protocol.py` 哨兵段（14 行）

```python
    cache_labels: list[dict] | None = None      # ← deprecated：接受并忽略（flow 打一条告警）
    cache_edits: list[dict] | None = None      # ← retired：非 None → 400（退役但不删声明！）
    session_id: str | None = None               # ← 保留：会话标识（低优先级）
    cache_edit_id: str | None = None            # ← 保留：会话标识（优先）
    window_blocks: int | None = 0               # ← retired：非 0 → 400（默认 0 = 假值）
    tombstone: bool | None = False              # ← retired：非 False → 400
    defer: bool | None = None                   # ← retired：非 None → 400
# ← 为什么删了契约还留着声明：pydantic 默认忽略未知字段——不声明的话带
#   cache_edits 的请求被静默吞掉（原生 200）。声明+哨兵默认值让"用了退役
#   字段"变成可判断的运行时信号（flow 的 getattr 真值判断与 None/0/False
#   精确配合）。退役 = 显式拒绝，不是消失
```

---

## 附：不变式速查（读代码时的对账表）

| 不变式 | 代码落点（本文行） |
|---|---|
| 链 == 物化(消息, local) | §2 record() 唯一写口 + §5.6 失败不吸收 fresh |
| 只增（账本/本地/标记） | §3 `|=`/SADD · §5.6 `∪` · 客户端纪律 |
| 先答后删 | §4.5 fresh 不在 strip · §5.5 手术后置 |
| 回执仅计 fresh | §5.6 del_tok 只 sum(deleted) |
| 写透（claim）不看手术成败 | §5.6 `if fresh: append` |
| 正确性不依赖优化 | §5.4 守卫/失败全退全量 |
| 保壳 | §4.5 elif dropped_here 分支 |
| 零读优化 | §5.6 if candidates 门 |
