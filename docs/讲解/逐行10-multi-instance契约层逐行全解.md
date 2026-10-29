# 逐行精讲 10：multi-instance 契约层逐行全解

> 本文覆盖 **multi-instance-cache-edit 全部所写代码**，逐行解释每一行为什么
> 存在、维护什么不变式、删掉会坏什么。配套概念版：第 10 讲。
> 引擎侧未改部分（kv_cache_editor / core / core_client / worker）见逐行 09
> ——本文 §8 只讲本次唯一的引擎增量（TP=2 多 KV 头）。
> 路径约定：仓库 `overlay/vllm/vllm/entrypoints/openai/cache_edit/`，容器内
> `/vllm-workspace/vllm/` + 同路径。
>
> 阅读顺序建议：§1 门禁 → §2 注册表（最小）→ §3 账本 → §4 物化（最厚）→
> §5 主管线（最重）→ §6-§9。

---

## §0 全景：本次写了什么

| 文件 | 行数 | 角色 | 一句话 |
|---|---|---|---|
| `__init__.py` | ~45 | 门禁 | internal-only 总开关的单一来源 |
| `state.py` | ~70 | 注册表 | 每会话（链, 本地记录），唯一不变式所在地 |
| `ledger.py` | ~210 | 共享账本 | 跨实例删除真相，三后端 + 降级 |
| `materialize.py` | ~480 | 契约解析 | 标记扫描/归一化/物化剥离/段定位 |
| `flow.py` | ~522 | 主管线 | 三态分类→追平→先答后删→写透→回执 |
| `api.py` | ~190 | 运维端点 | inspect/refs/reset/verify/health + 410 桩 |
| `protocol.py` | +14 行注释 | 退役哨兵 | 字段声明保留只为显式 400 |
| `cache_edit_ops.py` | ~40 行改动 | 引擎 bring-up | TP=2 多 KV 头布局 |
| `ledger_server.py` | ~70 | 部署件 | mini 共享账本（http 后端对端） |
| `run_dual_instance.sh` | ~60 | 部署件 | 双实例编排 |

五条贯穿全部代码的**不变式**（每节反复出现，最后 §10 与测试对照）：

1. **字节对齐**：标记不改变模板渲染的任何字节；剥离后的渲染 == 手术紧凑链；
2. **保壳**：删除段文本可以消失，`<|im_start|>role…<|im_end|>` 壳永远保留；
3. **链==物化**：`chain == encode(materialize(该轮消息, local))`，所有路径
   轮末原子维持；
4. **只增**：账本与本地记录只增不减；标记在客户端同样设一次永久携带；
5. **正确性不依赖优化**：追平/注入/账本全部可失败退全量，答案不变。

---

## §1 `__init__.py` —— 门禁单一来源

```python
API_ENABLED = os.environ.get("CACHE_EDIT_API", "0") == "1"
```

**逐行**：
- 唯一的一行有效代码。读环境变量一次，进程生命周期内定死。
- 默认 `"0"`（**关**）：internal-only 是部署红线——cache-edit 的扩展接口
  只用于内部调试/通信，外部部署必须默认拒绝而不是默认放行。
- 为什么放 `__init__.py` 而不是 flow.py：**单一来源**。flow（聊天路径）和
  api_server（端点挂载）都要读它；放包根保证两处永远一致——如果各自
  `os.environ.get`，将来某处改成读配置文件就会出现"聊天拒了但端点还挂着"
  的分裂态。
- 删掉会怎样：flow 的 `handle_chat` 入口检查失效 → 外部部署静默暴露内部
  接口，违反开放范围承诺。

其余是模块 docstring：架构图（谁调谁、UTILITY 通道拓扑）+ 开放范围声明。
**文档即契约**——`mode: native` 的含义、账本环境变量清单都在这里给运维
留底。

---

## §2 `state.py` —— 注册表与唯一不变式

```python
_MAX_SESSIONS = int(os.environ.get("CACHE_EDIT_MAX_SESSIONS", "64"))
```
- LRU 上限可调；64 是按"活跃调试会话数"定的（不是生产并发——生产里
  冷会话丢了链只会退化一次全量重算，无害）。

```python
class SessionRegistry:
    def __init__(self):
        self._s = {}      # sid -> {"chain", "deleted", "ts"}
```
- **整个实例的会话态就这一个 dict**。三个字段：
  - `chain: list[int]`：本实例最后服务轮的最终链（追平的原料）；
  - `deleted: set[str]`：**本地记录** = 这条链反映的删除位置集合；
  - `ts: float`：LRU 时间戳。

```python
    def get(self, sid):
        e = self._s.get(sid)
        if e is None:
            return None, set()
        e["ts"] = time.time()
        return list(e["chain"]), set(e["deleted"])
```
- 未知会话 → `(None, set())`：调用方（flow 分类段）拿到空 local → 所有
  标记进 candidates → 查账本分类。**不存在"会话不存在"这个错误态**——
  冷启动、漂移、重启统一走同一条分类路径。
- `list(...)`/`set(...)`：**防御性拷贝**。返回内部可变对象会让调用方
  无意修改绕过 `record()` 的原子性——不变式就守不住了。
- 顺手刷 `ts`：读即活跃，LRU 淘汰不活跃会话。

```python
    def record(self, sid, chain_ids, deleted):
        if not chain_ids:
            return
        self._s[sid] = {"chain": list(chain_ids),
                        "deleted": set(deleted),
                        "ts": time.time()}
        self._cap()
```
- **不变式的落点**：所有路径（无删除/手术成功/手术失败/追平成功/追平
  失败）都在轮末调用这一处，链和本地记录**同一次赋值**更新——这就是
  "原子"的含义（asyncio 单线程内，两次分别赋值之间不会插入其它协程，
  但合并成一次赋值让"只改一半"这种 bug 在结构上不可能）。
- `if not chain_ids: return`：空链不注册——空链意味着渲染本身失败或
  消息为空，注册它会污染下次守卫（`hist_len<=0` 分支兜住）。

```python
    def _cap(self):
        while len(self._s) > _MAX_SESSIONS:
            oldest = min(self._s, key=lambda k: self._s[k]["ts"])
            self._s.pop(oldest, None)
```
- 超限淘汰最不活跃会话。被淘汰会话的正确性不依赖本地记录——标记
  随请求重发，账本是真相，最多损失"下次回来多一次追平/重算"。

**退役对照**（为什么老 state.py 的三件套没了）：
- WAL 落盘：删除状态搬进共享账本 + 标记随请求走 → 重启丢注册表不丢
  正确性；链与 KV 同生命周期（重启即冷），落盘无意义；
- subst 替换表：剥离判据从"tool_use_id 查表"变为"标记在请求里"——
  服务端不再需要记忆"谁被替换过"；
- pending 懒删除：多实例下语义不成立——"稍后 flush"的前提是 flush 也
  发生在本实例，漂移直接打破它。

---

## §3 `ledger.py` —— 共享删除账本

### §3.1 数据模型与铁律

```
key:   cache_edit:<session_id>
value: 已执行删除位置键集合（"<msg_idx>" 或 "<msg_idx>.<part_idx>"）
TTL:   滑动续期（默认 7 天）
```

两条铁律，全部代码围绕它们：

1. **只增不覆写**。覆写"最后响应者的快照"会把别的实例已执行的事实抹掉
   （覆写方恰好没见过那些删除）→ 复活。只增的最坏情况是丢一条 → 丢失的
   标记被当 fresh 幂等重删 → 一轮内自愈。**覆写错在语义，缺失只错在性能**。
2. **写权限跟执行走**。只有 fresh 执行者在响应前追加；普通轮、追平轮
   零写（追平执行的是别人的旧删除，账本已有）。

### §3.2 构造与后端选择

```python
_LEDGER_BACKEND = os.environ.get("CACHE_EDIT_LEDGER_BACKEND", "memory")
```
- 模块级读一次。三个合法值对应三个类；这是**全系统唯一的部署期分叉**
  （详见第 10 讲 §10.4 的分叉图分析）。

```python
def get_ledger():
    if _LEDGER_BACKEND == "http":
        if not _LEDGER_URL:
            _warn("CACHE_EDIT_LEDGER_URL not set -> memory fallback")
            return _MemoryLedger()
        return _HttpLedger(_LEDGER_URL)
    if _LEDGER_BACKEND == "redis":
        if not _LEDGER_REDIS_URL:
            _warn(...); return _MemoryLedger()
        rl = _RedisLedger(_LEDGER_REDIS_URL)
        if rl._r is None:
            return _MemoryLedger()
        return rl
    return _MemoryLedger()
```
**逐行**：每个后端配错（缺 URL / redis 客户端导入失败）都**降级到
memory + 告警**而不是抛异常——服务起不来比多实例退化更糟。redis 的
导入失败探测发生在 `_RedisLedger.__init__`（lazy import，见 §3.5），
这里只看结果。

### §3.3 `_MemoryLedger`

```python
    async def read(self, sid):
        async with self._lock:
            e = self._s.get(sid)
            if e is None:
                return set()
            e["ts"] = time.time()
            return set(e["pos"])
```
**逐行**：
- **read 永不返回 None**——这是与网络后端的关键契约差异。`None` 在
  flow 分类段专指"不可达 → 降级"；进程内字典没有不可达的概念。
- 未知会话返回**空集**而不是 None：空集 = "账本可达且无记录" → 候选
  全部判 fresh（正确）；None = "不知道有没有" → 也要降级当 fresh，但
  会打降级日志。语义必须分开，否则单实例每轮都在打假告警。
- 读顺手刷 ts = TTL 滑动续期（活跃会话永不过期——过期会使全部标记
  被判 fresh、已删内容同轮复活并可能撞 max_model_len，**绝不允许活跃
  会话中途消失**）。

```python
    async def append(self, sid, positions):
        if not positions:
            return
        async with self._lock:
            e = self._s.setdefault(sid, {"pos": set(), "ts": time.time()})
            e["pos"] |= set(positions)
            e["ts"] = time.time()
```
- `|=` 集合并 = **幂等追加**：重复写同一位置是 no-op——"只增"的物理
  实现。
- `if not positions: return`：flow 里 fresh 为空也会调 append（普通轮
  走到写透分支前有 `if fresh:` 守卫，但追平失败路径不保证）——零写
  铁律从最内层兜住。

```python
    def sweep(self):
        now = time.time()
        for sid in list(self._s):
            if now - self._s[sid]["ts"] > _LEDGER_TTL:
                self._s[sid].pop ...
```
- 死会话清理。memory 后端无人调用 sweep（进程即生命周期），它是给
  ledger_server.py 的 janitor 复用的同构实现。

### §3.4 `_HttpLedger`

```python
    async def _session(self):
        if self._sess is None:
            import aiohttp
            self._sess = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=2.0))
        return self._sess
```
- aiohttp **lazy import**：vllm 自带依赖（容器内必有）；Session 惰性
  创建（进程启动时可能还没有事件循环）。
- `total=2.0`：账本在请求热路径上（分类段同步等待）——2 秒超时保证
  账本挂掉时 TTFT 只多 2 秒就降级，而不是把请求吊死。

```python
    async def read(self, sid):
        try:
            sess = await self._session()
            async with sess.get(f"{self._url}/ledger/{sid}") as r:
                if r.status != 200:
                    _warn(...); return None
                body = await r.json()
                return set(body.get("positions") or [])
        except Exception as e:
            _warn(f"read unreachable ({e!r}) -> degrade to fresh")
            return None
```
- **None 只有两个来源**：非 200 或异常（连接拒绝/超时）。两者都意味着
  "不知道" → 交给 flow 降级。宽 `except Exception` 是刻意的：网络栈的
  异常类型不可枚举，而这里的契约只需要二值（拿到/没拿到）。
- 告警带 `{e!r}`：排障时能直接看到是拒绝连接还是超时。

```python
    async def append(self, sid, positions):
        ...
        except Exception as e:
            _warn(f"append unreachable ({e!r}); positions not recorded "
                  f"(self-heals via fresh re-execute on other instances)")
```
- **append 失败不抛**：写透发生在响应返回前，抛了会把已成功的删除
  变成 5xx。丢了这条记录的后果 = 其它实例下次把它当 fresh 幂等重删一次
  ——告警信息里直接写明这条自愈路径，值班同学不用查文档。

### §3.5 `_RedisLedger`

```python
        try:
            import redis.asyncio as aioredis     # 延迟导入
            self._r = aioredis.from_url(
                url, socket_timeout=2.0, socket_connect_timeout=2.0)
        except Exception as e:
            _warn(f"redis backend unavailable ({e!r}) -> memory fallback")
            self._r = None
```
- redis-py **不是 vllm 依赖**（我们的容器默认源甚至装不上）——所以
  lazy import + 失败置 None，构造处（get_ledger）看到 None 换 memory。
  绝不让一个可选后端阻断服务启动。

```python
    async def read(self, sid):
        ...
            async with self._r.pipeline(transaction=False) as p:
                p.smembers(k)
                p.expire(k, int(_LEDGER_TTL))   # 滑动续期
                rs = await p.execute()
            return set(x.decode() if isinstance(x, bytes) else x
                       for x in (rs[0] or set()))
```
- `SMEMBERS + EXPIRE` 打一个 pipeline：**读即续期**原子化（两次往返
  之间进程崩溃也不会出现"读了但没续期"被 TTL 误杀）。
- `transaction=False`：两条命令不需要事务性，省 MULTI/EXEC 开销。
- `x.decode() if isinstance(x, bytes)`：redis 返回 bytes，位置键是
  str——防御性归一（decode_redis 客户端配置差异）。
- 同样 `except Exception → None`（降级契约与 http 后端一致）。

```python
    async def append(self, sid, positions):
            async with self._r.pipeline(transaction=False) as p:
                p.sadd(k, *sorted(positions))
                p.expire(k, int(_LEDGER_TTL))
                await p.execute()
```
- `SADD` 多值一次：集合语义天然幂等（与 memory 的 `|=` 同构）。
- append 也带 EXPIRE：写也续期（fresh 删除的会话必然活跃）。

**为什么没有 touch 独立方法**：续期搭 read/append 的车——普通轮零账本
交互（零读优化），也就无需续期；一旦有交互就续。活跃会话的判据从
"有请求"收窄为"有账本交互"，两者在多实例下等价（本地 carried 零读
意味着本实例已是真相持有者，过期也无害——真懂这段的话你已经懂这个
设计了）。

---

## §4 `materialize.py` —— 契约解析层

### §4.1 序列化三兄弟（渲染机器，与旧版逐字一致）

```python
def _serialize_tool_result(b):
    c = b.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(x.get("text", "") for x in c
                       if x.get("type") == "text")
    return json.dumps(c, ensure_ascii=False)
```
- 三形态归一：str 直通 / 块数组取 text 块拼接 / 其它（dict 等）JSON 化。
  **逐字保留旧实现**——这些函数的输出直接进模板渲染，动一个字节就是
  前缀命中崩 0（字节对齐红线）。

`_serialize_assistant`（hermes 风格 tool_call 文本化）与 `_tools_text`
同理：旧版逐字移植，本文不逐行（见逐行 08）。

### §4.2 标记读取：`_mark_value` / `scan_marks`

```python
def _mark_value(m):
    v = m.get("cache_control")
    if v is None:
        return None
    if v != "delete":
        raise ValueError(
            'cache_control must be the bare constant "delete" '
            f"(got {v!r}); set it once and carry it forever")
    return v
```
- **唯一合法值就是裸常量 `"delete"`**。任何其它值（`"deleted"`、
  `"pending"`、`"delete@42"` 轮次戳…）→ ValueError → flow 转 400。
- 为什么不给值留扩展空间：值是"客户端状态"的话就需要"谁改值、何时改"
  的协议——每多一个状态，多实例的一致性故事就复杂一分。裸常量让
  **消息值永远不需要同步**（线缆契约的核心决策，见第 10 讲 §10.2）。
- 错误信息写"设一次、永久携带"——把纪律写进报错，客户端修一次就懂。

```python
def scan_marks(messages):
    out = {}
    for i, m in enumerate(messages or []):
        if not isinstance(m, dict):
            continue
        if m.get("text_id") is not None:
            raise ValueError("text_id is retired; ...")
```
- `i` 是**原始消息下标**——它就是位置键的第一种形态（消息级 `"<i>"`）。
  为什么用下标不用内容哈希：append-only 全量重发下下标跨轮稳定，且
  便宜；哈希在内容重复时反而要消歧。
- `text_id` 检查在**标记检查之前**：退役字段优先报错——否则客户端带
  text_id + cache_control 的迁移期请求会被误导入新路径。
- 非 dict 消息跳过：pydantic 已保证 dict，这里是防御深度。

```python
        role = m.get("role")
        if _mark_value(m) is not None:
            if role == "tool":
                out[str(i)] = True
                continue
            if role == "user":
                if isinstance(m.get("content"), list):
                    raise ValueError("message-level cache_control on "
                        "list-content user message is unsupported; "
                        "mark individual text parts")
                out[str(i)] = True
                continue
            raise ValueError(
                'cache_control "delete" is only supported on tool messages,'
                f" user messages (string content) and user text parts "
                f"(got role {role!r})")
```
**逐行**（消息级挂法的白名单）：
- tool 消息：整条 tool 结果是一个可删段（生产上 99% 的删除对象）；
- user + 字符串 content：整条消息是一个可删段（简写挂法）；
- user + list content：**报错而不是降级**——"整条消息删除"对多 part
  消息有歧义（删哪个 part？全删还是保壳？），歧义 = 显式 400；
- assistant/system 挂标记：报错——assistant 内容是模型输出，删除它
  等于篡改对话历史（守卫会拒绝，不如入口就拒）。

```python
        c = m.get("content")
        if isinstance(c, list):
            for j, b in enumerate(c):
                if isinstance(b, dict) and _mark_value(b) is not None:
                    if b.get("type") != "text":
                        raise ValueError(...)
                    out[f"{i}.{j}"] = True
```
- 块级挂法：位置键 `"<msg_idx>.<part_idx>"`——两段结构坐标。只允许
  text part（image_url 等多模态 part 的"删除"没有 KV 语义——它们不进
  KV）。
- 注意外层已经处理过消息级，这里处理的是**消息级没挂**的 list 消息——
  两层配合实现"消息级 or 块级，不可同时"。

`has_marks` / `has_retired_text_id`：分流判据用的**宽松版**探测（只看
字段存在性，不校验值）——为什么分开：分流发生在契约校验之前，非法值
也要先进托管路径才能得到 400（而不是被原生路径静默吞掉）。

### §4.3 `_check_blocks`（角色感知的未知块报错）

```python
def _check_blocks(m):
    role = m.get("role")
    known = (("text", "tool_use", "thinking") if role == "assistant"
             else ("text", "tool_result"))
    for b in m.get("content") or []:
        if isinstance(b, dict) and b.get("type") not in known:
            raise ValueError(...)
```
- **按角色分白名单**：assistant 的合法块是 text/tool_use/thinking，
  user 的合法块是 text/tool_result。本地单测首跑 FAIL 的那个 bug 就是
    这里（第一版共用一个白名单，user 的 tool_result 被拒）——教训
  写进了第 10 讲 §10.8 的坑清单。
- 为什么 vision 块要报错而不是静默丢：**静默丢 = 用户以为图进了上下文
  实际没有**——这比 400 危险得多（和退役字段不静默忽略是同一条哲学）。

### §4.4 `normalize_openai`（形态翻译器，渲染零改动）

翻译规则四条（详见逐行 08，仍在服役逐字未动）：
1. `assistant.tool_calls` → `tool_use` 块；
2. `role:"tool"` → `tool_result` 块，连续的合并进下一条 user 消息
   （Anthropic 轨迹里工具结果和新问题同信封——不拼回去 token 序列就
   不同，命中分叉）；
3. **标记 → 合成 tool_result 块**（本次新增的翻译规则）：

```python
    def _tool_blocks():
        blocks = []
        for t in pending:
            b = {"type": "tool_result",
                 "tool_use_id": t.get("tool_call_id"),
                 "content": t.get("content") or ""}
            if t.get("cache_control") is not None:
                b["_mark"] = t["_mark_pos"]
            blocks.append(b)
        return blocks
```
- `b["_mark"] = t["_mark_pos"]`（= 原始消息下标 str）：**标记从 wire
  形态翻译成内部属性**。借 tool_result 的壳 = 打标/剥离/occurrence/
  手术坐标全套机器零新增——text part 的标记同样合成 tool_result
  （`tool_use_id=None`）。
- 下划线前缀 `_mark`：明示"内部属性，非 wire 字段"。

```python
        if role == "user":
            mark = _mark_value(m)
            c = m.get("content")
            if mark is not None:
                if not isinstance(c, str):
                    raise ValueError(...)
                blocks = (_tool_blocks() if pending else []) + \
                    [{"type": "tool_result", "_mark": str(mi),
                      "tool_use_id": None, "content": c}]
```
- 消息级简写的翻译：整条字符串消息 → 一个带 `_mark` 的 tool_result
  块。注意它排在 `_tool_blocks()` **之后**——文档序（tool 结果在前，
  新内容在后）与模板渲染序一致。

幂等性：`is_openai_native` 为假时原样返回——纯字符串消息不走翻译，
渲染与原生完全一致（S0 测试守护这一点）。

### §4.5 `materialize`（物化主入口）

签名：`materialize(messages, tools=None, strip_positions=None)`
→ `(out_messages, segments)`

```python
    strip = strip_positions or set()
    msgs = normalize_openai(
        [m for m in (messages or []) if isinstance(m, dict)])
```
- 先归一化再物化：翻译器保证后续只面对内部块形态。

```python
    rest = msgs
    sys_txt = None
    if msgs and msgs[0].get("role") == "system":
        c = msgs[0].get("content")
        sys_txt = c if isinstance(c, str) else \
            "\n".join(b.get("text", "") for b in c or []
                      if isinstance(b, dict))
        rest = msgs[1:]
    if tools:
        t = _tools_text(tools)
        sys_txt = (sys_txt + "\n\n" + t) if sys_txt else t
    if sys_txt is not None:
        out.append({"role": "system", "content": sys_txt})
```
- system 提取 + tools 烘焙成单条 system 文本——**与生产轨迹逐字一致**
  （烘焙文本的空格/换行都影响字节对齐，`_tools_text` 逐字保留旧版）。

逐消息循环（关键段）：

```python
        c = m.get("content")
        if isinstance(c, str):
            out.append({"role": m.get("role") or "user", "content": c + "\n"})
            continue
        _check_blocks(m)
        segs, dropped_here = [], False     # [txt, pos, ref]
        for b in c or []:
            t = b.get("type")
            if t == "tool_result":
                pos = b.get("_mark")
                if pos is not None:
                    if pos in strip:
                        dropped_here = True
                        continue
                    segs.append([_serialize_tool_result(b) + "\n", pos,
                                 b.get("tool_use_id") or pos])
                    continue
                segs.append([_serialize_tool_result(b) + "\n", None, None])
            elif t == "text":
                segs.append([b.get("text", "") + "\n", None, None])
```
**逐行**：
- 字符串路径 `c + "\n"`：与旧版逐字一致（字符串消息与块消息的空白
  归一差异由模板 strip 吸收——本地单测里那条"消息级 strip 归一后逐
  字节一致"断言守的就是它）；
- `pos in strip` → `continue`：**剥离判据就这一行**——旧版查 subst
  表，现在查请求里带来的标记集合。"谁删的"完全不重要（汇合点设计）；
- `dropped_here`：本消息是否发生过剥离——决定后面要不要留空壳；
- 未标记的 `_mark` 块照常渲染 + 记入 segs（fresh：先答后删要求内容
  本轮在场）；
- 每个 seg 三元组 `[文本, 位置键或None, ref]`——ref 供回执显示身份。

```python
        while segs and not segs[0][0].strip():
            segs.pop(0)
        if segs:
            segs[0][0] = segs[0][0].lstrip()
        while segs and not segs[-1][0].strip():
            segs.pop()
        if segs:
            segs[-1][0] = segs[-1][0].rstrip()
```
- **首尾空白对齐**：chat template 会 strip 整条消息 content 的首尾
  空白——物化预先做同样的事，让"消息 content"与"渲染文本"逐字一致
  （span 定位与剥离对齐都依赖这一点）。前 strip 后 strip 各自独立
  （先弹掉纯空白段，再对首尾段做 lstrip/rstrip）。

```python
        if segs:
            off = 0
            for txt, pos, ref in segs:
                if pos is not None:
                    segments.append({"pos": pos, "ref": ref,
                                     "mi": len(out), "off": off,
                                     "text": txt})
                off += len(txt)
            out.append({"role": m.get("role") or "user",
                        "content": "".join(txt for txt, _, _ in segs)})
        elif dropped_here:
            out.append({"role": m.get("role") or "user", "content": ""})
```
**逐行**：
- `mi` = 输出消息下标、`off` = 消息内字符偏移——**装配偏移**：segment
  的坐标是相对物化产物（不是原始消息）的，因为下游（flow）拿它去渲染
  文本里定位；
- `elif dropped_here:` → **空壳保留**：整条消息的可删段全被剥离时输出
  `content: ""` 而不是跳过。跳过会使序列里少一个
  `<|im_start|>user\n<|im_end|>` 壳 → 与手术紧凑链分叉（手术删段文本
  但保壳）→ 命中崩到全重算。**保壳是与手术语义的对偶**，两边必须逐字
  一致，这正是本地单测"空壳保留"断言验证的等式。

```python
    SEP = "\x00"
    full = SEP.join(m.get("content") or "" for m in out)
    base, acc = [], 0
    for m in out:
        base.append(acc)
        acc += len(m.get("content") or "") + len(SEP)
    for seg in segments:
        own = base[seg["mi"]] + seg["off"]
        cnt, p = 0, full.find(seg["text"])
        while 0 <= p < own:
            cnt += 1
            p = full.find(seg["text"], p + 1)
        seg["occurrence"] = cnt + 1
```
- **occurrence 内部消歧**：同文本多次出现时，数自己之前出现过的次数，
  得到自己是第几次（1-based）。`\x00` 做消息分隔符防跨消息误匹配。
- 注意这是 O(段数 × 全文) 的朴素实现——段数是个位数、全文几十万字符，
  一次 find 循环毫秒级，不值得上后缀自动机。
- **occurrence 不进 wire format**（旧契约的 label 字段退役了）——它
  纯粹是 `_find_occurrence` 定位时的消歧参数，客户端永远看不见。

---

## §5 `flow.py` —— 主管线（逐行最重）

### §5.1 进程级单例与工具函数（L35-89）

```python
_REGISTRY = SessionRegistry()   # 实例内内存态：链 + 本地记录
_LEDGER = get_ledger()          # 共享删除账本（memory/http/redis）
_BLOCK_SIZE = None
_TOKENIZER = None
```
- 模块级单例：API 进程一份。`_BLOCK_SIZE`/`_TOKENIZER` 惰性缓存
  （probe 一次/从 serving_chat 抠一次）。
- **为什么链放在 API 进程而不是引擎**：链是"逻辑状态"（这轮消息渲染
  出什么），引擎只管物理 KV。UTILITY 通道让两者解耦——引擎零部署
  感知的关键布局。

```python
def _get_tokenizer(serving_chat=None):
    global _TOKENIZER
    if _TOKENIZER is None:
        if serving_chat is not None:
            tok = getattr(getattr(serving_chat, "renderer", None),
                          "tokenizer", None)
            if tok is not None:
                _TOKENIZER = tok
    return _TOKENIZER
```
- 从 vLLM 的 serving 对象里抠 tokenizer（renderer.tokenizer）——与
  原生路径用同一个实例，**编码口径不可能漂移**（字节对齐的又一道保险）。
- 只成功一次；失败返回 None 由调用方 500。

```python
async def _rpc_async(eng, cmd, timeout=None):
    import asyncio
    if timeout is not None:
        return await asyncio.wait_for(eng.cache_edit_async(cmd), timeout)
    return await eng.cache_edit_async(cmd)
```
- UTILITY 通道的薄封装：`cache_edit_async` 是逐行 09 §5 建的原生 RPC
  （引擎主循环串行执行，天然与调度互斥）。ops 端点带超时，聊天路径
  不带（手术在响应关键路径上，宁可慢不可错杀）。

```python
async def _mini_prefill(eng, ids):
    async for _ in eng.generate({"prompt_token_ids": list(ids)},
                                SamplingParams(temperature=0, max_tokens=1),
                                f"ce-mini-{uuid.uuid4().hex[:8]}"):
        pass
```
- **洞块重算的原语**：真实 generate 调用（max_tokens=1、贪心）——
  prefill 期间引擎会按块哈希把前缀块写进缓存。为什么用 generate 而
  不是直接写张量：mamba 状态只能由前向计算产生（行拷贝拼不出来），
  复用引擎自己的 prefill 是唯一正确的来源。
- 请求名 `ce-mini-` 前缀：日志里可辨识、不与用户请求混淆。

```python
async def _fill_holes(eng, compact, hole_blocks):
    if not compact or not hole_blocks:
        return
    bs = await _get_bs(eng)
    for j in sorted(hole_blocks):
        end = min((j + 1) * bs, len(compact))
        if end > 0:
            await _mini_prefill(eng, compact[:end])
```
- 洞块（含新内容、无源可拷的块）按**升序**逐块 mini-prefill 到该块
  右边界：升序保证浅洞的结果被深洞的 prefill 复用（prefix caching
  白拿）。纯删除场景 `hole_blocks` 恒空（src_of 无 None），本函数
  是墓碑时代的遗产接口——留着是因为引擎回执契约不变，删了反而要
  改引擎。

### §5.2 段定位（L93-155）

```python
def _find_occurrence(text, content, n):
    pos = -1
    for _ in range(n):
        pos = text.find(content, pos + 1)
        if pos < 0:
            return -1
    return pos
```
- 第 n 次出现的起始下标。`pos+1` 起点允许相邻匹配（理论边界，实际
  段长 ≥1 不会重叠）。找不到 = -1（调用方降级或报错）。

```python
class _TokenIndexer:
    def __init__(self, tok, text):
        self.tok, self.text = tok, text
        self._starts = None
        try:
            enc = tok(text, add_special_tokens=False,
                      return_offsets_mapping=True)
            self._starts = [o[0] for o in enc["offset_mapping"]]
        except Exception:
            self._starts = False

    def __call__(self, char_pos):
        if self._starts is False:
            return len(self.tok.encode(self.text[:char_pos],
                                       add_special_tokens=False))
        import bisect
        return bisect.bisect_left(self._starts, char_pos)
```
**逐行**——字符位置 → token 边界的两种实现：
- **快路径**：全文一次 `return_offsets_mapping=True` 编码，取每个
  token 的起始字符位，二分找 `char_pos` 落在哪个 token 之前——
  O(N) 一次 + O(logN) 每次查询。多个 span 共享一次编码。
- **降级路径**（`self._starts = False`）：slow tokenizer 不支持
  offsets → 逐次 `encode(text[:char_pos])` 数长度——O(N²) 但保正确。
  布尔哨兵区分"还没试"（None）和"试过不行"（False）。
- `bisect_left(starts, char_pos)`：第一个起点 ≥ char_pos 的 token 下标
  = 严格在 char_pos 之前完成的 token 数。**若 char_pos 落在某个 token
  中间，返回的是下一个 token 的下标**——即"边界不齐就右收"。段文本
  来自模板渲染的完整段，天然 token 对齐（段边界是模板特殊 token 或
  段首字符），实测无错位；这也是为什么 span 必须从渲染文本里找而不能
  从原始消息里算。

```python
def _locate_segments(segments, wanted, text, tok):
    idx = _TokenIndexer(tok, text)
    want = set(wanted)
    out = {}
    for seg in segments:
        if seg["pos"] not in want:
            continue
        content = seg["text"]
        occurrence = int(seg.get("occurrence") or 1)
        pos = _find_occurrence(text, content, occurrence)
        if pos < 0:
            stripped = content.rstrip()
            if stripped and stripped != content:
                pos = _find_occurrence(text, stripped, occurrence)
                if pos >= 0:
                    content = stripped
        if pos < 0:
            raise ValueError(...)
        out[seg["pos"]] = (idx(pos), idx(pos + len(content)))
    missing = want - set(out)
    if missing:
        raise ValueError(f"marked positions not renderable: {sorted(missing)}")
    return out
```
**逐行**：
- 入参 `segments` 是物化产出的**文档序**段列表，`wanted` 是需要坐标的
  位置键集合（fresh 或追平目标），`text` 是**同一个物化**渲染出的文本
  ——定位与渲染同源，这是坐标正确性的根基；
- `occurrence` 消歧：同内容多次出现时按文档序取第 n 次；
- **rstrip 降级**：段若是消息末段，物化的 rstrip 已把尾空白裁掉，但
  strip 集合变化（比如同消息更晚的段被剥）可能改变谁是末段——找不到
  时用 rstrip 版再找一次，找到就把 span 也收窄（span 少删尾空白 =
  剥离侧多删，两侧仍对齐）；
- 输出 `{pos: (tokA, tokB)}`：**token 坐标闭开区间** [tokA, tokB)，
  供 delete_spans 直接食用；
- 末尾 missing 校验：wanted 里有段列表里找不到的 → 400（消息结构
  变了但标记还在——客户端 bug，显式报）。

### §5.3 分流与错误（L159-202）

```python
def _err(code, msg):
    return {"error": {"message": msg, "type": "cache_edit_error",
                      "code": code},
            "status_code": code}
```
- 统一错误包：api_router 认 `"status_code"` 键转 4xx JSONResponse。
  type 固定 `cache_edit_error` 便于客户端过滤。

```python
def is_cache_edit_request(request) -> bool:
    if any(getattr(request, f, None)
           for f in ("cache_labels", "session_id", "cache_edit_id",
                     "cache_edits", "window_blocks", "tombstone", "defer")):
        return True
    try:
        msgs = [m if isinstance(m, dict) else dict(m)
                for m in (request.messages or [])]
    except Exception:
        return False
    return materialize.has_marks(msgs) or materialize.has_retired_text_id(msgs)
```
**逐行**——这是 api_router 的分流判据（路由进托管 or 原生）：
- **七个顶层字段全查**：四个活跃/兼容字段（进托管正常处理）+ 三个
  退役字段 + text_id（进托管显式 400）。**退役字段必须路由进托管**是
  门禁负向验收抓出的真 bug：第一版只查活跃字段，只带 `cache_edits`
  的请求漏进原生路径被 pydantic 静默忽略——"客户端以为删除生效"恰是
  最危险状态；
- `getattr(request, f, None)` 宽容缺属性：api_router 对非 chat 请求
  复用本判据时不炸；
- 消息层：`has_marks`（cache_control 存在性）or `has_retired_text_id`
  ——都是宽松探测（不校验值），非法值留给 scan_marks 报精确错误；
- **无任何扩展 → False → 100% 原生路径**（S0 冒烟守护：行为与上游
  vLLM 完全一致）。

```python
def _warn_dropped(sid, local, marks, n_msgs):
    for p in sorted(local):
        if p not in marks:
            try:
                mi = int(p.split(".")[0])
            except ValueError:
                continue
            if mi < n_msgs:
                _log(f"WARNING session={sid}: position {p} deleted locally "
                     f"but unmarked in this request — ...")
```
- **漏带标记告警**：本地已删、本请求未标记 → 已删内容即将复活。只
  告警不拒绝（服务端无从判断客户端是故意重放历史还是漏带）。
- `mi < n_msgs` 守卫：位置对应的消息已不在消息列表里（客户端合法
  修剪了尾部？不可能——全量重发纪律；但防御性放过）不告警。

### §5.4 追平手术 `_catchup`（L206-251）

```python
async def _catchup(eng, tok, sid, request, messages, chain, local,
                   carried_local, catchup):
```
- 入参把"状态"全量传入：旧链 `chain`、本地记录 `local`、两类标记
  （carried_local 剥离 / catchup 待追平）。纯函数化便于推理。

```python
    ctk = getattr(request, "chat_template_kwargs", None) or {}
    msgs_local, segs_local = materialize.materialize(
        messages, tools=_tools_to_dicts(request.tools),
        strip_positions=set(carried_local))
    text_local = tok.apply_chat_template(
        msgs_local, tokenize=False, add_generation_prompt=True, **ctk)
    T_local = tok.encode(text_local, add_special_tokens=False)
```
**逐行**——**坐标同源守卫的物化侧**：
- 物化用 `strip_positions=carried_local`：**同步前本地态**（只剥本地
  已删的）。为什么不用共享态（多剥 catchup）：追平目标段在共享态渲染
  里不存在，无从定位；在本地态渲染里它还在——**append-only 下本地态
  渲染的前缀恰是旧链**（旧链 = 上一轮本地态渲染 − 当时删掉的段，
  本轮本地态多出来的是 append 的新消息）。这一行是整个追平机制成立
  的支点；
- `**ctk` 透传 chat_template_kwargs：与正常渲染同口径。

```python
    text_nogen = tok.apply_chat_template(
        msgs_local, tokenize=False, add_generation_prompt=False, **ctk)
    n_gen = len(T_local) - len(
        tok.encode(text_nogen, add_special_tokens=False))
    hist_len = max(0, len(chain) - n_gen)
    if hist_len <= 0:
        _log(f"catchup guard: chain shorter than generation prompt ...")
        return False
    if list(T_local[:hist_len]) != list(chain[:hist_len]):
        _log(f"catchup guard: re-render mismatch session={sid} ...")
        return False
```
**逐行**——**重渲染比对守卫**（含生成提示剥离）：
- `n_gen` = 生成提示后缀的 token 数：Qwen3.6 的生成提示**恒带 `<think>`
  脚手架**（`enable_thinking=False` 也只是空块）——链尾脚手架与后续
  历史轮的 assistant 渲染（无脚手架）**必然分叉**。守卫比较前必须从
  链尾剥掉等长后缀，否则每次正常追加历史都会误判"历史被改写"
  （M1 测试踩出的真 bug，第 10 讲 §10.8 坑 2）；
- 两次渲染差分求 n_gen 而不是硬编码脚手架文本：**跨模板自适应**
  （换模型/换模板不用改这里）；同时它天然是 cTk 一致性探测器——
  客户端中途改 chat_template_kwargs → n_gen 与链渲染时不符 → hist_len
  错位 → 比对失败 → 退全量（安全方向失败）；
- `hist_len <= 0`：链比生成提示还短 = 无历史可比 → 没什么可追平；
- 逐 token 前缀比对 `T_local[:hist_len] != chain[:hist_len]`：历史
  被改写的最终裁决。改写后旧链的 span 坐标**全部失效**——在错位的
  坐标上做手术等于损坏 KV。宁可全量重算（~秒级）不冒险（错 KV =
  精度损坏，不可检测）；
- 失败返回 False 且**不动注册表**：下一轮 catchup 重来（如果客户端
  修正了历史）或继续退全量。

```python
    spans = _locate_segments(segs_local, catchup, text_local, tok)
    span_list = sorted(spans[p] for p in catchup)
    rec = await _rpc_async(eng, {"op": "delete_spans", "ids": list(chain),
                                 "spans": span_list, "skip_blocks": 0})
```
- 定位坐标基于本地态渲染（与守卫同一渲染——**同源**）；span 按
  token 起点排序（引擎要求升序，多 span 右到左物理执行）；
- `ids: list(chain)`：**手术对象是旧链**，不是本轮 prompt——追平
  修的是"本实例的滞后 KV"，与本轮生成无关（本轮用共享态物化的
  有效 prompt）；
- `skip_blocks: 0`：纯 AMORTIZE（W 窗口旋钮退役后恒 0）。

```python
    if rec.get("status") != "ok":
        raise RuntimeError(f"catchup surgery failed: {rec.get('error')}")
    compact = rec.get("compact_ids") or []
    await _fill_holes(eng, compact, rec.get("hole_blocks"))
    _REGISTRY.record(sid, compact, set(local) | set(catchup))
```
- 引擎报错 → raise → 调用方 except 退全量（注册表未动，下轮重试）；
- 成功 → **注册表原子更新为（压缩链, local ∪ catchup）**——注意
  `local ∪ catchup`：本地记录吸收了追平的删除（此后这些标记对本地
  是 carried-local，零账本读）。**sync 严格在追平成功之后**：失败
  路径不吸收，下轮账本仍会说"missing"→ 重试（自愈闭环）。

### §5.5 fresh 手术 `_execute_fresh`（L255-283）

```python
async def _execute_fresh(eng, ids, fresh_spans, segments):
    if not fresh_spans:
        return [], [], None
```
- 空 fresh（普通轮/carried 轮/追平轮）零开销直返——**第三态三元组**
  `(deleted, errors, compact)`：compact 为 None 专指"手术没做成"
  （调用方据此决定链注册 full ids 还是 compact ids）。

```python
    refs = {s["pos"]: s["ref"] for s in segments}
    span_list = sorted(fresh_spans.values())
    try:
        rec = await _rpc_async(eng, {"op": "delete_spans", "ids": list(ids),
                                     "spans": span_list, "skip_blocks": 0})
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
        return deleted, [], compact
    except Exception as e:
        _log(f"fresh surgery failed ({e!r}); ledger still records the "
             f"deletion (next-turn catchup heals the KV)")
        return [], [{"error": str(e)}], None
```
**逐行**：
- `ids` = **本轮请求的 prompt**：fresh 手术在"刚渲染的链"上做（与
  追平的"旧链"相对）——先答后删的"删"半场；
- 回执 `tokens: B - A` 按 span 坐标差计（= 被删原文 token 数）；
  `ref`：tool 块显示 tool_call_id、文本块显示位置键——运维可读性；
- `except Exception` 宽捕获 + 返回 edit_errors：**生成后失败不得 5xx**
  （回答已经生成好了，客户端白等一轮）——运行期失败的契约是
  "200 + 回执里报错"；
- 失败时 compact=None：调用方注册 full ids 且 **fresh 不进 local**
  （但账本仍写——claim 语义，见 L402）。

### §5.6 主入口 `handle_chat`（L287-426）

```python
    if not API_ENABLED:
        return _err(400, "cache-edit API is internal-only and disabled ...")
```
- **第一道门**：门禁关 = 携带扩展的请求显式 400（附开启指引）。在
  所有其它逻辑之前——连 tokenizer 都不碰。

```python
    eng = serving_chat.engine_client
    tok = _get_tokenizer(serving_chat)
    if tok is None:
        return _err(500, "tokenizer unavailable (cache_edit init failed)")

    sid = request.cache_edit_id or request.session_id or "default"
```
- `cache_edit_id` 优先于 `session_id`（两者并存，旧客户端零迁移）；
  都没有 → "default"：**无会话字段的纯标记请求也能用**（分流判据
  包含 has_marks）——代价是所有匿名请求共享一个会话（文档写明纪律）。

```python
    # ---- 1) 契约校验 ----
    for f, hint in (
            ("cache_edits", 'in-place marks: cache_control: "delete"'),
            ("window_blocks", "not supported by the mark contract"),
            ("tombstone", "summaries are ordinary client messages now"),
            ("defer", "lazy deletion is retired; deletes are immediate")):
        if getattr(request, f, None):
            return _err(400, f"{f} is retired; use {hint}")
    try:
        marks = materialize.scan_marks(messages)
    except ValueError as e:
        return _err(400, str(e))
```
- **退役字段四连拒**：每个 hint 都是迁移指引（"用 cache_control"、
  "摘要是普通消息"…）——报错即文档；
- 注意 `getattr(request, f, None)` 真值判断与 protocol.py 的哨兵默认
  值配合（`window_blocks=0`/`tombstone=False` 为假 → 不触发）；
- `scan_marks` 的 ValueError（非法值/非法挂法/text_id）→ 400。
  **所有确定性校验都在生成前**——答完再报 400 是最差的客户端体验。

```python
    # ---- 2) 三态分类 ----
    chain, local = _REGISTRY.get(sid)
    carried_local = sorted(p for p in marks if p in local)
    candidates = sorted(p for p in marks if p not in local)
    catchup, fresh = [], []
    if candidates:
        shared = await _LEDGER.read(sid)
        if shared is None:
            _log(...)
            fresh = candidates
        else:
            catchup = [p for p in candidates if p in shared]
            fresh = [p for p in candidates if p not in shared]
    _warn_dropped(sid, local, marks, len(messages))
```
**逐行**——整个多实例设计的浓缩：
- `carried_local = marks ∩ local`：**本地自证零读**。集合只增 → 本地
  有 = 全局必然有，无需问账本——steady-state（两种部署的常态）零
  账本交互；
- `if candidates:`：只有存在"本地没有的标记"才读账本**一次**。普通轮
  （无新标记）连这一次都省；
- `shared is None`：账本不可达 → **候选当 fresh 降级**（渲染一轮 +
  幂等重删 + 重新写透）。正确性由删除幂等兜底——最坏多一次手术；
- `catchup/fresh` 按账本二分：**同一个标记在这两个实例上有不同含义**
  ——A 实例删过（账本有）→ B 实例的它是 carried-missing（追平）；
  没人删过 → 全局 fresh；
- `_warn_dropped` 在分类后：先知道 local 才知道谁被漏带。

```python
    # ---- 3) 追平（prefill 前；仅当有本地旧链且存在 missing）----
    if catchup and chain:
        try:
            await _catchup(...)
        except Exception as e:
            _log(f"catchup failed -> full prefill: {e!r}")
```
- 双条件：有 carried-missing **且** 本地有旧链（冷实例无链 → 无可
  追平，剥离即可——它的"追平"就是首轮 prefill 本身）；
- 失败降级：守卫不过/手术异常 → 全量（正确性恒真，见不变式 5）。

```python
    # ---- 4) 有效 prompt ----
    strip_all = set(carried_local) | set(catchup)
    ...
    if materialize.is_managed(messages):
        msgs_eff, segments = materialize.materialize(
            messages, tools=..., strip_positions=strip_all)
        text = tok.apply_chat_template(msgs_eff, ..., **ctk)
    else:
        segments = []
        text = tok.apply_chat_template(messages, ..., **ctk)
    ids = tok.encode(text, add_special_tokens=False)
    fresh_spans = _locate_segments(segments, fresh, text, tok)
```
**逐行**：
- `strip_all = carried_local ∪ catchup`：**汇合点**——本地删的和别处
  删的，剥离时一视同仁（物化对删除来源不敏感）；
- **共享态物化**：以共享真相（账本口径）决定剥离集。所有实例对同一
  请求算出**同一有效 prompt**（确定性）——这是"多实例零路由约束"的
  渲染侧根基；
- fresh 段**保留渲染**（不在 strip_all 里）——先答后删：本轮回答基于
  完整上下文，TTFT 与不带删除的请求一致；
- 非托管消息（纯字符串）直通模板：segments 空 → 后续 locate 自然
  无事可做（S0 原生行为守护）；
- `fresh_spans` 在生成**前**就算好：手术参数与渲染同源（同一次
  materialize 的产物），生成后的张量手术不再依赖任何渲染状态。

```python
    # ---- 5/6) 生成 ----
    rid = f"chatce-{uuid.uuid4().hex[:12]}"
    sampling = SamplingParams(temperature=temperature, max_tokens=max_tokens)

    if request.stream:
        return _stream_chat_response(...)

    out_text, cached, n_gen = "", 0, 0
    async for out in eng.generate({"prompt_token_ids": ids}, sampling, rid):
        if out.outputs:
            out_text = out.outputs[0].text
            n_gen = len(out.outputs[0].token_ids)
        cached = max(cached, _read_cached(out))
```
- 请求名 `chatce-` 前缀（日志辨识）；`prompt_token_ids` 直传——
  不走 OpenAI 协议层的模板（我们已经自己渲染了，**同款 tokenizer 同款
  模板**，字节口径由 `_get_tokenizer` 保证）；
- `cached = max(cached, ...)`：RequestOutput 多次 yield，命中数单调
  增长，取峰值。

```python
    # ---- 7) 术后 fresh 手术 + 注册 + 账本写透 ----
    deleted, edit_errors, compact = await _execute_fresh(...)
    new_local = set(strip_all) | (set(fresh) if compact is not None else set())
    _REGISTRY.record(sid, compact if compact is not None else list(ids),
                     new_local)
    if fresh:
        await _LEDGER.append(sid, set(fresh))
```
**逐行**——轮末三件事，顺序即语义：
- `new_local = strip_all ∪ (fresh if 手术成功)`：**手术失败则 fresh
  不进 local**——本地记录必须如实反映链（不变式 3：chain==物化( msgs, local)）。手术失败时链 = full ids，local 若吸收 fresh 就谎报了；
- 但 `if fresh: append(...)` **不看手术成败**——**claim 语义**：账本
  记"这个删除已被声明执行"。为什么失败也写：另一个实例如果此刻漂来，
  账本告诉它"已删" → 它按 carried 剥离 → 正确；而本地（失败的）实例
  下轮 candidates 里 fresh 重现 → 账本说已删 → **走追平** → 追平在
  旧链上补做这次删除 → KV 自愈。写账本是把"这个删除该发生"的声明
  全球广播，执行细节（哪台、何时、成功没）是各实例的本地事；
- 响应返回前完成 append = **写透**（write-through）：读到自己回执的
  客户端可以假设删除已全球可见（不写透的话，回执发出与账本写入之间
  有窗口，漂移请求可能看不到）。

```python
    del_tok = sum(d["tokens"] for d in deleted)
    return { ... "usage": {..., "prompt_tokens_details": {
                        "cached_tokens": cached,
                        "cache_deleted_input_tokens": del_tok},
                  "cache_deleted_input_tokens": del_tok,
                  "deleted": deleted, "edit_errors": edit_errors},
            "cache_marks": {"fresh": sorted(fresh),
                            "carried_local": sorted(carried_local),
                            "caught_up": sorted(catchup)}}
```
- `del_tok` **只计 fresh**（carried 剥离/追平不计——那是删除的后果，
  不是删除）；
- 嵌套字段挂 `prompt_tokens_details`（OpenAI 官方既有字段，**零新增
  顶层键**）+ 兼容顶层字段（两者恒等）；
- `cache_marks`：三态分类回执（调试性，冒烟 S1/S2/S3 断言的口径）。

### §5.7 流式路径（L430-512）

```python
def _stream_chat_response(eng, rid, ids, fresh_spans, segments, sid, model,
                          sampling, strip_all, fresh, carried_local):
```
- 进入时**分类/追平/有效 prompt 已完成**（handle_chat 里做完了才进来）
  ——流里只剩生成增量 + 收尾。函数签名就是"已完成状态"的清单。

```python
    async def gen():
        base = {...}
        out_text, cached, n_gen, finish = "", 0, 0, None
        registered = False
```
- `registered` 哨兵：区分"正常完成已注册"与"异常断开需兜底"。

```python
        yield sse({**base, "choices": [{"index": 0,
                   "delta": {"role": "assistant", "content": ""},
                   "finish_reason": None}]})
```
- 首帧 role delta：OpenAI 流式惯例（客户端框架按它初始化）。

```python
            async for out in eng.generate(...):
                cached = max(cached, _read_cached(out))
                if not out.outputs:
                    continue
                o = out.outputs[0]
                n_gen = len(o.token_ids)
                if o.text.startswith(out_text):
                    delta = o.text[len(out_text):]
                else:
                    delta = o.text
                out_text = o.text
                if delta:
                    yield sse({... "delta": {"content": delta} ...})
```
- vLLM 流式输出是**累计文本**（每次 yield 全文），协议要增量——
  `startswith` 判断正常增量，否则（理论上的重排）整帧替代；
- `if delta:` 空增量不发（省帧）。

```python
            deleted, edit_errors, compact = await _execute_fresh(...)
            new_local = ...
            _REGISTRY.record(...)
            registered = True
            if fresh:
                await _LEDGER.append(sid, set(fresh))
            ...
            yield sse({**base, "choices": [...{"finish_reason": finish}]})
            yield sse({**base, "choices": [], "usage": {...},
                       "cache_marks": {...}})
            yield "data: [DONE]\n\n"
```
- **收尾顺序**：手术 → 注册 → 写透 → finish 帧 → usage 尾帧 →
  [DONE]。手术夹在最后内容帧和尾帧之间——**客户端感知不到**（先答
  后删在流式的体现：TTFT/ITL 零损）；
- usage 尾帧带全部回执（与 non-stream 逐字段一致，S7 冒烟对照）。

```python
        except Exception as e:
            _log(f"stream {rid} aborted: {e!r}")
            # 不发 [DONE]：客户端以流异常终止感知错误
        finally:
            if not registered:
                _REGISTRY.record(sid, list(ids), set(strip_all))
```
- **客户端提前断开的兜底**：finally 注册（full ids, strip_all）——
  fresh 未执行未记账（手术没跑就不写账本——claim 只在**完整执行路径**
  发出；断开的生成没有"答完"，删除语义未达成）。下轮这些标记按
  fresh 重来（幂等）。注意 local 只吸收 strip_all：链=full ids 如实
  反映"什么都没删"。

```python
def _read_cached(out):
    v = getattr(out, "num_cached_tokens", None)
    if v:
        return int(v)
    m = getattr(out, "metrics", None)
    v = getattr(m, "num_cached_tokens", None)
    return int(v) if v else 0
```
- 命中数读取的**双口径兼容**：不同 vLLM 版本字段位置不同（顶层或
  metrics 内），getattr 链式探测。回显口径冒烟（S2 命中断言）依赖
  它在 0.25 上取到真值。

---

## §6 `api.py` —— 运维端点

（每个端点的角色定位 + 关键行；全部走 `flow._rpc_async` = UTILITY。）

```python
@router.post("/v1/cache_edits")
async def cache_edits_gone():
    return JSONResponse(status_code=410, content={
        "error": {"type": "cache_edit_removed", "message": ...}})
```
- **410 Gone 过渡桩**：老客户端 POST 独立删除端点会得到 410 + 指引
  （"用 cache_control 标记"）而不是 404（404 让人以为是 URL 打错）。
  门禁关闭态整个 router 不挂载（404）。

```python
@router.post("/v1/cache/reset")
```
- 清引擎 prefix cache + **本实例**注册表；**账本不动**——这是"单实例
  冷启动模拟"的语义：KV 冷、链丢弃，但删除真相在共享账本里保住
  （下一请求按账本物化剥离，零复活）。测试隔离就靠它。

```python
@router.get("/v1/cache/inspect")
    core = await _rpc_async(eng, {"op": "inspect"})
    ...
    rec = await _rpc_async(eng, {"op": "inspect", "ids": chain})
    out["engine_cached_blocks"] = rec.get("full_blocks")
    out["chain_block_ids"] = rec.get("chain_block_ids")
```
- 裸 inspect → 引擎池级（hash_map_size/free_blocks）；带 ids → 该链
  的块级（full_blocks + 物理块号列表）。**实例局部视图**——响应里
  明写 "deletion truth is the shared ledger"（多实例下别把这个端点
  的输出当真相，去 refs 对账）。
- `chain_block_ids`：链的物理块号列表（edit 前后肉眼对比块数变化的
  观测点，`test_edit_blocks.py` 的数据源）。

```python
@router.get("/v1/cache/refs")
    chain, local = flow._REGISTRY.get(sid)
    ledger = await flow._LEDGER.read(sid)
    return {"session_id": sid, "chain_tokens": ...,
            "deleted_local": sorted(local),
            "deleted_ledger": (sorted(ledger)
                               if ledger is not None else "UNREACHABLE"),
            "missing_locally": (sorted(set(ledger or set()) - local)
                                if ledger is not None else None)}
```
- **两级账本对账**：local（本实例）vs shared（全球）。`missing_locally`
  = 账本有本地无 = "如果此刻漂来一个请求会触发追平的位置"——多实例
  排障第一入口。

`/v1/cache/verify`：自包含 A/B（种子前缀入缓存→A 命中续算→uncache→
B 全重算→比对）——验证命中路径与重算路径数值一致性，独立于 cache-edit。
`/v1/cache/edit/health`：probe 引擎 + `ledger` 字段（**部署后第一条
命令**——看后端是 memory/http/redis 就是看部署形态）。

---

## §7 `protocol.py` —— 退役哨兵

```python
    cache_labels: list[dict] | None = None          # deprecated：接受并忽略（告警）
    cache_edits: list[dict] | None = None           # retired：非 None → 400
    session_id: str | None = None                   # 保留（会话标识，低优先级）
    cache_edit_id: str | None = None                # 保留（会话标识，优先）
    window_blocks: int | None = 0                   # retired：非 0 → 400
    tombstone: bool | None = False                  # retired：非 False → 400
    defer: bool | None = None                       # retired：非 None → 400
```
- **为什么删了契约还留着字段声明**：pydantic 默认忽略未知字段——
  不声明的话，带 `cache_edits` 的请求会被静默吞掉（原生 200）。声明 +
  哨兵默认值让"用了退役字段"这个事实流进 flow 的显式 400 分支
  （`getattr(request, f, None)` 真值判断与默认值精确配合：None/0/False
  = 假 = 未使用）。
- 这是"不静默忽略"哲学在协议层的实现——**退役是显式拒绝，不是消失**。

---

## §8 `cache_edit_ops.py` —— TP=2 多 KV 头（引擎侧唯一增量）

### §8.1 布局分支 `_fa_layout`

```python
    if len(shape) == 4 and shape[3] == 16 and bs % shape[2] == 0:
        nz = True                                 # 310P NZ
        page_rows = shape[2]
    elif len(shape) == 4 and shape[2] >= 1 and shape[3] > 16:
        page_rows = shape[1]          # 910 家族: [pages, rows, kv_heads, dim]
    else:
        raise RuntimeError(...)
```
**逐行**——判型顺序有讲究：
- **NZ 先判**（`shape[3]==16`）：310P 的 `[pages, dim/16, rows, 16]`
  尾维恒 16，用它锁死 NZ；`bs % shape[2]==0` 是 NZ 的行数整除约束；
- **910 家族后判**（`shape[2]>=1 and shape[3]>16`）：dim-2 是每 rank
  KV 头数（TP=4→1、TP=2→2），尾维是 head_dim（256/128，恒 >16 与
  NZ 互斥）。旧版只认 `shape[2]==1`——TP=2 首次启用时报
  `unsupported K layout (6084,128,2,256)`，就是这里；
- 判不出 → 显式 RuntimeError（带 probe 指引）：宁可拒绝也不猜布局
  （猜错 = 张量手术在错误的坐标上拷贝 = 损坏 KV）。

### §8.2 行拷贝内核（多头泛化）

```python
                else:
                    H = int(K.shape[2])
                    V[d_page[sl], d_row[sl]] = V[s_page[sl], s_row[sl]]
                    k3 = K[s_page[sl], s_row[sl]]             # [m, H, dim]
                    m2 = k3.shape[0]
                    k2d = k3.reshape(m2 * H, -1).to(torch.float32)  # [m*H, dim]
                    d2 = (dlt_t[sl].unsqueeze(1).expand(m2, H)
                          .reshape(-1).float())               # [m*H]
```
**逐行**——为什么这样推广是安全的：
- `[p, r]` 高级索引（邻接两维）取整行：H=1 时结果 [m,1,dim] 与旧
  `[p, r, 0]` 的 [m,dim] **语义等价**（reshape 后同构）——旧路径是
  新路径的退化特例，不是两条路径；
- **行向量 = 头维拼接**：KV 张量的"一个 token 一行"物理布局下，
  `[page, row]` 切片就是该 token 的全部 KV（H×dim 连续）——行拷贝
  天然覆盖所有头；
- 旋转角 `d2` 按 token 复制到每个头：**RoPE 角度只依赖 token 位置**，
  各 KV 头同角——这是数学上允许按 [m*H, dim] 展平逐行旋转的前提。

```python
                    ang = (-d2[:, None]) * inv[None, :]  # [m2, half]
                    ...
                    k2d = torch.cat([x1n, x2n, k2d[:, rotary_dim:]], dim=-1)
                ...
                    K[d_page[sl], d_row[sl]] = \
                        k2d.to(K.dtype).reshape(m2, H, -1)
```
- 旋转数学与单头版逐字同构（rotate_half 语义）；散回时 reshape 回
  [m, H, dim] 赋值——拷贝/旋转/散回三步全部头数无关。
- fp32 中转：BF16 旋转精度不足（与旧版一致的保守做法）。

### §8.3 写回自检

```python
                    diff = float((K[d_pg, d_rw] - K[s_pg, s_rw])
                                 .abs().max())
```
- 首层首 copy 的前 64 行逐位对拍（手术正确性的运行期抽样验证）；
  `[d_pg, d_rw]` 索引同样头数无关。

---

## §9 部署件

**`ledger_server.py`**（~70 行）：FastAPI 三路由
（`POST /ledger/{sid}/append` 幂等并集 / `GET /ledger/{sid}` 读+续期 /
`GET /stats`）+ threading janitor（5 分钟扫一次 TTL）。**内存单进程**
——重启清零，靠"标记重执行自愈"兜底（M5b 实测的就是这条路径）；
生产用 redis。

**`run_dual_instance.sh`**（~60 行）：容器内双 TP=2（卡 0-1/2-3、端口
8915/8916、rpc 25890/25891）+ 账本 8930，全部
`CACHE_EDIT_LEDGER_BACKEND=http` 指向 localhost。杀旧进程只在容器内
（共享机器红线）；等 HBM 释放的循环对全卡最大值有跨卡误报（他人占用
卡会触发假 WARN），已知无害。

---

## §10 不变式 ↔ 测试对照表

| 不变式 | 代码落点 | 测试断言 |
|---|---|---|
| 字节对齐（标记不改渲染） | materialize 归一化只加 `_mark` 属性 | 本地单测"渲染不变式" |
| 剥离==紧凑链 | strip 保壳 ↔ 手术保壳（materialize L空壳 / kv_cache_editor 壳） | 本地单测"空壳保留" + 探针 P2 命中 12288 |
| 链==物化(消息, local) | `record()` 唯一落点 + 手术失败不吸收 fresh | S3 压缩 + M1 T4 追平守卫通过 |
| 只增（账本/本地/标记） | `|=` / `∪` / 客户端纪律 | S8 幂等不复活 + M3 零复活 |
| 正确性不依赖优化 | 追平/注入/账本全可失败退全量 | M4 守卫退全量 + M5 账本停机自愈 |
| 先答后删 | fresh 保留渲染 + 手术后置 | S2 prompt 含被删内容 + TTFT 一致 |
| 回执仅计 fresh | `del_tok` 只 sum(deleted) | S3 carried 回执 0 |
| 写透（claim） | `if fresh: append` 不看手术成败 | M5c 收敛 + 单实例失败自愈路径 |
| 零读优化 | `if candidates:` 门 | （性能口径：steady-state 无账本日志） |

> 读完本文应能回答：为什么标记是裸常量、为什么账本只增、为什么追平
> 在同步前物化、为什么守卫要剥生成提示、为什么 claim 写透不看手术
> 成败、为什么空壳必须保留、为什么行拷贝按 H×dim 整行——每一条都
> 对应上文某一行的"为什么"。
