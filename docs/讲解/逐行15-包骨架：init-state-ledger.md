# 逐行 15：包骨架 —— `__init__.py` / `state.py` / `ledger.py`（逐行注释版）

> 本篇是 `vllm/entrypoints/openai/cache_edit/` 包的"状态层"：包入口与总开关、
> 实例内会话注册表、共享删除账本。三个文件都从头到尾逐行讲。
> 状态层的所有数据结构都为一个不变式服务（state.py docstring 里那句）：
>
>     chain == materialize(该轮消息, deleted) 的 token 序列
>
> 逐行 17（flow）的每一步都在维持它。

---

## §1 `__init__.py`（50 行）—— 包入口 + internal-only 总开关

```python
L1    # SPDX-License-Identifier: Apache-2.0
      # ← Apache 2.0 许可证标识——vLLM 上游每个文件的第一行惯例，新文件也遵守
 
L2    """Cache Edit —— 服务端会话状态与托管物化（vLLM 原生包）。
      # ← 模块 docstring 开始。整个 docstring 是"包的 README"：架构、开放
      #   范围、环境变量、调用拓扑——给上游维护者读的第一印象
 
L4    multi-instance-cache-edit 契约（多实例正确性零依赖路由）：
      # ← ↓ L4-17：六个成员文件的一句话职责表（谁干什么）——正文逐行对应：
L6      契约      删除指令 = 消息上的在位标记 cache_control: "delete"
L7               （裸常量，设一次、永久携带于全量重发；退役字段显式 400）
       # ← 契约本体：标记在消息上、不在顶层字段；设一次后每轮全量重发都要带
         #   （漏带 = 已删内容复活——客户端纪律）
L8      state.py  实例内注册表（纯内存）：会话链（追平原料）+ 本地记录
L9               （链反映的删除位置）——不变式 chain == materialize(msgs, deleted)
       # ← state 的两个核心概念：chain（本实例最后服务轮的 token 链）与
         #   deleted（这条链已反映的删除位置）——§2 全文都在讲它俩
L10     ledger.py 共享删除账本（跨实例真相）：每会话已删位置集合，只增日志、
L11              执行者响应前写透、TTL 滑动续期、降级阶梯（memory/http/redis）
       # ← ledger 的四个关键词：append-only / 写透 / 滑动 TTL / 后端降级
L12     materialize.py  托管物化：标记解析/剥离（保壳）+ 段定位（装配偏移 +
L13              occurrence 内部消歧）
L14     flow.py   chat 托管流程：三态分类（fresh / carried-missing / carried-local）
L15              → 追平手术（prefill 前，作用于本地旧链）→ 生成（先答后删）
L16              → fresh 手术（生成后，作用于当前请求链）→ 账本写透 → 回执
       # ← flow 的五幕剧：分类→追平→生成→手术→写透——逐行17 的目录
L17     api.py    运维/调试端点（实例局部视图 + 账本对账 + 410 桩）
 
L19    开放范围（internal-only）
L20    ------------------------
L21    本包暴露的全部接口——消息上的 cache_control 标记、请求扩展字段
L22    （cache_edit_id / session_id）与运维/调试端点（/v1/cache/*）——仅用于
L23    内部调试与通信，暂不开放给外部部署。
       # ← ↑ 部署红线声明：所有接口默认不对公网开放——这段话是给读源码
         #   的运维/维护者的"合同条款"
L24    统一由总开关 CACHE_EDIT_API 门禁（API_ENABLED，默认关闭）：
 
L26      - 未开启：携带扩展字段的请求 400 显式拒绝（不静默忽略——客户端误
L27        以为会话/删除已生效是最危险状态）；调试端点不挂载（404）；其余
L28        请求 100% 原生路径（与上游 vLLM 行为一致）。
       # ← 门禁关时的三种行为：聊天 400（显式）、端点 404（不挂载）、
         #   其余请求零扰动。"最危险状态"= 客户端以为删了实际没删
L29      - 开启（CACHE_EDIT_API=1，内部部署默认）：完整行为。
 
L31    多实例部署账本环境变量：CACHE_EDIT_LEDGER_BACKEND（memory/http/redis）、
L32    CACHE_EDIT_LEDGER_URL、CACHE_EDIT_LEDGER_REDIS_URL、CACHE_EDIT_LEDGER_TTL。
       # ← 四个账本环境变量的运维速查（语义在 ledger.py L31-35 逐个讲）
 
L34    调用拓扑（vllm serve）：
       # ← ↓ L36-43：ASCII 架构图——两进程、三条通道（UTILITY 去程、
         #   IPC 消息、Future 回程、RPC 到 worker）
L36       API server 进程                          EngineCore 子进程
L37       ┌────────────────────────────┐          ┌──────────────────────────────┐
L38       │ chat_completion/api_router │ UTILITY  │ EngineCore.cache_edit()      │
L39       │  └ cache_edit.flow         │ ───────→ │  └ v1/core/kv_cache_editor   │
L40       │ api.py（ops 端点）          │  IPC     │      └ collective_rpc        │
L41       │ state.py（链+本地记录）      │ ←─────── │        └ NPUWorker.cache_edit│
L42       │ ledger.py（共享账本客户端）   │  Future  │           _surgery（各 rank） │
L43       └────────────────────────────┘          └──────────────────────────────┘
       # ← 读法：左列 = 本包在 API 进程内的落点；右列 = 引擎进程内的调用链；
         #   三个箭头 = UTILITY 请求去程 / Future 结果回程 / collective_rpc
         #   广播到各 TP rank worker
L44    """
 
L46    import os
       # ← 标准库：唯一 import——读环境变量
 
L48    # internal-only 总开关（单一来源；flow.handle_chat 与 api_server 挂载
L49    # 均读此处）。默认关闭——见模块 docstring「开放范围」。
L50    API_ENABLED = os.environ.get("CACHE_EDIT_API", "0") == "1"
       # ← 全包唯一一行有效逻辑。os.environ.get("CACHE_EDIT_API", "0")
       #   读环境变量、缺省 "0"；== "1" → True，其余一切值（含未设）→ False。
       # ← 求值时机 = import 时刻，进程生命周期内冻结（改环境变量须重启）。
       # ← 放 __init__ 的原因：flow（聊天分流）与 api_server（端点挂载）
       #   两个消费方共享同一真值——单一来源，永不出现"聊天拒了但端点还
       #   挂着"或反之的分裂态
```

---

## §2 `state.py`（73 行）—— 实例内会话注册表

> 整个 API 进程的"每会话态"就这一个类、一个 dict。没有任何持久化：
> 链与 KV 同生命周期（重启即冷），跨重启/跨实例的删除真相在账本（§3）。

```python
L1    # SPDX-License-Identifier: Apache-2.0        # ← 许可证标识（同 §1）
L2    """实例内会话注册表（multi-instance-cache-edit）——纯内存，无持久化。
 
L4    每会话一条：
L5        {"chain": [...token ids...],   # 本实例最后服务轮的最终链（追平原料）
L6         "deleted": set(pos_key),      # 本地记录 = 链反映的删除位置集合
L7         "ts": float}                  # LRU 时间戳
       # ← 数据结构三件套的精确定义：
       #   chain   = list[int]，本实例最后服务轮的 prompt token 链（含生成
       #             提示脚手架、不含本轮生成的回复）——下轮"追平手术"
       #             的操作对象（原料）
       #   deleted = set[str]，结构坐标键集合（"3"、"4.0" 这种），指"chain
       #             里**已经**不包含的删除位置"——本地记录
       #   ts      = LRU 用，get/record 都刷新
 
L9    不变式（追平正确性的根基）：chain == materialize(该轮消息, deleted)
L10   的 token 序列——所有路径（无删除 / fresh 手术成功 / 手术失败回退 ids /
L11   追平失败退全量）都在每轮结束时以 record() 原子更新两者来维持。
       # ← 全文件最重要的一段：**不变式**。含义：把"该轮客户端消息"用
       #   "deleted 集合"做剥离物化，得到的 token 序列必须恰好等于 chain。
       #   ① 无删除轮：deleted=∅ → chain = 完整渲染 ids；
       #   ② fresh 手术成功：chain = compact（压缩链），deleted 含 fresh
       #     位置（物化剥离 fresh 后 = compact）；
       #   ③ fresh 手术失败：chain = ids（原文），deleted 不含 fresh
       #     （物化保留 fresh 渲染 = ids）——失败回退也维持不变式！
       #   ④ 追平失败退全量：chain = 新渲染 ids，deleted = carried 集
       #   ——追平/守卫/三态分类全部建立在这条不变式上，record() 是唯一
       #   写入口（"原子"的工程意义）
 
L13   相对旧版退役（职责迁移）：
L14       WAL 持久化       → 共享账本（ledger.py）接管跨重启/跨实例的删除状态；
L15                        链与 KV 同生命周期（重启即冷），无需落盘
       # ← 旧版把删除状态写盘（WAL）；新版：删除状态 = 账本（§3），
         #   chain 重启丢了就丢——账本还在，正确性无损
L16       subst 表         → 在位标记（cache_control）随请求携带
       # ← 旧版服务端存"替换表"；新版标记随客户端每轮重发，服务端零存
L17       pending 懒删除   → 多实例下语义不成立，禁用
       # ← "先记账稍后删"在多实例下会有竞态窗口（别处实例看不到），禁
L18       多链 LRU + 标签  → 仅最新链必要（追平作用于最新链；旧链无用）
       # ← 旧版存多链；新版每会话只存最新链
 
L20   线程：API 进程事件循环内单线程访问。
       # ← 并发模型声明：无锁的依据——FastAPI 事件循环内单线程顺序执行
         #   （await 点不会打断 dict 操作的原子性）
L21   """
 
L23   import os
      # ← 读 CACHE_EDIT_MAX_SESSIONS 环境变量
L24   import time
      # ← time.time() 做时间戳（LRU + 记录时刻）
 
L26   _MAX_SESSIONS = int(os.environ.get("CACHE_EDIT_MAX_SESSIONS", "64"))
      # ← 注册表容量上限，模块级常量，环境变量可调，默认 64。
      # ← 64 的量级 = "活跃调试会话数"。超限淘汰最不活跃会话（_cap）；
        #   被淘汰会话正确性无损：标记随请求重发 + 账本是真相，代价只是
        #   下次多一次全量重算（守卫自然退全量）
 
L29   class SessionRegistry:
      # ← 整个实例的会话态容器。flow.py 模块级单例 _REGISTRY 就是它的实例
        #   （逐行17 §3）；api.py 直接读 flow._REGISTRY（逐行18）
L30       def __init__(self):
L31           self._s = {}      # sid -> {"chain", "deleted", "ts"}
              # ← 内部存储：dict[str, dict]。键 = 会话 id；值 = L5-7 的三件套
                #   条目。所有方法都是对这个 dict 的一层薄封装
 
L33       def get(self, sid):
            # ← 读会话态（flow 每轮第一步）。参数 sid = 会话 id 字符串。
            #   返回 (chain 或 None, deleted 集合)——注意是**防御性拷贝**，
            #   调用方怎么改都不会污染内部态
L34           """→ (chain_ids 或 None, deleted 集合)。"""
L35           e = self._s.get(sid)
              # ← e = 该会话条目 dict；未知会话 → None
L36           if e is None:
L37               return None, set()
              # ← 未知会话：返回 (None, 空集)——**不报错**。冷启动 / 重启 /
                #   漂移到新实例 / 被淘汰，四种情况统一走同一条分类路径
                #   （flow 里 candidates 进账本查询），这是"零依赖路由"的
                #   关键设计：没有本地态不是错误，只是要多问一次账本
L38           e["ts"] = time.time()
              # ← 读即活跃：刷新 LRU 时间戳
L39           return list(e["chain"]), set(e["deleted"])
              # ← list()/set() = 浅拷贝。chain 拷成新 list、deleted 拷成新
                #   set——调用方增删元素不会绕过 record()（不变式守卫的
                #   结构性保障）
 
L41       def chain(self, sid):
            # ← 只读链（inspect 端点用，逐行18 §3）。返回 list[int] 或 None
L42           e = self._s.get(sid)
L43           return list(e["chain"]) if e else None
              # ← 同样防御性拷贝；未知会话 None（调用方按空处理）
 
L45       def deleted(self, sid):
            # ← 只读本地记录（refs 端点对账用，逐行18 §4）。返回 set[str]
            #   或空集
L46           e = self._s.get(sid)
L47           return set(e["deleted"]) if e else set()
 
L49       def record(self, sid, chain_ids, deleted):
            # ← **轮末唯一写入口**——flow 的所有路径（成功/失败/流式断连）
            #   最终都收敛到这一处。参数 chain_ids = list[int] 最终链；
            #   deleted = set[str] 链反映的删除位置
L50           """轮末原子更新（链 + 本地记录）。chain_ids 为空时不注册。"""
L51           if not chain_ids:
L52               return
              # ← 空链不注册：渲染失败/消息为空的轮。注册空链会让下轮守卫
                #   对不上（hist_len 为负等），宁可保持旧链或无链
L53           self._s[sid] = {"chain": list(chain_ids),
L54                           "deleted": set(deleted),
L55                           "ts": time.time()}
              # ← "原子"的工程实现：**一次赋值**同时更新链和记录——结构上
                #   杜绝"只改一半"（链是新的、记录是旧的）的中间态。旧条目
                #   被整个替换（只存最新链，L18 的退役决策在此兑现）
L56           self._cap()
              # ← 紧接着做容量淘汰（见下）
 
L58       def _cap(self):
            # ← 容量守卫：超上限淘汰最久未活跃会话
L59           while len(self._s) > _MAX_SESSIONS:
L60               oldest = min(self._s, key=lambda k: self._s[k]["ts"])
L61               self._s.pop(oldest, None)
              # ← min 按 ts 找最老键、pop 掉；while 循环处理一次淘汰多个
                #   的情况（容量收缩时）
 
L63       def drop(self, sid):
            # ← 删单会话（当前无调用方——保留为 API 完整性/测试钩子）
L64           self._s.pop(sid, None)
              # ← dict.pop(key, None)：不存在也安静返回
 
L66       def clear(self):
            # ← 全量清空。reset 端点（逐行18 §2）专用：清引擎 KV 时把链也
            #   丢掉——"单实例冷启动模拟"（重启语义），删除真相由账本保住
L67           """全量清空（reset 端点：单实例冷启动模拟——链丢弃，删除真相在账本）。"""
L68           self._s.clear()
 
L70       def all_sessions(self):
            # ← 全量快照（inspect/health 端点展示用）。返回
            #   dict[sid, {"chain_tokens": int, "deleted": sorted list}]
L71           return {k: {"chain_tokens": len(v["chain"]),
L72                       "deleted": sorted(v["deleted"])}
L73                   for k, v in self._s.items()}
              # ← 展示口径：链只报长度（省流量），记录排序（确定性输出）
```

---

## §3 `ledger.py`（211 行）—— 共享删除账本

> 跨实例删除状态的**唯一真相**。三个后端类 + 一个降级壳 + 一个工厂，
> 全部实现同一隐式接口：`await append(sid, positions)` /
> `await read(sid)` / `describe()`。

```python
L1    # SPDX-License-Identifier: Apache-2.0
L2    """共享删除账本（multi-instance-cache-edit）——跨实例会话删除状态的唯一真相。
 
L4    数据模型（只增日志，永不覆写）：
L5        key:   cache_edit:<session_id>
L6        value: executed 位置键集合（结构坐标 "<msg_idx>"[."<part_idx>"]）
L7        TTL:   滑动续期（每次读写刷新；活跃会话不得中途过期——过期会使全部
L8               标记被判 fresh、已删内容同轮复活并可能撞 max_model_len）
       # ← 数据模型三要素：键（sid 前缀命名空间）/ 值（位置键集合）/
       #   过期策略。L7-8 讲清 TTL 为什么必须**滑动**：会话活跃中一旦过期，
       #   账本瞬间"失忆"→ 客户端标记全部被分类成 fresh → 已删内容重新
       #   渲染进 prompt（复活）且链变长（可能撞 max_model_len）——
       #   这是正确性事故，不是性能问题
 
L10   写权限跟"执行"走：仅 fresh 删除的请求在生成完成后（响应前）追加自己
L11   执行的位置；普通轮与追平轮零写（追平执行的是旧删除，账本已有）。
       # ← 写权限规则 = 幂等性的根基：谁执行谁记账。追平轮写会重复记账
         #   （无害但膨胀）；普通轮写会"抢注"未执行的操作
 
L13   读模式：仅"本地记录中没有的候选标记"读一次分类；carried-local 判定
L14   本地自证零读（集合只增，本地条目必为全局真）。
       # ← 读优化：本地有的不查账本（本地集合只增 + 谁执行谁记账 ⇒ 本地
         #   ⊆ 账本，必然成立）；只有 candidates（本地没有的）查一次
 
L16   后端（CACHE_EDIT_LEDGER_BACKEND）：
L17       memory  进程内字典（默认；单实例部署 / 测试 / 降级兜底）
L18       http    指向 mini 账本服务 CACHE_EDIT_LEDGER_URL（多实例测试；
L19               aiohttp 客户端，vLLM 自带依赖）
L20       redis   redis-py 异步客户端 CACHE_EDIT_LEDGER_REDIS_URL（生产）；
L21               导入失败降级 memory + 告警
 
L23   降级契约：read 返回 None = 不可达（调用方按决策 2.5 把候选当 fresh：
L24   渲染一轮 + 幂等重删，账本恢复后自愈）；append 失败仅告警不阻断响应。
       # ← **降级契约**——本模块最重要的三行：read 的 None 是特殊信号
         #   （区别于空集"账本说没删过"！），调用方（flow）据此把候选
         #   全部当 fresh 处理：删过的内容重新渲染一轮 + 重删一遍
         #   （幂等），账本恢复后自愈。append 失败不抛错——响应不因
         #   账本故障而失败
L25   """
 
L27   import asyncio
      # ← asyncio.Lock（memory 后端的并发防护）
L28   import os
      # ← 读 4 个环境变量
L29   import time
      # ← 时间戳（TTL 刷新/清理）
 
L31   _LEDGER_BACKEND = os.environ.get("CACHE_EDIT_LEDGER_BACKEND", "memory")
      # ← 后端选择，模块级常量，默认 memory（单实例最优：零网络零依赖）
L32   _LEDGER_URL = os.environ.get("CACHE_EDIT_LEDGER_URL", "")
      # ← http 后端的服务地址（如 http://localhost:8930），仅 backend=http 用
L33   _LEDGER_REDIS_URL = os.environ.get("CACHE_EDIT_LEDGER_REDIS_URL", "")
      # ← redis 连接串（redis://...），仅 backend=redis 用
L35   _LEDGER_TTL = float(os.environ.get("CACHE_EDIT_LEDGER_TTL", "604800"))
      # ← 会话 TTL 秒数，默认 604800 = 7 天。滑动续期 = 每次读写都刷新
        #   （活跃会话永不过期；7 天粒度对齐"会话级"而非"请求级"）
 
L38   def _warn(msg):
      # ← 统一告警出口：前缀区分日志来源（grep 友好）
L39       print(f"[cache-edit-ledger] {msg}", flush=True)
      # ← print 而非 logging：与 flow._log 同口径——API 进程日志直出
        #   stdout，flush=True 保证容器日志即时可见
 
L42   class _MemoryLedger:
      # ← 后端一：进程内字典。单实例部署的默认后端 + 所有降级的兜底
L43       """进程内字典后端（单实例部署 / 测试 / 降级兜底）。
 
L45       永远可达（read 不返回 None）。TTL：滑动续期 + 惰性清理。
L46       线程/并发：API 进程事件循环内调用（async 接口，无真 IO）。
         # ← 关键差异：memory 后端 **read 永不返回 None**（永远可达）——
           #   降级路径（候选当 fresh）在单实例下永远不会触发
L47       """
 
L49       def __init__(self):
L50           self._s = {}          # sid -> {"pos": set, "ts": float}
              # ← 与 SessionRegistry 同构的存储：sid → {位置集合, 时间戳}
L51           self._lock = asyncio.Lock()
              # ← asyncio.Lock：虽然单事件循环内无真竞态，但 await 点之间
                #   的读-改-写序列仍需防重入（严谨性 + 接口对齐多线程后端）
 
L53       async def append(self, sid, positions):
            # ← 追加删除位置。参数 positions = Iterable[str]；返回 None
L54           if not positions:
L55               return
              # ← 空集合直接跳过（零开销；也避免为空集创建条目）
L56           async with self._lock:
              # ← 锁内做读-改-写三步（见下三行），保证 append 的原子性
L57               e = self._s.setdefault(sid, {"pos": set(), "ts": time.time()})
              # ← 条目不存在则创建——setdefault 一步完成"取或建"
L58               e["pos"] |= set(positions)
              # ← 集合并入（|= 就地并）：只增不覆写——同一位置重复 append
                #   是幂等 no-op
L59               e["ts"] = time.time()
              # ← 写即活跃：TTL 滑动续期
 
L61       async def read(self, sid):
            # ← 读会话的已删位置。返回 set[str]（**永不返回 None**——
            #   不可达语义只属于网络后端；空集 = "真没删过"）
L62           async with self._lock:
L63               e = self._s.get(sid)
L64               if e is None:
L65                   return set()
              # ← 未知会话 = 空集（账本语义：没删过）
L66               e["ts"] = time.time()
              # ← 读也续期（活跃会话的定义 = 有读或有写）
L67               return set(e["pos"])
              # ← 防御性拷贝（同 state.py 的纪律）
 
L69       def describe(self):
            # ← 后端自述（health/inspect 端点展示）。返回 str
L70           return f"memory(sessions={len(self._s)})"
 
L72       def sweep(self):
            # ← 死会话清理（TTL 内无任何读写的会话）。当前无内部调用方——
            #   部署脚本/测试可手动触发；进程内字典的会话量级小，惰性即可
L73           """死会话清理（TTL 内无任何读写的会话）。"""
L74           now = time.time()
L75           for sid in list(self._s):
              # ← list() 先快照键集：迭代中 pop 不炸（dict 迭代中不可改）
L76               if now - self._s[sid]["ts"] > _LEDGER_TTL:
L77                   self._s.pop(sid, None)
              # ← 超过 TTL 未活跃 → 整条目删除（只删"账本失忆也不伤人"
                #   的死会话：活跃会话因滑动续期永不满足此条件）
 
L80   class _HttpLedger:
      # ← 后端二：独立 mini 账本服务（deploy/ledger_server.py）的 HTTP 客户端。
      #   多实例测试的主力（双实例 + 一个共享 HTTP 服务）
L81       """mini 账本服务后端（多实例测试：双进程 + 共享 HTTP 服务）。
 
L83       协议：POST {url}/ledger/<sid>/append  {"positions": [...]}
L84             GET  {url}/ledger/<sid>         → {"positions": [...]}
L85       TTL 由服务端滑动管理。不可达 → read 返回 None（调用方降级）。
         # ← 协议极简：两个端点、JSON 体。TTL 逻辑全在服务端——客户端
           #   只管发请求（瘦客户端）
L86       """
 
L88       def __init__(self, url):
L89           self._url = url.rstrip("/")
              # ← 去尾部斜杠：拼接路径时不用再操心双斜杠
L90           self._sess = None
              # ← aiohttp.ClientSession 惰性创建（None = 未创建）
 
L92       async def _session(self):
            # ← 会话惰性创建器：首次调用时 import aiohttp 并建 ClientSession。
            #   返回 ClientSession
L93           if self._sess is None:
L94               import aiohttp
              # ← 函数内 import：aiohttp 是 vLLM 自带依赖，但仍推迟到
                #   首次真正用 HTTP 后端时——memory 后端的部署零开销
L95               self._sess = aiohttp.ClientSession(
L96                   timeout=aiohttp.ClientTimeout(total=2.0))
              # ← 总超时 2 秒：账本查询在请求关键路径上（三态分类），
                #   宁可快速失败走降级（fresh 重删，自愈），也不让用户
                #   请求挂死在账本上
 
L99       async def append(self, sid, positions):
            # ← 追加（协议 L83）。失败只告警不抛（L23 降级契约）
L100          if not positions:
L101              return
              # ← 空集合跳过（同 memory）
L102          try:
L103              sess = await self._session()
              # ← 确保会话存在（可能首次创建）
L104              async with sess.post(
L105                      f"{self._url}/ledger/{sid}/append",
L106                      json={"positions": sorted(positions)}) as r:
                  # ← POST 位置列表；sorted = 确定性请求体（日志/测试可重现）。
                  #   async with = 请求结束自动释放连接
L107                  if r.status != 200:
L108                      _warn(f"append HTTP {r.status} (sid={sid})")
              # ← 非 200 只告警——"positions not recorded" 的后果由
                #   自愈机制兜底（别的实例下次会把它当 fresh 重删）
L109          except Exception as e:
L110              _warn(f"append unreachable ({e!r}); positions not recorded "
L111                    f"(self-heals via fresh re-execute on other instances)")
              # ← 网络异常同上：告警里直接写出自愈路径，运维日志可读
 
L113      async def read(self, sid):
            # ← 读（协议 L84）。**不可达返回 None**（区别于空集！）
L114          try:
L115              sess = await self._session()
L116              async with sess.get(f"{self._url}/ledger/{sid}") as r:
L117                  if r.status != 200:
L118                      _warn(f"read HTTP {r.status} (sid={sid}) -> degrade")
L119                      return None
              # ← 非 200 = 服务活着但会话出错 → 按不可达降级（保守：
                #   宁可多删一轮，不可复活）
L120              body = await r.json()
L121              return set(body.get("positions") or [])
              # ← 200：解析 positions 列表 → set。`or []` 容忍 null/缺失
L122          except Exception as e:
L123              _warn(f"read unreachable ({e!r}) -> degrade to fresh")
L124              return None
              # ← 超时/连接失败 → None：调用方把候选当 fresh（L23 契约）
 
L126      def describe(self):
L127          return f"http({self._url})"
 
L130  class _RedisLedger:
      # ← 后端三：redis 异步客户端。生产多实例的形态——redis 单点天然
      #   跨实例、跨进程、跨容器，且 TTL/集合运算原生支持
L131      """redis-py 异步后端（生产多实例）。导入失败 → 降级 memory。"""
 
L133      def __init__(self, url):
L134          self._url = url
L135          self._r = None
              # ← redis 客户端实例；None = 不可用（构造失败或未配置）
L136          try:
L137              import redis.asyncio as aioredis     # 延迟导入
              # ← redis-py 不是 vLLM 必备依赖 → 函数内 import，ImportError
                #   走 except 分支降级
L138              self._r = aioredis.from_url(
L139                  url, socket_timeout=2.0, socket_connect_timeout=2.0)
              # ← from_url 不真连（惰性），但预置 2 秒读写/连接超时——
                #   与 http 后端同参数（账本查询在关键路径上）
L140          except Exception as e:
L141              _warn(f"redis backend unavailable ({e!r}) -> memory fallback")
L142              self._r = None
              # ← 构造失败（缺依赖/坏 URL）→ None；工厂函数（L196）会据此
                #   降级到 memory
 
L144      @staticmethod
L145      def _k(sid):
L146          return f"cache_edit:{sid}"
              # ← redis 键名构造：cache_edit: 前缀做命名空间（同库多业务隔离）
 
L148      async def append(self, sid, positions):
            # ← 追加。失败告警不抛（降级契约）
L149          if not positions or self._r is None:
L150              return
              # ← 空集 / 后端不可用 → 跳过
L151          try:
L152              k = self._k(sid)
L153              async with self._r.pipeline(transaction=False) as p:
              # ← pipeline：两条命令一次往返（省 RTT）；transaction=False =
                #   不需要 MULTI/EXEC 原子性（sadd 和 expire 谁先谁后无害）
L154                  p.sadd(k, *sorted(positions))
              # ← 集合添加（sorted 同样只为确定性）：redis SADD 天然幂等
L155                  p.expire(k, int(_LEDGER_TTL))
              # ← **TTL 续期在写侧**：每次 append 重置过期时钟（滑动）
L156                  await p.execute()
              # ← 发出 pipeline
L157          except Exception as e:
L158              _warn(f"append failed ({e!r}); positions not recorded")
 
L160      async def read(self, sid):
            # ← 读。不可达/失败 → None（降级信号）
L161          if self._r is None:
L162              return None
              # ← 构造期就不可用 → 恒 None（调用方每轮降级）
L163          try:
L164              k = self._k(sid)
L165              async with self._r.pipeline(transaction=False) as p:
L166                  p.smembers(k)
              # ← 读全集合成员
L167                  p.expire(k, int(_LEDGER_TTL))   # 滑动续期
              # ← **读也续期**：与 memory 后端的 e["ts"]=time.time() 对齐
                #   ——活跃会话（还在被读）永不过期
L168                  rs = await p.execute()
              # ← rs = [smembers 结果, expire 结果]，按入队序返回
L169              return set(x.decode() if isinstance(x, bytes) else x
L170                         for x in (rs[0] or set()))
              # ← redis 返回 bytes 成员 → 逐个 decode 成 str；`or set()`
                #   容忍键不存在（redis 对缺失键的 smembers 返回空集，
                #   这里是双保险）
L171          except Exception as e:
L172              _warn(f"read failed ({e!r}) -> degrade to fresh")
L173              return None
 
L175      def describe(self):
L176          return f"redis({self._url})" if self._r else "redis->memory"
              # ← 不可用时自述为 redis->memory：描述的是"被工厂降级前的状态"
 
L179  class _FallbackLedger:
      # ← 降级壳：把任何后端包一层，构造时的告警只发一次（后续调用静默转发）。
      #   当前工厂直接换 memory 实例，这个类保留给"构造成功后运行期退化"
      #   的形态扩展
L181      """redis/http 构造失败时的降级壳（memory + 告警）。"""
 
L183      def __init__(self, inner, why):
            # ← inner = 被包裹的真实后端；why = 降级原因（启动时告警一次）
L184          self._inner = inner
L185          _warn(why)
 
L186      async def append(self, sid, positions):
L187          await self._inner.append(sid, positions)
              # ← 纯转发——壳不改变语义，只收拢告警时机
 
L189      async def read(self, sid):
L190          return await self._inner.read(sid)
 
L192      def describe(self):
L193          return self._inner.describe()
 
L196  def get_ledger():
      # ← 工厂函数：按环境变量三选一并处理配置错误。flow.py import 时调用
        # 一次（_LEDGER = get_ledger()），进程内单例
L197      """按环境变量构造账本单例（API 进程启动时调用一次）。"""
L198      if _LEDGER_BACKEND == "http":
L199          if not _LEDGER_URL:
L200              _warn("CACHE_EDIT_LEDGER_URL not set -> memory fallback")
L201              return _MemoryLedger()
              # ← 选了 http 却没给地址 = 配置错误 → memory + 告警
                #   （可用性优先：宁可单实例账本，也不拒绝启动）
L202          return _HttpLedger(_LEDGER_URL)
L203      if _LEDGER_BACKEND == "redis":
L204          if not _LEDGER_REDIS_URL:
L205              _warn("CACHE_EDIT_LEDGER_REDIS_URL not set -> memory fallback")
L206              return _MemoryLedger()
L207          rl = _RedisLedger(_LEDGER_REDIS_URL)
L208          if rl._r is None:
L209              return _MemoryLedger()
              # ← redis 客户端构造失败（缺依赖/坏 URL）→ memory；
                #   注意这里直接换实例而非包 _FallbackLedger——构造期
                #   就知道不可用，换壳更干净
L210          return rl
L211      return _MemoryLedger()
      # ← backend=memory 或任何未知值：兜底 memory——**后端配置永远
        #   不会让进程起不来**
```

**§3 贯穿全文的三个契约**（调用方 flow 依赖的接口语义）：
1. `read` 返回 `set` = 账本可达且内容真实（空集 = 真没删过）；
2. `read` 返回 `None` = 不可达 → 调用方把候选标记全部当 fresh（多删一轮，
   幂等无害；**绝不**把 None 当空集处理——那会复活已删内容）；
3. `append` 永不抛异常 → 响应不因账本故障而失败。
