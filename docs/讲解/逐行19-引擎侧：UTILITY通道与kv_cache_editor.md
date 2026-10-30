# 逐行 19：引擎侧 —— UTILITY 通道 hunks + `kv_cache_editor.py`（逐行注释版）

> **⚠️ 契约 v2 注记（purge-legacy-contract，2026-10-30）**：手术
> 收敛为**纯删除**：`delete_span` 单段 op、`_compact_map/
> _build_compact` 的 marker 插入维度、洞块（hole_blocks）判定
> 与 mini-prefill 补洞、`skip_blocks` W 窗口全部移除；
> `delete_spans` 只吃 [(A,B)]，`_do_surgery` 按每行净平移
> R(−Δ) 分解（数学不变——2000 组随机 spans 与旧实现 marker
> 为空路径对拍逐位等价）。回执字段删除 blocks_skipped/
> hole_blocks/marker_tokens。op 分发：probe/delete_spans/
> inspect/uncache/reset_cache。


> 本篇覆盖引擎进程侧的全部改动：三个改文件的接线 hunks（+64 行）+
> 核心新文件 `vllm/v1/core/kv_cache_editor.py`（425 行，**整个项目的心脏**）。
>
> 先讲通道（§0-§3：一个 dict 怎么从 API 进程到达手术规划器），再讲
> 手术本身（§4：压缩链怎么算、块怎么拷、哈希怎么注册）。

---

## §0 通道总览：`cache_edit(payload)` 的四跳

```
flow._rpc_async(eng, cmd)                     API 进程（逐行17 §3）
  └ AsyncLLM.cache_edit_async(payload)          ← async_llm.py hunk（§1）
     └ AsyncMPClient.cache_edit_async(payload)  ← core_client.py hunk（§2）
        └ [ZMQ IPC] EngineCoreRequestType.UTILITY 消息 (0, call_id, "cache_edit", (payload,))
          └ EngineCore 主循环处理消息            ← 上游机制（不在改动里）
             └ getattr(self, "cache_edit")(*args)  ← 同步执行，主循环线程
                └ EngineCore.cache_edit(payload)   ← core.py hunk（§3）
                   └ KVCacheEditor.handle(payload) ← 本文件（§4）
                      └ _do_surgery → collective_rpc → 各 TP rank（逐行20）
```

**为什么这条通道是"天然的"**：UTILITY 消息由引擎主循环在调度步之间
处理——手术运行时调度器不会同时碰 KV 管理器（**天然互斥**），且手术
不需要引擎空闲（步间就能插入，**天然免空闲**）。插件时代要自建
ZMQ 侧信道 + post_step drain + idle 回调来模拟这两点，侵入式后一行
都不需要。

## §1 `v1/engine/async_llm.py`（+8 行）—— AsyncLLM 门面

**位置**：`AsyncLLM`（API 进程持有的引擎客户端门面类）里，
`collective_rpc_async` 之后。`vllm serve` 的 app.state.engine_client
就是 AsyncLLM 实例。

```python
L974          return await self.engine_core.collective_rpc_async(
L975              method, timeout, args, kwargs
L976          )
             # ← 上游原行：collective_rpc 的异步门面（self.engine_core =
             #   EngineCoreClient 的某个实现——serve 场景是 AsyncMPClient）
 
L978      async def cache_edit_async(self, payload: dict) -> dict:
             # ← **本 hunk 主体**：cache-edit 的 AsyncLLM 门面方法。
             #   payload = 命令 dict（{"op": ...}）；返回引擎侧 handle()
             #   的回执 dict。flow._rpc_async 的 eng.cache_edit_async
             #   最终调到的就是它（AsyncLLM 是 flow 眼中的 eng）
L979          """Cache-edit surgery op（cache-edit-invasive；UTILITY 通道）。
 
L981          委托 EngineCoreClient.cache_edit_async → EngineCore.cache_edit →
L982          vllm/v1/core/kv_cache_editor.py。payload 协议见该模块。
             # ← docstring 就是调用链（§0 图的后三跳）——门面方法的
             #   全部职责：转发 + 指路
L983          """
L984          return await self.engine_core.cache_edit_async(payload)
             # ← 纯转发到 EngineCoreClient 实例。无超时/无重试/无包装——
             #   保持 UTILITY 的直通语义（超时由 flow 的 asyncio.wait_for
             #   按需加，见逐行17 §3）
```

## §2 `v1/engine/core_client.py`（+24 行，4 处）—— 四个实现类各就各位

`EngineCoreClient` 是抽象基类，四个子类覆盖不同部署形态；
`cache_edit(_async)` 按"ABC 声明 → 各实现"的上游惯例接线。

### §2.1 ABC 抽象声明（L204-215）

```python
L195      def collective_rpc(            # ← 上游原行：抽象方法示例（签名风格
L196          self,                     #   参照物——我们的方法保持同款）
L197          method: str | Callable[..., _R],
L198          timeout: float | None = None,
L199          args: tuple = (),
L200          kwargs: dict[str, Any] | None = None,
L201      ) -> list[_R]:
L202          raise NotImplementedError
           # ← 上游惯例：ABC 用 raise NotImplementedError 表达抽象
 
L204      def cache_edit(self, payload: dict) -> dict:
             # ← 同步版抽象声明。payload = 命令 dict；返回回执 dict
L205          """Cache-edit surgery op（UTILITY 通道；见 EngineCore.cache_edit）。
 
L207          payload: {"op": "probe"|"delete_span"|"delete_spans"|"inspect"|
L208                         "uncache"|"reset_cache", ...}——协议见
L209          vllm/v1/core/kv_cache_editor.py。
             # ← docstring 即协议摘要（六个 op 名）——实现者看 ABC 就
             #   知道契约，不用跳转
L210          """
L211          raise NotImplementedError
             # ← 不实现 = 子类必须各自落实（防"忘了实现还静默跑"）
L213      async def cache_edit_async(self, payload: dict) -> dict:
             # ← 异步版抽象声明（API 进程实际用的是这个）
L214          """Async 版 cache_edit。"""
L215          raise NotImplementedError
```

### §2.2 InprocClient（L378-379）—— 同进程直调

```python
L369      def collective_rpc(                      # ← 上游原行（签名略）
L376          return self.engine_core.collective_rpc(method, timeout, args, kwargs)
           # ← 上游原行：同款直调模式——InprocClient 的一切方法都是
           #   "拿到 EngineCore 对象直接调"
 
L378      def cache_edit(self, payload: dict) -> dict:
L379          return self.engine_core.cache_edit(payload)
           # ← **直调**：InprocClient 场景 EngineCore 就在同一个进程里
           #   （self.engine_core 是真对象不是代理）——调用即执行，
           #   没有序列化。用于 V1 Engine 本地模式 / 测试
           # ← 注意：InprocClient 没实现 async 版——上游约定 async 版
           #   默认走 run方法 包装（同进程下 sync/async 无通道差异）
```

### §2.3 SyncMPClient（L960-961）—— 跨进程同步 RPC

```python
L951      def collective_rpc(                      # ← 上游原行（签名略）
L958          return self.call_utility("collective_rpc", method, timeout, args, kwargs)
           # ← 上游原行：collective_rpc 本身就走 call_utility——
           #   我们的方法是**完全同款**的第五个 UTILITY 方法
 
L960      def cache_edit(self, payload: dict) -> dict:
L961          return self.call_utility("cache_edit", payload)
           # ← 走上游 **call_utility**（L891-897，上游机制）：
           #   ① uuid 生成 call_id；② 建 Future 存入 utility_results；
           #   ③ 发送 EngineCoreRequestType.UTILITY 消息
           #      (client_idx=0, call_id, 方法名"cache_edit", (payload,))；
           #   ④ future.result() **阻塞**等引擎回填。
           # ← payload 是纯 dict（msgspec 可无损序列化）——这是
           #   core.py 里"payload 为纯 dict（msgspec 直传）"的含义
```

### §2.4 AsyncMPClient（L1218-1221）—— 跨进程异步 RPC（serve 的主路径）

```python
L1208          method: str | Callable[..., _R],    # ← 上游原行：collective_rpc_async
L1214          return await self.call_utility_async( #   的签名尾部（参照物）
L1215              "collective_rpc", method, timeout, args, kwargs
L1216          )
 
L1218      async def cache_edit_async(self, payload: dict) -> dict:
             # ← 异步版：**vllm serve 的实际通道**（AsyncLLM.engine_core
             #   在 serve 场景就是 AsyncMPClient）
L1219          # DP（多引擎）下按 session 路由到持有该会话链的引擎是后续工作
L1220          # （单引擎部署已可用）；当前走默认引擎。
             # ← **已知边界**：DP（数据并行多引擎）部署时 sid 路由未做
             #   ——README 的 TODO 清单对应项。单引擎（含 TP）完全可用
L1221          return await self.call_utility_async("cache_edit", payload)
             # ← call_utility_async（L1120+，上游机制）：同 call_utility
             #   但 Future 用异步等待（事件循环不阻塞）——API 进程
             #   在等手术结果时还能服务其他请求
```

## §3 `v1/engine/core.py`（+32 行，2 处）—— EngineCore 目标方法

### §3.1 `__init__` 内的槽位（L226-228）

```python
L221      self.step_fn = (                    # ← 上游原行：步函数选择
L222          self.step if self.batch_queue is None else self.step_with_batch_queue
L223      )
L224      self.async_scheduling = vllm_config.scheduler_config.async_scheduling
           # ← 上游原行：异步调度开关（我们的 hunk 紧随其后）
 
L226      # Cache edit surgery（cache-edit-invasive）：惰性构造，见
L227      # _get_cache_editor / cache_edit（UTILITY 通道目标方法）。
L228      self._cache_editor = None
           # ← 编辑器槽位：None = 未构造。**构造是惰性的**（§3.2）——
           #   不启用 cache-edit 的部署永远停在 None，零开销
           # ← 放 __init__ 的意义：属性从对象诞生就存在（getattr 不会
           #   AttributeError）——_get_cache_editor 的 getattr 判空
           #   才有确定语义
 
L230      self.aborts_queue = queue.Queue[list[str]]()   # ← 上游原行
```

### §3.2 目标方法 + 惰性构造器（L859-883）

```python
L850      def collective_rpc(                 # ← 上游原行：EngineCore 的
L851          self,                          #   collective_rpc（对比物）
L852          method: str | Callable[..., _R],
L853          timeout: float | None = None,
L854          args: tuple = (),
L855          kwargs: dict[str, Any] | None = None,
L856      ) -> list[_R]:
L857          return self.model_executor.collective_rpc(method, timeout, args, kwargs)
 
L859      # ------------------------------------------------------------------
L860      # Cache edit surgery（cache-edit-invasive）。
L861      # 调用通道：EngineCoreRequestType.UTILITY → getattr(self, "cache_edit")
L862      # ——UTILITY 在引擎主循环线程同步执行（_invoke_utility_method），
L863      # 手术与调度器天然互斥、天然免空闲。协议/语义见
L864      # vllm/v1/core/kv_cache_editor.py（api-optimize 插件移植）。
           # ← 块注释讲清"这个方法为什么长这样"：它是 UTILITY 消息的
           #   getattr 目标（上游主循环 L1416-1429 解包消息后
           #   getattr(self, "cache_edit")(*args) 调到这——见 §0 图）
L865      # ------------------------------------------------------------------
L866      def cache_edit(self, payload: dict) -> dict:
             # ← **UTILITY 目标方法**：签名 (dict) -> dict——纯 dict 进出
             #   （msgspec 序列化友好；§2.3 的注释在这里兑现）
L867          """Cache-edit op dispatch（probe/delete_span/delete_spans/
L868          inspect/uncache/reset_cache）。payload 为纯 dict（msgspec 直传）。"""
L869          editor = self._get_cache_editor()
             # ← 拿（或首次构造）编辑器单例
L870          return editor.handle(payload)
             # ← 全部逻辑在编辑器里——本方法只是"UTILITY → 编辑器"的
             #   跳板（op 分发见 §4.9）
 
L872      def _get_cache_editor(self):
             # ← 惰性构造器。返回 KVCacheEditor 单例
L873          # 惰性构造：未启用 cache-edit 的部署零开销（方法从不被调用）。
L874          # request_block_hasher 仅在 prefix caching/connector 开启时存在，
L875          # 构造时缺失即为配置错误，明确报错。
             # ← 两个前置说明：① 惰性 = 不用不花钱；② hasher 依赖 =
             #    prefix caching 必须开（否则引擎没有块哈希机器，手术
             #    无从注册——明确报错优于深处崩溃）
L876          if getattr(self, "_cache_editor", None) is None:
             # ← getattr 判空（而非 self._cache_editor 直接访问）：
             #   防御 __init__ 异常路径下属性缺失的情况
L877              from vllm.v1.core.kv_cache_editor import KVCacheEditor
             # ← 函数内 import：KVCacheEditor 及其依赖（v1.kv_cache_interface
             #   等）只在首次手术时加载——启动路径零增重
L878              if self.request_block_hasher is None:
L879                  raise RuntimeError(
L880                      "cache_edit requires prefix caching to be enabled "
L881                      "(request_block_hasher unavailable)")
             # ← 配置错误显式报错（run_vllm_serve.sh 恒开 prefix caching，
             #   所以正常部署见不到这条——手工起服务漏了 --enable-prefix-caching
             #   时它就是唯一的救命提示）
L882              self._cache_editor = KVCacheEditor(self)
             # ← 构造并缓存：编辑器持有 core 的全部引用（调度器/块池/
             #   哈希器/执行器——见 §4.3），构造即"接管"这些句柄
L883          return self._cache_editor
```

---

## §4 `v1/core/kv_cache_editor.py`（425 行全）—— 手术规划器

### §4.1 模块 docstring（L1-27）

```python
L1    # SPDX-License-Identifier: Apache-2.0
L2    """In-place prefix-cache surgery for hybrid models (cache edit).
 
L4    对一个已完成（KV 已入前缀缓存）的会话执行 AMORTIZE 删除：
L5      1. 复算原链 / 压缩链的块哈希（复用引擎的 request_block_hasher 闭包）
L6      2. full-attn 组：为压缩链的每个"可整块溯源"的块分配新物理块，
L7         构造行级拷贝计划（接缝块拆 前缀行/后缀行，后缀行 R(-Δ) 旋转）
L8      3. mamba 组 ×N：分配新槽，整槽拷贝最深状态快照（残影语义）
L9      4. worker 侧经 collective_rpc 执行张量手术
L10        （Ascend: vllm_ascend/worker/cache_edit_ops.py）
L11      5. 哈希注册（set_block_hash + map.insert），free 成"已缓存可逐出"态
      # ← 手术五步总纲（§4.6 的 _do_surgery 逐步对应）。几个关键词：
      #   · AMORTIZE：能拷的拷（接缝块拆行处理），不能拷的（洞块/W 窗口）
      #     留给后续请求重算——把"删除后全量重算"摊销掉
      #   · R(-Δ)：RoPE 旋转修正——后缀行原始位置偏了 Δ，转回去
      #   · 残影：mamba 状态从"看过全文"的快照拷贝（含被删内容的记忆）
      #   · free 成"已缓存可逐出"：块注册哈希后 free——此后可被命中、
      #     也可被 LRU 逐出（与真实请求写入的缓存块同态）
 
L13   之后客户端重发压缩后的 token 流即按普通 prefix-cache 路径命中。
      # ← 手术的最终目的：**下一轮请求走 100% 原生前缀命中路径**——
      #   手术不是新缓存机制，是把缓存内容"改"成客户端想要的形态
 
L15   调用通道：EngineCoreRequestType.UTILITY → EngineCore.cache_edit(payload)
L16   → 本模块 handle()。UTILITY 在引擎主循环线程同步执行（见
L17   core.py::_invoke_utility_method），与调度器天然互斥、天然免空闲——
L18   替代插件时代的 ZMQ 侧信道 + post_step drain + idle 回调机制。
      # ← §0 的通道叙述（源码视角再说一遍——给单独读本文件的人）
 
L20   功能与语义基准：cache-edit 插件（api-optimize，vLLM 0.23 端到端验证）
L21   的 surgery_planner.py 移植；块哈希写入用 0.25 的 set_block_hash
L22   （含累计 num_tokens，对齐 BlockPool.cache_full_blocks 语义）。
      # ← 移植声明：数学与插件版同源（0.23 验证过端到端精度）；
      #   0.25 的 API 差异（block_hash 变只读 property，写入须走
      #   set_block_hash(key, num_tokens)）——Phase 0.5 抓到的唯一
      #   功能漂移，在此适配
L23 
L24   上游化备注（PR-1 候选）：request_block_hasher 的 SimpleNamespace 垫片
L25   未来应升级为 RequestBlockHasher 的公有 hash_chain(token_ids) 方法——
L26   当前垫片复用引擎自带的闭包（与真实请求哈希路径恒一致，零漂移风险）。
      # ← 上游化路线：垫片（§4.2 _make_hasher_shim）是过渡形态，
      #   正名后是 RequestBlockHasher.hash_chain 公有方法
L27   """
 
L29   import json
      # ← spec 的序列化（collective_rpc 传 JSON 字符串给 worker）
L30   import time
      # ← handle() 里 delete_* 的 surgery_ms 计时
L31   from types import SimpleNamespace
      # ← 哈希器垫片的构造材料（属性袋对象）
 
L33   from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec
      # ← KV 组类型：混合模型（qwen3_5）的调度器把层分成若干组——
      #   full attention 组（块=1536 token 的标准 KV）和 mamba 组
      #   （GDN 线性注意力，状态槽）。手术对两类组分别处理
L34   from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
      # ← 哈希→缓存键的构造函数：块哈希 + 组 id → 唯一键（同一链在
      #   FA 组和 mamba 组的键不同——各组的缓存独立索引）
```

### §4.2 模块级三函数（L37-84）—— 压缩数学

```python
L37   def _compact_map(orig_len, edits):
      # ← **压缩映射计算器**。orig_len = 原流长度；edits = [(A, B,
      #   marker_ids)] 升序非重叠编辑列表（删除 [A,B) 并原地插入
      #   marker）。返回 (src_of, delta_of) 两个与压缩流 C' 等长的列表
L38       """非重叠 edits [(A, B, marker_ids)] → (src_of[p], delta_of[p])，p ∈ 替换流 C'。
 
L40       marker_ids 为空/None 即纯删除（与旧实现逐位一致）。src_of[p] = C'
L41       第 p 个 token 在原流的位置（marker 位置 = None）；delta_of[p] = 该行
L42       需旋转的净平移量 = 源位置前的累计删除 − 累计插入（前缀行 0，marker
L43       行 0 且永不注入）。旋转闭包 R(−(Δ−L)) 与多 span 复合同理（数学
L44       文档 §1 推论：群元素乘法可交换，插入只改变每行的净平移量）。
      # ← 两个输出列的语义：
      #   src_of[p]  = C' 第 p 个 token 从原流哪里来（None = 新内容）
      #   delta_of[p]= 该行的**净左移量** = 源位置 − 新位置 = 它前面的
      #               (累计删除 − 累计插入)。K 的 RoPE 是按原位置算的，
      #               行左移了 Δ → 需要旋转 R(−Δ) 把位置编码修到新位置
      #   旋转可交换：2D 旋转群是交换群——多段删除的复合旋转 =
      #   各段旋转之和 → 每行只存一个净 Δ 就够（这是 delete_spans
      #   一次手术数学等价于逐段手术的根基）
L45       """
L46       edits = sorted((a, b, tuple(m or ())) for a, b, m in edits)
          # ← 归一 + 排序：marker 转 tuple（可比较）、None → ()；
          #   按 (A, B) 升序（游走要求）
L47       src_of, delta_of = [], []
          # ← 两个输出列
L48       i, cumdel, cumins = 0, 0, 0
          # ← i = 原流游标；cumdel/cumins = 累计删除/插入计数
L49       for A, B, marker in edits:
          # ← 逐编辑游走（升序保证区间不回退）
L50           while i < A:                      # 保留区 [i, A)：源行 + 净平移
L51               src_of.append(i)
              # ← 保留区每个 token：源 = 自己
L52               delta_of.append(cumdel - cumins)
              # ← 平移 = 此前的净删除（这段还没动过——编辑从 A 才开始）
L53               i += 1
L54           cumdel += B - i                   # [A, B) 全部删除
          # ← 跳过 [A,B)：累计删除 += 区间长度（此刻 i==A）
L55           i = B
          # ← 游标直接跳到 B（区间消耗完毕）
L56           src_of.extend([None] * len(marker))   # marker 行：无源、不旋转
L57           delta_of.extend([0] * len(marker))
          # ← marker（新插入 token）：无源（None = 洞）、平移 0（它们
          #   的 K 本来就是新算的，位置天然正确）
L58           cumins += len(marker)
          # ← 累计插入 += marker 长度
L59       while i < orig_len:
          # ← 尾部保留区（最后一个编辑之后）
L60           src_of.append(i)
L61           delta_of.append(cumdel - cumins)
L62           i += 1
L63       return src_of, delta_of
 
      # ==== 走查示例（背下这个就懂了）====
      #   原流 8 token：[t0 t1 t2 t3 t4 t5 t6 t7]，编辑 (3, 5, [M])
      #   （删 t3 t4、原位插入 M）→ C' = [t0 t1 t2 M t5 t6 t7]
      #   游走：保留 [0,3) → src=[0,1,2], delta=[0,0,0]
      #         跳过 [3,5) → cumdel=2；插入 M → src += [None], delta += [0]，cumins=1
      #         尾部 [5,8) → src += [5,6,7], delta += [1,1,1]   ← 2-1=1
      #   验证：t5 原位置 5、新位置 4，左移 1 = delta ✓ → 旋转 R(−1)
      #         修 RoPE 位置 5→4 ✓
 
L66   def _build_compact(orig_ids, edits):
      # ← 压缩流构造器（src_of 的"物化"）。返回 list[int] = C' 的 token id
L67       """edits [(A, B, marker_ids)] → 替换流 C'（与 _compact_map 的游走一致）。"""
L68       out, pos = [], 0
L69       for A, B, marker in edits:
L70           out.extend(orig_ids[pos:A])
          # ← 保留区 [pos, A) 原样拷贝
L71           out.extend(marker or ())
          # ← 插入 marker
L72           pos = B
          # ← 游标跳过删除区
L73       out.extend(orig_ids[pos:])
      # ← 尾部
L74       return out
      # ← 与 _compact_map 同一游走逻辑的"取内容"版——两者**必须**一致
      #   （L158 的 assert len(C) == len(src_of) 是游走一致性的运行时防线）
 
L77   def _make_hasher_shim(token_ids):
      # ← 哈希器垫片构造器。token_ids = 待哈希的 token 流。返回一个
      #   "长得像 Request" 的 SimpleNamespace——引擎的
      #   request_block_hasher 闭包吃 Request 对象，我们只有 token 流
L78       """构造 request_block_hasher 可食的最小请求垫片（与真实 Request 字段对齐，
      block_hashes 置空 = 从头全量重算）。"""
L80       return SimpleNamespace(
L81           block_hashes=[], all_token_ids=list(token_ids),
          # ← block_hashes=[] ：哈希器看到"没有任何已算哈希"→ 从头
          #   全量计算整链每块的哈希（正是手术需要的）
L82           num_tokens=len(token_ids), mm_features=None, mm_hashes=None,
L83           mm_positions=None, mm_items=None, lora_request=None, cache_salt=None,
L84           prompt_embeds=None)
      # ← 其余字段全部 None/空：哈希器逐个检查这些字段（多模态/lora/
      #   salt 会改变哈希输入），None = 全部走"纯文本、无盐"分支——
      #   与真实聊天请求（无 mm/lora）的哈希路径**恒一致**
```

### §4.3 `KVCacheEditor.__init__`（L87-108）—— 引擎句柄的接管

```python
L87   class KVCacheEditor:
L88       """EngineCore 内的缓存手术规划器（单实例，引擎主循环线程串行调用）。"""
      # ← 并发模型声明：UTILITY 串行 → 本类**无锁**是安全的（§0）
 
L90       def __init__(self, core):
          # ← core = EngineCore 实例（core.py §3.2 传入 self）
L91           self._mkkey = make_block_hash_with_group_id
          # ← 存函数引用（热路径少一次全局查找）
L92           self.core = core
          # ← 引擎核引用（备用）
L93           self.kcm = core.scheduler.kv_cache_manager
          # ← kcm = KVCacheManager：块分配/释放/前缀匹配的管理者
          #   （手术的"分配新块"走它的 block_pool）
L94           self.bp = self.kcm.block_pool
          # ← bp = BlockPool：物理块池。cached_block_hash_to_block /
          #   get_new_blocks / free_blocks / free_block_queue 全在它上面
L95           self.hasher = core.request_block_hasher
          # ← 哈希器闭包：token 流 → 块哈希列表（真实请求的哈希路径）
L96           self.mex = core.model_executor
          # ← mex = 模型执行器：collective_rpc 的入口（→ 各 TP rank）
L97           groups = self.kcm.kv_cache_config.kv_cache_groups
          # ← groups = KV 组列表（混合模型 = 1 个 FA 组 + N 个 mamba 组）
L98           self.bs = groups[0].kv_cache_spec.block_size
          # ← bs = 块大小（910B3 混合 = 1536；310P = 896）——
          #   手术一切坐标计算的粒度
L99           self.fa_group_id = None
          # ← FA 组的组 id（遍历中填）
L100          self.fa_layers = []
          # ← FA 组的层号列表（如 [3,7,...,63]——spec 里要传给 worker）
L101          self.mamba_groups = []  # [(group_id, [layer_idx...])]
          # ← mamba 组列表：[(组id, 层号列表)]（GDN 层，如 48 层）
L102          for gid, g in enumerate(groups):
              # ← 遍历所有组做分类
L103              idxs = [int(n.split(".layers.")[1].split(".")[0])
                      for n in g.layer_names]
              # ← 层名（如 "model.layers.3.self_attn..."）→ 层号（3）。
              #   split 两次取中段——对层名字符串的硬解析（上游层名
              #   命名稳定，0.25/0.26 两版验证过）
L105              if isinstance(g.kv_cache_spec, FullAttentionSpec):
L106                  self.fa_group_id, self.fa_layers = gid, idxs
              # ← FA 组：记组 id + 层号（假设恰一个 FA 组——qwen3_5 属实）
L107              elif isinstance(g.kv_cache_spec, MambaSpec):
L108                  self.mamba_groups.append((gid, idxs))
              # ← mamba 组：append（可能多个——每层一组或分组，按引擎配置）
```

### §4.4 哈希辅助（L110-116）

```python
L110      # ---------------- 哈希 ----------------
L111      def chain_hashes(self, token_ids):
              # ← token 流 → 块哈希列表。返回 list（每整块一个哈希；
              #   末尾不足整块的部分没有哈希）
L112          return self.hasher(_make_hasher_shim(token_ids))
              # ← 垫片喂给引擎哈希器——与真实请求**同一条代码路径**
              #   （零漂移：请求怎么算哈希，手术就怎么算——命中与
              #   注册天然对齐）
 
L114      def cached_block(self, h, gid):
              # ← 查块缓存。h = 块哈希；gid = 组 id。返回命中的 Block
              #   对象或 None
L115          blk = self.bp.get_cached_block(h, [gid])
              # ← BlockPool 查询（按哈希 + 组）
L116          return blk[0] if blk else None
              # ← get_cached_block 返回块列表（可能多个候选），取第一个；
              #   空 = 未命中
```

### §4.5 手术入口（L118-135）—— 两个兼容壳

```python
L118      # ---------------- 手术 ----------------
L119      def delete_span(self, orig_ids, A, B, skip_blocks=0, marker_ids=None):
              # ← 单段删除入口（兼容旧协议）。orig_ids = 原链 token；
              #   [A,B) = 删除区间；skip_blocks = W 窗口；marker_ids =
              #   墓碑 token（替换语义）。返回回执 dict
L120          """删除 orig_ids[A:B]（单段）；marker_ids 非空时原位替换为墓碑
              标记 token（替换语义，净平移旋转）。返回回执。兼容入口。"""
L122          return self._do_surgery(orig_ids, [(A, B)], skip_blocks,
L123                                  [marker_ids] if marker_ids is not None
L124                                  else None)
              # ← 包装成单元素列表调核心（markers=None = 全纯删除）
 
L126      def delete_spans(self, orig_ids, spans, skip_blocks=0, markers=None):
              # ← 多段删除入口（**现行契约的手术主入口**——flow 的
              #   fresh 与 catchup 都调 delete_spans op）。spans =
              #   [(A,B),...] 升序非重叠；markers 与 spans 一一对应
              #   （None 元素 = 该段纯删除）。返回回执 dict
L127          """一次手术删除多个不重叠 span（[(A,B),...]），接缝注入数收窄为 1。
L128          markers 与 spans 一一对应（None = 该段纯删除）。
 
L130          旋转按每行净平移 R(−(Δ−L)) 分解（前缀行 0 恒等，marker 行不注入），
L131          与逐段手术数学等价（R(−Δ₁)·R(−Δ₂) = R(−(ΣΔ))；插入只改净平移量）。
L132          返回回执（含 compact_ids + spans + hole_blocks）。
              # ← "接缝注入数收窄为 1"：逐段手术每段一个接缝块，多段
              #   一次做只有一个共同接缝结构——省块省计算；数学等价
              #   性由旋转群交换性保证（§4.2 注释的推论）
L133          """
L134          return self._do_surgery(
L135              orig_ids, [tuple(s) for s in spans], skip_blocks, markers)
              # ← spans 元素转 tuple（可排序）后进核心
```

### §4.6 `_do_surgery`（L137-334）—— 核心手术（六个阶段）

#### 阶段 0：参数与压缩流（L137-163）

```python
L137      def _do_surgery(self, orig_ids, spans, skip_blocks=0, markers=None):
              # ← **核心手术**。orig_ids = 原链（须已完整入前缀缓存）；
              #   spans/markers/skip_blocks 同上。返回回执 dict（字段表
              #   见本篇 §5）
L138          """核心手术：删除/替换 spans 后的流 C'，行级计划 + mamba 残影 + 注册。
 
L140          orig_ids 须已完整入前缀缓存。skip_blocks=k（W 窗口旋钮）：跳过注入
L141          接缝后的前 k 个块（后续请求自然重算）；k=0 纯 AMORTIZE。
L142          markers：每段的墓碑 token 序列（None=纯删除）。含 marker 的块为
L143          **洞块**（新内容无源可拷）——跳过注入，回执 hole_blocks 交由
L144          API 侧 mini-prefill 精确重算（复用 W 窗口机制）。
              # ← 三个前置语义：① 原链已在缓存（否则没有源可拷）；
              #   ② W 窗口（现行 flow 恒 0）；③ 洞块的处理责任划分：
              #   引擎只标记，API 侧补算（逐行17 §3 _fill_holes）
L145          """
L146          bs = self.bs
              # ← 块大小（局部别名）
L147          spans = sorted(spans)
              # ← 排序（防调用方乱序；重叠不在此查——上游契约保证）
L148          for A, B in spans:
L149              assert 0 < A < B <= len(orig_ids), f"bad span {(A, B)}"
              # ← 区间合法性断言：非空、界内（A>0 保证 start_j ≥ 0；
              #   纯前缀删除不合法——链头永远保留）
L150          markers = list(markers) if markers else [None] * len(spans)
              # ← markers 归一：None → 全 None 列表
L151          if len(markers) != len(spans):
L152              raise ValueError("markers/spans length mismatch")
              # ← 一一对应检查
L153          edits = []
L154          for (A, B), m in sorted(zip(spans, markers), key=lambda p: p[0]):
L155              edits.append((A, B, [int(x) for x in m] if m else []))
              # ← 组装 edits：按 span 起点排序 + marker 转 int 列表
L156          src_of, delta_of = _compact_map(len(orig_ids), edits)
              # ← 压缩映射（§4.2 的数学）
L157          C = _build_compact(orig_ids, edits)
              # ← 压缩流 C'（token id 列表）
L158          assert len(C) == len(src_of)
              # ← 游走一致性断言（两个函数同源逻辑的运行时防线）
L159          deleted_tokens = sum(B - A for A, B, _ in edits)
              # ← 纯删除量（回执的 cache_deleted_input_tokens）
L160          marker_tokens = sum(len(mk) for _, _, mk in edits)
              # ← 插入量（回执的 marker_tokens）
L161          h_orig = self.chain_hashes(orig_ids)
              # ← 原链块哈希列表（找源块用）
L162          h_C = self.chain_hashes(C)
              # ← 压缩链块哈希列表（注册/查重用）
L163          F_orig, F_C = len(h_orig), len(h_C)
              # ← 两条链的整块数
```

#### 阶段 1：洞块与源块（L165-189）

```python
L165          def _blk_cached(j):
                  # ← 内部谓词：C' 的第 j 块是否已在缓存（幂等检查）
L166              return self.bp.cached_block_hash_to_block.get_one_block(
L167                  self._mkkey(h_C[j], self.fa_group_id)) is not None
                  # ← 直接查 FA 组的哈希表（get_one_block = 取一个或 None）
 
              # 洞块：块内含 marker token（新内容）→ 不可行级注入，需 mini-prefill
L170          hole_js = set()
              # ← 洞块下标集合
L171          for j in range(F_C):
L172              lo, hi = j * bs, min((j + 1) * bs, len(C))
              # ← 第 j 块在 C' 里的 token 范围 [lo, hi)（末块可能不满）
L173              if any(src_of[p] is None for p in range(lo, hi)):
L174                  hole_js.add(j)
              # ← 块内任一 token 无源（marker）→ 洞块。洞块无法行级拷贝
              #   （新内容没有源行），只能重算（mini-prefill）
 
              # 源块定位（full-attn 组）：止于连续可用前缀。缺失的块（录制回复
              # 尾区未入缓存 / LRU 逐出）不硬性报错——手术注入深度自动受限
              # （行级检查按 avail 深度判定可溯源），mamba 源本就取最深可用。
L179          src_block_ids = []
              # ← 原链链块号 → 物理块号的映射表（spec 的 src_blocks）
L180          avail = 0
              # ← 原链**连续可用**前缀的块数
L181          for k in range(F_orig):
L182              blk = self.cached_block(h_orig[k], self.fa_group_id)
L183              if blk is None:
L184                  break
                  # ← 第一个缺失块即止（后续不连续的块不用于拷贝——
                  #   源行定位按连续链坐标算，断档即停）
L185              src_block_ids.append(blk.block_id)
              # ← 记物理块号（链块 k 的实体）
L186              avail += 1
L187          if avail == 0:
L188              raise RuntimeError(
L189                  "original chain fully evicted; nothing to operate on")
              # ← 完全逐出 = 无源可拷。**这条报错对应 DEPLOY.md 的第一个
              #   常见问题**（测试数据 < 2 块时链没进缓存就删）
```

#### 阶段 2：注入块计划（L191-227）

```python
              # ---- C' 的注入块（full-attn）----
              # 已缓存块（重复删除 / 部分 LRU 逐出后残留的压缩链块）直接复用：只注入
              # 缺失块，既不与既有哈希冲突，也避免为已就绪内容重复分配物理块。
L194          copies, reg, new_blocks = [], [], []
              # ← copies = 行级拷贝计划（给 worker）；reg = 待注册三元组
              #   (缓存键, 块, 累计token数)；new_blocks = 本次新分配的
              #   物理块（最后统一 free）
L195          injected_j = []
              # ← 已注入的 C' 块下标（mamba 深度选择用）
L196          start_j = edits[0][0] // bs
              # ← 注入起点块 = 第一个编辑的起点所在块。此前的块与原链
              #   **逐 token 相同**（保留区），它们的哈希 == h_orig 同
              #   位置哈希 → 已在缓存，无需注入
L197          for j in range(start_j + skip_blocks, F_C):
                  # ← 从起点块（+W 窗口）扫到链尾
L198              if _blk_cached(j):
L199                  continue  # 已缓存 → 复用（含幂等墓碑的洞块），无需注入
                  # ← 幂等路径：重复删除同一内容、或上次手术注入过的块
                  #   ——直接复用（**幂等不复活**的机器级保证）
L200              if j in hole_js:
L201                  continue  # 洞块 → 跳过注入，继续评估更深块（mini-prefill 重算）
                  # ← 洞块跳过但**不 break**——更深的非洞块还能注入
                  #   （洞块由 API 侧补；深度对账时洞块会暂时算缺失）
L202              src_abs, dst_rows, deltas = [], [], []
                  # ← 本块的行计划三列：绝对源 token 号 / 块内行号 / 旋转量
L203              ok = True
L204              for p in range(j * bs, (j + 1) * bs):
                  # ← 逐 token（行）评估
L205                  sp = src_of[p]
                  # ← 本行的源位置（j 非洞块 → 必非 None）
L206                  if sp >= avail * bs:      # 源行超出连续可用前缀（尾区/逐出）
                      ok = False
                      break
                  # ← 源行落在可用前缀之外 → 本块不可整块溯源。
                  #   且 src_of 单调不减 → 更深的块更不行 → 外层 break
L209                  src_abs.append(sp)
                  # ← 记源绝对位置（worker 按它算物理页）
L210                  dst_rows.append(p % bs)
                  # ← 目标块内行号（p 对 bs 取模）
L211                  deltas.append(delta_of[p])
                  # ← 本行旋转量（前缀行 0、后缀行净 Δ）
L212              if not ok:
L213                  break
                  # ← 深度受限：更深的块全部放弃（后续请求重算——AMORTIZE）
L214              blk = self.bp.get_new_blocks(1)[0]
                  # ← 分配一个新物理块（从 free 队列摘出，独占持有）
L215              copies.append({"dst_block": blk.block_id,
L216                             "src_abs": src_abs,
L217                             "dst_rows": dst_rows,
L218                             "deltas": deltas})
              # ← 行级拷贝计划成型（worker 的核心输入，逐行20 §4）
L219              new_blocks.append(blk)
              # ← 记入新块清单（注册后统一 free）
L220              reg.append((self._mkkey(h_C[j], self.fa_group_id), blk,
L221                          (j + 1) * bs))
              # ← 待注册三元组：缓存键 = 哈希+组id；块；**累计 token 数**
              #   = (j+1)*bs——对齐 BlockPool.cache_full_blocks 的
              #   num_hash_tokens 语义（0.25 的 set_block_hash 要求）
L222              injected_j.append(j)
 
              # 待补洞块（未缓存的洞；W 窗口内的洞由 W mini-prefill 顺带覆盖）
L225          pending_holes = sorted(
L226              j for j in hole_js
L227              if j >= start_j + skip_blocks and not _blk_cached(j))
              # ← 回执的 hole_blocks：注入区起点之后、未缓存的洞
              #   （W 窗口内的洞会被窗口 mini-prefill 顺带覆盖，不算 pending）
```

#### 阶段 3：mamba 残影注入（L229-263）

```python
              # ---- mamba 状态注入（残影：复用最深可用快照）----
              # hybrid 前缀命中被 mamba 门控：C' 链上若无任何 mamba 状态则下一请求
              # 零命中。已缓存快照复用，这里只注入缺失的。
              # ↑ 为什么要给 mamba 注入：混合架构的前缀命中要求 FA 块和
              #   mamba 状态都在——只补 FA 不补 mamba，下一请求照样全重算
L232          if injected_j:
L233              j_deep = max(injected_j)      # C' 侧最深注入块（必非洞块）
                  # ← 有 FA 注入：取最深的注入块作为 mamba 状态的锚
                  #   （FA 注到哪，mamba 状态就该跟到哪——命中深度对齐）
L234          elif skip_blocks == 0 and F_C > 0:
                  # ← 无 FA 注入（全复用/纯前缀）且无 W 窗口：
L235              # 纯前缀兜底：C' 链最深整块；墓碑场景避开洞块（洞块将由
L236              # mini-prefill 的请求结束注册自行落快照，预注册会同键冲突）
L237              j_deep = next((j for j in range(F_C - 1, -1, -1)
L238                             if j not in hole_js), None)
                  # ← 从链尾往前找第一个非洞块。避开洞块的原因：mini-prefill
                  #   请求结束时引擎会**自己**注册洞块末的 mamba 快照
                  #   ——我们先注册会占同一个键（同键冲突）
L239          else:
L240              j_deep = None                 # W 窗口：mini-prefill 重算并自行注册
              # ← W 窗口路径：窗口内块会重算并自行注册 → 不预注入
L241          mamba_specs = []
              # ← mamba 拷贝计划（给 worker）
L242          if j_deep is not None:
L243              for gid, layer_idxs in self.mamba_groups:
                  # ← 逐 mamba 组（每组一份状态）
L244                  mkey = self._mkkey(h_C[j_deep], gid)
                      # ← 本组的目标缓存键（压缩链锚块哈希 + 组 id）
L245                  if self.bp.cached_block_hash_to_block.get_one_block(mkey) is not None:
L246                      continue  # 快照已缓存 → 复用
                      # ← 幂等：锚块快照已在（上次手术/重算注册过）
L247                  src_blk = None
                      # ← 源快照块（从原链找）
L248                  # 深者优先：多次删除后当前链末块未必注册（上次手术的
L249                  # 注入深度受限），取最深可用的状态快照（残影语义）
L250                  for k in range(F_orig - 1, -1, -1):
L251                      src_blk = self.cached_block(h_orig[k], gid)
L252                      if src_blk is not None:
L253                          break
                      # ← 从原链尾往前找第一个**有 mamba 快照**的块。
                      #   "残影"的确切含义：这个快照是模型看过完整
                      #   原文后的状态（含被删内容的影响）——拷它 =
                      #   压缩链带着对被删内容的记忆继续跑。近似但
                      #   可接受（回放验证精度无损）；且是唯一选择
                      #   （不存在"没看过被删内容"的现成快照）
L254                  if src_blk is None:
L255                      if copies:
L256                          raise RuntimeError(f"mamba state block missing (g{gid})")
                      # ← FA 有拷贝计划但 mamba 无源——内部不一致
                      #   （FA 块在缓存里、mamba 却全没了，理论不可达）
                      #   → 硬报错（宁可手术失败也不做半套）
L257                      continue  # 纯前缀兜底路径：无源可拷则放弃注册（降级不报错）
                      # ← 纯前缀路径（无 copies）：放弃 mamba 注册，
                      #   降级为无 mamba 状态（下一请求 mamba 侧重算）
L258                  dst = self.bp.get_new_blocks(1)[0]
                      # ← 分配新槽（mamba 的"块"= 状态槽）
L259                  mamba_specs.append({"layer_indices": layer_idxs,
L260                                      "src_slot": src_blk.block_id,
L261                                      "dst_slot": dst.block_id})
                  # ← 拷贝计划：整槽拷 src→dst（worker 侧逐层 conv+ssm 全拷）
L262                  new_blocks.append(dst)
L263                  reg.append((mkey, dst, (j_deep + 1) * bs))
                  # ← 同款注册三元组（键 = mkey，累计数 = 锚块边界）
```

#### 阶段 4：全缓存快路径（L265-285）

```python
              # ---- 全缓存 / 无缺失块：直接返回（幂等删除或压缩链已完整缓存）----
L266          if not copies and not mamba_specs:
                  # ← 一个都不用拷（全部已缓存/洞也补过）
L267              self.bp.free_blocks(new_blocks)
                  # ← 归还分配的块（此刻 new_blocks 必为空——防御性调用）
L268              depth = self._chain_depth(h_C, F_C)
                  # ← 深度对账（§4.7）
L269              return {
L270                  "cache_deleted_input_tokens": deleted_tokens,
L271                  "orig_len": len(orig_ids),
L272                  "compact_len": len(C),
L273                  "src_blocks_available": avail,
L274                  "blocks_injected": 0,
L275                  "blocks_skipped": skip_blocks,
L276                  "mamba_groups_injected": 0,
L277                  "verify": None,
L278                  "compact_ids": C,
L279                  "spans": spans,
L280                  "already_cached": not pending_holes,
                  # ← **幂等信号**：True = 压缩链已完整在缓存（重复删除的
                  #   常态回执）——flow 不区分对待（结果一致）
L281                  "compact_full_blocks": F_C,
L282                  "cached_full_blocks": depth,
L283                  "hole_blocks": pending_holes,
L284                  "marker_tokens": marker_tokens,
L285              }
              # ← 与成功回执同构（注入数全 0）——字段表见 §5
```

#### 阶段 5：worker 张量手术（L287-302）

```python
              # ---- worker 张量手术（各 TP rank）----
              # 注意：物理块号 ≠ 链上第 k 块（分配顺序决定），必须传映射表
L289          spec = {"delta": len(orig_ids) - len(C),
                  # ← 总删除量（含 marker 抵消：原长-新长）；worker 回执用
L290                  "block_size": bs,
                  # ← 块大小（worker 的坐标换算基准）
L291                  "src_blocks": src_block_ids,
                  # ← **链块号→物理块号映射表**（注释强调的：物理块号由
                  #   分配顺序决定、与链位置无关——不传表 worker 无法
                  #   定位源页）
L292                  "full_attn": {"layer_indices": self.fa_layers,
L293                                "copies": copies},
                  # ← FA 部分：层号列表 + 行级拷贝计划
L294                  "mamba": {"groups": mamba_specs}}
                  # ← mamba 部分：组级拷贝计划
L295          results = self.mex.collective_rpc(
L296              "cache_edit_surgery", args=(json.dumps(spec),))
              # ← **广播手术**：collective_rpc 把方法名+参数发到每个 TP
              #   rank worker（NPUWorker.cache_edit_surgery，逐行20 §1）
              #   ——各 rank 各自对自己分片上的张量执行同一计划（TP 下
              #   每 rank 持有 KV 的一份切分）。JSON 字符串 = 跨进程序列化
L297          verify = None
L298          for r in (results if isinstance(results, list) else [results]):
                  # ← 兼容 list / 单值两种返回形态（TP=1 时可能是单值）
L299              d = json.loads(r)
L300              if d.get("status") != "ok":
L301                  raise RuntimeError(f"worker surgery failed: {r}")
                  # ← 任一 rank 失败 → 整体失败（raise 到 handle →
                  #   flow 的 catch——claim 语义路径）
L302              verify = d.get("verify", verify)
                  # ← 取回写回自检（逐行20 §4.6 的 verify；各 rank 同一
                  #   计划，取最后非 None 即可）
```

#### 阶段 6：注册 + 释放 + 对账（L304-334）

```python
              # ---- 哈希注册 + 释放为已缓存态 ----
              # reg 里都是分配前已确认缺失的块（UTILITY 在引擎主循环线程串行执行，
              # 无并发注册竞态），直接写入即可。set_block_hash 携带累计 num_tokens
              # （对齐 BlockPool.cache_full_blocks 的 num_hash_tokens 语义）。
L308          for key, blk, nt in reg:
L309              blk.set_block_hash(key, nt)
                  # ← 块对象写入哈希 + 累计 token 数（0.25 API：block_hash
                  #   是只读 property，必须走 setter）
L310              self.bp.cached_block_hash_to_block.insert(key, blk)
                  # ← 哈希表登记（此后这个键可被前缀匹配命中）
L311          self.bp.free_blocks(new_blocks)
              # ← **释放成"已缓存可逐出"态**：BlockPool 对有哈希的块的
              #   free 不是销毁，而是进 evictable 队列——可命中、可被
              #   LRU 逐出（与真实请求写的缓存块完全同态）。**不 free
              #   会泄漏**（块永远被持有却不再使用）
 
              # ---- 注入深度对账：压缩链前缀实际已缓存的整块数 ----
              # 手术只能从源链完整块取行，压缩链末块若需源链部分块区域则放弃注入
              # （深度 < F_C）。洞块尚未 mini-prefill 时深度止于首个洞块——
              # API 侧补洞后此值自然恢复（repair_tail 判定按补洞后口径）。
L317          depth = self._chain_depth(h_C, F_C)
 
L319          return {
L320              "cache_deleted_input_tokens": deleted_tokens,
L321              "orig_len": len(orig_ids),
L322              "compact_len": len(C),
L323              "src_blocks_available": avail,
L324              "blocks_injected": len(copies),
L325              "blocks_skipped": skip_blocks,
L326              "mamba_groups_injected": len(mamba_specs),
L327              "verify": verify,
L328              "compact_ids": C,
L329              "spans": spans,
L330              "compact_full_blocks": F_C,
L331              "cached_full_blocks": depth,
L332              "hole_blocks": pending_holes,
L333              "marker_tokens": marker_tokens,
L334          }
```

### §4.7 `_chain_depth`（L336-345）

```python
L336      def _chain_depth(self, h_C, F_C):
              # ← 压缩链前缀实际已缓存块数。h_C = 压缩链哈希；F_C = 整块数。
              #   返回 int
L337          """压缩链前缀实际已缓存的整块数（遇首个缺失即止）。"""
L338          depth = 0
L339          for j in range(F_C):
L340              if self.bp.cached_block_hash_to_block.get_one_block(
L341                      self._mkkey(h_C[j], self.fa_group_id)) is not None:
L342                  depth += 1
L343              else:
L344                  break
              # ← 从链头数连续命中的块：第一个缺失即止（后缀有块也不算
              #   ——前缀命中语义）。它衡量"下一请求能命中多深"：
              #   · 理想 = F_C（全链命中）
              #   · 深度受限（源链尾区不可用）→ 不足
              #   · 有未补的洞 → 止于首洞（API 补洞后恢复）
L345          return depth
```

### §4.8 验证辅助（L347-371）

```python
L347      # ---------------- 验证辅助 ----------------
L348      def block_ids_of(self, token_ids):
              # ← token 流 → 各块物理块号列表。inspect op 用（逐行18 §4）。
              #   返回 list[int | None]（None = 该块未命中）
L349          """token 流的全部 full-attn 缓存块物理 id（须已缓存）。"""
L350          hashes = self.chain_hashes(token_ids)
L351          ids = []
L352          for h in hashes:
L353              blk = self.cached_block(h, self.fa_group_id)
L354              ids.append(blk.block_id if blk else None)
L355          return ids
              # ← 哈希逐块查缓存——inspect 端点的"链上哪些块还活着"审计
 
L357      def uncache(self, token_ids):
              # ← 摘除 token 流的全部缓存注册。verify op 用（逐行18 §6）。
              #   返回摘除条数 int
L358          """把 token 流注册的哈希全部弹出（块回普通 free 态，张量保留）。"""
L359          hashes = self.chain_hashes(token_ids)
L360          gids = [self.fa_group_id] + [g for g, _ in self.mamba_groups]
              # ← FA 组 + 全部 mamba 组（两边注册都要摘）
L361          n = 0
L362          for gid in gids:
L363              for h in hashes:
L364                  blk = self.cached_block(h, gid)
L365                  if blk is None:
L366                      continue
                  # ← 该组该块未注册：跳过
L367                  key = self._mkkey(h, gid)
L368                  self.bp.cached_block_hash_to_block.pop(key, blk.block_id)
                  # ← 哈希表弹出（指定块 id——同键多块时只摘这个）
L369                  blk.reset_hash()
                  # ← 块对象清哈希（回"无哈希"态）
L370                  n += 1
L371          return n
              # ← 注意：**张量数据不删**（KV 还在显存里，只是不可命中）——
              #   verify 的 B 臂重算会覆盖/重新分配。轻量且可逆
```

### §4.9 `handle`——op 分发（L373-425）

```python
L373      # ---------------- op 分发（UTILITY payload）----------------
L374      def handle(self, msg: dict) -> dict:
              # ← **UTILITY payload 的总入口**（EngineCore.cache_edit 的
              #   唯一后继，§3.2）。msg = 命令 dict。返回回执 dict
L375          """API 侧 engine_client.cache_edit(payload) 的引擎侧实现。
 
L377          ops：probe / delete_span / delete_spans / inspect / uncache /
L378          reset_cache（与插件时代 ZMQ 协议同构，多一层 status 包装）。
              # ← 六个 op 与插件协议同构（wire 兼容的最后一环）
L379          """
L380          op = msg.get("op")
L381          if op == "probe":
                  # ---- 探针：引擎全局指标 + worker 布局报告 ----
L382              out = {"status": "ok", "block_size": self.bs,
L383                     "free_blocks": self.bp.free_block_queue.num_free_blocks,
L384                     "hash_map_size": len(self.bp.cached_block_hash_to_block)}
                  # ← 引擎侧三指标：块大小 / 空闲块数 / 哈希表条目数
                  #   （health 端点 + flow._get_bs 的数据源）
L385              # worker 布局探针：各 TP rank 的 kv_caches 张量形状/dtype
L386              # （跨环境部署诊断用——布局由 worker 侧运行时推导）。
L387              wr = self.mex.collective_rpc("cache_edit_probe", args=())
                  # ← 广播 probe 到各 rank（逐行20 §3：张量形状/dtype/
                  #   rope 配置报告）
L388              out["workers"] = [json.loads(r) for r in
L389                                (wr if isinstance(wr, list) else [wr])]
                  # ← 各 rank 报告列表化
L390              return out
L391          if op == "delete_span":
                  # ---- 单段删除（带计时包装）----
L392              t0 = time.time()
L393              r = self.delete_span(msg["ids"], msg["A"], msg["B"],
L394                                   skip_blocks=int(msg.get("skip_blocks") or 0),
L395                                   marker_ids=msg.get("marker"))
                  # ← 参数从 msg 解包（ids/A/B 必填，skip_blocks/marker 可选）
L396              r.pop("verify", None)
                  # ← 删掉 verify（回传 API 不需要——减小 payload）
L397              r["status"] = "ok"
L398              r["surgery_ms"] = round((time.time() - t0) * 1000, 1)
                  # ← 计时（含 collective_rpc 的全 rank 往返——真实手术耗时）
L399              return r
L400          if op == "delete_spans":
                  # ---- 多段删除（现行契约主 op）----
L401              t0 = time.time()
L402              r = self.delete_spans(msg["ids"], msg["spans"],
L403                                   skip_blocks=int(msg.get("skip_blocks") or 0),
L404                                   markers=msg.get("markers"))
L405              r.pop("verify", None)
L406              r["status"] = "ok"
L407              r["surgery_ms"] = round((time.time() - t0) * 1000, 1)
L408              return r
                  # ← 与 delete_span 完全同款包装（区别只在 spans/markers）
L409          if op == "inspect":
                  # ---- 块级审计 ----
L410              ids = msg.get("ids") or []
L411              blocks = self.block_ids_of(ids) if ids else []
                  # ← 有 ids 才做链审计（否则空——inspect 端点两次调用
                  #   的两种形态：全局概览 / 链审计）
L412              return {"status": "ok", "block_size": self.bs,
L413                      "full_blocks": len([b for b in blocks if b is not None]),
                  # ← 命中整块数
L414                      "chain_block_ids": blocks,
L415                      "hash_map_size": len(self.bp.cached_block_hash_to_block),
L416                      "free_blocks": self.bp.free_block_queue.num_free_blocks}
L417          if op == "uncache":
                  # ---- 摘除注册 ----
L418              return {"status": "ok",
L419                      "uncached_entries": self.uncache(msg["ids"])}
L420          if op == "reset_cache":
                  # ---- 清空整个前缀缓存 ----
L421              self.bp.reset_prefix_cache()
                  # ← BlockPool 上游方法：清哈希表 + 回收全部缓存态块
L422              return {"status": "ok",
L423                      "hash_map_size": len(self.bp.cached_block_hash_to_block),
L424                      "free_blocks": self.bp.free_block_queue.num_free_blocks}
L425          return {"status": "error", "error": f"unknown op {op!r}"}
              # ← 未知 op 显式报错（不静默——运维误打错 op 能立刻看见）
```

## §5 回执字段总表（`_do_surgery` 两处 return 的并集）

| 字段 | 类型 | 含义 / 消费方 |
|---|---|---|
| `status` | str | handle 包装：`"ok"` / `"error"` |
| `surgery_ms` | float | handle 包装：手术全程耗时（含 RPC 往返）——flow 的 catchup 日志 / deleted 回执 |
| `cache_deleted_input_tokens` | int | 纯删除 token 量（不含 marker）——flow 回执的 `del_tok` |
| `orig_len` / `compact_len` | int | 原链 / 压缩链长度——日志与对账 |
| `src_blocks_available` | int | 原链连续可用前缀块数（`avail`）——注入深度受限的观测 |
| `blocks_injected` | int | 本次注入的 FA 块数——deleted 回执 |
| `blocks_skipped` | int | W 窗口跳过块数（现行恒 0） |
| `mamba_groups_injected` | int | 注入的 mamba 组快照数 |
| `verify` | dict/None | worker 写回自检（checked/mismatch）——handle 会 pop 掉 |
| `compact_ids` | list[int] | **压缩链 token 流**——flow 注册表 record 的链 |
| `spans` | list | 本次手术的 span 列表（回显） |
| `already_cached` | bool | 幂等快路径信号：压缩链已完整缓存 |
| `compact_full_blocks` / `cached_full_blocks` | int | 压缩链整块数 F_C / 注入后前缀实缓存块数（深度对账） |
| `hole_blocks` | list[int] | 待补洞块——flow `_fill_holes` 的输入 |
| `marker_tokens` | int | 插入的墓碑 token 数 |
