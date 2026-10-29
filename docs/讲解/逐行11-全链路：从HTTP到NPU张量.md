# 逐行精讲 11：侵入式 cache-edit 全链路逐行（从 HTTP 到 NPU 张量）

> 本文覆盖**整个侵入式 cache-edit 系统**——不是某次增量，而是 15 个文件
> 的完整实现：一次带删除标记的请求从 HTTP 进来，到 NPU 上 KV 张量被
> 物理改写，再回到 HTTP 回执的**每一站**。每站先贴真实代码，再逐行
> 讲"为什么在这、维护什么不变式、删掉坏什么"。
> API 侧包（flow/materialize/ledger/state）的完整逐行在**逐行 10**
> （本文 §4 给速览与接口面）；本文的重头是**引擎侧 9 文件**——
> 上游插入点、手术规划器、张量手术。
> 配套概念版：第 10 讲（契约/账本/追平）、第 8 讲（先答后删/归一化）。
> 路径约定：仓库 `overlay/vllm/`、`overlay/vllm-ascend/`；容器内
> `/vllm-workspace/` + 同路径。

---

## §0 一次删除请求的完整旅程（总图）

```
①  HTTP POST /v1/chat/completions（消息带 cache_control:"delete"）
       │  api_server.py  build_app：无改动路径（只有 ops 路由挂载受 API_ENABLED 门禁）
       ▼
②  api_router.py  create_chat_completion +28 行
       is_cache_edit_request(request) → True → flow.handle_chat(handler, request)
       │  （False → 100% 原生路径，与上游 vLLM 逐字节一致）
       ▼
③  cache_edit/flow.py  handle_chat（API 进程）
       门禁 → 退役字段 400 → scan_marks → 三态分类（本地记录/共享账本）
       → [多实例漂移时] 追平手术 ⑥' → materialize 物化（carried 剥离/fresh 保留）
       → apply_chat_template + encode = 有效 prompt ids
       → fresh span 坐标（_TokenIndexer 字符→token）
       ▼
④  eng.generate(ids)（正常 prefill/decode——fresh 内容本轮在场：先答后删）
       ▼
⑤  生成完成后：flow._rpc_async(eng, {"op":"delete_spans", ids, spans})
       │  async_llm.py +8 行 → core_client.py +36 行
       │  （AsyncMPClient.call_utility_async —— 走 vLLM 原生 UTILITY 消息队列）
       ▼
⑥  EngineCore 主循环（core.py +30 行）：收到 UTILITY 帧
       _invoke_utility_method("cache_edit", payload) —— 主循环线程同步执行
       → KVCacheEditor.handle(msg)（kv_cache_editor.py）
       ▼
⑦  KVCacheEditor._do_surgery（手术规划，纯 CPU）
       紧凑流 C = orig − spans（_compact_map 编辑代数）
       行级拷贝计划 copies（源链块→新块）；mamba 残影槽计划
       → mex.collective_rpc("cache_edit_surgery", spec)
       ▼
⑧  各 TP rank 的 NPUWorker.cache_edit_surgery（worker.py +26 行）
       → cache_edit_ops.cache_edit_surgery（本 rank 张量手术）
       K/V 行拷贝 + K 的 RoPE 维旋转 R(−Δ)；mamba conv/ssm 整槽拷贝
       ▼
⑨  回到 ⑦：哈希注册（紧凑链块写入前缀缓存哈希表）+ 块释放为可逐出态
       回执 {compact_ids, blocks_injected, hole_blocks, ...}
       ▼
⑩  回到 ③：注册（链, 本地记录）→ fresh 写透共享账本（claim）
       → HTTP 响应（usage.prompt_tokens_details.cache_deleted_input_tokens）
```

下一轮请求命中：prefill 的块哈希查到 ⑨ 注册的紧凑块 → 物理命中
（`cached_tokens`），这就是"删除后还能命中"的全链路。

**15 个文件按站分类**：

| 站 | 文件 | 性质 |
|---|---|---|
| ①② | api_server.py / api_router.py | 改（+14/+28 行，上游插入） |
| ③⑩ | cache_edit/flow.py | 新（522 行，API 管线） |
| ③ | cache_edit/materialize.py | 新（~480 行，契约解析） |
| ③ | cache_edit/state.py · ledger.py | 新（~70/~210 行，实例态/共享态） |
| ①⑩ | cache_edit/api.py · __init__.py | 新（运维端点/门禁） |
| ② | chat_completion/protocol.py | 改（+14 行哨兵） |
| ⑤ | v1/engine/async_llm.py · core_client.py | 改（+8/+36 行，客户端通道） |
| ⑥ | v1/engine/core.py | 改（+30 行，服务端分发） |
| ⑦ | v1/core/kv_cache_editor.py | 新（425 行，手术规划器） |
| ⑧ | vllm_ascend/worker/worker.py | 改（+26 行，RPC 桩） |
| ⑧ | vllm_ascend/worker/cache_edit_ops.py | 新（474 行，张量手术） |

---

## §1 上游插入点逐行（6 个被改文件的每个 hunk）

### §1.1 `api_server.py`（+14 行，`build_app` 内）

```python
    register_vllm_serve_api_routers(app)

    # Cache Edit 运维/调试端点（cache-edit-invasive）……internal-only
    from vllm.entrypoints.openai.cache_edit import API_ENABLED as _cache_edit_on

    if _cache_edit_on:
        from vllm.entrypoints.openai.cache_edit.api import (
            attach_router as register_cache_edit_api_router,
        )
        register_cache_edit_api_router(app)

    from vllm.entrypoints.openai.models.api_router import (...)
```

**逐行**：
- 位置在 `register_vllm_serve_api_routers` 之后、其它子路由注册之前——
  FastAPI 路由按注册序匹配，cache-edit 的 ops 路由（`/v1/cache/*`）与
  上游路由无重叠，先后无所谓，但**贴着其它 attach_router 放**是上游
  风格（`attach_router` 惯例）；
- `API_ENABLED as _cache_edit_on`：**门禁在 import 时刻生效**——关闭
  时连 `cache_edit.api` 模块都不加载（404 不是运行时判断而是路由
  压根不存在）；
- 注意这里**没有**聊天路径的改动——分流在 api_router（§1.2）。

### §1.2 `api_router.py`（+28 行，`create_chat_completion` 内）

```python
    if handler is None:
        raise NotImplementedError(...)

    # ---- Cache Edit 扩展字段分流（cache-edit-invasive）----
    from vllm.entrypoints.openai.cache_edit import flow as _cache_edit_flow

    if _cache_edit_flow.is_cache_edit_request(request):
        result = await _cache_edit_flow.handle_chat(handler, request,
                                                    raw_request)
        if isinstance(result, dict):
            if "status_code" in result:  # _err
                return JSONResponse(content=result["error"],
                                    status_code=result["status_code"])
            return JSONResponse(
                content=result,
                headers=metrics_header(metrics_header_format))
        if isinstance(result, StreamingResponse):
            return result
        if hasattr(result, "model_dump"):
            return JSONResponse(content=result.model_dump(),
                                status_code=getattr(
                                    getattr(result, "error", None),
                                    "code", 500))
        return JSONResponse(content={"error": repr(result)}, status_code=500)

    generator = await handler.create_chat_completion(request, raw_request)   ← 原生路径
```

**逐行**：
- 插入点在 `handler is None` 检查后、原生 `create_chat_completion` 调用
  前——**分流是唯一分叉**：`is_cache_edit_request` 为 False 时后续
  代码与上游逐字节一致（S0 冒烟断言"无扩展字段请求 100% 原生"守的
  就是这个 if 的否分支）；
- 函数内 import：让"部署了 overlay 但从不发扩展请求"的进程几乎零
  import 开销（cache_edit 包很重——含 ledger/materialize）；
- **返回值三态契约**：dict（完整响应/错误）/ StreamingResponse（SSE
  直通）/ ErrorResponse（上游错误对象，`model_dump` 兜底转 JSON）。
  这个三态就是 flow.handle_chat 的返回签名——两个文件的接口面就
  这一行；
- `headers=metrics_header(...)`：给托管路径响应带上与原生一致的
  prometheus 头——监控口径不分叉。

### §1.3 `protocol.py`（哨兵段）

```python
    # 下列字段均已【退役】：字段声明保留仅为了显式拒绝（非默认值 → 400
    # 附迁移指引），不得静默忽略。
    cache_labels: list[dict] | None = None          # deprecated：接受并忽略（告警）
    cache_edits: list[dict] | None = None           # retired：非 None → 400
    session_id: str | None = None                   # 保留（会话标识，低优先级）
    cache_edit_id: str | None = None                # 保留（会话标识，优先）
    window_blocks: int | None = 0                   # retired：非 0 → 400
    tombstone: bool | None = False                  # retired：非 False → 400
    defer: bool | None = None                       # retired：非 None → 400
```

**逐行**——pydantic 的默认忽略未知字段是"静默吞"的根源；**声明 +
哨兵默认值**让"客户端用了退役字段"这个事实变成一个可判断的运行时
信号（flow 里 `getattr(request, f, None)` 的真值判断与 None/0/False
默认值精确配合）。不声明的话：老客户端发 `cache_edits` → pydantic
丢弃 → 原生 200 → 客户端以为删除生效（最危险状态）。

### §1.4 `async_llm.py`（+8 行）

```python
    async def cache_edit_async(self, payload: dict) -> dict:
        """Cache-edit surgery op（cache-edit-invasive；UTILITY 通道）。…"""
        return await self.engine_core.cache_edit_async(payload)
```

**逐行**：`AsyncLLM` 是 API 进程手里的 `serving_chat.engine_client`
——这一行把"手术请求"从 API 层递到 EngineCoreClient 层。纯委托，
没有逻辑——**通道的意义在于复用，不在于代码量**。

### §1.5 `core.py`（+30 行，EngineCore 内两处）

```python
        # EngineCore.__init__ 尾部：
        self._cache_editor = None
```
- 惰性哨兵字段：不启用 cache-edit 的部署**零构造开销**（§1.5.2 才建）。

```python
    def cache_edit(self, payload: dict) -> dict:
        editor = self._get_cache_editor()
        return editor.handle(payload)

    def _get_cache_editor(self):
        if getattr(self, "_cache_editor", None) is None:
            from vllm.v1.core.kv_cache_editor import KVCacheEditor
            if self.request_block_hasher is None:
                raise RuntimeError(
                    "cache_edit requires prefix caching to be enabled "
                    "(request_block_hasher unavailable)")
            self._cache_editor = KVCacheEditor(self)
        return self._cache_editor
```

**逐行**——这段是"侵入式"三个字最精妙的地方：
- `cache_edit` 这个**方法名本身就是协议**：vLLM 原生的 UTILITY 消息
  机制按 `getattr(engine_core, method_name)` 反射调用（原生用于
  `collective_rpc`/`save_sharded_state` 等运维方法）——我们**没有
  新建消息类型**，只是注册了一个新方法。对比插件时代的做法（ZMQ
  侧信道 + post_step drain）：零新基建、零并发风险；
- 方法在**主循环线程**被 `_invoke_utility_method` 同步执行 → 手术
  与调度器**天然互斥**（不可能出现手术改块时调度器同时读块）——
  不需要锁，因为根本不并发（§5.1 专题）；
- "免空闲"：UTILITY 帧在主循环 step 之间被处理，引擎没有
  `sleep/wait` 的窗口（插件时代要在 `post_step` 排空队列，容易和
  引擎版本耦合）；
- `request_block_hasher is None` 显式报错：不开 `--enable-prefix-caching`
  时上游不构造 hasher——手术的前提（块哈希链）不存在，**配置错误
  要在第一次使用时就报清楚**，而不是手术到一半炸出 KeyError；
- 函数内 import：EngineCore 进程启动路径不背这个模块（484 行）。

### §1.6 `core_client.py`（+36 行，四处）

```python
class EngineCoreClient(ABC):
    def cache_edit(self, payload: dict) -> dict:
        raise NotImplementedError
    async def cache_edit_async(self, payload: dict) -> dict:
        raise NotImplementedError

class InprocClient(EngineCoreClient):
    def cache_edit(self, payload: dict) -> dict:
        return self.engine_core.cache_edit(payload)

class SyncMPClient(MPClient):
    def cache_edit(self, payload: dict) -> dict:
        return self.call_utility("cache_edit", payload)

class AsyncMPClient(MPClient):
    async def cache_edit_async(self, payload: dict) -> dict:
        # DP（多引擎）下按 session 路由到持有该会话链的引擎是后续工作
        #（单引擎部署已可用）；当前走默认引擎。
        return await self.call_utility_async("cache_edit", payload)
```

**逐行**——四个类是 vLLM 引擎进程拓扑的四种形态，每种一行实现：
- **ABC**：签名契约（同步/异步两版）；
- **InprocClient**（`vllm serve` 以 debug 单进程跑）：直接方法调用
  ——`engine_core.cache_edit` 就是 §1.5 那个方法；
- **SyncMPClient / AsyncMPClient**（生产形态，EngineCore 是子进程）：
  `call_utility` 是**上游现成的** UTILITY 消息封装——把
  `("cache_edit", payload)` 打包成 UTILITY 帧投给子进程。注意
  payload 是纯 dict，msgspec 直传——**协议零自定义类型**（msgspec
  strict 模式拒绝未知类型，dict 是唯一安全载体）；
- DPAsyncMPClient 的注释是诚实的边界声明：数据并行（多 EngineCore）
  时手术路由未做——本系统多实例指**多个 vllm serve 进程**（各自的
  EngineCore），不是单 serve 内的 DP。

### §1.7 `worker.py`（+26 行，NPUWorker 内五桩）

```python
    def cache_edit_probe(self) -> str:
        from vllm_ascend.worker import cache_edit_ops
        return cache_edit_ops.cache_edit_probe(self)
    def cache_edit_surgery(self, spec_json: str) -> str: ...
    def cache_edit_snapshot(self, spec_json: str) -> str: ...
    def cache_edit_compare(self, spec_json: str) -> str: ...
    def cache_edit_sample(self, spec_json: str) -> str: ...
```

**逐行**：
- `collective_rpc(method, args)` 的反射协议同样按方法名分发到每个
  TP rank 的 worker——五个桩 = 五个可 RPC 的入口；
- 桩里只有 import + 委托：**硬件耦合面收敛在 cache_edit_ops.py 一个
  文件**（B3→B4 可复用红线第 3 条），worker.py 的 hunk 永远不用动；
- `str → str`（JSON 字符串进出）：`collective_rpc` 的参数要过
  pickle/msgspec，字符串是最抗版本漂移的载体。

---

## §2 `vllm/v1/core/kv_cache_editor.py` —— 手术规划器（引擎核心）

### §2.1 模块级三函数（编辑代数）

```python
def _compact_map(orig_len, edits):
    """非重叠 edits [(A, B, marker_ids)] → (src_of[p], delta_of[p])，p ∈ 替换流 C'。

    marker_ids 为空/None 即纯删除（与旧实现逐位一致）。src_of[p] = C'
    第 p 个 token 在原流的位置（marker 位置 = None）；delta_of[p] = 该行
    需旋转的净平移量 = 源位置前的累计删除 − 累计插入（前缀行 0，marker
    行 0 且永不注入）。旋转闭包 R(−(Δ−L)) 与多 span 复合同理（数学
    文档 §1 推论：群元素乘法可交换，插入只改变每行的净平移量）。
    """
    edits = sorted((a, b, tuple(m or ())) for a, b, m in edits)
    src_of, delta_of = [], []
    i, cumdel, cumins = 0, 0, 0
    for A, B, marker in edits:
        while i < A:                      # 保留区 [i, A)：源行 + 净平移
            src_of.append(i)
            delta_of.append(cumdel - cumins)
            i += 1
        cumdel += B - i                   # [A, B) 全部删除
        i = B
        src_of.extend([None] * len(marker))   # marker 行：无源、不旋转
        delta_of.extend([0] * len(marker))
        cumins += len(marker)
    while i < orig_len:
        src_of.append(i)
        delta_of.append(cumdel - cumins)
        i += 1
    return src_of, delta_of
```

**逐行**——这是整个手术的数学心脏，三个输出量：
- `edits` 先排序：**要求 span 互不重叠**（多段删除的合并手术前提；
  `_do_surgery` 里有 assert）；
- 一次游走 `i` 扫过原流，三个累计量：
  - `src_of[p]`：紧凑流第 p 个 token 的**源位置**——行级拷贝的寻址表
    （worker 按"绝对源 token 号"找源页/行）；
  - `delta_of[p]`：该 token 相对原位置的**净平移** = 前面的累计删除
    − 累计插入。K 的 RoPE 维按位置编码——token 左移了 Δ，位置编码
    就老了 Δ，要转 R(−Δ) 把它转成新位置的编码；
  - `None` 行 = marker（墓碑文本，替换语义）——无源可拷（内容是新的，
    必须重算 = 洞块）且不旋转（没有"原来的位置"）；
- **为什么是"净平移"而不是逐段旋转**：两段删除 Δ₁、Δ₂ 对同一行的
  效果 = R(−Δ₁)·R(−Δ₂) = R(−(Δ₁+Δ₂))（旋转是阿贝尔群，乘法可
  交换）——所以一段行做**一次**复合旋转即可，合并手术与逐段手术
  数学等价（这是 delete_spans 单次 RPC 替代 N 次的依据）。

```python
def _build_compact(orig_ids, edits):
    out, pos = [], 0
    for A, B, marker in edits:
        out.extend(orig_ids[pos:A])
        out.extend(marker or ())
        pos = B
    out.extend(orig_ids[pos:])
    return out
```

- 紧凑流 C 的构造，游走方式与 `_compact_map` 严格一致（同一循环
  结构 → `len(C) == len(src_of)` 由 assert 保证）。

```python
def _make_hasher_shim(token_ids):
    return SimpleNamespace(
        block_hashes=[], all_token_ids=list(token_ids),
        num_tokens=len(token_ids), mm_features=None, mm_hashes=None,
        mm_positions=None, mm_items=None, lora_request=None, cache_salt=None,
        prompt_embeds=None)
```

- vLLM 的 `request_block_hasher(request)` 算的是**链式块哈希**（第 j
  块的哈希 = f(第 j−1 块哈希, 本块 token)）——这是前缀命中的根基，
  **必须复用上游实现**而不是自己写哈希（否则同一前缀两种哈希值，
  命中永不交叉）；
- shim 把裸 token 流包装成 hasher 需要的 Request 最小形态：
  `block_hashes=[]` 表示"从零算"，多模态/LoRA 字段全 None（手术
  场景纯文本）。

### §2.2 `KVCacheEditor.__init__`（运行时结构推导）

```python
        self._mkkey = make_block_hash_with_group_id
        self.core = core
        self.kcm = core.scheduler.kv_cache_manager
        self.bp = self.kcm.block_pool
        self.hasher = core.request_block_hasher
        self.mex = core.model_executor
        groups = self.kcm.kv_cache_config.kv_cache_groups
        self.bs = groups[0].kv_cache_spec.block_size
        self.fa_group_id = None
        self.fa_layers = []
        self.mamba_groups = []  # [(group_id, [layer_idx...])]
        for gid, g in enumerate(groups):
            idxs = [int(n.split(".layers.")[1].split(".")[0])
                    for n in g.layer_names]
            if isinstance(g.kv_cache_spec, FullAttentionSpec):
                self.fa_group_id, self.fa_layers = gid, idxs
            elif isinstance(g.kv_cache_spec, MambaSpec):
                self.mamba_groups.append((gid, idxs))
```

**逐行**——构造即自省，一切结构从运行时配置推导：
- `self.bs = groups[0].kv_cache_spec.block_size`：块大小（910 上 1536、
  310P 上 896）——**不硬编码**（B3/B4/310P 通吃的第 1 条红线）；
- 遍历 kv_cache_groups 分拣两类层：**FullAttentionSpec**（块状 KV，
  行拷贝可编辑）与 **MambaSpec**（状态槽，只能整槽拷贝）。Qwen3.6
  是混合架构：48 个 GDN 层 + 16 个 full-attn 层——**两类都要处理，
  这是与纯 transformer 最大的差异**；
- layer 名字串解析出层号（`model.layers.N.self_attn...` → N）——
  worker 侧张量按层号索引；
- `self.hasher = core.request_block_hasher`：§1.5 校验过非 None。

```python
    def chain_hashes(self, token_ids):
        return self.hasher(_make_hasher_shim(token_ids))

    def cached_block(self, h, gid):
        blk = self.bp.get_cached_block(h, [gid])
        return blk[0] if blk else None
```

- `chain_hashes`：token 流 → 链式块哈希列表（每完整块一个）。
  **手术侧与 prefill 侧用同一个 hasher、同一个 shim 构造** → 紧凑
  链的哈希与"客户端真的发这条短 prompt"时的哈希**逐位相同**——
  下一轮 prefill 才查得到手术注册的块（删除后命中的哈希学根基）。

### §2.3 `_do_surgery`（手术规划主函数，逐行最重）

```python
    def _do_surgery(self, orig_ids, spans, skip_blocks=0, markers=None):
        bs = self.bs
        spans = sorted(spans)
        for A, B in spans:
            assert 0 < A < B <= len(orig_ids), f"bad span {(A, B)}"
        markers = list(markers) if markers else [None] * len(spans)
        if len(markers) != len(spans):
            raise ValueError("markers/spans length mismatch")
        edits = []
        for (A, B), m in sorted(zip(spans, markers), key=lambda p: p[0]):
            edits.append((A, B, [int(x) for x in m] if m else []))
```

- 入参校验全部**前置**：span 排序 + 边界 assert（A>0：位置 0 是
  `<|im_start|>` 序列头，删它必然毁模板）、标记数对齐。规划阶段
  错误**绝不带进张量操作**（NPU 上炸 mid-flight 不可诊断）。

```python
        src_of, delta_of = _compact_map(len(orig_ids), edits)
        C = _build_compact(orig_ids, edits)
        assert len(C) == len(src_of)
        deleted_tokens = sum(B - A for A, B, _ in edits)
        marker_tokens = sum(len(mk) for _, _, mk in edits)
        h_orig = self.chain_hashes(orig_ids)
        h_C = self.chain_hashes(C)
        F_orig, F_C = len(h_orig), len(h_C)
```

- 紧凑流 + 双侧哈希：**原链哈希**（找源块用）与**紧凑链哈希**
  （注册新块用）。`F_orig/F_C` = 两侧的完整块数。

```python
        def _blk_cached(j):
            return self.bp.cached_block_hash_to_block.get_one_block(
                self._mkkey(h_C[j], self.fa_group_id)) is not None

        # 洞块：块内含 marker token（新内容）→ 不可行级注入，需 mini-prefill
        hole_js = set()
        for j in range(F_C):
            lo, hi = j * bs, min((j + 1) * bs, len(C))
            if any(src_of[p] is None for p in range(lo, hi)):
                hole_js.add(j)
```

- `_blk_cached`：紧凑链第 j 块**是否已在**前缀缓存——幂等删除/部分
  LRU 残留时的复用判据（见下）；
- 洞块判定：块内任一位置无源（marker 行）→ 该块含新内容，**行拷贝
  拼不出来**（新 token 的 KV 只能前向计算产生）→ 交给 API 侧
  mini-prefill。**纯删除场景 marker 恒空 → 洞块恒空**。

```python
        # 源块定位（full-attn 组）：止于连续可用前缀。
        src_block_ids = []
        avail = 0
        for k in range(F_orig):
            blk = self.cached_block(h_orig[k], self.fa_group_id)
            if blk is None:
                break
            src_block_ids.append(blk.block_id)
            avail += 1
        if avail == 0:
            raise RuntimeError("original chain fully evicted; nothing to operate on")
```

- **avail = 源链的连续可用块深度**：从第 0 块起逐块查缓存，断在哪
  就是哪。原链的块是本请求 prefill 时注册的——通常全在；但**尾部
  部分块不进哈希表**（vLLM 只哈希完整块）、或被 LRU 逐出——avail
  可能 < F_orig；
- `avail == 0` 显式报错：原链一块都不在（比如 reset 之后、或链早已
  被逐出）→ 手术无对象。**这正是"测试数据不足 2 块会假故障"的
  引擎侧真相**：不足一块的链 F_orig=0 → avail=0。

```python
        copies, reg, new_blocks = [], [], []
        injected_j = []
        start_j = edits[0][0] // bs
        for j in range(start_j + skip_blocks, F_C):
            if _blk_cached(j):
                continue  # 已缓存 → 复用（含幂等墓碑的洞块），无需注入
            if j in hole_js:
                continue  # 洞块 → 跳过注入，继续评估更深块
            src_abs, dst_rows, deltas = [], [], []
            ok = True
            for p in range(j * bs, (j + 1) * bs):
                sp = src_of[p]
                if sp >= avail * bs:
                    ok = False
                    break
                src_abs.append(sp)
                dst_rows.append(p % bs)
                deltas.append(delta_of[p])
            if not ok:
                break
            blk = self.bp.get_new_blocks(1)[0]
            copies.append({"dst_block": blk.block_id,
                           "src_abs": src_abs,
                           "dst_rows": dst_rows,
                           "deltas": deltas})
            new_blocks.append(blk)
            reg.append((self._mkkey(h_C[j], self.fa_group_id), blk,
                        (j + 1) * bs))
            injected_j.append(j)
```

**逐行**——行级注入计划（手术的核心循环）：
- `start_j = edits[0][0] // bs`：第一个编辑点所在的块——**更浅的块
  与原链逐字节相同**（编辑在它们右边），原块直接可用（哈希已注册），
  从 start_j 开始才有活干；
- 三个 continue/break 分支：
  1. `_blk_cached(j)`：紧凑块已在缓存（重复手术/上次手术注入过）
     → **复用不重注**（幂等；也避免同哈希双块冲突）；
  2. 洞块：跳过（mini-prefill 的活）；
  3. `sp >= avail * bs`：本块的某个源行落在**源链的不可用区**
     （部分块/被逐出）→ `break`——**注入深度止于 avail**，更深的
     紧凑块全部放弃（下一轮 prefill 重算这些段——AMORTIZE 语义的
     引擎侧来源）；
- 每个可注入的紧凑块分配**一个新物理块** `get_new_blocks(1)`，把
  逐行计划（src_abs 绝对源 token / dst_rows 块内行号 / deltas 旋转
  量）交给 worker 拷贝；
- `reg.append((hash, blk, (j+1)*bs))`：待注册表——哈希用紧凑链第 j
  块的链式哈希（下一轮 prefill 才查得到），num_tokens 用累计值
  （对齐 `BlockPool.cache_full_blocks` 的 num_hash_tokens 语义）；
- **块内行循环的数学**：紧凑流块内位置 p → 源 `src_of[p]`，块的
  内容 = 原链若干行的拼接（可能来自**两个**源块——接缝块天然支持，
  因为寻址按绝对 token 号而不是按块号）。

```python
        pending_holes = sorted(
            j for j in hole_js
            if j >= start_j + skip_blocks and not _blk_cached(j))
```

- 待补洞 = 未缓存的洞块（已缓存的洞是幂等重复，mini-prefill 都不用）。

```python
        if injected_j:
            j_deep = max(injected_j)      # C' 侧最深注入块（必非洞块）
        elif skip_blocks == 0 and F_C > 0:
            j_deep = next((j for j in range(F_C - 1, -1, -1)
                           if j not in hole_js), None)
        else:
            j_deep = None
```

- **残影锚点选择**：有注入取最深注入块；无注入（全复用/全洞/纯前缀
  兜底）取最深非洞块；W 窗口模式干脆 None（mini-prefill 自己会注册
  快照）。为什么要"最深"——mamba 状态越深，对紧凑链前缀的近似越好。

```python
        mamba_specs = []
        if j_deep is not None:
            for gid, layer_idxs in self.mamba_groups:
                mkey = self._mkkey(h_C[j_deep], gid)
                if self.bp.cached_block_hash_to_block.get_one_block(mkey) is not None:
                    continue  # 快照已缓存 → 复用
                src_blk = None
                for k in range(F_orig - 1, -1, -1):
                    src_blk = self.cached_block(h_orig[k], gid)
                    if src_blk is not None:
                        break
                if src_blk is None:
                    if copies:
                        raise RuntimeError(f"mamba state block missing (g{gid})")
                    continue  # 纯前缀兜底路径：无源可拷则放弃注册（降级不报错）
                dst = self.bp.get_new_blocks(1)[0]
                mamba_specs.append({"layer_indices": layer_idxs,
                                    "src_slot": src_blk.block_id,
                                    "dst_slot": dst.block_id})
                new_blocks.append(dst)
                reg.append((mkey, dst, (j_deep + 1) * bs))
```

**逐行**——**mamba 残影**（混合架构命门）：
- **问题**：hybrid 前缀命中被 mamba 门控——链上任何 mamba 状态都没
  有的话，下一请求**零命中**（只有 attention 块没有状态读不出连贯
  序列）。而 mamba 状态（conv+ssm）是**整段历史的压缩摘要**，删除
  任何 token 后它就"错"了——无法行级编辑；
- **解法（残影）**：拷一个**旧链最深可用**的 mamba 快照过来，挂在
  紧凑链 j_deep 边界的哈希上。这个状态"见过"被删内容——是**近似**
  而非精确。近似性说明：① 它只在 j_deep 边界处被读取（下一 prefill
  从最深命中边界取状态续算）；② 删除的内容本就要"假装不存在"，状态
  对其无记忆反而符合语义直觉；③ 实测精度无损（回放 A/B 臂 + 大重算
  轮匹配率一致），理论分析见第 4 讲；
- `快照已缓存 → 复用`：幂等；
- 源选择**深者优先**（F_orig-1 倒着找）：多次手术后当前链末块未必
  注册（上次手术注入深度受限），取最深可用的；
- `src_blk is None` 双分支：有 attention 拷贝却没状态源 → 自相矛盾
  报错（attention 块在状态却不在，BlockPool 出了问题）；纯前缀
  兜底路径（没有 copies）→ 静默放弃注册（降级：下一轮 mamba 不
  命中，prefill 自会建状态）。

```python
        if not copies and not mamba_specs:
            self.bp.free_blocks(new_blocks)
            depth = self._chain_depth(h_C, F_C)
            return {..., "blocks_injected": 0, "already_cached": not pending_holes,
                    ...}
```

- **全缓存早退**：紧凑链块全在缓存（幂等删除第二轮）且无需 mamba
  → 不做任何张量操作直接回执。`free_blocks(new_blocks)` 归还刚才
  （其实没消耗的）分配。

```python
        spec = {"delta": len(orig_ids) - len(C),
                "block_size": bs,
                "src_blocks": src_block_ids,
                "full_attn": {"layer_indices": self.fa_layers,
                              "copies": copies},
                "mamba": {"groups": mamba_specs}}
        results = self.mex.collective_rpc(
            "cache_edit_surgery", args=(json.dumps(spec),))
        verify = None
        for r in (results if isinstance(results, list) else [results]):
            d = json.loads(r)
            if d.get("status") != "ok":
                raise RuntimeError(f"worker surgery failed: {r}")
            verify = d.get("verify", verify)
```

- **worker RPC spec**：`delta`（总平移量，回执用）、`src_blocks`
  （链块号→物理块号映射表——**物理块号 ≠ 链上第 k 块**，分配顺序
  决定，worker 侧必须查表）、`copies`（行级计划）、mamba 槽对；
- `collective_rpc`：广播到**每个 TP rank**——每个 rank 持有全序列
  的 KV 分片（层间切分），各自对自己的层做同样寻址的拷贝；
- 任一 rank 失败 → raise（调用方 API 层转 edit_errors）。

```python
        for key, blk, nt in reg:
            blk.set_block_hash(key, nt)
            self.bp.cached_block_hash_to_block.insert(key, blk)
        self.bp.free_blocks(new_blocks)
        depth = self._chain_depth(h_C, F_C)
        return {
            "cache_deleted_input_tokens": deleted_tokens, ...
            "compact_ids": C, "spans": spans,
            "compact_full_blocks": F_C, "cached_full_blocks": depth,
            "hole_blocks": pending_holes, ...}
```

- **注册 + 释放**：`set_block_hash(key, nt)` 打标记后插入
  `cached_block_hash_to_block`（下一轮 prefill 的查表结构）；
  `free_blocks(new_blocks)` 把刚分配的块**释放为可逐出态**——vLLM
  语义：有哈希的 free 块进 evictable 队列，既是缓存也可被新负载
  回收——手术结果与正常 prefill 的块**生命周期完全一致**（不搞
  特殊 pin，不破坏 LRU 公平性）；
- **为什么注册无竞态**（注释原话）：UTILITY 在主循环线程串行执行，
  全程没有第二个注册者——不需要锁；
- 回执字段：`cached_full_blocks`（注入深度对账）= API 侧 repair
  判定的输入。

### §2.4 辅助与分发

`_chain_depth`（紧凑链已缓存的前缀深度，遇缺即止——回执对账用）；
`block_ids_of`（链→物理块号表，inspect 端点给 `test_edit_blocks`
看块数用）；`uncache`（把链的全部哈希弹出——块回普通 free 态，
张量保留——verify 端点做 B 侧冷启动用）；`handle`（op 分发：
probe 带 worker 布局探针 / delete_span|delete_spans 包 status+
surgery_ms / inspect / uncache / reset_cache → `bp.reset_prefix_cache()`）。

---

## §3 `vllm_ascend/worker/cache_edit_ops.py` —— worker 张量手术

### §3.1 常量与推导

```python
_DEFAULT_THETA = 1e7
_DEFAULT_ROTARY_DIM = 64      # partial RoPE：仅前 64/256 维携带位置
_SURGERY_BATCH = int(os.environ.get("CACHE_EDIT_SURGERY_BATCH", "0"))
_ROPE_CFG_CACHE = {}
```

- **partial RoPE** 是本型号的隐蔽陷阱：Qwen3.6 只有 K 的前 64 维
  （共 256）是位置维——旋转只动这 64 维，**其余 192 维原样拷**。
  `rotary_dim` 错了整条链的位置编码全毁；
- `_SURGERY_BATCH`：行级 gather/scatter 分批，控 NPU 临存峰值（0 =
  不分批——行数以万计的手术实测无需分）。

```python
def _rope_cfg(worker):
    ...theta/rotary_dim 从 model config 逐级推导（rope_theta/
    rotary_dim），失败回退默认值 + warning 一次...
```

- **上游化红线**：模型常数不硬编码。推导链
  `vllm_config.model_config.hf_config.text_config.rope_theta` 跨
  版本脆弱——所以 try/except + 回退（对 Qwen3.6-27B 恒正确）+
  cache（每 worker 一次）。

`_iter_kv` / `cache_edit_probe`：探针把各 rank 的 kv_caches 形状/
dtype 汇报给 health 端点——**部署第一诊断命令**（B3 见
`[18900,128,1,256]`、TP=2 见 `[6084,128,2,256]`、310P 见 NZ 形态）。
`_inv_freq`：RoPE 逆频率表（fp32、每进程缓存一次）。

### §3.2 `_fa_layout`（布局自适应）

```python
    shape = tuple(int(x) for x in K0.shape)
    nz = False
    if len(shape) == 4 and shape[3] == 16 and bs % shape[2] == 0:
        nz = True                                 # 310P NZ: [pages, dim/16, rows, 16]
        page_rows = shape[2]
    elif len(shape) == 4 and shape[2] >= 1 and shape[3] > 16:
        page_rows = shape[1]          # 910 家族: [pages, rows, kv_heads, dim]
    else:
        raise RuntimeError(f"unsupported K layout {shape} ...")
    if page_rows <= 0 or bs % page_rows != 0:
        raise RuntimeError(f"layout mismatch: block_size {bs} not divisible ...")
    return page_rows, max(1, bs // page_rows), nz
```

**逐行**——同一份拷贝内核跑三种物理布局，靠这一个函数翻译：
- **判型顺序**：NZ 先判（尾维恒 16 是 310P 分块格式的指纹），910
  家族后判（`shape[2]` 是每 rank KV 头数：TP=4→1、TP=2→2，尾维是
  head_dim 恒 >16，两分支互斥）；
- 输出三元组：`page_rows`（每子页行数=token 数）+
  `pages_per_block`（每块子页数，910 pip 构建是 12：128 行 kernel
  子页）+ `nz` 旗标。物理寻址通式：
  `flat_page = 物理块 × ppb + off//page_rows`，`row = off%page_rows`；
- **判不出就报错**（带 health 指引）：宁可拒绝也不猜——猜错 = 在
  错误坐标上拷贝 = 损坏 KV 不可检测。TP=2 首次启用时的
  `unsupported K layout (6084,128,2,256)` 就是这个 else 兜住了
  （那时还没有多头分支）。

### §3.3 `_preflight`（CPU 侧边界预检）

```python
        row_bound = K0.shape[2] if nz else K0.shape[1]   # token 轴
        if max(mx_sr, mx_dr) >= row_bound:
            errs.append(f"full-attn row OOB: ...")
    if errs:
        raise RuntimeError("cache_edit_surgery PREFLIGHT FAILED (host-side "
                           f"layout/bounds check): {errs} | diag={...}")
```

- **任何索引送上 NPU 前先在 CPU 验边界**（页越界/行越界/块映射
  非法）。为什么：vector core 越界崩溃是**异步炸**（报错在后续
  无关 prefill 上，栈都不对）——310P 排障时 EH0012 那种"半夜鬼
  故事"的教训。preflight 让错误在投递前变成带 diag 的明确异常。

### §3.4 `cache_edit_surgery`（张量手术逐行）

```python
    mr = worker.model_runner
    theta, rotary_dim = _rope_cfg(worker)
    delta = spec["delta"]
    bs = spec.get("block_size", 1536)
    src_blocks = spec["src_blocks"]  # 链块号 → 物理块号（分配顺序决定）

    fa = spec.get("full_attn")
    if fa and fa.get("copies"):
        page_rows, pages_per_block, nz = _fa_layout(worker, fa, bs)
    else:
        page_rows, pages_per_block, nz = 128, max(1, bs // 128), False
    _preflight(worker, spec, src_blocks, bs, page_rows, pages_per_block, nz)

    def _phys_page(src_abs_val):
        """绝对源 token 号 → (物理页, 行)。链块号经 src_blocks 映射。"""
        chain_blk, off = divmod(int(src_abs_val), bs)
        phys = src_blocks[chain_blk]
        return (phys * pages_per_block + off // page_rows,
                off % page_rows)
```

- 布局只在**有活干**时推导（纯 mamba 手术用不着 FA 布局）；
- `_phys_page`：行计划的**物理寻址**——绝对 token 号 ÷ 块大小 =
  （链块号, 块内偏移），链块号查 `src_blocks` 表换物理块号，再
  按布局拆（页, 行）。**物理块号 ≠ 链上第 k 块**（分配顺序决定）
  ——这张表就是引擎侧为什么必须传 `src_blocks` 的原因。

```python
    if fa:
        for li in fa["layer_indices"]:
            K, V = mr.kv_caches[li][0], mr.kv_caches[li][1]
            # 批量化：合并本层全部 copies 的行计划，一次 gather→rotate→scatter
            #（新块彼此互不相交、源块只读，批量无读写冲突）
            s_pages, s_rows, d_pages, d_rows, deltas = [], [], [], [], []
            for c in fa["copies"]:
                db = c["dst_block"] * pages_per_block
                for sp, dr, dlt in zip(c["src_abs"], c["dst_rows"],
                                       c["deltas"]):
                    spg, srw = _phys_page(sp)
                    s_pages.append(spg); s_rows.append(srw)
                    d_pages.append(db + dr // page_rows)
                    d_rows.append(dr % page_rows)
                    deltas.append(dlt)
```

- 展开成**五列平行的行计划**（源页/源行/目标页/目标行/旋转量）——
  批量化理由：一次 `index_select`/高级索引拉全部行，比逐行循环快
  一个数量级；无冲突理由：目标块互不相交、源块只读。

```python
                if nz:
                    # 310P NZ：……展平单轴 index_select/index_copy_……
                    a16, pr, s3 = K.shape[1], K.shape[2], K.shape[3]
                    K2 = K.view(-1, s3); V2 = V.view(-1, s3)
                    ar = torch.arange(a16, device=K.device)
                    sf = ((s_page[sl].unsqueeze(1) + ar.unsqueeze(0)) * pr
                          + s_row[sl].unsqueeze(1)).reshape(-1)
                    df = ...
                    V2.index_copy_(0, df, V2.index_select(0, sf))
                    k2d = K2.index_select(0, sf).reshape(
                        -1, a16 * s3).to(torch.float32)
```

- **NZ 路径为什么要绕**：非相邻高级索引（`K[p, :, t, :]`）在
  torch_npu 2.10（310P）触发**未注册流算子**——
  `aclrtAllocatorGetByStream` 报 stream 未注册，且**异步**炸在后续
  无关请求的 ReshapeCacheOperation 上。解法：把
  `(page, a, token)` 三坐标折叠成单轴下标
  `(p*a16+a)*pr+t`，用注册算子族的 `index_select/index_copy_`——
  与 910 路径同族。这就是逐行 09 里"三段二分定位"修的那个坑。

```python
                else:
                    # 910 家族（含多 KV 头：TP=4 → H=1、TP=2 → H=2）：
                    # 行向量 = 头维拼接，[p, r] 切片取整行（H=1 时与旧
                    # [p, r, 0] 索引等价）；旋转角仅依赖 token 位置 →
                    # 各头同角，按 [m*H, dim] 展平逐行旋转
                    H = int(K.shape[2])
                    V[d_page[sl], d_row[sl]] = V[s_page[sl], s_row[sl]]
                    k3 = K[s_page[sl], s_row[sl]]             # [m, H, dim]
                    m2 = k3.shape[0]
                    k2d = k3.reshape(m2 * H, -1).to(torch.float32)  # [m*H, dim]
                    d2 = (dlt_t[sl].unsqueeze(1).expand(m2, H)
                          .reshape(-1).float())               # [m*H]
```

- **910 家族路径**（逐行 10 §8.2 详讲过，这里给全文定位）：V 整行
  拷贝（`[p, r]` 邻接高级索引取该 token 全部 KV = H×dim 连续切片，
  H=1 时与旧 `[p, r, 0]` 语义等价——**新路径是旧路径的泛化，不是
  第二条路径**）；K 同样取整行后展平成 [m×H, dim] 准备旋转。

```python
                d = dlt_t[sl]
                if bool((d != 0).any()):
                    half = rotary_dim // 2
                    inv = _inv_freq(worker, K.device)
                    ang = (-d2[:, None]) * inv[None, :]  # [m2, half]
                    c = torch.cos(ang); s = torch.sin(ang)
                    x1, x2 = k2d[:, :half], k2d[:, half:rotary_dim]
                    x1n = x1 * c - x2 * s
                    x2n = x1 * s + x2 * c
                    k2d = torch.cat([x1n, x2n, k2d[:, rotary_dim:]], dim=-1)
                if nz:
                    K2.index_copy_(0, df, k2d.to(K.dtype).reshape(-1, s3))
                else:
                    K[d_page[sl], d_row[sl]] = \
                        k2d.to(K.dtype).reshape(m2, H, -1)
```

**逐行**——**RoPE 旋转 R(−Δ)**（删除的物理意义所在）：
- `if (d != 0).any()`：编辑点左边的行 Δ=0 → `ang=0` → cos=1/sin=0
  → 恒等——**数学上自动跳过**，但仍省一次三角函数开销（按批判断）；
- `ang = (−Δ)·inv_freq`：token 左移了 Δ 位，它的位置编码老了 Δ
  ——旋转矩阵 R(−Δ) 把编码转回"新位置"应有的值。**K 才转**（只有
  K 携带位置编码；V 无位置语义原样拷）；
- NeoX 半分配对：`x1 = 前 half 维`、`x2 = rotary 维的后 half`，
  旋转 = `[x1·cos − x2·sin, x1·sin + x2·cos]`——与模型 prefill
  时的旋转实现**逐位一致**（不一致 = 命中后注意力算错位置）；
- `k2d[:, rotary_dim:]`：**partial RoPE 的后 192 维原样保留**——
  这一片不转、只随行搬运；
- fp32 中转：bf16 直接算三角函数精度不够（与 prefill 的数值路径
  对齐要求）；
- 散回：按批 `index_copy_`（NZ）或高级索引赋值（910），cast 回
  原生 dtype。

```python
    mb = spec.get("mamba")
    if mb:
        for g in mb["groups"]:
            src, dst = g["src_slot"], g["dst_slot"]
            for li in g["layer_indices"]:
                conv, ssm = mr.kv_caches[li][0], mr.kv_caches[li][1]
                conv[dst].copy_(conv[src])
                ssm[dst].copy_(ssm[src])
    torch.npu.synchronize()
```

- **mamba 整槽拷贝**（残影的 worker 侧）：conv [num_blocks,3,2560]/
  ssm [num_blocks,12,128,128] 按槽号（= group 的 block_id）整槽
  clone——不能编辑（状态是全历史压缩摘要），拷旧近似（§2.3 残影
  分析）；
- `npu.synchronize()`：collective_rpc 返回前必须同步——异步流上
  的拷贝没落定就返回，EngineCore 会读到旧值。

```python
    # ---- 写回自检（第一层，前缀行应逐位等于源行） ----
    verify = {"checked": 0, "mismatch": 0}
    if fa and fa["copies"]:
        ...对第一个 copy 的前 64 行逐位对拍 K 的 dst vs src...
                if diff > 0.01:
                    verify["mismatch"] += 1
```

- **运行期抽样自检**：拷完立刻抽 64 行读回来对拍（Δ=0 的前缀行
  应逐位相等；>0.01 的容差吸收 bf16 的表示误差）。mismatch 计数进
  回执 verify 字段——不阻断（单个 rank 的抽样没对上可能是更深层的
  问题，交给上层决定），但可观测。

### §3.5 `cache_edit_snapshot/compare/sample`（验证辅助）

三件套：snapshot 克隆指定逻辑块的 K/V（内存中），compare 与当前值
逐位对账（接缝行前缀侧/后缀侧分开统计 bad 数），sample 抽取块行做
人工检查。**仅测试用**（`test_invasive.sh` 的手术前后 K/V 对账），
生产路径不经过。

---

## §4 API 侧包速览（全量逐行见逐行 10）

| 文件 | 角色 | 与引擎侧的接口面 |
|---|---|---|
| `__init__.py` | 门禁单一来源（`API_ENABLED`） | 决定 ops 路由是否挂载（§1.1） |
| `protocol.py` 哨兵 | 退役字段显式化 | 分流判据的输入 |
| `flow.py` | 主管线：三态分类→追平→先答后删→写透 | **§⑥ 的 payload 构造者**（delete_spans 的 ids/spans）+ **§⑨ 回执的消费者**（compact_ids/hole_blocks） |
| `materialize.py` | 标记扫描/归一化/物化/段定位 | 给 flow 提供 span 的**字符坐标**；`_TokenIndexer` 转成 token 坐标 |
| `state.py` | 实例内（链, 本地记录） | 链 = §6 手术的 `orig_ids` 来源 |
| `ledger.py` | 共享删除真相（memory/http/redis） | 不接触引擎——纯 API 层状态 |
| `api.py` | ops 端点 | probe/inspect/uncache/reset_cache 的 HTTP 面 |

**一句话接口面**：API 侧只对引擎说四种话（probe / delete_spans /
inspect / reset_cache——都是纯 dict 经 UTILITY），引擎只回纯 dict
回执。**引擎不知道会话、标记、账本为何物**——它是纯 token 级
"在这条链上删这些 span"的机器。这个分层是多实例状态机全在 API 层
的前提（第 10 讲分叉分析的根基）。

---

## §5 三个专题

### §5.1 为什么 UTILITY 通道天然安全（不用锁）

vLLM v1 EngineCore 是**单线程事件循环**：step（调度+执行）与
UTILITY 帧处理交替进行，互不重叠。因此：
- 手术执行时调度器不可能同时在读/写块表（**互斥免费**）；
- 注册（set_block_hash+insert）与 prefill 的注册不可能并发
  （**无竞态**，§2.3 注释原话的依据）；
- 手术不会"插入"正在运行的 step 中间（**免空闲**）——最坏在当前
  step 结束后立即执行（延迟毫秒级，实测 surgery_ms 0.3-750ms）。
插件时代的 ZMQ 侧信道要 `post_step` 排空 + 与调度器抢时序——UTILITY
把这些全部消掉，这就是"侵入式反而更简单"的论证。

### §5.2 手术数学小结

1. **净平移旋转**：删除 Δ 后行 p 左移，K 的 RoPE 前缀维转 R(−Δ)
   补偿位置编码；多段复合 R(−ΣΔ)（阿贝尔群可交换）→ 合并手术与
   逐段手术等价；
2. **partial RoPE**：只转前 rotary_dim 维（64/256），其余原样；
3. **mamba 残影**：状态不可编辑（全历史摘要），整槽拷旧近似——
   近似性由"删除语义本就要遗忘该内容"+ 实测精度对拍双背书。

### §5.3 生命周期与回收

- 手术分配的新块：注册哈希后 `free_blocks` → **evictable 队列**——
  与正常 prefill 块同生命周期，LRU 公平回收；
- 旧链块：**不主动 uncache**——留在缓存里作为可逐出条目（其它并发
  请求可能还在命中它；正确性由链注册表指向紧凑链保证）。显存收益
  = 会话稳态占用变小 + 旧块可回收（`test_edit_blocks` 看到的
  4→1）。

---

## §6 不变式与验证对照

| 不变式 | 本文中位置 | 验证 |
|---|---|---|
| 哈希同源（手术侧==prefill 侧） | §2.2 `chain_hashes`/§2.1 shim | 探针 P2 命中 12288、S3b 恢复命中 |
| 注入止于 avail（AMORTIZE） | §2.3 `sp >= avail*bs → break` | B 臂摊销尖峰 2-13K 后 1-2 轮恢复 |
| K 转前缀维/V 原样/partial RoPE | §3.4 旋转段 | A/B 臂精度与大重算轮一致 |
| 残影不阻断 | §2.3 `src_blk is None → continue` | （降级路径）M5 停机自愈 |
| 物理寻址经 src_blocks 表 | §3.4 `_phys_page` | M1 T4 追平后命中 1536 |
| 布局判不出即拒绝 | §3.2 else raise | TP=2 bring-up 实测触发过 |
| 张量手术同步后才返回 | §3.4 `npu.synchronize` | verify 自检 0 mismatch |
| 引擎零部署感知 | §4 接口面 | 多实例 M1-M5 25/25 |

## §7 带读路线图

第一遍（跑通）：DEPLOY.md 部署 → 冒烟 42 项 → 回看 §0 总图对号。
第二遍（读引擎）：§1.5-1.7（通道）→ §2.1（代数）→ §2.3（规划）→
§3.4（张量）——按一次请求的时序读。
第三遍（读 API）：第 10 讲 → 逐行 10 → 回到本文 §4 对接口面。
第四遍（验证数学）：拿 `deploy/probe_posthit.py` 的实测数字（链
24817→删 11590→紧凑 13227→下轮命中 12288）逐段对账 §2/§3 的每个
输出量。
