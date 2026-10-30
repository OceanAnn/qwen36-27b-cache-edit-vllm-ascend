# 逐行 14：API 边界三文件 —— 挂载 / 分流 / 协议字段（逐行注释版）

> **⚠️ 契约 v2 注记（purge-legacy-contract，2026-10-30）**：本文
> 所述协议字段块已收敛为**唯一扩展字段 `session_id`**——六个
> 历史字段（cache_labels/cache_edits/cache_edit_id/window_blocks/
> tombstone/defer）全部退役：不再声明、不再识别、不再 400
> （携带旧字段验证通过、语义忽略，不构成托管信号；实测 pydantic
> `extra='allow'`）。分流判据同步收敛为「session_id 存在，或消息
> 携带 cache_control 标记（任意取值——非法值也要进托管路径显式
> 400）」；标记值改为对象 `{"type": "delete"}`。挂载
> （api_server/api_router）零变化。


> 本篇覆盖 3 个**改文件**的插入 hunk（共 +58 行）。它们都在 HTTP 入口层，
> 自身几乎不含业务逻辑——职责只有一个：**把带 cache-edit 扩展的请求从
> 原生 vLLM 路径上"摘出来"，交给 `cache_edit` 包**；其余请求 100% 原生。
>
> 行号为 `overlay/vllm/vllm/...` 下文件的真实行号。改文件只讲 hunk 及
> 其紧邻上下文（其余为上游原代码）；新文件（逐行 15~20）从头讲到尾。

---

## §1 `entrypoints/openai/api_server.py`（+14 行）—— 运维路由的按需挂载

**位置**：`build_app(args)` 函数内，紧随上游的 serve 路由注册之后。
`build_app` 是 vLLM OpenAI 兼容服务的 FastAPI 应用工厂——`vllm serve`
启动时构造全部路由表就在这里。我们在路由表里插入自己的运维端点。

```python
L182  from vllm.entrypoints.serve import register_vllm_serve_api_routers
     # ← 上游原行：导入 serve 路由组的统一注册器（/v1/chat/completions 等业务端点在更下游挂）
 
L184  register_vllm_serve_api_routers(app)
     # ← 上游原行：先把上游全部 serve 路由挂到 app 上——我们的 hunk 插在它后面
 
L186  # Cache Edit 运维/调试端点（cache-edit-invasive）：inspect/verify/
L187  # health/reset/refs + 410 桩。internal-only——仅 CACHE_EDIT_API=1 时
L188  # 挂载（默认不挂载，外部部署 404，见 cache_edit/__init__.py 开放范围）。
L189  # 命令走 app.state.engine_client 的 UTILITY 通道——engine_client 未
L190  # 就绪前挂载不影响（惰性使用）。
     # ← ↑ 5 行块注释 = 本 hunk 的"设计说明牌"：讲了三件事——挂哪些端点、
     #   为什么受门禁控制、为什么可以在启动早期挂载。逐条拆解：
     #   ① 端点清单 = inspect / verify / health / reset / refs + 两个 410 桩（见逐行18）；
     #   ② internal-only：CACHE_EDIT_API 默认 "0"（关），此时路由根本不注册，
     #     外部请求得到 FastAPI 的 404——比"注册了再在 handler 里拒绝"更强
     #     （不暴露端点存在性，也零路由开销）；
     #   ③ 挂载 ≠ 使用：端点 handler 里才取 app.state.engine_client 发命令，
     #     而 engine_client 在 lifespan 阶段才就绪——启动序上先挂路由没有问题
 
L191  from vllm.entrypoints.openai.cache_edit import API_ENABLED as _cache_edit_on
     # ← 从 cache_edit 包根导入总开关布尔，别名 _cache_edit_on。
     # ← API_ENABLED 在包 __init__ 里求值一次（读环境变量 CACHE_EDIT_API，
     #   =="1" 才 True）——import 时刻冻结，之后改环境变量不再生效（要重启）。
     # ← 为什么 import 放函数内而不是模块顶：① 不给未启用部署增加任何
     #   import 开销/失败面（cache_edit 包只在这里被拉起）；② 保持本 hunk
     #   对上游文件的侵入最小（删掉这 14 行即完全还原）
 
L193  if _cache_edit_on:
     # ← 门禁开（CACHE_EDIT_API=1）才进入挂载分支；关则整段跳过 = 404 语义
 
L194      from vllm.entrypoints.openai.cache_edit.api import (
L195          attach_router as register_cache_edit_api_router,
L196      )
         # ← 导入 api.py 的挂载函数并改名 register_cache_edit_api_router——
         #   命名刻意对齐本函数里其他路由注册器的取名惯例（register_*_api_router），
         #   hunk 读起来像上游原生代码。attach_router(app) 内部就是
         #   app.include_router(router)（vllm 0.25 的挂载惯例，见逐行18 §6）
 
L198      register_cache_edit_api_router(app)
         # ← 实际挂载：/v1/cache/* 与 /v1/cache_edits* 端点进入路由表。
         #   此后带这些路径的请求会命中我们的 handler；门禁关的部署连
         #   路由都不存在
 
L200  from vllm.entrypoints.openai.models.api_router import (   # ← 上游原行
L201      attach_router as register_models_api_router,          # ← 上游原行
L202  )                                                          # ← 上游原行
L204  register_models_api_router(app)                           # ← 上游原行
     # ↑ hunk 结束后上游继续挂 models 等路由——插入点选择在"业务路由已挂、
     #   其余路由未挂"的位置，纯粹是 diff 最小化的落点，无时序含义
```

**本 hunk 的设计要点**（为什么是这 14 行而不是别的）：
- **单一开关来源**：门禁布尔只从 `cache_edit/__init__.py` 读（`API_ENABLED`），
  `flow.handle_chat`（聊天分流拒绝）与这里（端点挂载）共用一个真值——
  结构上杜绝"聊天拒了但端点还挂着"的分裂态。
- **404 优于运行时拒绝**：不挂载让"接口存在"这个信息本身都不暴露，
  这是 internal-only 的最强形态。
- **回滚等价性**：整段删除后文件与上游逐字节一致（`overlay-pristine/`
  里存有原版可对拍）。

---

## §2 `entrypoints/openai/chat_completion/api_router.py`（+28 行）—— 请求分流

**位置**：`create_chat_completion` 路由函数内、上游拿到 chat handler 之后、
调用原生 `create_chat_completion` 之前。这是**每个** `/v1/chat/completions`
请求的必经之路——分流判据在这里做，决定请求走原生还是托管。

```python
L51  @with_cancellation          # ← 上游装饰器：客户端断开时自动取消请求
L52  @load_aware_call            # ← 上游装饰器：过载保护（负载高时拒绝新请求）
L53  async def create_chat_completion(request: ChatCompletionRequest, raw_request: Request):
     # ← 上游路由函数。request = 已通过 pydantic 校验的请求体（含 §3 的
     #   7 个扩展字段）；raw_request = 原始 FastAPI Request（取头/状态用）
L54      metrics_header_format = raw_request.headers.get(
L55          ENDPOINT_LOAD_METRICS_FORMAT_HEADER_LABEL, ""
L56      )
         # ← 上游原行：读负载指标响应头的格式要求（给最后的响应加 metrics 头用）
 
L57      handler = chat(raw_request)
         # ← 上游原行：按请求解析出的 handler（模型对应的 serving_chat 对象）。
         #   handler 里挂着 engine_client 与 renderer/tokenizer——我们的
         #   flow 正是从它俩拿到引擎通道和分词器（见逐行17 §5.1）
L58      if handler is None:
L59          raise NotImplementedError("The model does not support Chat Completions API")
         # ← 上游原行：模型不支持 chat 协议 → 501。我们的 hunk 必须插在
         #   这之后——托管路径同样需要一个能渲染/能生成的 handler
 
L61      # ---- Cache Edit 扩展字段分流（cache-edit-invasive）----
L62      # 带扩展字段的请求走 cache_edit 流程（渲染/打标/内联删除/手术回执），
L63      # 其余请求 100% 原生路径。返回值三态与 flow 契约对齐：
L64      #   dict → JSONResponse（含扩展 usage 字段，wire format 与插件版一致）
L65      #   StreamingResponse → 直通（SSE）
L66      #   _err dict → 4xx JSONResponse
         # ← ↑ 块注释讲清楚两件事：分流原则（其余请求零扰动）与
         #   handle_chat 的三种返回形态如何被消化——正文马上逐行兑现
 
L67      from vllm.entrypoints.openai.cache_edit import flow as _cache_edit_flow
         # ← 函数内导入 flow 模块（托管流程的全部实现，见逐行17）。
         # ← 与 §1 同理：不启用 cache-edit 的部署不为它付 import 成本；
         #   函数内 import 在 Python 里只执行一次（模块缓存），无逐请求开销
 
L69      if _cache_edit_flow.is_cache_edit_request(request):
         # ← 分流判据（定义见逐行17 §4.2）。True = 请求带了任一扩展信号：
         #   ① 7 个顶层扩展字段任一非默认（cache_edit_id/session_id/
         #     cache_labels/cache_edits/window_blocks/tombstone/defer）；
         #   ② 消息携带 cache_control 标记（在位删除指令）；
         #   ③ 消息携带退役的 text_id（必须显式 400，不能静默）。
         # ← False = 纯原生请求 → 整个 if 块跳过，直接落到 L89 原生路径，
         #   代价只有一次函数调用 + 一次字段扫描（微秒级）
 
L70          result = await _cache_edit_flow.handle_chat(handler, request,
L71                                                      raw_request)
             # ← 托管主入口（逐行17 §5.6）：门禁检查→契约校验→三态分类→
             #   追平→物化→生成→fresh 手术→注册/写账本→回执。
             # ← result 是一个"多态返回值"，接下来 8 行就是它的类型分派
 
L72          if isinstance(result, dict):
             # ← 第一形态：dict。又分两种——错误 dict（含 status_code 键）
             #   与成功响应 dict（完整 chat.completion JSON）
L73              if "status_code" in result:  # _err
                 # ← 错误 dict 的识别特征：_err() 构造时塞了 status_code 键
                 #   （见逐行17 §4.1）——400/500 等由此而来
L74                  return JSONResponse(content=result["error"],
L75                                      status_code=result["status_code"])
                 # ← 把 _err 的 error 体（{message,type,code}）作为响应体，
                 #   status_code 作为 HTTP 状态码返回。到此 4xx 闭环
 
L76              return JSONResponse(
L77                  content=result,
L78                  headers=metrics_header(metrics_header_format))
                 # ← 成功 dict：整个 dict 就是响应 JSON（含扩展 usage 字段：
                 #   cache_deleted_input_tokens / cache_marks / deleted 等，
                 #   wire format 与插件版逐字节一致——回放对拍的底气）。
                 #   metrics_header(...) 是上游辅助函数，按 L54 读到的格式
                 #   附加负载指标响应头（保持上游行为不缺斤短两）
 
L79          if isinstance(result, StreamingResponse):
L80              return result
             # ← 第二形态：流式响应对象（stream=true 时 handle_chat 返回
             #   starlette StreamingResponse，SSE 生成器在内部，见逐行17 §7）。
             #   直接透传——SSE 的帧由 flow 的生成器逐帧吐出
 
L81          # ErrorResponse（引擎错误形态兜底）
L82          if hasattr(result, "model_dump"):
             # ← 第三形态兜底：handle_chat 若返回 pydantic 模型（如上游的
             #   ErrorResponse），它有 model_dump 方法。正常流程不会走到
             #   这里——这是防御性分支，保证任何返回值都有确定归宿
L83              return JSONResponse(content=result.model_dump(),
L84                                  status_code=getattr(
L85                                      getattr(result, "error", None),
L86                                      "code", 500))
                 # ← 序列化 pydantic 错误体；状态码取 result.error.code，
                 #   两层 getattr 链中任一缺失都回落 500（不因兜底路径
                 #   自身炸掉）
 
L87          return JSONResponse(content={"error": repr(result)}, status_code=500)
             # ← 终极兜底：返回值既非 dict 非流非 pydantic（理论不可达）——
             #   repr 进 500，让诡异状态至少可见可诊断
 
L89      generator = await handler.create_chat_completion(request, raw_request)
         # ← 上游原行：**原生路径入口**。上面的 if 没拦下的请求从这里
         #   走完全上游逻辑——这就是"无扩展 → 100% 原生"的代码学保证：
         #   我们的代码在原生路径前只做了一次判据函数调用
 
L91      if isinstance(generator, ErrorResponse):   # ← 上游原行：原生路径自己的
L92          return JSONResponse(                   #   错误处理，与本 hunk 无关
```

**本 hunk 的设计要点**：
- **分流判据放在 handler 校验之后**：托管路径复用 handler 的 engine_client
  和 tokenizer，必须保证 handler 可用。
- **退役字段也触发分流**（判据含 `cache_edits/window_blocks/tombstone/defer`）：
  老客户端带旧字段请求若走原生会被静默忽略——客户端误以为删除已生效是
  最危险状态。这是多实例验收抓出的真 bug 修复（负向 14/14 的由来）。
- **wire format 兼容**：成功 dict 直接就是插件版响应的字段结构，回放
  A/B 两臂可逐字段对拍。

---

## §3 `entrypoints/openai/chat_completion/protocol.py`（+16 行）—— 七个协议字段

**位置**：`ChatCompletionRequest`（pydantic 请求模型）的 sampling 参数段
之后。没有这些字段声明，带扩展字段的请求体在 pydantic 校验层就被拒——
根本走不到 api_router 的分流判据。

```python
L271      bad_words: list[str] = Field(default_factory=list)    # ← 上游原行：
L272      # --8<-- [end:chat-completion-sampling-params]        #   sampling 参数段
                                                             #   的结束标记
L274      # --8<-- [start:cache-edit-params]
           # ← 上游用 --8<-- 标记做文档自动同步（docs 里同名锚点会抽取这段）。
           #   我们沿用该惯例给扩展字段段打标记——上游化 PR 里维护者
           #   能一眼识别这是新增段
L275      # Cache Edit 扩展字段（multi-instance-cache-edit 契约）。无这些字段
L276      # 的请求 100% 原生路径。协议与语义见 vllm/entrypoints/openai/cache_edit/。
L277      # 删除指令 = 消息上的在位标记 cache_control: "delete"（裸常量、设一次、
L278      # 永久携带）——不再经由下列任何顶层字段。
L279      # 下列字段均已【退役】：字段声明保留仅为了显式拒绝（非默认值 → 400
L280      # 附迁移指引），不得静默忽略。
           # ← ↑ 块注释 = 本段的契约总纲：删除指令的**唯一**表达是消息上的
           #   cache_control 标记；下列顶层字段只有两个还活着（会话标识），
           #   其余四个是"墓碑字段"——活着只为了把老客户端挡在门口并指路
 
L281      cache_labels: list[dict] | None = None          # deprecated：接受并忽略（告警）
           # ← 类型 list[dict] | None，默认 None。旧契约的标签合并机制，
           #   现已废弃：携带时请求仍走托管路径（is_cache_edit_request
           #   判 True），flow 里只打一条 deprecation 日志、不参与逻辑
L282      cache_edits: list[dict] | None = None           # retired：非 None → 400
           # ← 旧契约的"删除指令数组"（inline-only 之前的形态）。非 None
           #   → flow 第 1 步显式 400，错误信息附迁移指引（改用在位标记）
L283      session_id: str | None = None                   # 保留（会话标识，低优先级）
           # ← 会话 id。多实例/注册表/账本都以它隔离会话态
L284      cache_edit_id: str | None = None                # 保留（会话标识，优先）
           # ← 会话 id 的优先形态：sid = cache_edit_id or session_id or
           #   "default"（逐行17 §5.6）。两个字段并存是历史兼容：
           #   新客户端用 cache_edit_id，语义更准确
L285      window_blocks: int | None = 0                    # retired：非 0 → 400
           # ← 旧契约的 W 窗口旋钮（接缝后跳过 k 块注入）。**默认 0 是精心
           #   选择的**：0 = 未携带 = falsy——既不触发分流判据（§2 L69 的
           #   any() 对 0 判 False），也不触发 400；客户端一旦真的传了
           #   非 0 值才被拒。bool 字段 tombstone 默认 False 同理
L286      tombstone: bool | None = False                   # retired：非 False → 400
           # ← 旧契约的"墓碑摘要"开关——摘要是普通客户端消息，不再是服务端概念
L287      defer: bool | None = None                       # retired：非 None → 400
           # ← 旧契约的懒删除开关——多实例下语义不成立（删除立即执行）
L288      # --8<-- [end:cache-edit-params]
           # ← 段结束标记
 
L290      # --8<-- [start:chat-completion-extra-params]    # ← 上游原行：下一段
L291      echo: bool = Field(                              #   （extra params）开始
```

**本 hunk 的设计要点**：
- **为什么退役字段还声明**：pydantic 模型对未知字段的处理取决于模型配置；
  显式声明 + 显式 400 是唯一能"既接受请求体、又明确拒绝语义"的路径，
  且错误信息可以带迁移指引（`'in-place marks: cache_control: "delete"'`）。
- **默认值 = 分流判据的 truthiness**：`window_blocks=0 / tombstone=False /
  defer=None` 让"用户没传"和"用户传了默认值"都自然落回原生/放行，
  `is_cache_edit_request` 的 `any(getattr(...))` 无需特殊处理。
- **消息内的 cache_control 不在此声明**：它是 messages 列表里 dict 的
  自由字段（pydantic 对 list 内 dict 默认不严格校验），由
  `materialize.scan_marks` 在托管路径内做值校验（唯 "delete" 合法）。
