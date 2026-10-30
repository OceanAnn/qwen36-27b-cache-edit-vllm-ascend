# 逐行 18：运维/调试端点 `api.py`（逐行注释版，184 行全）

> **⚠️ 契约 v2 注记（purge-legacy-contract，2026-10-30）**：本文
> 所述 `/v1/cache_edits` 与 `/v1/cache_edits/flush` 两个 410
> 过渡桩已**删除**（端点不存在 → 恒 404，门禁关闭态不再特判）；
> ops 清单收敛为 probe/delete_spans/inspect/uncache/reset_cache
> （delete_span 单段 op 已随纯删除语义移除）。其余端点
> （reset/inspect/refs/verify/health）零变化。


> `/v1/cache/*` 六个端点 + 两个 410 桩。**编辑的唯一入口是聊天接口**
> （flow.py，逐行17）；本文件全部是 internal-only 的运维/调试工具：
> 重置、审计、对账、自验证、健康检查。
>
> 三个共同点：
> - 全部经 `_rpc_async` → UTILITY 通道打引擎（与聊天手术同一通道）；
> - 全部直接读 `flow` 的模块级单例（_REGISTRY/_LEDGER/_BLOCK_SIZE）——
>   与聊天路径共享同一份实例态（对账才有意义）；
> - 视角是**实例局部**（instance-local）：共享账本才是真相，这里给的
>   是"本实例看见了什么"。

---

## §1 文件头与基础设施（L1-39）

```python
L1    # SPDX-License-Identifier: Apache-2.0
L2    """Cache Edit —— 运维/调试端点（multi-instance-cache-edit）。
 
L4    端点（internal-only，受 CACHE_EDIT_API 门禁）：
      # ← ↓ 端点总表：路径 + 用途一句话（api_server 挂载的就是这批）
L6      POST /v1/chat/completions + cache_control 标记   编辑唯一入口（flow.py）
      # ← 重申架构立场：**删除走聊天协议**，不走独立编辑端点——
      #   这是 inline-only 契约的核心（410 桩就是旧端点的墓碑）
L7      POST /v1/cache/reset                      清空引擎 prefix cache + 本实例注册表
L8                                              （账本不动——单实例冷启动模拟）
L9      GET  /v1/cache/inspect                    本实例链账本 + 引擎块级审计（实例局部视图）
L10     GET  /v1/cache/refs?session_id=           本地记录 + 共享账本对账（debug）
L11     POST /v1/cache/verify                     自包含 A/B 命中验证（debug）
L12     GET  /v1/cache/edit/health                健康检查 + 账本后端发布
L13     POST /v1/cache_edits[/flush]              410 Gone 过渡桩（端点已移除）
 
L15   命令通道：app.state.engine_client.cache_edit_async（UTILITY）。
      # ← 技术声明：所有引擎命令的统一走法。app.state.engine_client 是
      #   FastAPI 的应用级状态（lifespan 里注入的 AsyncLLM）——
      #   api_server 在 build_app 时挂路由、engine_client 就绪在启动末尾，
      #   端点运行期才取，无时序问题（逐行14 §1 的"惰性使用"）
L16   """
 
L18   import time
      # ← verify 端点的耗时计量
L19   import uuid
      # ← verify 的请求 id
 
L21   from fastapi import APIRouter, Request
      # ← APIRouter = 路由器（attach_router 挂到 app）；Request = 注入的
      #   请求对象（取 app.state、query 参数）
L22   from fastapi.responses import JSONResponse
      # ← 4xx/5xx 的自定义响应体
 
L24   from vllm import SamplingParams
      # ← verify 端点自己发起生成（A/B 双算）需要采样参数
 
L26   from . import flow
      # ← 直接 import 整个 flow 模块——端点里大量读 flow._REGISTRY /
      #   flow._LEDGER / flow._BLOCK_SIZE 模块级单例
L27   from .flow import _rpc_async, _read_cached
      # ← 复用 flow 的私有工具（Python 无真私有——这是有意的同包互信）：
      #   _rpc_async = UTILITY 调用封装；_read_cached = 命中数读取器
 
L29   router = APIRouter()
      # ← 本文件的路由器实例——attach_router 把它 include 进 app
 
 
L32   def _eng(request: Request):
      # ← 引擎客户端取用器。request = FastAPI Request。返回 engine_client
L33       return request.app.state.engine_client
      # ← app.state.engine_client = AsyncLLM 实例（lifespan 注入）。
      #   每个端点的第一行几乎都是它
 
L36   def _tok(request: Request):
      # ← 分词器取用器。返回 tokenizer 或 None
L37       sc = getattr(request.app.state, "openai_serving_chat", None)
      # ← app 级的 serving_chat（serve 启动后注入）——注意与聊天路径的
      #   handler 不同来源，但 tokenizer 是同一个（flow._TOKENIZER 缓存）
L38       return flow._get_tokenizer(sc)
      # ← 走 flow 的缓存逻辑（第一次拿到后进程内冻结）
```

## §2 410 Gone 过渡桩（L41-60）

```python
L41   # ---- 410 Gone 过渡桩（inline-only-cache-edits）----
      # ← "过渡桩"的定位：旧客户端还在打旧端点——直接 404 会让他们以为
      #   "服务挂了"，410 + 迁移指引是**有交代地退役**
 
L42   @router.post("/v1/cache_edits")
      # ← 旧契约的独立编辑端点（提交删除指令数组）——已移除
L43   async def cache_edits_gone():
L44       return JSONResponse(status_code=410, content={
      # ← 410 Gone：语义精确——"资源已永久移除"
L45           "error": {"type": "cache_edit_removed",
      # ← 错误类型 = 已移除（区别于 400 参数错）
L46                     "message": "POST /v1/cache_edits has been removed; edits "
L47                                "are in-place now: mark deletable content with "
L48                                'cache_control: "delete" on the message '
L49                                "(tool result / text part / string-content "
L50                                "user message) in the /v1/chat/completions "
L51                                "request body"}})
      # ← 错误信息 = 迁移指引全文：在哪打（聊天接口）+ 三种合法挂法——
      #   老客户端拿报错即拿到升级文档
 
L54   @router.post("/v1/cache_edits/flush")
      # ← 旧契约的"冲刷懒删除"端点——懒删除整个机制已退役
L55   async def cache_edits_flush_gone():
L56       return JSONResponse(status_code=410, content={
L57           "error": {"type": "cache_edit_removed",
L58                     "message": "deferred deletes and flush are retired; "
L59                                "deletes are immediate in-place "
L60                                '(cache_control: "delete")'}})
      # ← 同款 410：懒删除（deferred）+ 冲刷（flush）都退役，删除是即时的
```

## §3 `POST /v1/cache/reset`（L63-78）—— 冷启动模拟

```python
L63   @router.post("/v1/cache/reset")
L64   async def cache_reset(request: Request):
L65       """清空引擎 prefix cache 与本实例注册表（账本不动）。
 
L67       用途：测试隔离 / 单实例冷启动模拟——重启语义（KV 冷 + 链丢弃），
L68       删除状态由共享账本保住（下一请求按账本物化剥离，零复活）。
      # ← 这个端点存在的意义 = **可测性**：多实例用例（M 系列）需要
      #   "把一个实例打回冷启动"来验证账本兜底——不用真重启进程
      #   （重启要 10 分钟权重加载，reset 是毫秒级）
L69       """
L70       try:
L71           rec = await _rpc_async(_eng(request), {"op": "reset_cache"},
L72                                  timeout=60)
          # ← 引擎侧 reset_cache op（kv_cache_editor.handle，逐行19）：
          #   清空整个前缀缓存（哈希表 + 缓存态块回收）。timeout=60：
          #   reset 涉及大量块回收，给足余量
L73       except Exception as e:
L74           return JSONResponse(status_code=500, content={"error": repr(e)})
      # ← 通道异常 → 500 + repr（运维端点，错误原样可见）
L75       if rec.get("status") != "ok":
L76           return JSONResponse(status_code=500, content=rec)
      # ← 引擎报错 → 500 + 引擎回执（诊断信息全量透传）
L77       flow._REGISTRY.clear()
      # ← 引擎清完了才清注册表——**顺序有意**：先清引擎（可能失败），
      #   成功再清链。反过来会出现"链没了 KV 还在"的错态（当然即使
      #   这样账本也能兜住——但没必要主动制造）
L78       return rec
      # ← 成功：返回引擎回执（status=ok + 清理后的 hash_map_size /
      #   free_blocks——清理效果的直接证据）
```

## §4 `GET /v1/cache/inspect`（L81-106）—— 实例局部审计

```python
L81   @router.get("/v1/cache/inspect")
L82   async def cache_inspect(request: Request):
L83       """本实例视图（instance-local）：链账本 + 引擎块级审计。"""
      # ← inspect 的两个维度：API 进程视角（注册表）+ 引擎视角（块缓存）
L84       eng = _eng(request)
L85       try:
L86           core = await _rpc_async(eng, {"op": "inspect"})
      # ← 引擎全局概览 op：block_size / hash_map_size / free_blocks
      #   （不传 ids = 不做链审计，只要全局指标）
L87       except Exception as e:
L88           core = {"error": str(e)}
      # ← 引擎不可达**不阻断**端点：core 塞错误信息继续返回注册表侧——
      #   半份诊断信息好过 500
L89       sessions = {}
      # ← 会话审计结果容器
L90       for sid, info in flow._REGISTRY.all_sessions().items():
      # ← 遍历本实例全部会话（逐行15 §2 all_sessions）
L91           chain = flow._REGISTRY.chain(sid)
      # ← 该会话的链（副本）
L92           out = {"chain_tokens": info["chain_tokens"],
      # ← 链长度（token 数）
L93                  "deleted_local": info["deleted"], "engine_cached_blocks": None}
          # ← 本地记录（排序后的位置键列表）+ 命中数占位（下面填）
L94           if chain:
              # ← 有链才做块级审计
L95               try:
L96                   rec = await _rpc_async(eng, {"op": "inspect", "ids": chain})
      # ← 带 ids 的 inspect：引擎逐块查"这条链的哈希还在不在缓存"
      #   （kv_cache_editor.block_ids_of，逐行19 §8）
L97                   out["engine_cached_blocks"] = rec.get("full_blocks")
      # ← 完整块命中数（链上多少块整块在缓存里）
L98                   out["chain_block_ids"] = rec.get("chain_block_ids")
      # ← 逐块物理块 id（None = 该块未命中）——追平/命中排障的硬证据
L99               except Exception as e:
L100                  out["engine_cached_blocks"] = f"error:{e}"
      # ← 单会话审计失败也不阻断：错误字符串就位（其余会话继续）
L101          sessions[sid] = out
L102      return {"block_size": flow._BLOCK_SIZE,
      # ← 本 API 进程缓存的块大小（None = 还没 probe 过——inspect 本身
      #   不触发 probe，保持只读语义）
L103              "ledger": flow._LEDGER.describe(),
      # ← 账本后端自述（memory(sessions=N) / http(...) / redis(...)）
L104              "note": "instance-local view; the deletion truth is the shared "
L105                      "ledger (see /v1/cache/refs)",
      # ← **免责声明字段**：提醒读者本视图是实例局部的、真相在账本——
      #   多实例下本实例的 deleted_local 只是全局态的投影
L106              "sessions": sessions}
```

## §5 `GET /v1/cache/refs`（L109-121）—— 本地记录 vs 共享账本

```python
L109  @router.get("/v1/cache/refs")
L110  async def cache_refs(request: Request):
L111      """会话对账：本实例本地记录 vs 共享账本（debug）。"""
      # ← **多实例排障的主力端点**：漂移后到底删了什么、本地知道多少，
      #   一次看清
L112      sid = request.query_params.get("session_id") or "default"
      # ← 会话 id 从 query 参数取（?session_id=sess-42），缺省 default
L113      chain, local = flow._REGISTRY.get(sid)
      # ← 本地态：链 + 本地记录（get 会刷新 LRU 时间戳——inspect 类
      #   读操作也算活跃）
L114      ledger = await flow._LEDGER.read(sid)
      # ← 共享账本读。None = 不可达（下一行处理）
L115      return {"session_id": sid,
L116              "chain_tokens": len(chain) if chain else 0,
      # ← 链长（无链 0）
L117              "deleted_local": sorted(local),
      # ← 本地记录（排序 = 确定性）
L118              "deleted_ledger": (sorted(ledger)
L119                                 if ledger is not None else "UNREACHABLE"),
      # ← 账本记录；不可达时**字符串哨兵** "UNREACHABLE"——不与
      #   排序后的位置列表混淆（JSON 里类型即语义）
L120              "missing_locally": (sorted(set(ledger or set()) - local)
L121                                  if ledger is not None else None)}
      # ← **对账核心字段**：账本有、本地没有的位置 = "本地漂移量"——
      #   下轮这些位置会被判 catchup（追平目标）。多实例用例 M1 的
      #   "四轮推演"靠它观测漂移→追平→收敛的全过程
```

## §6 `POST /v1/cache/verify`（L124-162）—— 自包含 A/B 命中验证

```python
L124  @router.post("/v1/cache/verify")
L125  async def cache_verify(request: Request):
L126      """A/B 同流双算（debug，自包含）：种子前缀先入缓存→A 命中续算；
L127      uncache 后 B 从零重算。验证命中路径与重算路径的一致性。"""
      # ← 这是**给部署者的信心端点**：证明"前缀命中算出的 token"与
      #   "从零重算的 token"一致——手术的正确性最终依赖这个不变量
      #   （手术后命中 = 删除后仍得到与全量重算相同的结果）
L128      body = await request.json()
      # ← 读请求体（text / max_tokens 两个可选参数）
L129      text = body.get("text", "hi")
      # ← 待验证的续算文本（默认最小值）
L130      max_tokens = int(body.get("max_tokens") or 256)
      # ← 生成上限
L131      tok = _tok(request)
      # ← 分词器
L132      eng = _eng(request)
L133      seed = "[cache-edit verify] 前缀种子段，用于自包含 A/B 命中验证。\n"
      # ← 种子文本：刻意做成**大概率不与任何真实会话前缀重合**的内容——
      #   verify 的前缀命中只能命中自己种的（自包含）
L134      prefix = tok.encode(seed * 120, add_special_tokens=False)
      # ← 种子重复 120 遍编码 = 长前缀（>2 块，满足手术/命中的块粒度
      #   要求——DEPLOY.md 的"勿缩小测试数据"同理）
L135      ids = prefix + tok.encode(text, add_special_tokens=False)
      # ← 完整 prompt = 种子前缀 + 待验证文本
 
L137      async def gen():
      # ← 单次生成的内封装（A、B 各调一次）。返回指标 dict
L138          t0, txt, cached = time.time(), "", 0
      # ← 计时起点 / 累积文本 / 命中数
L139          async for out in eng.generate(
L140                  {"prompt_token_ids": ids},
      # ← 直接喂 token（跳过模板/分词——verify 与聊天协议无关，
      #   测的是引擎层命中语义）
L141                  SamplingParams(temperature=0, max_tokens=max_tokens),
      # ← temperature=0：A/B 对比要求确定性
L142                  f"ceverify-{uuid.uuid4().hex[:8]}"):
      # ← 唯一请求 id（verify 前缀 ceverify）
L143              if out.outputs:
L144                  txt = out.outputs[0].text
      # ← 累积输出文本
L145              cached = max(cached, _read_cached(out))
      # ← 命中数（复用 flow 的读取器）
L146          return {"cached_tokens": cached, "text": txt[:200],
      # ← 回执：命中数 + 输出**前 200 字符**（对比够用，响应不臃肿）
L147                  "total_s": round(time.time() - t0, 2)}
      # ← 生成耗时（对比 A/B 的 TTFT 差异可以直观看命中效果）
 
L149      async for _ in eng.generate(
L150              {"prompt_token_ids": prefix},
L151              SamplingParams(temperature=0, max_tokens=1),
L152              f"ceseed-{uuid.uuid4().hex[:8]}"):
L153          pass
      # ← **种种子**：对 prefix 单独跑一次生成——把种子前缀的 KV 灌进
      #   缓存并注册哈希（普通请求完成路径）。此后 A 的 prefix 应全命中
L154      a = await gen()                    # A: 命中续算
      # ← A 臂：种子已缓存 → prompt 前缀命中，只有 text 部分重算
L155      await _rpc_async(eng, {"op": "uncache", "ids": ids})
      # ← **摘除**：uncache op 把这条链的全部哈希弹出缓存（逐行19 §8
      #   uncache）——块回普通 free 态（张量数据保留，只是不再可命中）
L156      b = await gen()                    # B: 从零重算
      # ← B 臂：同一 prompt，但缓存已摘 → 全量重算
L157      match = 0
L158      for x, y in zip(a["text"], b["text"]):
L159          if x != y:
L160              break
L161          match += 1
      # ← 逐字符比对 A/B 输出，match = 公共前缀长度（一致性度量）
L162      return {"A": a, "B": b, "char_match": match}
      # ← 回执：A 指标（应显示大 cached_tokens）/ B 指标（cached≈0）/
      #   char_match（= 输出长度 ⇒ 完全一致 ⇒ 命中路径可信）
```

## §7 `GET /v1/cache/edit/health`（L165-179）+ 挂载（L182-184）

```python
L165  @router.get("/v1/cache/edit/health")
L166  async def health(request: Request):
      # ← 全链路健康检查（部署冒烟第一站）
L167      try:
L168          core = await _rpc_async(_eng(request), {"op": "probe"}, timeout=10)
      # ← probe op：EngineCore → KVCacheEditor → collective_rpc 广播
      #   "cache_edit_probe" 到**每个 TP rank worker**（逐行20 §3）——
      #   这一行打通 API→EngineCore→worker 三层，任何一层挂了都会抛
L169          return {"ok": True, "engine_core": "up",
L170                  "block_size": core.get("block_size"),
      # ← 引擎块大小（1536/896——顺带验证机型适配）
L171                  "workers": core.get("workers"),
      # ← 各 rank 的 kv_caches 形状/dtype/rope 配置——**KV 布局探针**：
      #   部署到新硬件（B4/310P）先打这个端点看布局是否被 _fa_layout
      #   认识（逐行20 §2）
L172                  "sessions_local": len(flow._REGISTRY.all_sessions()),
      # ← 本实例会话数
L173                  "ledger": flow._LEDGER.describe(),
      # ← 账本后端自述
L174                  "mode": "native"}
      # ← mode=native = 侵入式原生实现（区别插件模式的 mode 字段值）
L175      except Exception as e:
L176          return {"ok": False, "error": str(e),
      # ← 失败也返回 200 + ok=False（健康端点的惯例：可用性探测不区分
      #   "服务挂"和"服务回错误"——调用方只看 ok 字段）
L177                  "sessions_local": len(flow._REGISTRY.all_sessions()),
L178                  "ledger": flow._LEDGER.describe(),
L179                  "mode": "native"}
      # ← 失败分支尽量多给上下文（注册表和账本是 API 进程内的，probe
      #   挂了也能读）
 
L182  def attach_router(app):
      # ← 挂载函数——api_server.py 门禁分支里调用的就是它（逐行14 §1 L198）
L183      """build_app 挂载（vllm 0.25 attach_router 惯例）。"""
L184      app.include_router(router)
      # ← 把本文件全部路由注册进 app。函数名对齐上游其他 api_router 的
      #   attach_router 惯例——上游化 PR 的 reviewer 看着眼熟
```

## §8 端点速查（运维视角）

| 端点 | 一句话 | 关键回执字段 |
|---|---|---|
| `POST /v1/cache/reset` | 冷启动模拟（引擎 KV + 本地链清空，账本保留） | `hash_map_size`, `free_blocks` |
| `GET /v1/cache/inspect` | 实例局部审计（链账本 + 引擎块级） | `sessions[sid].engine_cached_blocks` |
| `GET /v1/cache/refs?session_id=` | 本地记录 vs 账本对账 | `missing_locally`（漂移量） |
| `POST /v1/cache/verify` | A/B 命中一致性自验证 | `char_match`（=输出长 ⇒ 命中可信） |
| `GET /v1/cache/edit/health` | 三层链路 + KV 布局探针 | `ok`, `workers[]` |
| `POST /v1/cache_edits[/flush]` | 410 迁移指引桩 | — |
