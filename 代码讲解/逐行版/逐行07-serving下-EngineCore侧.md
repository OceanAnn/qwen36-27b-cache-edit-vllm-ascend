# 逐行精讲 07：`serving.py` 下半——路由/中间件注入 + EngineCore 侧（843-1349 行）

> 配套概念版：第 6 讲。本册覆盖：管理路由（843-994）、build_app 包装与中间件（998-1106）、EngineCore 钩子与 ZMQ 服务（1110-1349）。
> 与上半的分界：`register_serving()`（1344 行）= 两半各自的激活入口。

## 0. 下半全景

```
register_serving()（每个进程都执行）
  ├ patch_engine_core()                        ← 只在 EngineCore 进程咬合
  │    └ 钩 get_supported_tasks → _start_core_listener(core)
  │         ├ ZMQ ROUTER 监听线程 worker()       ★手术命令的入口
  │         ├ handle(msg) 分发 op
  │         │    └ _run_in_engine(fn)：手术闭包投递到引擎主循环线程
  │         ├ planner()：SurgeryPlanner 懒单例（第 4 册）
  │         └ _patch_post_step：主循环每步后排空手术队列
  └ patch_build_app()                           ← 只在 API 进程咬合
       └ 包装 vllm 的 build_app
            └ build_app_with_cache_edit(...)
                 ├ app.include_router(_build_router())   ← 路由
                 └ app.middleware("http")(cache_edit_chat_mw) ← 中间件
                      └ 有扩展字段？→ _chat_with_cache_edit（第 6 册）
```

## 1. `_build_router()`（843-994 行）——路由工厂

> **输入**：无　**输出**：FastAPI APIRouter　**用途**：构造 cache-edit 的全部路由
> **调用方**：build_app_with_cache_edit（1034 行，只调一次）

### 1.1 两个 410 过渡桩（854-872 行）

```python
854      @router.post("/v1/cache_edits")
855      async def cache_edits_gone():
856          return JSONResponse(status_code=410, content={
857              "error": {"type": "cache_edit_removed",
858                        "message": "POST /v1/cache_edits has been removed; "
859                                   "edits are inline-only: send cache_edits ..."}})
863      @router.post("/v1/cache_edits/flush")   # 同构，消息不同
```
**410 Gone** = "这个端点永远没了"。历史：编辑操作曾经是独立端点，后收敛为 chat body 内联（inline-only）。桩保留一个版本给**迁移期自诊断**——老客户端打过来能收到明确的迁移指引而不是 404 茫然。

### 1.2 `/v1/cache/reset`（874-883 行）

```python
875      async def cache_reset():
877          try:
878              rec = await _rpc_async({"op": "reset_cache"}, timeout=60)
879          except Exception as e:
880              return JSONResponse(status_code=500, content={"error": repr(e)})
881          if rec.get("status") != "ok":
882              return JSONResponse(status_code=500, content=rec)
883          return rec
```
清空引擎前缀缓存——**基准测试臂间隔离**用（防上一臂残留的手术链造成假命中）。**不动账本/WAL**。`@router.post` 装饰器把函数注册成路由。

### 1.3 `/v1/cache/inspect`（885-913 行）

```python
886      async def cache_inspect():
888          core = await _rpc_async({"op": "inspect"})      # 引擎总况
891          sessions = {}
892          for sid in _REGISTRY.all_sessions():
893              chains = _REGISTRY.chains(sid)
894              out_chains = [{"num_tokens": len(c["ids"]),
895                             "labels": {k: list(v) for k, v in c["labels"].items()},
896                             "ts": c["ts"], "engine_cached_blocks": None}
897                            for c in chains]
899              if out_chains:      # 对账：仅最新链查引擎侧
901                  try:
902                      rec = await _rpc_async({"op": "inspect",
903                                              "ids": chains[-1]["ids"]})
904                      out_chains[-1]["engine_cached_blocks"] = rec.get("full_blocks")
905                  except Exception as e:
906                      out_chains[-1]["engine_cached_blocks"] = f"error:{e}"
908              refs = _REGISTRY.list_refs(sid)
909              sessions[sid] = {"chains": out_chains,
910                               "deleted": sorted(refs["deleted"]),
911                               "pending": _REGISTRY.pending(sid)}
912          return {"block_size": _BLOCK_SIZE, "engine": core, "sessions": sessions}
```
| 变量 | 含义 |
|---|---|
| `core` | 引擎侧总况（经 ZMQ 问的 inspect op） |
| `sessions` / `sid` | 全会话汇总 / 会话 id |
| `out_chains` | 输出形态的链列表（labels 的值转 list——JSON 不认元组） |
| `engine_cached_blocks` | **对账字段**：最新链在引擎侧实际还缓存几个整块（账本说有 vs 引擎真有）——排查"标记在、缓存无" |

### 1.4 `/v1/cache/refs`（915-930 行）

```python
916      async def cache_refs(request: Request):
917          sid = request.query_params.get("session_id") or "default"
918          refs = _REGISTRY.list_refs(sid)
921          subst = _REGISTRY.deleted_substitutions(sid)
922          deleted = {k: {"ts": v,
923                         "mode": (subst.get(k) or {}).get("mode", "pure"),
924                         "tombstone_text": (subst.get(k) or {}).get("tombstone_text")}
925                    for k, v in refs["deleted"].items()}
927          return {"session_id": sid, "registered": {...}, "deleted": deleted}
```
单会话引用全集 + **已删引用的替换状态**（mode/tombstone_text——`subst.get(k) or {}` 防 None，老删除无记录视为 pure）。`request.query_params.get`：URL 查询参数 `?session_id=xxx`。

### 1.5 `/v1/cache/verify`（932-972 行）——自包含 A/B 双算

```python
936          body = await request.json()
937          text = body.get("text", "hi")
938          max_tokens = int(body.get("max_tokens") or 256)
939          tok = _get_tokenizer()
941          seed = "[cache-edit verify] 前缀种子段，用于自包含 A/B 命中验证。\n"
942          prefix = tok.encode(seed * 120, add_special_tokens=False)
943          ids = prefix + tok.encode(text, add_special_tokens=False)
944          eng = _get_engine_client(request)
946          async def gen():
947              t0, txt, cached = time.time(), "", 0
948              async for out in eng.generate({"prompt_token_ids": ids}, ...):
949                  if out.outputs:
950                      txt = out.outputs[0].text
951                  cached = max(cached, _read_cached(out))
952              return {"cached_tokens": cached, "text": txt[:200],
953                      "total_s": round(time.time() - t0, 2)}
959          async for _ in eng.generate({"prompt_token_ids": prefix},    # 种子
960                  SamplingParams(temperature=0, max_tokens=1), ...):
961              pass
964          a = await gen()                    # A: 命中续算
965          await _rpc_async({"op": "uncache", "ids": ids})
966          b = await gen()                    # B: 从零重算
967          match = 0
968          for x, y in zip(a["text"], b["text"]):
969              if x != y:
970                  break
971              match += 1
972          return {"A": a, "B": b, "char_match": match}
```
| 变量 | 含义 |
|---|---|
| `seed` / `prefix` | 种子文本 / 编码出的前缀（×120 约 2 块——**不依赖任何在册链**，删除操作后仍可运行） |
| `gen()` | 内嵌函数：跑一次生成，返回命中数/文本前 200 字/耗时 |
| `a` / `b` | A 路（命中续算）/ B 路（uncache 后从零重算） |
| `match` | 两路文本的**公共前缀长度**（逐字符比到第一个不同） |

**验证什么**：命中路径与重算路径的一致性——A、B 文本应该基本一致（同温度 0）。`uncache` 把 ids 注册的哈希全部弹出（第 4 册 7 节），B 路就真的从零算。

### 1.6 `/v1/cache/edit/health`（974-992 行）

```python
976      async def health():
977          try:
978              core = await _rpc_async({"op": "probe"}, timeout=10)
979              return {"ok": True, "engine_core": "up",
980                      "block_size": core.get("block_size"),
981                      "workers": core.get("workers"),
982                      "rpc_port": _RPC_PORT,
983                      "sessions": len(_REGISTRY.all_sessions()),
986                      "tombstone_template": _TOMBSTONE_TEMPLATE,
987                      "tombstone_summary_template": _TOMBSTONE_SUMMARY_TEMPLATE,
988                      "lazy_delete_threshold": _LAZY_THRESHOLD,
989                      "compat": compat.get_report()}
990          except Exception as e:
991              return {"ok": False, "error": str(e), ...}
```
就绪检查 + **生效配置发布**：986-987 把环境变量覆盖后的**实际模板文本**透出——客户端（bench 的 BS 臂）预计算墓碑 marker 用它对齐口径（design D4 单一事实源：health 发布模板、回执是权威）。timeout=10：忙引擎下 health 也不能吊死。

## 2. `patch_build_app()`（998-1101 行）——中间件注入 ★

> **输入**：无　**输出**：无（副作用：包装模块的 build_app）
> **用途**：让 vllm serve 构建出的 FastAPI app 长出 cache-edit 的路由和中间件
> **调用方**：register_serving（1348 行）

### 2.1 覆盖三条构建路径（1007-1023 行）

```python
1007      targets = {}
1008      for mod_path in ("vllm.entrypoints.api_server",
1009                       "vllm.entrypoints.openai.api_server"):
1010          try:
1011              import importlib
1012              m = importlib.import_module(mod_path)
1013              if hasattr(m, "build_app"):
1014                  targets[mod_path] = m
1015          except Exception:
1016              pass
1017      main_mod = sys.modules.get("__main__")
1018      if main_mod is not None and hasattr(main_mod, "build_app") \
1019              and getattr(main_mod, "__name__", "") == "__main__":
1020          main_file = getattr(main_mod, "__file__", "") or ""
1021          if "api_server" in main_file:
1022              targets["__main__"] = main_mod
```
| 变量 | 含义 |
|---|---|
| `targets` | {模块路径: 模块对象}——要包装的目标 |
| `m` / `mod_path` | importlib 动态导入的模块 / 模块路径字符串 |
| `main_mod` / `main_file` | `__main__` 模块（python -m 直跑时的入口）/ 它的文件路径 |

**为什么要三条**：① `vllm serve` CLI 的规范路径；② 新合并路径；③ **`python -m vllm.entrypoints.openai.api_server` 直跑**——此时模块以 `__main__` 身份执行，**和规范名导入的副本是两个不同对象**，补丁必须落在 `__main__` 的命名空间才生效。每条都 try/except——不存在就跳过。

### 2.2 包装闭包（1025-1095 行）

```python
1025      def _wrap(as_mod):
1026          if getattr(as_mod, "_cache_edit_patched", False):
1027              return
1028          orig_build = as_mod.build_app
1030          def build_app_with_cache_edit(*a, _orig=orig_build, **kw):
1031              app = _orig(*a, **kw)
1032              try:
1033                  if not getattr(app, "_cache_edit_app_patched", False):
1034                      app.include_router(_build_router())
```
| 变量 | 含义 |
|---|---|
| `_wrap` | **包装单个模块**的内嵌函数 |
| `as_mod` | 待包装的模块对象 |
| `orig_build` | 原始 build_app（先存下来防自引用丢失） |
| `build_app_with_cache_edit` | 替换上去的新函数——`_orig=orig_build` **默认参数绑死原函数**（防闭包变量被改） |
| `app` | 原函数构建出的 FastAPI 应用 |

三层幂等保护：1026（模块级）、1033（app 级）——重复调用零副作用。

### 2.3 中间件本体（1036-1071 行）★

```python
1036                      async def cache_edit_chat_mw(request, call_next):
1037                          global _APP_STATE
1038                          _APP_STATE = request.app.state
1039                          if request.url.path != "/v1/chat/completions":
1040                              return await call_next(request)
1041                          raw = await request.body()
1042                          try:
1043                              body = json.loads(raw)
1044                          except Exception:
1045                              body = None
1046                          if not isinstance(body, dict) or not (
1047                                  "cache_labels" in body
1048                                  or "cache_edits" in body
1049                                  or "session_id" in body):
1059                              return await call_next(request)
1060                          try:
1061                              result = await _chat_with_cache_edit(request, body)
1063                          except Exception as e:
1064                              return _json_response(500, {"error": repr(e)})
1065                          if _is_err(result):
1066                              return _json_response(result["status_code"],
1067                                                    result["error"])
1068                          if not isinstance(result, dict):
1069                              return result
1070                          return _json_response(200, result)
```
| 变量 | 含义 |
|---|---|
| `request` / `call_next` | Starlette 中间件协议的固定签名：当前请求 / 下游处理函数 |
| `raw` / `body` | 原始字节 / 解析后的 JSON（解析失败 = None） |
| `result` | _chat_with_cache_edit 的返回（dict / StreamingResponse / 错误 dict） |

逐行读：
- 1038：**顺手存 _APP_STATE**——_get_engine_client 的"无 request"形态靠它（第 6 册 8 节）
- 1039-1040：**非 chat 路径直接放行**——中间件只管这一个端点
- 1041-1045：读 body 并解析。**为什么读 body 不会坏事**：Starlette 的 `_CachedRequest` 会缓存 body，下游再读时自动回放一次——1054-1059 行注释警告**切勿自行覆盖 `request._receive`**：那条路径不经过缓存，会把 body 泄给 listen_for_disconnect（下游收到错误数据）
- 1046-1049：**透传判定**——三个扩展字段一个都没有 → 原生路径（`session_id` 也是扩展字段：托管客户端每请求都带；完全无扩展仍 100% 原生）
- 1061：进插件流水线（第 6 册）
- 1065-1067：`_is_err` 判定错误 dict → 按里面的 status_code 回 4xx
- 1068-1069：**非 dict = StreamingResponse**（流式路径）直接透传
- 1070：正常 dict 包 200 返回

### 2.4 装饰器失败回退（1073-1084 行）

```python
1073                      try:
1074                          app.middleware("http")(cache_edit_chat_mw)
1075                      except RuntimeError:
1079                          from starlette.middleware import Middleware as SMw
1080                          from starlette.middleware.base import BaseHTTPMiddleware
1081                          app.user_middleware.insert(
1082                              0, SMw(BaseHTTPMiddleware,
1083                                     dispatch=cache_edit_chat_mw))
1084                          app.middleware_stack = app.build_middleware_stack()
```
**两条注册路径**：装饰器正常注册；`vllm serve` CLI 先启动 app 再补路由时装饰器被 Starlette 拒绝（"after an application has started" RuntimeError）→ 手动把中间件**插进 user_middleware 列表头部**再**重建中间件栈**。手动版的 `BaseHTTPMiddleware` 包装是 Starlette 底层注册的等价写法。

```python
1094          as_mod.build_app = build_app_with_cache_edit
1095          as_mod._cache_edit_patched = True
1097      for m in targets.values():
1098          try:
1099              _wrap(m)
1100          except Exception as e:
1101              print(f"[cache-edit-serve] wrap {m} failed: {e}", flush=True)
```
1094：**替换模块属性**——之后任何人调 `build_app()` 拿到的都是包装版。1097-1100：逐模块包装，单个失败不挡其他。

## 3. `patch_engine_core()`（1110-1130 行）

> **输入**：无　**输出**：无　**用途**：钩住 EngineCore 的启动握手方法
> **调用方**：register_serving（1348 行）

```python
1114      try:
1115          EngineCore = compat.get_engine_core_class()
1116      except Exception:
1117          return
1118      if getattr(EngineCore, "_cache_edit_listener_hook", False):
1119          return
1120      orig_gts = EngineCore.get_supported_tasks
1122      def gts_with_listener(self):
1123          try:
1124              _start_core_listener(self)
1125          except Exception as e:
1126              print(f"[cache-edit-core] listener start failed: {e}", flush=True)
1127          return orig_gts(self)
1129      EngineCore.get_supported_tasks = gts_with_listener
1130      EngineCore._cache_edit_listener_hook = True
```
| 变量 | 含义 |
|---|---|
| `orig_gts` | 原始 get_supported_tasks |
| `gts_with_listener` | 替换版：先起监听、再调原方法 |

- 1114-1117：**非 EngineCore 进程直接返回**（import 失败 = 这个进程没有 EngineCore 类）——这就是"按进程角色自然分派"
- **为什么钩 get_supported_tasks 而不是 `__init__`**（1113 行注释）：插件加载发生在 `EngineCore.__init__` **内部**（构造时 import 触发入口点）——此时 `__init__` 已在执行中，补丁它对当次构造无效；`get_supported_tasks` 是构造完成后启动握手**必经**的方法，钩它 = 在正确时机拿到实例

## 4. `_start_core_listener(core)`（1133-1338 行）★EngineCore 侧心脏

> **输入**：`core`——EngineCore 实例　**输出**：无（起后台线程）
> **用途**：起 ZMQ 命令服务 + 建立免空闲手术调度
> **调用方**：gts_with_listener（1124 行，每进程一次）

### 4.1 免空闲手术的四件套（1140-1203 行）

```python
1140      _surgeries = []                 # [(fn, result_slot)]
1141      _surgery_lock = threading.Lock()
1142      _planner_lock = threading.Lock()
1147      def _drain_surgeries():
1149          with _surgery_lock:
1150              if not _surgeries:
1151                  return
1152              jobs = list(_surgeries)
1153              _surgeries.clear()
1154          for fn, slot in jobs:
1155              try:
1156                  slot["result"] = fn()
1157              except Exception as e:
1158                  slot["result"] = {"status": "error", "error": repr(e)}
1159              slot["event"].set()
```
| 变量 | 含义 |
|---|---|
| `_surgeries` | 手术闭包队列——`(函数, 结果槽)` 二元组 |
| `_surgery_lock` | 保护队列的互斥锁（入队/取队都要） |
| `jobs` | 接管出的当前批次（锁外执行——**持锁时间最短化**） |
| `fn` / `slot` | 一个手术闭包 / 它的结果槽 dict |
| `slot["result"]` / `slot["event"]` | 执行结果 / 完成信号（等待方 `event.wait()`） |

- `_drain_surgeries` **设计为在引擎主循环线程执行**——同一线程顺序执行 = 与调度器天然互斥
- 1158：单场手术失败**不中断排水**——错误进结果槽，等待方拿到 error

```python
1161      def _patch_post_step():
1162          if getattr(core, "_cache_edit_pp_patched", False):
1163              return
1164          orig_pp = core.post_step
1166          def pp_with_drain(model_executed):
1167              r = orig_pp(model_executed)
1168              _drain_surgeries()
1169              return r
1171          core.post_step = pp_with_drain
1172          core._cache_edit_pp_patched = True
```
包装 `post_step`（引擎主循环每步调度后必调）：**先调原函数，再排水**——引擎忙时手术在每步间隙里执行。幂等保护同款。

```python
1174      def _wake_engine():
1175          try:
1176              from vllm.v1.engine import EngineCoreRequestType
1177              core.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, None))
1178          except Exception:
1179              pass
```
**戳醒引擎**：往输入队列塞一条 WAKEUP 消息——引擎空闲（主循环阻塞在队列上等请求）时，没有新请求它就不会跑 post_step，手术永远排不上；WAKEUP 让它空转一步 → 触发排水。

```python
1181      def _run_in_engine(fn, timeout=180.0):
1186          if _IDLE_WAIT:
1187              t0 = time.time()
1188              while core.scheduler.has_requests():
1189                  if time.time() - t0 > timeout:
1190                      raise RuntimeError("engine busy (idle-wait timeout)")
1191                  time.sleep(0.05)
1192              return fn()
1193          slot = {"event": threading.Event(), "result": None}
1194          with _surgery_lock:
1195              _surgeries.append((fn, slot))
1196          try:
1197              core._idle_state_callbacks.append(lambda c: _drain_surgeries())
1198          except Exception:
1199              pass
1200          _wake_engine()
1201          if not slot["event"].wait(timeout):
1202              raise RuntimeError("surgery dispatch timed out")
1203          return slot["result"]
```
| 变量 | 含义 |
|---|---|
| `fn` | 要在主循环线程执行的手术闭包 |
| `slot` | 结果槽（threading.Event + result 字段） |

三条路径：
- 1186-1192 **_IDLE_WAIT=1 的旧路径**（调试回退）：轮询等引擎完全空闲 + 50ms 间隔 + 超时，然后**本线程直接执行**
- 1193-1195 默认路径：**入队**（锁内 append）
- 1197 给空闲回调列表挂一个排水函数（引擎进入空闲态时也会触发——双保险）；1198 except：属性不存在就算了（版本差异）
- 1200 戳醒；1201 `event.wait(timeout)` **阻塞等结果**；超时抛错

### 4.2 planner 懒单例与三个 impl（1205-1238 行）

```python
1207      def planner():
1208          global _CORE_PLANNER
1209          if _CORE_PLANNER is None:
1210              with _planner_lock:
1211                  if _CORE_PLANNER is None:
1212                      from cache_edit_plugin.surgery_planner import SurgeryPlanner
1213                      _CORE_PLANNER = SurgeryPlanner(core)
1214          return _CORE_PLANNER
```
**双重检查锁单例**：两次 `is None` 判断夹住加锁构造——第一次判空避免热路径加锁，锁内再判防并发重复构造。SurgeryPlanner 构造要抓引擎内部对象（第 4 册 3 节），**第一次手术命令时才做**。

```python
1216      def _delete_span_impl(msg):
1217          t0 = time.time()
1218          r = planner().delete_span(msg["ids"], msg["A"], msg["B"],
1219                                    skip_blocks=int(msg.get("skip_blocks") or 0),
1220                                    marker_ids=msg.get("marker"))
1221          r.pop("verify", None)
1222          r["status"] = "ok"
1223          r["surgery_ms"] = round((time.time() - t0) * 1000, 1)
1224          return r
```
| 变量 | 含义 |
|---|---|
| `msg` | ZMQ 收到的命令 dict（API 侧 `_rpc_async` 的 cmd） |
| `r` | planner 回执（第 4 册 6.8 节） |

- `int(msg.get("skip_blocks") or 0)`：or 0 防空串/None（同 58 行手法）
- 1221 `pop("verify")`：丢弃 worker 写回自检（API 侧不需要，省传输）
- 1223 补上墙钟耗时 `surgery_ms`（回执字段）

`_delete_spans_impl`（1226-1234）同构（多段版）；`_uncache_impl`（1236-1238）包 `planner().uncache(msg["ids"])`。

### 4.3 op 分发 `handle(msg)`（1240-1289 行）

> **输入**：`msg`——命令 dict　**输出**：应答 dict　**调用方**：worker 线程（快 op 内联 / 慢 op 子线程）

```python
1240      def handle(msg):
1241          op = msg.get("op")
1242          if op == "probe":
1243              p = planner()
1244              out = {"status": "ok", "block_size": p.bs,
1245                     "free_blocks": p.bp.free_block_queue.num_free_blocks,
1246                     "hash_map_size": len(p.bp.cached_block_hash_to_block)}
1252              def _worker_probe():
1253                  wr = p.mex.collective_rpc("cache_edit_probe", args=())
1254                  return [json.loads(r) for r in
1255                          (wr if isinstance(wr, list) else [wr])]
1256              try:
1259                  out["workers"] = _run_in_engine(_worker_probe, timeout=8)
1260              except Exception as e:
1261                  out["workers"] = {"error": repr(e)}
1262              return out
1263          if op == "delete_span":
1264              return _run_in_engine(lambda: _delete_span_impl(msg))
1265          if op == "delete_spans":
1266              return _run_in_engine(lambda: _delete_spans_impl(msg))
1267          if op == "inspect":
1268              p = planner()
1269              ids = msg.get("ids") or []
1270              blocks = p.block_ids_of(ids) if ids else []
1271              return {"status": "ok", "block_size": p.bs,
1272                      "full_blocks": len([b for b in blocks if b is not None]),
1273                      "chain_block_ids": blocks, ...}
1276          if op == "uncache":
1277              return _run_in_engine(lambda: _uncache_impl(msg))
1278          if op == "reset_cache":
1280              try:
1281                  p = planner()
1282                  p.bp.reset_prefix_cache()
1283                  return {"status": "ok", ...}
1287              except Exception as e:
1288                  return {"status": "error", "error": repr(e)}
1289          return {"status": "error", "error": f"unknown op {op!r}"}
```
| 变量 | 含义 |
|---|---|
| `op` | 命令名 |
| `p` | planner 实例 |
| `out` / `wr` | probe 应答 / worker 探针的原始返回 |
| `blocks` | inspect 的块号列表（None=不在缓存） |

**关键设计点**：
- probe 的 **worker 探针也走 `_run_in_engine`**（1259）——注释 1250-1251 说明：`collective_rpc` 与手术**共用响应队列**，并发调用会**交叉读响应**（手术误收 probe 输出 → 假 409）——必须串行进主循环。timeout=8：忙引擎下不超过 health 端点 10s 上限，超时降级 `workers:{error}`、health 本身仍 ok
- 1264 `lambda: _delete_span_impl(msg)`：闭包捕获 msg——`_run_in_engine` 收到的是"执行这个函数"的闭包，不是立即执行
- inspect 只读不排队（直接算）；reset_cache 直接调块池

### 4.4 ZMQ ROUTER 线程 `worker()`（1291-1335 行）★

> **输入**：无（循环读 socket）　**输出**：无（守护线程）
> **用途**：命令通道的服务端——收命令、回应答

```python
1294          ctx = zmq.Context()
1295          sock = ctx.socket(zmq.ROUTER)
1296          sock.bind(_RPC_ADDR)
1297          send_lock = threading.Lock()
1301          def _reply(identity, payload):
1302              with send_lock:
1303                  sock.send_multipart([identity, json.dumps(payload).encode()])
1305          def _surgery_worker(identity, cmd):
1306              try:
1307                  resp = handle(cmd)   # 内部 _run_in_engine 阻塞等待主循环
1308              except Exception as e:
1309                  resp = {"status": "error", "error": repr(e)}
1310              _reply(identity, resp)
1312          while True:
1313              try:
1314                  parts = sock.recv_multipart()
1315                  if len(parts) < 2:
1316                      continue
1317                  identity, frame = parts[0], parts[1]
1318                  try:
1319                      cmd = json.loads(frame)
1320                  except Exception:
1321                      _reply(identity, {"status": "error", "error": "bad json"})
1322                      continue
1324                  if cmd.get("op") in ("delete_span", "delete_spans", "uncache"):
1325                      threading.Thread(target=_surgery_worker,
1326                                       args=(identity, cmd),
1327                                       daemon=True).start()
1328                  else:
1329                      try:
1330                          _reply(identity, handle(cmd))
1331                      except Exception as e:
1332                          _reply(identity, {"status": "error", "error": repr(e)})
1334              except Exception:
1335                  time.sleep(0.01)
```
| 变量 | 含义 |
|---|---|
| `sock` | **ROUTER** socket（服务端角色）——`bind` 监听；API 侧的 DEALER `connect` 过来 |
| `send_lock` | 应答发送锁——多线程共写一个 socket 必须串行 |
| `identity` / `frame` | **ROUTER 协议的必备结构**：对方地址帧 / 内容帧——ROUTER 回信必须带上 identity（否则不知道回给谁） |
| `cmd` | 解析后的命令 |
| `_reply` | 内嵌函数：带 identity 回一帧 |
| `_surgery_worker` | 慢命令的处理函数（在子线程里跑） |

**线程模型的分流**（1324-1332）：
- **慢 op**（三种手术类）：每命令**起一个守护子线程**处理——监听线程立刻回去收下一条（多个删除可并行排队）；子线程里的 `handle` → `_run_in_engine` 阻塞等主循环执行完再回信
- **快 op**（probe/inspect/reset）：内联直接算直接回
- 1334-1335：**外层兜底 except + sleep**——recv 出任何异常不退出循环（监听线程挂了整个编辑功能就没了）

```python
1337      threading.Thread(target=worker, daemon=True,
1338                       name="cache-edit-rpc").start()
```
起线程。`daemon=True`：主进程退出时自动跟着死（不阻塞关机）。

## 5. `register_serving()`（1344-1349 行）——两半的总入口

```python
1344  def register_serving():
1345      """由 cache_edit_plugin.register() 调用（所有进程都会执行，各自激活）。"""
1346      if not _ENABLED:
1347          return
1348      patch_engine_core()   # 仅在 EngineCore 子进程生效
1349      patch_build_app()     # 仅在 API server 进程生效
```
两个 patch 在每个进程都会执行，但：
- API 进程里 `get_engine_core_class()` import 失败（1114-1117）→ patch_engine_core 空转
- EngineCore/Worker 进程里没有 api_server 模块（1008-1016 的 except）→ patch_build_app 空转

**不需要显式判断"我是谁"——角色由环境自然分派**。

## 6. 全册变量总表（下半特有）

| 变量 | 所在 | 一句话 |
|---|---|---|
| `targets` / `as_mod` / `orig_build` | patch_build_app | 包装目标模块 / 单个模块 / 原始构建函数 |
| `request` / `call_next` / `raw` / `body` | 中间件 | 请求 / 下游 / 原始字节 / 解析 JSON |
| `orig_gts` / `EngineCore` | patch_engine_core | 原握手方法 / EngineCore 类 |
| `_surgeries` / `_surgery_lock` | 监听器 | 手术闭包队列 / 其锁 |
| `jobs` / `fn` / `slot` | _drain_surgeries | 当前批次 / 闭包 / 结果槽 |
| `orig_pp` | _patch_post_step | 原 post_step |
| `slot` / `_CORE_PLANNER` | _run_in_engine / planner | 结果槽 / planner 单例 |
| `msg` / `op` / `r` | handle | 命令 / 命令名 / 回执 |
| `identity` / `frame` / `cmd` / `send_lock` | worker | ROUTER 地址帧 / 内容帧 / 命令 / 发送锁 |

---

## 全系列完

至此逐行版 7 册完成，覆盖插件全部 6 个源文件 + 入口配置。建议的使用方式：
1. 打开源文件和对应册**并排读**（册里所有行号都能直接跳转）
2. 卡在某个变量上看不懂 → 先查该册的变量总表
3. 想知道某函数"谁调它"→ 看函数档案卡的"调用方"字段，顺着行号跳
