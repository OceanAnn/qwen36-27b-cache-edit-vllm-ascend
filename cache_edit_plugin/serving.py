# SPDX-License-Identifier: Apache-2.0
"""Cache Edit —— vllm serve 集成层（lmcache 风格：插件自动加载，零命令行改动）。

架构（vllm serve 下 EngineCore 恒为子进程，无法进程内直连）：

  API server 进程                          EngineCore 子进程
  ┌────────────────────────────┐          ┌──────────────────────────────┐
  │ build_app 包装（本插件注入） │   ZMQ    │ EngineCore.__init__ 包装      │
  │  ├ /v1/chat/completions    │  REQ/REP │  └ 命令监听线程               │
  │  │  中间件：cache_labels/   │ ───────→ │     等引擎空闲后在本进程执行   │
  │  │  cache_edits 扩展字段    │          │     SurgeryPlanner.delete_span│
  │  └ /v1/cache_edits         │          │       └ collective_rpc → 4 worker│
  │     /v1/cache/inspect      │          │        (NPUWorker 补丁，已有) │
  │     /v1/cache/verify       │          │                              │
  └────────────────────────────┘          └──────────────────────────────┘

  接口保持 OpenAI 兼容：无扩展字段的请求 100% 原生透传；
  带扩展字段的请求走 cache-edit 流程（无状态：客户端每次发全量 messages，
  与生产网关一致；删除对上一链手术，压缩后下一请求按前缀缓存命中）。

  扩展字段（chat 请求 body 顶层，标准 OpenAI 客户端忽略）：
    cache_labels:  [{"cache_reference": "toolu_x", "content": "<tool_result 全文>"}]
    cache_edits:   [{"type": "delete", "cache_reference": "toolu_x"}]
    window_blocks: int（W 窗口，默认 0 = 纯 AMORTIZE；≥后缀块数 = EXACT）

配置：CACHE_EDIT_PLUGIN=1（总开关）；CACHE_EDIT_RPC_PORT（默认 25890）。
"""

import asyncio
import json
import os
import threading
import time
import uuid

_ENABLED = os.environ.get("CACHE_EDIT_PLUGIN") == "1"
_RPC_PORT = int(os.environ.get("CACHE_EDIT_RPC_PORT", "25890"))
_RPC_ADDR = f"tcp://127.0.0.1:{_RPC_PORT}"
_MAX_CHAINS = 4  # 链注册表容量（LRU；多会话各自成链，ref 全局唯一）

# ---------------- API 进程侧状态 ----------------
_TOKENIZER = None
_SOCK = None
_SOCK_LOCK = threading.Lock()
_REGISTRY = {"chains": []}   # [{"ids": [...], "labels": {ref: (A,B)}, "ts"}]
_KNOWN_DELETED = set()
_BLOCK_SIZE = None
_APP_STATE = None


def _get_tokenizer(model=None):
    """API 进程 tokenizer：优先用引擎真实模型路径（app.state.args）。

    ⚠ 不能用客户端传的 model 字段——那是 served name（如 qwen36-27b），
    离线环境会去 huggingface.co HEAD 探测并失败。
    """
    global _TOKENIZER
    if _TOKENIZER is None:
        name = model or os.environ.get("CACHE_EDIT_MODEL_PATH")
        if _APP_STATE is not None:
            try:
                args = _APP_STATE.args
                name = getattr(args, "tokenizer", None) or args.model
            except Exception:
                pass
        from transformers import AutoTokenizer
        _TOKENIZER = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    return _TOKENIZER


def _rpc(cmd, timeout=180.0):
    """同步 ZMQ REQ → EngineCore 进程命令通道（调用方用 to_thread 包裹）。"""
    global _SOCK
    import zmq
    with _SOCK_LOCK:
        if _SOCK is None:
            ctx = zmq.Context()
            _SOCK = ctx.socket(zmq.REQ)
            _SOCK.setsockopt(zmq.LINGER, 0)
            _SOCK.connect(_RPC_ADDR)
        poller = zmq.Poller()
        poller.register(_SOCK, zmq.POLLIN)
        _SOCK.send_json(cmd)
        if poller.poll(int(timeout * 1000)):
            return _SOCK.recv_json()
        _SOCK.close(0)
        _SOCK = None
        raise TimeoutError(f"cache-edit core rpc timeout ({timeout}s)")


async def _rpc_async(cmd, timeout=180.0):
    return await asyncio.to_thread(_rpc, cmd, timeout)


async def _get_bs():
    global _BLOCK_SIZE
    if _BLOCK_SIZE is None:
        r = await _rpc_async({"op": "probe"}, timeout=300)
        _BLOCK_SIZE = r.get("block_size", 1536)
    return _BLOCK_SIZE


# ---------------- 链注册表 ----------------
def _register_chain(ids, labels):
    chains = _REGISTRY["chains"]
    chains.append({"ids": list(ids), "labels": dict(labels), "ts": time.time()})
    while len(chains) > _MAX_CHAINS:
        chains.pop(0)


def _resolve_refs(refs):
    """在链注册表里定位每个 ref（最新链优先）。返回 {ref: (chain_idx, A, B)}。"""
    out = {}
    for r in refs:
        found = None
        for ci in range(len(_REGISTRY["chains"]) - 1, -1, -1):
            span = _REGISTRY["chains"][ci]["labels"].get(r)
            if span:
                found = (ci, span[0], span[1])
                break
        if not found:
            raise KeyError(r)
        out[r] = found
    if len({v[0] for v in out.values()}) > 1:
        raise ValueError("edits span multiple chains; ambiguous")
    return out


# ---------------- 删除执行（chat 内联与独立端点共用） ----------------
async def _apply_edits(edits, window_blocks=0):
    """执行 delete 列表（原子：先全解析，再右到左逐个手术）。返回回执。"""
    for e in edits:
        if e.get("type") != "delete":
            raise ValueError(f"unsupported edit type {e.get('type')!r}")
        if not e.get("cache_reference"):
            raise ValueError("edit needs cache_reference")
    refs = [e["cache_reference"] for e in edits]
    if len(set(refs)) != len(refs):
        raise ValueError("duplicate cache_reference in edits")
    try:
        resolved = _resolve_refs(refs)
    except KeyError as e:
        missing = e.args[0]
        raise LookupError(
            f"cache_reference {missing!r} not tracked"
            + (" (already deleted?)" if missing in _KNOWN_DELETED else ""))
    except ValueError as e:
        raise ValueError(str(e))

    chain_ids = _REGISTRY["chains"][next(iter(resolved.values()))[0]]["ids"]
    ci = next(iter(resolved.values()))[0]
    deleted = []
    for r in sorted(refs, key=lambda x: -resolved[x][1]):  # 右到左
        _, A, B = resolved[r]
        rec = await _rpc_async({"op": "delete_span", "ids": chain_ids,
                                "A": A, "B": B, "skip_blocks": window_blocks})
        if rec.get("status") != "ok":
            raise RuntimeError(f"surgery failed: {rec.get('error')}")
        compact = rec.get("compact_ids") or []
        skipped = rec.get("blocks_skipped", 0)
        # 注册链同步更新：ids←compact，幸存 span 左移（后续编辑用新坐标）
        ch = _REGISTRY["chains"][ci]
        if compact:
            ch["ids"] = list(compact)
            for ref2, (a2, b2) in list(ch["labels"].items()):
                if a2 >= B:
                    ch["labels"][ref2] = (a2 - (B - A), b2 - (B - A))
                elif b2 > A:
                    ch["labels"].pop(ref2, None)
            chain_ids = ch["ids"]
        if window_blocks > 0 and skipped > 0 and compact:
            bs = await _get_bs()
            end = min((A // bs + window_blocks) * bs, len(compact))
            if end > 0:
                await _mini_prefill(compact[:end])
        deleted.append({"cache_reference": r, "tokens": B - A,
                        "surgery_ms": rec.get("surgery_ms", 0.0),
                        "blocks_injected": rec.get("blocks_injected", 0),
                        "blocks_skipped": skipped})
        for c2 in _REGISTRY["chains"]:
            c2["labels"].pop(r, None)
        _KNOWN_DELETED.add(r)
    return deleted


async def _mini_prefill(ids):
    from vllm import SamplingParams
    eng = _get_engine_client()
    async for _ in eng.generate({"prompt_token_ids": list(ids)},
                                SamplingParams(temperature=0, max_tokens=1),
                                f"ce-mini-{uuid.uuid4().hex[:8]}"):
        pass


def _get_engine_client(request=None):
    state = request.app.state if request is not None else _APP_STATE
    if state is None:
        raise RuntimeError("app state not ready")
    c = getattr(state, "engine_client", None)
    if c is not None:
        return c
    for name in ("openai_serving_chat", "openai_serving_completion",
                 "anthropic_serving_messages"):
        c = getattr(getattr(state, name, None), "engine_client", None)
        if c is not None:
            return c
    raise RuntimeError("engine client not reachable from app.state")


# ---------------- chat 扩展流程 ----------------
async def _chat_with_cache_edit(request, body):
    """带 cache_labels/cache_edits 的 /v1/chat/completions 处理。"""
    labels = body.get("cache_labels") or []
    edits = body.get("cache_edits") or []
    window = int(body.get("window_blocks") or 0)
    model = body.get("model") or "default"
    # 未传 max_tokens = 不限制（SamplingParams 默认：生成到 EOS/上下文上限）
    mt = body.get("max_tokens")
    max_tokens = int(mt) if mt else None
    temperature = float(body.get("temperature", 0.0))
    if body.get("stream"):
        return _err(400, "stream=true not supported with cache_labels/"
                         "cache_edits (v1)")

    # 1) 内联删除（对上一链手术；本请求 messages 应已是被删内容移除后的形态）
    deleted = []
    if edits:
        try:
            deleted = await _apply_edits(edits, window)
        except LookupError as e:
            msg = str(e)
            return _err(409 if "already deleted" in msg else 404, msg)
        except ValueError as e:
            return _err(400, str(e))
        except RuntimeError as e:
            # 手术目标不在缓存（链块被逐出/链不足一个块）——冲突态而非内部错误
            return _err(409, str(e))

    # 2) 渲染 prompt（标准 messages → chat template）
    tok = _get_tokenizer(model)
    try:
        text = tok.apply_chat_template(body.get("messages") or [],
                                       tokenize=False,
                                       add_generation_prompt=True)
    except Exception as e:
        return _err(400, f"chat template render failed: {e}")
    ids = tok.encode(text, add_special_tokens=False)

    # 3) 标签 span 定位（content 须在渲染文本中逐字出现）
    spans = {}
    search_from = 0
    for lb in labels:
        ref, content = lb.get("cache_reference"), lb.get("content")
        if not ref or content is None:
            return _err(400, "cache_label needs cache_reference and content")
        pos = text.find(content, search_from)
        if pos < 0:
            # chat template 会 trim 消息尾随空白——标签恰为消息末段时其
            # 尾部 \n 不在渲染文本里；降级用 rstrip 内容再找一次
            stripped = content.rstrip()
            if stripped and stripped != content:
                pos = text.find(stripped, search_from)
                if pos >= 0:
                    content = stripped
        if pos < 0:
            return _err(400, f"label {ref!r} content not found verbatim in "
                             "rendered prompt (messages 必须含该 tool_result "
                             "全文)")
        a = len(tok.encode(text[:pos], add_special_tokens=False))
        b = len(tok.encode(text[:pos + len(content)],
                           add_special_tokens=False))
        spans[ref] = (a, b)
        search_from = pos + len(content)

    # 4) 生成
    from vllm import SamplingParams
    eng = _get_engine_client(request)
    rid = f"chatce-{uuid.uuid4().hex[:12]}"
    out_text, cached, n_gen = "", 0, 0
    async for out in eng.generate(
            {"prompt_token_ids": ids},
            SamplingParams(temperature=temperature, max_tokens=max_tokens),
            rid):
        if out.outputs:
            out_text = out.outputs[0].text
            n_gen = len(out.outputs[0].token_ids)
        cached = max(cached, _read_cached(out))

    # 5) 注册新链（下一轮删除的对象）
    _register_chain(ids, spans)
    return {
        "id": rid, "object": "chat.completion",
        "created": int(time.time()), "model": model,
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": out_text}}],
        "usage": {"prompt_tokens": len(ids),
                  "completion_tokens": n_gen,
                  "total_tokens": len(ids) + n_gen,
                  "cached_tokens": cached,
                  "recomputed_tokens": len(ids) - cached,
                  "cache_deleted_input_tokens": sum(d["tokens"]
                                                    for d in deleted),
                  "deleted": deleted},
        "cache_labels_registered": list(spans.keys()),
    }


def _read_cached(out):
    """RequestOutput 的前缀命中数：直接属性优先，metrics 兜底。"""
    v = getattr(out, "num_cached_tokens", None)
    if v:
        return int(v)
    m = getattr(out, "metrics", None)
    v = getattr(m, "num_cached_tokens", None)
    return int(v) if v else 0


def _err(code, msg):
    return {"error": {"message": msg, "type": "cache_edit_error",
                      "code": code},
            "status_code": code}


def _is_err(x):
    return isinstance(x, dict) and "status_code" in x


# ---------------- Router（cache edit 专属端点）----------------
def _build_router():
    from fastapi import APIRouter, Request
    from fastapi.responses import JSONResponse
    from vllm import SamplingParams

    router = APIRouter()

    @router.post("/v1/cache_edits")
    async def cache_edits(request: Request):
        body = await request.json()
        edits = body.get("edits") or []
        window = int(body.get("window_blocks") or 0)
        if not edits:
            return JSONResponse(status_code=400, content={"error":
                                                          "edits required"})
        try:
            deleted = await _apply_edits(edits, window)
        except LookupError as e:
            msg = str(e)
            return JSONResponse(status_code=409 if "already deleted" in msg
                                else 404, content={"error": msg})
        except ValueError as e:
            return JSONResponse(status_code=400, content={"error": str(e)})
        except RuntimeError as e:
            # 手术目标不在缓存（链块被逐出/链不足一个块）——冲突态而非内部错误
            return JSONResponse(status_code=409, content={"error": str(e)})
        return {"cache_deleted_input_tokens": sum(d["tokens"]
                                                  for d in deleted),
                "deleted": deleted,
                "total_ms": round(sum(d["surgery_ms"] for d in deleted), 1)}

    @router.get("/v1/cache/inspect")
    async def cache_inspect():
        try:
            core = await _rpc_async({"op": "inspect"})
        except Exception as e:
            core = {"error": str(e)}
        chains = [{"num_tokens": len(c["ids"]),
                   "labels": {k: list(v) for k, v in c["labels"].items()},
                   "ts": c["ts"]} for c in _REGISTRY["chains"]]
        return {"block_size": _BLOCK_SIZE, "engine": core,
                "registry_chains": chains,
                "known_deleted": sorted(_KNOWN_DELETED)}

    @router.post("/v1/cache/verify")
    async def cache_verify(request: Request):
        """A/B 同流双算（debug，自包含）：种子前缀先入缓存→A 命中续算；
        uncache 后 B 从零重算。验证命中路径与重算路径的一致性。"""
        body = await request.json()
        text = body.get("text", "hi")
        max_tokens = int(body.get("max_tokens") or 256)
        tok = _get_tokenizer()
        # 种子前缀 ~2 块，不依赖任何在册链（删除操作后仍可运行）
        seed = "[cache-edit verify] 前缀种子段，用于自包含 A/B 命中验证。\n"
        prefix = tok.encode(seed * 120, add_special_tokens=False)
        ids = prefix + tok.encode(text, add_special_tokens=False)
        eng = _get_engine_client(request)

        async def gen():
            t0, txt, cached = time.time(), "", 0
            async for out in eng.generate(
                    {"prompt_token_ids": ids},
                    SamplingParams(temperature=0, max_tokens=max_tokens),
                    f"ceverify-{uuid.uuid4().hex[:8]}"):
                if out.outputs:
                    txt = out.outputs[0].text
                cached = max(cached, _read_cached(out))
            return {"cached_tokens": cached, "text": txt[:200],
                    "total_s": round(time.time() - t0, 2)}

        # 种子：把前缀块种进缓存（1 token 生成即可）
        async for _ in eng.generate(
                {"prompt_token_ids": prefix},
                SamplingParams(temperature=0, max_tokens=1),
                f"ceseed-{uuid.uuid4().hex[:8]}"):
            pass
        a = await gen()                    # A: 命中续算
        await _rpc_async({"op": "uncache", "ids": ids})
        b = await gen()                    # B: 从零重算
        match = 0
        for x, y in zip(a["text"], b["text"]):
            if x != y:
                break
            match += 1
        return {"A": a, "B": b, "char_match": match}

    @router.get("/v1/cache/edit/health")
    async def health():
        try:
            core = await _rpc_async({"op": "probe"}, timeout=10)
            return {"ok": True, "engine_core": "up",
                    "block_size": core.get("block_size"),
                    "rpc_port": _RPC_PORT,
                    "chains": len(_REGISTRY["chains"])}
        except Exception as e:
            return {"ok": False, "error": str(e), "rpc_port": _RPC_PORT}

    return router


# ---------------- build_app / chat 中间件注入 ----------------
def patch_build_app():
    """API 进程：包装 vllm 的 build_app，追加 cache-edit 路由与 chat 中间件。

    覆盖三条构建路径：vllm serve CLI（cli/serve.py 规范导入
    vllm.entrypoints.openai.api_server.run_server）、新合并路径
    vllm.entrypoints.api_server、以及 python -m 直跑（模块作 __main__，
    补丁须落在 __main__ 的全局命名空间上才生效）。
    """
    import sys
    targets = {}
    for mod_path in ("vllm.entrypoints.api_server",
                     "vllm.entrypoints.openai.api_server"):
        try:
            import importlib
            m = importlib.import_module(mod_path)
            if hasattr(m, "build_app"):
                targets[mod_path] = m
        except Exception:
            pass
    # python -m 直跑：模块以 __main__ 身份执行，规范名副本与它是两个对象
    main_mod = sys.modules.get("__main__")
    if main_mod is not None and hasattr(main_mod, "build_app") \
            and getattr(main_mod, "__name__", "") == "__main__":
        main_file = getattr(main_mod, "__file__", "") or ""
        if "api_server" in main_file:
            targets["__main__"] = main_mod

    def _wrap(as_mod):
        if getattr(as_mod, "_cache_edit_patched", False):
            return
        orig_build = as_mod.build_app

        def build_app_with_cache_edit(*a, _orig=orig_build, **kw):
            app = _orig(*a, **kw)
            try:
                if not getattr(app, "_cache_edit_app_patched", False):
                    app.include_router(_build_router())

                    async def cache_edit_chat_mw(request, call_next):
                        global _APP_STATE
                        _APP_STATE = request.app.state
                        if request.url.path != "/v1/chat/completions":
                            return await call_next(request)
                        raw = await request.body()
                        try:
                            body = json.loads(raw)
                        except Exception:
                            body = None
                        if not isinstance(body, dict) or not (
                                "cache_labels" in body
                                or "cache_edits" in body):
                            # 原生请求：直接透传。body 已被读取并缓存在
                            # Starlette _CachedRequest 上（self._body），
                            # wrapped_receive 状态机会自动向下游回放一次，
                            # 之后转发原始 receive 等 http.disconnect——
                            # ⚠ 切勿自行覆盖 request._receive：那条路径
                            # 不经过缓存，会把 body 泄给 listen_for_disconnect
                            return await call_next(request)
                        try:
                            result = await _chat_with_cache_edit(request,
                                                                 body)
                        except Exception as e:
                            return _json_response(500, {"error": repr(e)})
                        if _is_err(result):
                            return _json_response(result["status_code"],
                                                  result["error"])
                        return _json_response(200, result)

                    try:
                        app.middleware("http")(cache_edit_chat_mw)
                    except RuntimeError:
                        # vllm serve CLI 先启动 app 再补路由：装饰器路径被
                        # Starlette 拒绝（"after an application has started"），
                        # 手动注入 user_middleware 并重建中间件栈
                        from starlette.middleware import Middleware as SMw
                        from starlette.middleware.base import BaseHTTPMiddleware
                        app.user_middleware.insert(
                            0, SMw(BaseHTTPMiddleware,
                                   dispatch=cache_edit_chat_mw))
                        app.middleware_stack = app.build_middleware_stack()
                    app._cache_edit_app_patched = True

                print(f"[cache-edit-serve] router + chat middleware attached "
                      f"via {getattr(as_mod, '__name__', '?')} "
                      f"(rpc {_RPC_ADDR})", flush=True)
            except Exception as e:
                print(f"[cache-edit-serve] patch failed: {e}", flush=True)
            return app

        as_mod.build_app = build_app_with_cache_edit
        as_mod._cache_edit_patched = True

    for m in targets.values():
        try:
            _wrap(m)
        except Exception as e:
            print(f"[cache-edit-serve] wrap {m} failed: {e}", flush=True)


def _json_response(code, payload):
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=code, content=payload)


# ---------------- EngineCore 进程侧：命令通道 ----------------
def patch_engine_core():
    """EngineCore 子进程：借 get_supported_tasks（启动握手必经、晚于构造）
    抓实例并起 ZMQ REP 命令监听。插件在 EngineCore.__init__ 内部才加载，
    直接补丁 __init__ 对当次构造无效——必须钩 post-init 方法。"""
    try:
        from vllm.v1.engine.core import EngineCore
    except Exception:
        return
    if getattr(EngineCore, "_cache_edit_listener_hook", False):
        return
    orig_gts = EngineCore.get_supported_tasks

    def gts_with_listener(self):
        try:
            _start_core_listener(self)
        except Exception as e:
            print(f"[cache-edit-core] listener start failed: {e}", flush=True)
        return orig_gts(self)

    EngineCore.get_supported_tasks = gts_with_listener
    EngineCore._cache_edit_listener_hook = True


def _start_core_listener(core):
    import zmq
    global _CORE_PLANNER
    if getattr(core, "_cache_edit_listener_on", False):
        return
    core._cache_edit_listener_on = True

    def planner():
        global _CORE_PLANNER
        if _CORE_PLANNER is None:
            from cache_edit_plugin.surgery_planner import SurgeryPlanner
            _CORE_PLANNER = SurgeryPlanner(core)
        return _CORE_PLANNER

    def handle(msg):
        op = msg.get("op")
        if op == "probe":
            p = planner()
            return {"status": "ok", "block_size": p.bs,
                    "free_blocks": p.bp.free_block_queue.num_free_blocks,
                    "hash_map_size": len(p.bp.cached_block_hash_to_block)}
        if op == "delete_span":
            t0 = time.time()
            r = planner().delete_span(msg["ids"], msg["A"], msg["B"],
                                      skip_blocks=int(msg.get("skip_blocks")
                                                      or 0))
            r.pop("verify", None)
            r["status"] = "ok"
            r["surgery_ms"] = round((time.time() - t0) * 1000, 1)
            return r
        if op == "inspect":
            p = planner()
            ids = msg.get("ids") or []
            blocks = p.block_ids_of(ids) if ids else []
            return {"status": "ok", "block_size": p.bs,
                    "full_blocks": len([b for b in blocks if b is not None]),
                    "chain_block_ids": blocks,
                    "hash_map_size": len(p.bp.cached_block_hash_to_block),
                    "free_blocks": p.bp.free_block_queue.num_free_blocks}
        if op == "uncache":
            return {"status": "ok",
                    "uncached_entries": planner().uncache(msg["ids"])}
        return {"status": "error", "error": f"unknown op {op!r}"}

    def worker():
        ctx = zmq.Context()
        sock = ctx.socket(zmq.REP)
        sock.bind(_RPC_ADDR)
        print(f"[cache-edit-core] command channel on {_RPC_ADDR} "
              f"(pid={os.getpid()})", flush=True)
        while True:
            try:
                msg = sock.recv_json()
                # 等引擎空闲（调度器无在途请求）再动缓存——避免与调度并发
                # 修改 block_pool。串行测试场景天然满足；有在途请求时等待。
                t0 = time.time()
                while core.scheduler.has_requests():
                    if time.time() - t0 > 120:
                        break
                    time.sleep(0.05)
                if core.scheduler.has_requests():
                    sock.send_json({"status": "error",
                                    "error": "engine busy (120s)"})
                else:
                    sock.send_json(handle(msg))
            except Exception as e:
                try:
                    sock.send_json({"status": "error", "error": repr(e)})
                except Exception:
                    pass

    threading.Thread(target=worker, daemon=True,
                     name="cache-edit-rpc").start()


_CORE_PLANNER = None


def register_serving():
    """由 cache_edit_plugin.register() 调用（所有进程都会执行，各自激活）。"""
    if not _ENABLED:
        return
    patch_engine_core()   # 仅在 EngineCore 子进程生效
    patch_build_app()     # 仅在 API server 进程生效
