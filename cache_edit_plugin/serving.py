# SPDX-License-Identifier: Apache-2.0
"""Cache Edit 插件 —— serve 集成（契约 v2：plugin-port-v2）。

两条集成线（与插件 v1 相同的壳，契约 v2 的芯）：

  API 进程
    - patch_build_app：挂 /v1/cache/* 运维路由 + /v1/chat/completions
      HTTP 中间件（raw body 分流：session_id 或 cache_control 标记）
    - _chat_with_cache_edit：v2 托管管线（与侵入式 flow.handle_chat 同构）
        1. 契约校验（标记扫描——非法值/挂法 400）
        2. 三态分类（本地记录 → carried-local；候选 → 查共享账本一次 →
           carried-locally-missing / fresh；账本不可达 → 候选当 fresh 降级）
        3. 追平（prefill 前）：本地态物化 → 逐 token 前缀比对守卫 →
           delete_spans 剔除别处执行的删除 → 压缩链（失败退全量）
        4. 有效 prompt = 共享态物化（carried 剥离、fresh 保留渲染——先答后删）
        5. 生成（fresh 内容在本轮上下文，TTFT 与不带删除的请求一致）
        6. 生成后：fresh 手术（当前请求链）→ 最终链
        7. 注册（链, 本地记录）原子更新；fresh 执行 → 响应前追加写透账本
        8. 回执：cache_deleted_input_tokens 仅计本轮 fresh 删除
  EngineCore 进程
    - patch_engine_core（get_supported_tasks 钩子）→ ZMQ ROUTER 命令监听
      + 手术闭包投递（post_step drain / idle 回调——主循环线程串行，
      与调度器互斥；等价侵入式的 UTILITY 通道语义）

门禁（与侵入式 cache_edit/__init__ 同一语义）：CACHE_EDIT_PLUGIN=1 且
CACHE_EDIT_API 非 1 时——携带扩展的请求显式 400、/v1/cache/* 不挂载、
普通请求 100% 原生。CACHE_EDIT_PLUGIN=0 时插件整体离场（纯上游行为）。
"""

import asyncio
import json
import os
import threading
import time
import uuid

from . import compat
from . import materialize
from .session_state import SessionRegistry
from .ledger import get_ledger

_ENABLED = os.environ.get("CACHE_EDIT_PLUGIN") == "1"
_RPC_PORT = int(os.environ.get("CACHE_EDIT_RPC_PORT", "25890"))
_RPC_ADDR = f"tcp://127.0.0.1:{_RPC_PORT}"
_IDLE_WAIT = os.environ.get("CACHE_EDIT_IDLE_WAIT") == "1"

# 开放范围总开关（internal-only）：与侵入式 cache_edit/__init__ 同源语义。
# 默认关——外部暴露的部署不得开启。
API_ENABLED = os.environ.get("CACHE_EDIT_API") == "1"

# ---------------- API 进程侧状态 ----------------
_TOKENIZER = None
_REGISTRY = SessionRegistry()   # 实例内内存态：链 + 本地记录（追平原料）
_LEDGER = get_ledger()          # 共享删除账本（memory/http/redis）
_APP_STATE = None


def _log(msg):
    print(f"[cache-edit-serve] {msg}", flush=True)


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
    """同步 ZMQ DEALER → EngineCore ROUTER 命令通道（每次调用独立 socket，
    并发安全，无全局锁）。调用方用 to_thread 包裹。"""
    import zmq
    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.DEALER)
    sock.setsockopt(zmq.LINGER, 0)
    sock.connect(_RPC_ADDR)
    try:
        sock.send_multipart([json.dumps(cmd).encode()])
        poller = zmq.Poller()
        poller.register(sock, zmq.POLLIN)
        if poller.poll(int(timeout * 1000)):
            parts = sock.recv_multipart()
            for f in parts:
                if f.strip():
                    return json.loads(f)
            return {"status": "error", "error": "empty reply"}
        raise TimeoutError(f"cache-edit core rpc timeout ({timeout}s)")
    finally:
        sock.close(0)


async def _rpc_async(cmd, timeout=180.0):
    return await asyncio.to_thread(_rpc, cmd, timeout)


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


def _json_response(code, payload):
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=code, content=payload)


# ---------------- 标记段定位（文档序 + 内部 occurrence 消歧）----------------
def _find_occurrence(text, content, n):
    """content 第 n 次出现（1-based）的起始下标；不足返回 -1。"""
    pos = -1
    for _ in range(n):
        pos = text.find(content, pos + 1)
        if pos < 0:
            return -1
    return pos


class _TokenIndexer:
    """字符位置 → 其前的完整 token 数（全文一次编码 + offset_mapping
    二分；slow tokenizer 不支持 offsets 时降级逐次编码）。"""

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


def _locate_segments(segments, wanted, text, tok):
    """标记段（文档序）→ {pos: (tokA, tokB)}；找不到 → ValueError。

    定位口径与旧版 label 定位一致（occurrence 消歧 + 消息末段 rstrip
    降级），span 覆盖段文本（含内部尾随 \\n；末段 rstrip 与模板 strip
    对齐——手术剔除后与下一轮物化剥离逐字节对齐）。
    """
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
            raise ValueError(
                f"marked content at position {seg['pos']} not found "
                f"verbatim in rendered prompt")
        out[seg["pos"]] = (idx(pos), idx(pos + len(content)))
    missing = want - set(out)
    if missing:
        raise ValueError(f"marked positions not renderable: {sorted(missing)}")
    return out


# ---------------- chat 托管流程（契约 v2，与侵入式 flow 同构）----------------
def _warn_dropped(sid, local, marks, n_msgs):
    """漏带标记告警：本地已删但请求未标记（客户端纪律排障信号）。"""
    for p in sorted(local):
        if p not in marks:
            try:
                mi = int(p.split(".")[0])
            except ValueError:
                continue
            if mi < n_msgs:
                _log(f"WARNING session={sid}: position {p} deleted locally "
                     f"but unmarked in this request — deleted content may "
                     f"resurrect (client dropped the mark)")


# ---------------- 追平（prefill 前，作用于本地旧链）----------------
async def _catchup(tok, sid, body, messages, chain, local,
                   carried_local, catchup):
    """追平手术：本地态物化定位 → 前缀比对守卫 → delete_spans。

    坐标同源守卫：span 在"同步前本地态"的物化里定位（append-only 下
    其前缀恰为旧链——共享态渲染里追平目标不存在，无从表达）。
    守卫不过 / 手术失败 → False（调用方退全量，注册表不动）。
    成功 → 注册表更新为（压缩链, local ∪ catchup），返回 True。
    """
    ctk = body.get("chat_template_kwargs") or {}
    msgs_local, segs_local = materialize.materialize(
        messages, tools=body.get("tools"),
        strip_positions=set(carried_local))
    text_local = tok.apply_chat_template(
        msgs_local, tokenize=False, add_generation_prompt=True, **ctk)
    T_local = tok.encode(text_local, add_special_tokens=False)
    # 生成提示后缀（Qwen3.6 恒带 <think> 脚手架——enable_thinking=False
    # 也只是空块）不能与后续历史轮的 assistant 渲染前缀对齐：链尾脚手架
    # 对上"历史里同一轮的 assistant 消息"必然分叉。守卫比较前从两侧
    # 剥掉等长后缀（当前 cTk 与链渲染时不同 → 长度不符 → 守卫自然拒绝）。
    text_nogen = tok.apply_chat_template(
        msgs_local, tokenize=False, add_generation_prompt=False, **ctk)
    n_gen = len(T_local) - len(
        tok.encode(text_nogen, add_special_tokens=False))
    hist_len = max(0, len(chain) - n_gen)
    if hist_len <= 0:
        _log(f"catchup guard: chain shorter than generation prompt "
             f"session={sid}; nothing to catch up -> full prefill")
        return False
    if list(T_local[:hist_len]) != list(chain[:hist_len]):
        _log(f"catchup guard: re-render mismatch session={sid} "
             f"(history rewritten?); skipping catchup -> full prefill")
        return False
    spans = _locate_segments(segs_local, catchup, text_local, tok)
    span_list = sorted(spans[p] for p in catchup)
    rec = await _rpc_async({"op": "delete_spans", "ids": list(chain),
                            "spans": span_list})
    if rec.get("status") != "ok":
        raise RuntimeError(f"catchup surgery failed: {rec.get('error')}")
    compact = rec.get("compact_ids") or []
    _REGISTRY.record(sid, compact, set(local) | set(catchup))
    _log(f"catchup session={sid}: spans={sorted(catchup)} "
         f"chain {len(chain)} -> {len(compact)} tokens, "
         f"surgery {rec.get('surgery_ms', 0):.1f}ms")
    return True


# ---------------- fresh 手术（生成后，作用于当前请求链）----------------
async def _execute_fresh(ids, fresh_spans, segments):
    """生成后执行 fresh 删除（先答后删的第二半）。

    返回 (deleted 回执, edit_errors, compact_ids 或 None)。
    运行期失败 → 回执 200 + edit_errors（契约不变）；记账由调用方
    无条件写透（claim 语义——手术失败时下轮追平自愈 KV）。
    """
    if not fresh_spans:
        return [], [], None
    refs = {s["pos"]: s["ref"] for s in segments}
    span_list = sorted(fresh_spans.values())
    try:
        rec = await _rpc_async({"op": "delete_spans", "ids": list(ids),
                                "spans": span_list})
        if rec.get("status") != "ok":
            raise RuntimeError(f"surgery failed: {rec.get('error')}")
        compact = rec.get("compact_ids") or []
        deleted = [{"ref": refs.get(p, p),
                    "tokens": B - A,
                    "surgery_ms": rec.get("surgery_ms", 0.0),
                    "blocks_injected": rec.get("blocks_injected", 0)}
                   for p, (A, B) in sorted(fresh_spans.items())]
        return deleted, [], compact
    except Exception as e:
        _log(f"fresh surgery failed ({e!r}); ledger still records the "
             f"deletion (next-turn catchup heals the KV)")
        return [], [{"error": str(e)}], None


async def _chat_with_cache_edit(request, body):
    """带 session_id / cache_control 标记的 /v1/chat/completions 处理
    （契约 v2：先答后删 + 三态分类 + 追平）。

    返回：非流式 → 完整响应 dict；流式 → StreamingResponse（SSE）；
    错误 → _err dict（中间件转 4xx）。
    """
    if not API_ENABLED:
        return _err(
            400,
            "cache-edit API is internal-only and disabled on this deployment "
            "(set CACHE_EDIT_API=1 to enable); the request carried cache-edit "
            "extension fields, so it is rejected explicitly instead of being "
            "silently ignored")

    sid = body.get("session_id") or "default"
    model = body.get("model") or "default"
    messages = [m for m in (body.get("messages") or [])
                if isinstance(m, dict)]
    mt = body.get("max_tokens")
    max_tokens = int(mt) if mt else None
    t = body.get("temperature")
    temperature = float(t) if t is not None else 0.0

    # ---- 1) 契约校验：标记扫描（非法值/挂法 400）----
    try:
        marks = materialize.scan_marks(messages)
    except ValueError as e:
        return _err(400, str(e))

    # ---- 2) 三态分类 ----
    chain, local = _REGISTRY.get(sid)
    carried_local = sorted(p for p in marks if p in local)
    candidates = sorted(p for p in marks if p not in local)
    catchup, fresh = [], []
    if candidates:
        shared = await _LEDGER.read(sid)     # None = 不可达（降级）
        if shared is None:
            _log(f"ledger unreachable; treating {len(candidates)} "
                 f"candidate mark(s) as fresh (degraded, self-healing)")
            fresh = candidates
        else:
            catchup = [p for p in candidates if p in shared]
            fresh = [p for p in candidates if p not in shared]
    _warn_dropped(sid, local, marks, len(messages))

    # ---- 3) 追平（prefill 前；仅当有本地旧链且存在 missing）----
    if catchup and chain:
        tok = _get_tokenizer(model)
        try:
            await _catchup(tok, sid, body, messages, chain, local,
                           carried_local, catchup)
        except Exception as e:
            _log(f"catchup failed -> full prefill: {e!r}")

    # ---- 4) 有效 prompt（共享态物化：carried 剥离、fresh 保留渲染）----
    strip_all = set(carried_local) | set(catchup)
    ctk = body.get("chat_template_kwargs") or {}
    tok = _get_tokenizer(model)
    if materialize.is_managed(messages):
        try:
            msgs_eff, segments = materialize.materialize(
                messages, tools=body.get("tools"),
                strip_positions=strip_all)
        except ValueError as e:
            return _err(400, str(e))
        text = tok.apply_chat_template(
            msgs_eff, tokenize=False, add_generation_prompt=True, **ctk)
    else:
        segments = []
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **ctk)
    ids = tok.encode(text, add_special_tokens=False)
    try:
        fresh_spans = _locate_segments(segments, fresh, text, tok)
    except ValueError as e:
        return _err(400, str(e))

    # ---- 5/6) 生成（先答后删：fresh 内容在本轮上下文）----
    from vllm import SamplingParams
    eng = _get_engine_client(request)
    rid = f"chatce-{uuid.uuid4().hex[:12]}"
    sampling = SamplingParams(temperature=temperature, max_tokens=max_tokens)

    if body.get("stream"):
        return _stream_chat_response(eng, rid, ids, fresh_spans, segments,
                                     sid, model, sampling, strip_all,
                                     sorted(fresh), carried_local)

    out_text, cached, n_gen = "", 0, 0
    async for out in eng.generate({"prompt_token_ids": ids}, sampling, rid):
        if out.outputs:
            out_text = out.outputs[0].text
            n_gen = len(out.outputs[0].token_ids)
        cached = max(cached, _read_cached(out))

    # ---- 7) 术后 fresh 手术 + 注册 + 账本写透 ----
    deleted, edit_errors, compact = await _execute_fresh(
        ids, fresh_spans, segments)
    new_local = set(strip_all) | (set(fresh) if compact is not None else set())
    _REGISTRY.record(sid, compact if compact is not None else list(ids),
                     new_local)
    if fresh:
        await _LEDGER.append(sid, set(fresh))   # 响应前写透（claim 语义）

    del_tok = sum(d["tokens"] for d in deleted)
    return {
        "id": rid, "object": "chat.completion",
        "created": int(time.time()), "model": model,
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant",
                                 "content": out_text}}],
        "usage": {"prompt_tokens": len(ids),
                  "completion_tokens": n_gen,
                  "total_tokens": len(ids) + n_gen,
                  "cached_tokens": cached,
                  "recomputed_tokens": len(ids) - cached,
                  "prompt_tokens_details": {
                      "cached_tokens": cached,
                      "cache_deleted_input_tokens": del_tok},
                  "cache_deleted_input_tokens": del_tok,
                  "deleted": deleted,
                  "edit_errors": edit_errors},
        "cache_marks": {"fresh": sorted(fresh),
                        "carried_local": sorted(carried_local),
                        "caught_up": sorted(catchup)},
    }


# ---------------- 流式路径 ----------------
def _stream_chat_response(eng, rid, ids, fresh_spans, segments, sid, model,
                          sampling, strip_all, fresh, carried_local):
    """流式 chat.completion.chunk（SSE）——先答后删 + 追平/回执契约。

    进入本函数时分类/追平/有效 prompt 已完成；流中仅生成增量。正常完成
    后：fresh 手术 → 注册最终链 → 账本写透 → usage 尾帧 → [DONE]。
    客户端提前断开：finally 兜底注册（ids, strip_all）——fresh 未执行
    未记账，下轮按 fresh 重来（幂等）。
    """
    from starlette.responses import StreamingResponse

    async def gen():
        base = {"id": rid, "object": "chat.completion.chunk",
                "created": int(time.time()), "model": model}
        out_text, cached, n_gen, finish = "", 0, 0, None
        registered = False

        def sse(obj):
            return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

        # 首帧：role delta（OpenAI 惯例）
        yield sse({**base, "choices": [{"index": 0,
                   "delta": {"role": "assistant", "content": ""},
                   "finish_reason": None}]})
        try:
            async for out in eng.generate({"prompt_token_ids": ids},
                                          sampling, rid):
                cached = max(cached, _read_cached(out))
                if not out.outputs:
                    continue
                o = out.outputs[0]
                n_gen = len(o.token_ids)
                # o.text 为累积文本；增量 = 尾部差分（异常收缩则全量重发）
                if o.text.startswith(out_text):
                    delta = o.text[len(out_text):]
                else:
                    delta = o.text
                out_text = o.text
                if delta:
                    yield sse({**base, "choices": [{"index": 0,
                               "delta": {"content": delta},
                               "finish_reason": None}]})
                if o.finish_reason:
                    finish = o.finish_reason
                    break
            if finish is None:
                finish = "stop"
            # 先答后删：正常完成后执行 fresh 手术（回执进 usage 尾帧）
            deleted, edit_errors, compact = await _execute_fresh(
                ids, fresh_spans, segments)
            new_local = set(strip_all) | \
                (set(fresh) if compact is not None else set())
            _REGISTRY.record(sid, compact if compact is not None else list(ids),
                             new_local)
            registered = True
            if fresh:
                await _LEDGER.append(sid, set(fresh))
            del_tok = sum(d["tokens"] for d in deleted)
            yield sse({**base, "choices": [{"index": 0, "delta": {},
                       "finish_reason": finish}]})
            yield sse({**base, "choices": [], "usage": {
                "prompt_tokens": len(ids),
                "completion_tokens": n_gen,
                "total_tokens": len(ids) + n_gen,
                "cached_tokens": cached,
                "recomputed_tokens": len(ids) - cached,
                "prompt_tokens_details": {
                    "cached_tokens": cached,
                    "cache_deleted_input_tokens": del_tok},
                "cache_deleted_input_tokens": del_tok,
                "deleted": deleted,
                "edit_errors": edit_errors},
                "cache_marks": {"fresh": sorted(fresh),
                                "carried_local": sorted(carried_local)}})
            yield "data: [DONE]\n\n"
        except Exception as e:
            _log(f"stream {rid} aborted: {e!r}")
            # 不发 [DONE]：客户端以流异常终止感知错误
        finally:
            if not registered:
                _REGISTRY.record(sid, list(ids), set(strip_all))

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})


# ---------------- Router（cache edit 专属端点，契约 v2）----------------
def _build_router():
    from fastapi import APIRouter, Request
    from vllm import SamplingParams

    router = APIRouter()

    @router.post("/v1/cache/reset")
    async def cache_reset():
        """清空引擎 prefix cache 与本实例注册表（账本不动）。

        用途：测试隔离 / 单实例冷启动模拟——重启语义（KV 冷 + 链丢弃），
        删除状态由共享账本保住（下一请求按账本物化剥离，零复活）。
        """
        try:
            rec = await _rpc_async({"op": "reset_cache"}, timeout=60)
        except Exception as e:
            return _json_response(500, {"error": repr(e)})
        if rec.get("status") != "ok":
            return _json_response(500, rec)
        _REGISTRY.clear()
        return rec

    @router.get("/v1/cache/inspect")
    async def cache_inspect():
        """本实例视图（instance-local）：链账本 + 引擎块级审计。"""
        try:
            core = await _rpc_async({"op": "inspect"})
        except Exception as e:
            core = {"error": str(e)}
        sessions = {}
        for sid, info in _REGISTRY.all_sessions().items():
            chain = _REGISTRY.chain(sid)
            out = {"chain_tokens": info["chain_tokens"],
                   "deleted_local": info["deleted"],
                   "engine_cached_blocks": None}
            if chain:
                try:
                    rec = await _rpc_async({"op": "inspect", "ids": chain})
                    out["engine_cached_blocks"] = rec.get("full_blocks")
                    out["chain_block_ids"] = rec.get("chain_block_ids")
                except Exception as e:
                    out["engine_cached_blocks"] = f"error:{e}"
            sessions[sid] = out
        return {"block_size": (core or {}).get("block_size"),
                "engine": core,
                "ledger": _LEDGER.describe(),
                "note": "instance-local view; the deletion truth is the "
                        "shared ledger (see /v1/cache/refs)",
                "sessions": sessions}

    @router.get("/v1/cache/refs")
    async def cache_refs(request: Request):
        """会话对账：本实例本地记录 vs 共享账本（debug）。"""
        sid = request.query_params.get("session_id") or "default"
        chain, local = _REGISTRY.get(sid)
        ledger = await _LEDGER.read(sid)
        return {"session_id": sid,
                "chain_tokens": len(chain) if chain else 0,
                "deleted_local": sorted(local),
                "deleted_ledger": (sorted(ledger)
                                   if ledger is not None else "UNREACHABLE"),
                "missing_locally": (sorted(set(ledger or set()) - local)
                                    if ledger is not None else None)}

    @router.post("/v1/cache/verify")
    async def cache_verify(request: Request):
        """A/B 同流双算（debug，自包含）：种子前缀先入缓存→A 命中续算；
        uncache 后 B 从零重算。验证命中路径与重算路径的一致性。"""
        body = await request.json()
        text = body.get("text", "hi")
        max_tokens = int(body.get("max_tokens") or 256)
        tok = _get_tokenizer()
        eng = _get_engine_client(request)
        seed = "[cache-edit verify] 前缀种子段，用于自包含 A/B 命中验证。\n"
        prefix = tok.encode(seed * 120, add_special_tokens=False)
        ids = prefix + tok.encode(text, add_special_tokens=False)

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
                    "workers": core.get("workers"),
                    "rpc_port": _RPC_PORT,
                    "sessions_local": len(_REGISTRY.all_sessions()),
                    "ledger": _LEDGER.describe(),
                    "mode": "plugin",
                    "compat": compat.get_report()}
        except Exception as e:
            return {"ok": False, "error": str(e), "rpc_port": _RPC_PORT,
                    "sessions_local": len(_REGISTRY.all_sessions()),
                    "ledger": _LEDGER.describe(),
                    "mode": "plugin",
                    "compat": compat.get_report()}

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
                    if API_ENABLED:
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
                        # 分流判据（契约 v2）：顶层 session_id 存在，或消息
                        # 携带 cache_control 标记（任意取值——非法值也要进
                        # 托管路径，在标记扫描处得到显式 400）。无任何扩展
                        # → 100% 原生透传。body 已被读取并缓存在 Starlette
                        # _CachedRequest 上（self._body），wrapped_receive
                        # 状态机会自动向下游回放一次，之后转发原始 receive
                        # 等 http.disconnect——
                        # ⚠ 切勿自行覆盖 request._receive：那条路径不经过
                        # 缓存，会把 body 泄给 listen_for_disconnect
                        msgs = body.get("messages") if isinstance(
                            body, dict) else None
                        managed = isinstance(body, dict) and (
                            "session_id" in body
                            or (isinstance(msgs, list)
                                and materialize.has_marks(msgs)))
                        if not managed:
                            return await call_next(request)
                        try:
                            result = await _chat_with_cache_edit(request,
                                                                 body)
                        except Exception as e:
                            return _json_response(500, {"error": repr(e)})
                        if _is_err(result):
                            return _json_response(result["status_code"],
                                                  result["error"])
                        if not isinstance(result, dict):
                            # StreamingResponse（stream=true 路径）直通
                            return result
                        return _json_response(200, result)

                    try:
                        app.middleware("http")(cache_edit_chat_mw)
                    except RuntimeError:
                        # vllm serve CLI 先启动 app 再补路由：装饰器路径被
                        # Starlette 拒绝（"after an application has
                        # started"），手动注入 user_middleware 并重建中间件栈
                        from starlette.middleware import Middleware as SMw
                        from starlette.middleware.base import BaseHTTPMiddleware
                        app.user_middleware.insert(
                            0, SMw(BaseHTTPMiddleware,
                                   dispatch=cache_edit_chat_mw))
                        app.middleware_stack = app.build_middleware_stack()
                    app._cache_edit_app_patched = True

                print(f"[cache-edit-serve] router + chat middleware attached "
                      f"via {getattr(as_mod, '__name__', '?')} "
                      f"(rpc {_RPC_ADDR}, api={'on' if API_ENABLED else 'OFF'})",
                      flush=True)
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


# ---------------- EngineCore 进程侧：命令通道 ----------------
def patch_engine_core():
    """EngineCore 子进程：借 get_supported_tasks（启动握手必经、晚于构造）
    抓实例并起 ZMQ REP 命令监听。插件在 EngineCore.__init__ 内部才加载，
    直接补丁 __init__ 对当次构造无效——必须钩 post-init 方法。"""
    try:
        EngineCore = compat.get_engine_core_class()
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

    # ---- 免空闲手术（D1）：手术闭包投递到引擎主循环线程执行 ----
    # 主循环单线程（step_fn + post_step），在 post_step 里 drain 手术队列
    # 即与调度器互斥；空闲时经 idle 回调 drain（等价现状"等空闲"）。
    _surgeries = []                 # [(fn, result_slot)]
    _surgery_lock = threading.Lock()
    _planner_lock = threading.Lock()

    def _drain_surgeries():
        """主循环线程：执行排队手术并回填结果（幂等，空闲/繁忙两路共用）。"""
        with _surgery_lock:
            if not _surgeries:
                return
            jobs = list(_surgeries)
            _surgeries.clear()
        for fn, slot in jobs:
            try:
                slot["result"] = fn()
            except Exception as e:
                slot["result"] = {"status": "error", "error": repr(e)}
            slot["event"].set()

    def _patch_post_step():
        if getattr(core, "_cache_edit_pp_patched", False):
            return
        orig_pp = core.post_step

        def pp_with_drain(model_executed):
            r = orig_pp(model_executed)
            _drain_surgeries()
            return r

        core.post_step = pp_with_drain
        core._cache_edit_pp_patched = True

    def _wake_engine():
        try:
            from vllm.v1.engine import EngineCoreRequestType
            core.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, None))
        except Exception:
            pass

    def _run_in_engine(fn, timeout=180.0):
        """在引擎主循环线程执行手术闭包（免空闲、调度器互斥）。

        _IDLE_WAIT=1 回退为现状"等空闲后本线程直接执行"。
        """
        if _IDLE_WAIT:
            t0 = time.time()
            while core.scheduler.has_requests():
                if time.time() - t0 > timeout:
                    raise RuntimeError("engine busy (idle-wait timeout)")
                time.sleep(0.05)
            return fn()
        slot = {"event": threading.Event(), "result": None}
        with _surgery_lock:
            _surgeries.append((fn, slot))
        try:
            core._idle_state_callbacks.append(lambda c: _drain_surgeries())
        except Exception:
            pass
        _wake_engine()
        if not slot["event"].wait(timeout):
            raise RuntimeError("surgery dispatch timed out")
        return slot["result"]

    _patch_post_step()

    def planner():
        global _CORE_PLANNER
        if _CORE_PLANNER is None:
            with _planner_lock:
                if _CORE_PLANNER is None:
                    from cache_edit_plugin.surgery_planner import SurgeryPlanner
                    _CORE_PLANNER = SurgeryPlanner(core)
        return _CORE_PLANNER

    def _delete_spans_impl(msg):
        t0 = time.time()
        r = planner().delete_spans(msg["ids"], msg["spans"])
        r.pop("verify", None)
        r["status"] = "ok"
        r["surgery_ms"] = round((time.time() - t0) * 1000, 1)
        return r

    def _uncache_impl(msg):
        return {"status": "ok",
                "uncached_entries": planner().uncache(msg["ids"])}

    def handle(msg):
        """op 分发（契约 v2：probe/delete_spans/inspect/uncache/reset_cache
        ——delete_span 单段 op 已随纯删除收敛移除）。"""
        op = msg.get("op")
        if op == "probe":
            p = planner()
            out = {"status": "ok", "block_size": p.bs,
                   "free_blocks": p.bp.free_block_queue.num_free_blocks,
                   "hash_map_size": len(p.bp.cached_block_hash_to_block)}
            # worker 布局探针：各 TP rank 的 kv_caches 张量形状/dtype。
            # ⚠ 经 _run_in_engine 串行：collective_rpc 与手术共用响应
            # 队列，并发调用会交叉读响应（手术误收 probe 输出 → 假 409）
            def _worker_probe():
                wr = p.mex.collective_rpc("cache_edit_probe", args=())
                return [json.loads(r) for r in
                        (wr if isinstance(wr, list) else [wr])]
            try:
                # timeout=8：忙引擎下不超过 health 端点 10s 上限——超时
                # 降级为 workers:{error}，health 本身保持 ok
                out["workers"] = _run_in_engine(_worker_probe, timeout=8)
            except Exception as e:
                out["workers"] = {"error": repr(e)}
            return out
        if op == "delete_spans":
            return _run_in_engine(lambda: _delete_spans_impl(msg))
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
            return _run_in_engine(lambda: _uncache_impl(msg))
        if op == "reset_cache":
            try:
                p = planner()
                p.bp.reset_prefix_cache()
                return {"status": "ok",
                        "hash_map_size":
                            len(p.bp.cached_block_hash_to_block),
                        "free_blocks":
                            p.bp.free_block_queue.num_free_blocks}
            except Exception as e:
                return {"status": "error", "error": repr(e)}
        return {"status": "error", "error": f"unknown op {op!r}"}

    def worker():
        """ROUTER 命令通道：读 op 同步回，手术 op 投递给后台线程（不阻塞监听），
        待主循环线程手术完成后异步回——实现读 op 不被手术阻塞（D3 并发化）。"""
        ctx = zmq.Context()
        sock = ctx.socket(zmq.ROUTER)
        sock.bind(_RPC_ADDR)
        send_lock = threading.Lock()
        print(f"[cache-edit-core] command channel on {_RPC_ADDR} "
              f"(pid={os.getpid()})", flush=True)

        def _reply(identity, payload):
            with send_lock:
                sock.send_multipart([identity, json.dumps(payload).encode()])

        def _surgery_worker(identity, cmd):
            try:
                resp = handle(cmd)   # 内部 _run_in_engine 阻塞等待主循环
            except Exception as e:
                resp = {"status": "error", "error": repr(e)}
            _reply(identity, resp)

        while True:
            try:
                parts = sock.recv_multipart()
                if len(parts) < 2:
                    continue
                identity, frame = parts[0], parts[1]
                try:
                    cmd = json.loads(frame)
                except Exception:
                    _reply(identity, {"status": "error",
                                      "error": "bad json"})
                    continue
                if cmd.get("op") in ("delete_spans", "uncache"):
                    threading.Thread(target=_surgery_worker,
                                     args=(identity, cmd),
                                     daemon=True).start()
                else:
                    try:
                        _reply(identity, handle(cmd))
                    except Exception as e:
                        _reply(identity, {"status": "error",
                                          "error": repr(e)})
            except Exception:
                time.sleep(0.01)

    threading.Thread(target=worker, daemon=True,
                     name="cache-edit-rpc").start()


_CORE_PLANNER = None


def register_serving():
    """由 cache_edit_plugin.register() 调用（所有进程都会执行，各自激活）。"""
    if not _ENABLED:
        return
    patch_engine_core()   # 仅在 EngineCore 子进程生效
    patch_build_app()     # 仅在 API server 进程生效
