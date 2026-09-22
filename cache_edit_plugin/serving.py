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

from . import compat
from .session_state import SessionRegistry
from .textutil import find_occurrence, shift_span, span_from_offsets

_ENABLED = os.environ.get("CACHE_EDIT_PLUGIN") == "1"
_RPC_PORT = int(os.environ.get("CACHE_EDIT_RPC_PORT", "25890"))
_RPC_ADDR = f"tcp://127.0.0.1:{_RPC_PORT}"
_MERGE_SPANS = os.environ.get("CACHE_EDIT_MERGE_SPANS") == "1"
_IDLE_WAIT = os.environ.get("CACHE_EDIT_IDLE_WAIT") == "1"
# 懒删除：独立端点 /v1/cache_edits 的删除累计 token 阈值（0=立即删除，默认）。
# >0 时先入 pending 队列（回执 deferred），达阈值 / 显式 flush / 链被立即
# 手术时才合并执行（单次 delete_spans 手术）。内联 chat 删除不受影响。
_LAZY_THRESHOLD = int(os.environ.get("CACHE_EDIT_LAZY_DELETE", "0") or "0")

# ---------------- API 进程侧状态 ----------------
_TOKENIZER = None
_REGISTRY = SessionRegistry()   # 会话键控链注册表（含 WAL 持久化，见 session_state）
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


async def _get_bs():
    global _BLOCK_SIZE
    if _BLOCK_SIZE is None:
        r = await _rpc_async({"op": "probe"}, timeout=300)
        _BLOCK_SIZE = r.get("block_size", 1536)
    return _BLOCK_SIZE


# ---------------- 链注册表 ----------------
def _register_chain(sid, ids, labels):
    _REGISTRY.register_chain(sid, ids, labels)


def _resolve_refs(sid, refs):
    """在会话内链注册表定位每个 ref（最新链优先）。返回 {ref: (chain_idx, A, B)}。"""
    return _REGISTRY.resolve_refs(sid, refs)


# ---------------- 删除执行（chat 内联与独立端点共用） ----------------
async def _apply_edits(edits, sid, window_blocks=0, repair_tail=False,
                       defer=False):
    """执行 delete 列表（原子：先全解析，再右到左逐个手术）。

    返回 {"deleted": [...], "deferred": [...], "errors": [...]}。
    - defer（独立端点 + CACHE_EDIT_LAZY_DELETE>0 + 非窗口）：入 pending
      队列不手术，累计达阈值自动 flush（单次合并手术）。坐标安全：立即
      手术压缩同链后 shift_pending 平移队列坐标。
    - repair_tail：独立端点置 True——手术注入深度不足（压缩链尾块需源链
      部分块区域，无法行级溯源）时补算压缩链，防止连续删除 avail 级联
      缩水至 409。内联路径不补（客户端重发即等效补算）。
    """
    for e in edits:
        if e.get("type") != "delete":
            raise ValueError(f"unsupported edit type {e.get('type')!r}")
        if not e.get("cache_reference"):
            raise ValueError("edit needs cache_reference")
    refs = [e["cache_reference"] for e in edits]
    if len(set(refs)) != len(refs):
        raise ValueError("duplicate cache_reference in edits")
    try:
        resolved = _resolve_refs(sid, refs)
    except KeyError as e:
        missing = e.args[0]
        raise LookupError(
            f"cache_reference {missing!r} not tracked"
            + (" (already deleted?)" if _REGISTRY.is_deleted(sid, missing)
               else ""))
    except ValueError as e:
        raise ValueError(str(e))

    chains = _REGISTRY.chains(sid)
    ci = next(iter(resolved.values()))[0]
    chain_ids = chains[ci]["ids"]

    # span 预校验（planner SpanError 的 HTTP 侧第一道防线 → 400）：
    # v1 不支持删除从 prompt 首 token 开始的段（A=0），逆序/越界同拒
    for r in refs:
        _, A, B = resolved[r]
        if not 0 < A < B <= len(chain_ids):
            raise ValueError(
                f"invalid span for {r!r}: ({A}, {B}) 需要 0 < A < B <= "
                f"{len(chain_ids)}（v1 不支持从 prompt 首 token 开始删除）")

    # ---- 懒删除：入队不手术，达阈值自动 flush（独立端点专用）----
    if defer and window_blocks == 0:
        ch = chains[ci]
        _REGISTRY.enqueue_pending(sid, [
            {"ref": r, "chain_cid": ch["cid"],
             "A": resolved[r][1], "B": resolved[r][2]} for r in refs])
        for r in refs:
            _REGISTRY.remove_label(sid, r)
            _REGISTRY.mark_deleted(sid, r)
        _REGISTRY.persist(sid)
        if _REGISTRY.pending_tokens(sid) >= _LAZY_THRESHOLD:
            deleted, errors = await _flush_pending(sid)
            return {"deleted": deleted, "deferred": [], "errors": errors}
        return {"deleted": [],
                "deferred": [{"cache_reference": r,
                              "tokens": resolved[r][2] - resolved[r][1]}
                             for r in refs],
                "errors": []}

    # 合并手术路径（CACHE_EDIT_MERGE_SPANS=1，且非 W 窗口、多段）：
    # 单次 RPC 删全部 span，接缝注入数收窄为 1；回执按段拆分上报。
    if _MERGE_SPANS and window_blocks == 0 and len(refs) > 1:
        spans = sorted((A, B) for _, A, B in resolved.values())
        rec = await _rpc_async({"op": "delete_spans", "ids": chain_ids,
                                "spans": spans, "skip_blocks": 0})
        if rec.get("status") != "ok":
            raise RuntimeError(f"surgery failed: {rec.get('error')}")
        compact = rec.get("compact_ids") or []
        ch = chains[ci]
        if compact:
            ch["ids"] = list(compact)
            for ref2, (a2, b2) in list(ch["labels"].items()):
                s = shift_span(a2, b2, spans)
                if s is None:
                    ch["labels"].pop(ref2, None)
                else:
                    ch["labels"][ref2] = s
            _REGISTRY.shift_pending(sid, ch["cid"], spans)  # 懒队列坐标平移
        if (repair_tail and window_blocks == 0 and compact
                and rec.get("cached_full_blocks", 0)
                < rec.get("compact_full_blocks", 0)):
            await _mini_prefill(compact)  # 尾块补算，恢复完整注入深度
        deleted = []
        for r in refs:
            _, A, B = resolved[r]
            deleted.append({"cache_reference": r, "tokens": B - A,
                            "surgery_ms": rec.get("surgery_ms", 0.0),
                            "blocks_injected": rec.get("blocks_injected", 0),
                            "blocks_skipped": 0,
                            "verify_checked_rows":
                                rec.get("verify_checked_rows", 0),
                            "verify_mismatch":
                                rec.get("verify_mismatch", 0),
                            "verify_coverage":
                                rec.get("verify_coverage", "unavailable")})
            _REGISTRY.remove_label(sid, r)
            _REGISTRY.mark_deleted(sid, r)
        _REGISTRY.persist(sid)
        return {"deleted": deleted, "deferred": [], "errors": []}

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
        ch = chains[ci]
        if compact:
            ch["ids"] = list(compact)
            for ref2, (a2, b2) in list(ch["labels"].items()):
                if a2 >= B:
                    ch["labels"][ref2] = (a2 - (B - A), b2 - (B - A))
                elif b2 > A:
                    ch["labels"].pop(ref2, None)
            chain_ids = ch["ids"]
            _REGISTRY.shift_pending(sid, ch["cid"], [(A, B)])  # 懒队列坐标平移
        if window_blocks > 0 and skipped > 0 and compact:
            bs = await _get_bs()
            end = min((A // bs + window_blocks) * bs, len(compact))
            if end > 0:
                await _mini_prefill(compact[:end])
        elif (repair_tail and window_blocks == 0 and compact
                and rec.get("cached_full_blocks", 0)
                < rec.get("compact_full_blocks", 0)):
            await _mini_prefill(chain_ids)  # 尾块补算，恢复完整注入深度
        deleted.append({"cache_reference": r, "tokens": B - A,
                        "surgery_ms": rec.get("surgery_ms", 0.0),
                        "blocks_injected": rec.get("blocks_injected", 0),
                        "blocks_skipped": skipped,
                        "verify_checked_rows":
                            rec.get("verify_checked_rows", 0),
                        "verify_mismatch":
                            rec.get("verify_mismatch", 0),
                        "verify_coverage":
                            rec.get("verify_coverage", "unavailable")})
        _REGISTRY.remove_label(sid, r)
        _REGISTRY.mark_deleted(sid, r)
    _REGISTRY.persist(sid)
    return {"deleted": deleted, "deferred": [], "errors": []}


async def _flush_pending(sid):
    """执行会话 pending 队列：按链分组，每组一次 delete_spans 合并手术。

    失败组（链块被逐出 / 链已淘汰）计入 errors 丢弃——与立即删除失败
    语义一致（409 安全降级），错误对调用方透明。
    """
    pend = _REGISTRY.pop_pending(sid)
    deleted, errors = [], []
    groups = {}
    for p in pend:
        groups.setdefault(p["chain_cid"], []).append(p)
    for cid, items in groups.items():
        ch = _REGISTRY.chain_by_id(sid, cid)
        if ch is None:
            for p in items:  # 链已被会话内 LRU 淘汰，安全跳过
                errors.append({"cache_reference": p["ref"],
                               "error": "chain evicted from registry"})
            continue
        spans = sorted((p["A"], p["B"]) for p in items)
        try:
            rec = await _rpc_async({"op": "delete_spans", "ids": ch["ids"],
                                    "spans": spans, "skip_blocks": 0})
            if rec.get("status") != "ok":
                raise RuntimeError(rec.get("error"))
            compact = rec.get("compact_ids") or []
            if compact:
                ch["ids"] = list(compact)
                for ref2, (a2, b2) in list(ch["labels"].items()):
                    s = shift_span(a2, b2, spans)
                    if s is None:
                        ch["labels"].pop(ref2, None)
                    else:
                        ch["labels"][ref2] = s
            if (compact and rec.get("cached_full_blocks", 0)
                    < rec.get("compact_full_blocks", 0)):
                await _mini_prefill(compact)  # 尾块补算
            for p in items:
                deleted.append({"cache_reference": p["ref"],
                                "tokens": p["B"] - p["A"],
                                "surgery_ms": rec.get("surgery_ms", 0.0),
                                "blocks_injected": rec.get("blocks_injected", 0),
                                "blocks_skipped": 0,
                                "verify_checked_rows":
                                    rec.get("verify_checked_rows", 0),
                                "verify_mismatch":
                                    rec.get("verify_mismatch", 0),
                                "verify_coverage":
                                    rec.get("verify_coverage", "unavailable")})
        except Exception as e:
            for p in items:
                errors.append({"cache_reference": p["ref"],
                               "error": repr(e)})
    _REGISTRY.persist(sid)
    return deleted, errors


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
# 采样参数透传开关：0 = 回退旧版行为（仅 temperature/max_tokens，其余忽略）
_PASSTHROUGH_SAMPLING = os.environ.get(
    "CACHE_EDIT_PASSTHROUGH_SAMPLING", "1") == "1"


def _sampling_kwargs(body):
    """打标请求采样参数 → SamplingParams kwargs（白名单透传）。

    body 未携带的字段不进 kwargs（用引擎默认，与原生请求一致）；
    非法值返回 (None, errmsg) → 400。白名单见 README 协议规则。
    CACHE_EDIT_PASSTHROUGH_SAMPLING=0 时回退 v1 行为
    （仅 temperature/max_tokens）。
    """
    kw = {}
    v, e = _parse_float(body.get("temperature"), "temperature", default=0.0)
    if e:
        return None, e
    kw["temperature"] = v
    v, e = _parse_int(body.get("max_tokens"), "max_tokens", minimum=1)
    if e:
        return None, e
    if v is not None:
        kw["max_tokens"] = v
    if not _PASSTHROUGH_SAMPLING:
        return kw, None
    for k, lo, hi in (("top_p", 0.0, 1.0), ("min_p", 0.0, 1.0),
                      ("repetition_penalty", 0.0, None),
                      ("presence_penalty", -2.0, 2.0),
                      ("frequency_penalty", -2.0, 2.0)):
        if body.get(k) is not None:
            v, e = _parse_float(body[k], k, minimum=lo, maximum=hi)
            if e:
                return None, e
            kw[k] = v
    for k in ("top_k", "seed"):
        if body.get(k) is not None:
            v, e = _parse_int(body[k], k,
                              minimum=(-1 if k == "top_k" else 0))
            if e:
                return None, e
            kw[k] = v
    stop = body.get("stop")
    if stop is not None:
        if isinstance(stop, str):
            kw["stop"] = [stop]
        elif isinstance(stop, list) and all(isinstance(s, str)
                                            for s in stop):
            kw["stop"] = list(stop)
        else:
            return None, "stop must be a string or a list of strings"
    stids = body.get("stop_token_ids")
    if stids is not None:
        if not (isinstance(stids, list)
                and all(isinstance(x, int) and not isinstance(x, bool)
                        for x in stids)):
            return None, "stop_token_ids must be a list of integers"
        kw["stop_token_ids"] = list(stids)
    return kw, None


def _encode_with_offsets(tok, text):
    """全文单次编码：fast tokenizer 返回 (ids, offsets)；不支持
    offset mapping 时回退 (encode(text), None)（标签定位走逐前缀路径）。"""
    try:
        enc = tok(text, add_special_tokens=False,
                  return_offsets_mapping=True)
        return enc["input_ids"], enc["offset_mapping"]
    except (TypeError, NotImplementedError, ValueError):
        return tok.encode(text, add_special_tokens=False), None


async def _chat_with_cache_edit(request, body):
    """带 cache_labels/cache_edits 的 /v1/chat/completions 处理。"""
    labels = body.get("cache_labels") or []
    edits = body.get("cache_edits") or []
    window, werr = _parse_int(body.get("window_blocks"), "window_blocks",
                              default=0, minimum=0)
    if werr:
        return _err(400, werr)
    sid = body.get("session_id") or "default"
    model = body.get("model") or "default"
    if body.get("n") not in (None, 1):
        return _err(400, "n>1 not supported with cache_labels/cache_edits "
                         "(v1)；如需多候选请拆分多次请求")
    if body.get("stream"):
        return _err(400, "stream=true not supported with cache_labels/"
                         "cache_edits (v1)")
    sp_kw, serr = _sampling_kwargs(body)
    if serr:
        return _err(400, serr)

    # 1) 内联删除（对上一链手术；本请求 messages 应已是被删内容移除后的形态）
    deleted = []
    if edits:
        try:
            deleted = (await _apply_edits(edits, sid, window))["deleted"]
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
    # O(n)：单次全文编码（fast tokenizer 附带 offset mapping 供标签定位）
    ids, offsets = _encode_with_offsets(tok, text)

    # 3) 标签 span 定位（content 须在渲染文本中逐字出现；occurrence 消歧）
    spans = {}
    for lb in labels:
        ref, content = lb.get("cache_reference"), lb.get("content")
        if not ref or content is None:
            return _err(400, "cache_label needs cache_reference and content")
        occurrence, oerr = _parse_int(lb.get("occurrence"),
                                      "cache_labels[].occurrence",
                                      default=1, minimum=1)
        if oerr:
            return _err(400, oerr)
        pos = find_occurrence(text, content, occurrence)
        if pos < 0:
            # chat template 会 trim 消息尾随空白——标签恰为消息末段时其
            # 尾部 \n 不在渲染文本里；降级用 rstrip 内容再找一次
            stripped = content.rstrip()
            if stripped and stripped != content:
                pos = find_occurrence(text, stripped, occurrence)
                if pos >= 0:
                    content = stripped
        if pos < 0:
            return _err(400, f"label {ref!r} content not found verbatim in "
                             "rendered prompt (messages 必须含该 tool_result "
                             "全文)")
        if offsets is not None:
            # offset mapping 路径：跨界 token 计入标签 span（整 token 删除
            # 更安全）；token 边界对齐时与逐前缀编码路径结果一致
            a, b = span_from_offsets(offsets, pos, pos + len(content))
        else:
            # 回退路径：逐前缀编码（每标签两次全前缀 encode，与旧版一致）
            a = len(tok.encode(text[:pos], add_special_tokens=False))
            b = len(tok.encode(text[:pos + len(content)],
                               add_special_tokens=False))
        spans[ref] = (a, b)

    # 4) 生成（采样参数白名单透传，见 _sampling_kwargs）
    from vllm import SamplingParams
    eng = _get_engine_client(request)
    rid = f"chatce-{uuid.uuid4().hex[:12]}"
    out_text, cached, n_gen = "", 0, 0
    async for out in eng.generate(
            {"prompt_token_ids": ids},
            SamplingParams(**sp_kw),
            rid):
        if out.outputs:
            out_text = out.outputs[0].text
            n_gen = len(out.outputs[0].token_ids)
        cached = max(cached, _read_cached(out))

    # 5) 注册新链（下一轮删除的对象）
    _register_chain(sid, ids, spans)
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


def _parse_int(val, name, default=None, minimum=None, maximum=None):
    """协议整数字段校验：缺省/空 → default；非法（非整数/越界）→
    (None, errmsg)。bool 显式拒绝（JSON true/false 是 int 子类）。"""
    if val is None or val == "":
        return default, None
    if isinstance(val, bool):
        return None, f"{name} must be an integer"
    if isinstance(val, float):
        if not val.is_integer():
            return None, f"{name} must be an integer"
        val = int(val)
    if not isinstance(val, int):
        return None, f"{name} must be an integer"
    if minimum is not None and val < minimum:
        return None, f"{name} must be >= {minimum}"
    if maximum is not None and val > maximum:
        return None, f"{name} must be <= {maximum}"
    return val, None


def _parse_float(val, name, default=None, minimum=None, maximum=None):
    """协议浮点字段校验：缺省/空 → default；非法（非数值/越界）→
    (None, errmsg)。"""
    if val is None or val == "":
        return default, None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None, f"{name} must be a number"
    v = float(val)
    if minimum is not None and v < minimum:
        return None, f"{name} must be >= {minimum}"
    if maximum is not None and v > maximum:
        return None, f"{name} must be <= {maximum}"
    return v, None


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
        window, werr = _parse_int(body.get("window_blocks"), "window_blocks",
                                  default=0, minimum=0)
        if werr:
            return JSONResponse(status_code=400,
                                content={"error": werr})
        sid = body.get("session_id") or "default"
        if not edits:
            return JSONResponse(status_code=400, content={"error":
                                                          "edits required"})
        # 请求级 defer 覆盖进程级开关（实验/混跑用）：缺省按 CACHE_EDIT_LAZY_DELETE
        d_flag = body.get("defer")
        if d_flag is None:
            defer = _LAZY_THRESHOLD > 0 and window == 0
        else:
            defer = bool(d_flag) and window == 0
        try:
            rec = await _apply_edits(edits, sid, window, repair_tail=True,
                                     defer=defer)
        except LookupError as e:
            msg = str(e)
            return JSONResponse(status_code=409 if "already deleted" in msg
                                else 404, content={"error": msg})
        except ValueError as e:
            return JSONResponse(status_code=400, content={"error": str(e)})
        except RuntimeError as e:
            # 手术目标不在缓存（链块被逐出/链不足一个块）——冲突态而非内部错误
            return JSONResponse(status_code=409, content={"error": str(e)})
        deleted = rec["deleted"]
        resp = {"session_id": sid,
                "cache_deleted_input_tokens": sum(d["tokens"]
                                                  for d in deleted),
                "deleted": deleted,
                "total_ms": round(sum(d["surgery_ms"] for d in deleted), 1)}
        if rec.get("deferred"):
            resp["deferred"] = rec["deferred"]
            resp["deferred_total_tokens"] = sum(
                d["tokens"] for d in rec["deferred"])
        if rec.get("errors"):
            resp["errors"] = rec["errors"]
        return resp

    @router.post("/v1/cache_edits/flush")
    async def cache_edits_flush(request: Request):
        """强制执行懒删除 pending 队列（可指定 session_id，缺省全部会话）。"""
        try:
            body = await request.json()
        except Exception:
            body = {}
        sid = (body or {}).get("session_id")
        sids = [sid] if sid else list(_REGISTRY.all_sessions())
        flushed, errors = [], []
        for s in sids:
            if not _REGISTRY.pending(s):
                continue
            try:
                d, e = await _flush_pending(s)
                flushed += d
                errors += e
            except Exception as ex:
                errors.append({"session": s, "error": repr(ex)})
        return {"flushed": flushed, "errors": errors,
                "flushed_total_tokens": sum(d["tokens"] for d in flushed),
                "total_ms": round(sum(d.get("surgery_ms", 0)
                                      for d in flushed), 1)}

    @router.post("/v1/cache/reset")
    async def cache_reset():
        """清空引擎 prefix cache（基准测试臂间隔离用；不影响账本/WAL）。"""
        try:
            rec = await _rpc_async({"op": "reset_cache"}, timeout=60)
        except Exception as e:
            return JSONResponse(status_code=500, content={"error": repr(e)})
        if rec.get("status") != "ok":
            return JSONResponse(status_code=500, content=rec)
        return rec

    @router.get("/v1/cache/inspect")
    async def cache_inspect():
        try:
            core = await _rpc_async({"op": "inspect"})
        except Exception as e:
            core = {"error": str(e)}
        sessions = {}
        for sid in _REGISTRY.all_sessions():
            chains = _REGISTRY.chains(sid)
            out_chains = [{"num_tokens": len(c["ids"]),
                           "labels": {k: list(v)
                                      for k, v in c["labels"].items()},
                           "ts": c["ts"], "cid": c.get("cid"),
                           "engine_cached_blocks": None}
                          for c in chains]
            # 对账：仅最新链查引擎侧命中（full_blocks = 仍缓存的整块数）
            if out_chains:
                try:
                    rec = await _rpc_async({"op": "inspect",
                                            "ids": chains[-1]["ids"]})
                    out_chains[-1]["engine_cached_blocks"] = rec.get(
                        "full_blocks")
                except Exception as e:
                    out_chains[-1]["engine_cached_blocks"] = f"error:{e}"
            refs = _REGISTRY.list_refs(sid)
            sessions[sid] = {"chains": out_chains,
                             "deleted": sorted(refs["deleted"]),
                             "pending": _REGISTRY.pending(sid)}
        return {"block_size": _BLOCK_SIZE, "engine": core,
                "sessions": sessions}

    @router.get("/v1/cache/refs")
    async def cache_refs(request: Request):
        sid = request.query_params.get("session_id") or "default"
        refs = _REGISTRY.list_refs(sid)
        return {"session_id": sid,
                "registered": {k: list(v)
                               for k, v in refs["registered"].items()},
                "deleted": {k: v for k, v in refs["deleted"].items()}}

    @router.post("/v1/cache/verify")
    async def cache_verify(request: Request):
        """A/B 同流双算（debug，自包含）：种子前缀先入缓存→A 命中续算；
        uncache 后 B 从零重算。验证命中路径与重算路径的一致性。"""
        body = await request.json()
        text = body.get("text", "hi")
        max_tokens, mterr = _parse_int(body.get("max_tokens"), "max_tokens",
                                       default=256, minimum=1)
        if mterr:
            return JSONResponse(status_code=400,
                                content={"error": mterr})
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
                    "sessions": len(_REGISTRY.all_sessions()),
                    "compat": _compat_report_with_mc(core)}
        except Exception as e:
            return {"ok": False, "error": str(e), "rpc_port": _RPC_PORT,
                    "compat": compat.get_report()}

    def _compat_report_with_mc(core_reply):
        """compat 五点报告 + EngineCore 侧第六点（model-constants）合并。"""
        report = compat.get_report()
        mc = (core_reply or {}).get("model_constants")
        if mc is None:
            return report
        report = dict(report or {"points": {}})
        points = dict(report.get("points", {}))
        points["model_constants"] = {
            "status": "ok" if mc.get("ok") else "missing",
            "detail": mc.get("detail", "")}
        report["points"] = points
        report["ok"] = bool(report.get("ok")) and bool(mc.get("ok"))
        return report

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
        # drain 回调已在 _start_core_listener 一次性注册（幂等），此处只唤醒
        _wake_engine()
        if not slot["event"].wait(timeout):
            raise RuntimeError("surgery dispatch timed out")
        return slot["result"]

    _patch_post_step()

    # 空闲 drain 回调：一次性注册（幂等守卫），不随派发次数增长——
    # 与 post_step hook 双触发源冗余，对冲任一机制在宿主版本升级中失效
    if not getattr(core, "_cache_edit_idle_cb_on", False):
        try:
            core._idle_state_callbacks.append(lambda c: _drain_surgeries())
            core._cache_edit_idle_cb_on = True
        except Exception as e:
            print(f"[cache-edit-core] idle callback install failed "
                  f"(post_step hook 仍生效): {e}", flush=True)

    # ---- 模型常量校验（compat 第六点，fail-closed）----
    # 手术常量（θ/rotary 维/子页数）与实际模型 config + worker 张量布局
    # 比对；不符 → 手术 op 拒绝（原生透传不受影响），probe/health 披露
    _mc = {"ok": None, "detail": "not checked yet"}

    def _validate_model_constants(p):
        try:
            hf = getattr(getattr(core, "model_config", None),
                         "hf_config", None)
            layout = None
            try:
                res = p.mex.collective_rpc("cache_edit_probe", args=())
                layout = json.loads(res[0] if isinstance(res, list)
                                    else res)
            except Exception as e:
                _mc["detail"] = f"worker probe failed: {e!r}"
            ok, detail = compat.check_model_constants(hf, layout, p.bs)
            _mc["ok"], _mc["detail"] = ok, detail
            if not ok:
                print(f"[cache-edit-core] model-constants mismatch, "
                      f"surgery DISABLED: {detail}", flush=True)
        except Exception as e:
            _mc["ok"], _mc["detail"] = False, repr(e)
            print(f"[cache-edit-core] model-constants check error, "
                  f"surgery DISABLED: {e!r}", flush=True)

    def planner():
        global _CORE_PLANNER
        if _CORE_PLANNER is None:
            with _planner_lock:
                if _CORE_PLANNER is None:
                    from cache_edit_plugin.surgery_planner import SurgeryPlanner
                    _CORE_PLANNER = SurgeryPlanner(core)
                    _validate_model_constants(_CORE_PLANNER)
        return _CORE_PLANNER

    def _delete_span_impl(msg):
        t0 = time.time()
        r = planner().delete_span(msg["ids"], msg["A"], msg["B"],
                                  skip_blocks=int(msg.get("skip_blocks") or 0))
        r["status"] = "ok"
        r["surgery_ms"] = round((time.time() - t0) * 1000, 1)
        return r

    def _delete_spans_impl(msg):
        t0 = time.time()
        r = planner().delete_spans(msg["ids"], msg["spans"],
                                   skip_blocks=int(msg.get("skip_blocks") or 0))
        r["status"] = "ok"
        r["surgery_ms"] = round((time.time() - t0) * 1000, 1)
        return r

    def _uncache_impl(msg):
        return {"status": "ok",
                "uncached_entries": planner().uncache(msg["ids"])}

    def handle(msg):
        op = msg.get("op")
        if op == "probe":
            # 只读诊断：线程外直读（近似快照，免派发等待）——审计结论
            # 以主循环内的手术对账为准；model_constants 为第六点校验结果
            p = planner()
            return {"status": "ok", "block_size": p.bs,
                    "free_blocks": p.bp.free_block_queue.num_free_blocks,
                    "hash_map_size": len(p.bp.cached_block_hash_to_block),
                    "model_constants": _mc}
        if op in ("delete_span", "delete_spans") and _mc["ok"] is not True:
            return {"status": "error",
                    "error": "model constants mismatch, surgery disabled: "
                             f"{_mc['detail']}"}
        if op == "delete_span":
            return _run_in_engine(lambda: _delete_span_impl(msg))
        if op == "delete_spans":
            return _run_in_engine(lambda: _delete_spans_impl(msg))
        if op == "inspect":
            # 只读诊断：线程外直读（近似快照，非互斥读，值可能瞬时滞后）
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
            # 写操作：必须与手术同路径派发到引擎主循环线程（与调度器
            # 互斥），不得在 ZMQ 监听线程直接改 block pool
            def _reset_impl():
                p = planner()
                p.bp.reset_prefix_cache()
                return {"status": "ok",
                        "hash_map_size":
                            len(p.bp.cached_block_hash_to_block),
                        "free_blocks":
                            p.bp.free_block_queue.num_free_blocks}
            return _run_in_engine(_reset_impl)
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

        # 需经主循环派发/可能等待的 op 投递给后台线程（不阻塞监听），
        # 待主循环执行完成后异步回——读 op（probe/inspect）保持即时应答
        _BLOCKING_OPS = ("delete_span", "delete_spans", "uncache",
                         "reset_cache")

        # 瞬时异常限频日志：同 streak 前 3 条逐条打，之后每 10s 汇总一条
        _err_streak = {"key": None, "n": 0, "t_last": 0.0}

        def _log_worker_error(e):
            key = type(e).__name__
            if key != _err_streak["key"]:
                _err_streak.update(key=key, n=0)
            _err_streak["n"] += 1
            now = time.time()
            if _err_streak["n"] <= 3 or now - _err_streak["t_last"] >= 10:
                print(f"[cache-edit-core] rpc worker error "
                      f"({key} x{_err_streak['n']}): {e!r}", flush=True)
                _err_streak["t_last"] = now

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
                if cmd.get("op") in _BLOCKING_OPS:
                    threading.Thread(target=_surgery_worker,
                                     args=(identity, cmd),
                                     daemon=True).start()
                else:
                    try:
                        _reply(identity, handle(cmd))
                    except Exception as e:
                        _reply(identity, {"status": "error",
                                          "error": repr(e)})
            except zmq.ZMQError as e:
                # 上下文终止/套接字中断（进程关闭）：记录后优雅退出
                print(f"[cache-edit-core] command channel closed: {e}",
                      flush=True)
                break
            except Exception as e:
                _log_worker_error(e)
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
