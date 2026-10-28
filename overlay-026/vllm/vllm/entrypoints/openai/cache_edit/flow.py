# SPDX-License-Identifier: Apache-2.0
"""Cache Edit —— chat 托管流程（multi-instance-cache-edit 契约）。

每请求管线（先答后删 + 三态分类 + 追平）：

    1. 契约校验（退役字段 400 / 标记扫描——非法值 400）
    2. 三态分类（本地记录 → carried-local；候选 → 查共享账本一次 →
       carried-locally-missing / fresh；账本不可达 → 候选当 fresh 降级）
    3. 追平（prefill 前）：本地态物化 → 逐 token 前缀比对守卫 →
       delete_spans 剔除别处执行的删除 → 压缩链（失败退全量）
    4. 有效 prompt = 共享态物化（carried 剥离、fresh 保留渲染——先答后删）
    5. 生成（fresh 内容在本轮上下文，TTFT 与不带删除的请求一致）
    6. 生成后：fresh 手术（当前请求链）→ 最终链
    7. 注册（链, 本地记录）原子更新；fresh 执行 → 响应前追加写透账本；
       手术失败也写透（claim 语义：下轮追平自愈 KV）
    8. 回执：cache_deleted_input_tokens 仅计本轮 fresh 删除

命令通道：EngineCoreRequestType.UTILITY（引擎主循环串行，与调度器
天然互斥）——引擎侧零改动，手术复用 delete_span/delete_spans 机器。
"""

import json
import time
import uuid

from vllm import SamplingParams

from . import materialize
from .state import SessionRegistry
from .ledger import get_ledger

# 开放范围总开关（internal-only）：定义于包 __init__（单一来源）。
from . import API_ENABLED

# ---------------- API 进程侧状态 ----------------
_REGISTRY = SessionRegistry()   # 实例内内存态：链 + 本地记录（追平原料）
_LEDGER = get_ledger()          # 共享删除账本（memory/http/redis）
_BLOCK_SIZE = None
_TOKENIZER = None


def _log(msg):
    print(f"[cache-edit] {msg}", flush=True)


def _get_tokenizer(serving_chat=None):
    """API 进程 tokenizer（serving_chat 的 renderer.tokenizer）。"""
    global _TOKENIZER
    if _TOKENIZER is None:
        if serving_chat is not None:
            tok = getattr(getattr(serving_chat, "renderer", None),
                          "tokenizer", None)
            if tok is not None:
                _TOKENIZER = tok
    return _TOKENIZER


# ---------------- 引擎命令（UTILITY 通道）----------------
async def _rpc_async(eng, cmd, timeout=None):
    import asyncio
    if timeout is not None:
        return await asyncio.wait_for(eng.cache_edit_async(cmd), timeout)
    return await eng.cache_edit_async(cmd)


async def _get_bs(eng):
    global _BLOCK_SIZE
    if _BLOCK_SIZE is None:
        r = await _rpc_async(eng, {"op": "probe"})
        _BLOCK_SIZE = r.get("block_size", 1536)
    return _BLOCK_SIZE


async def _mini_prefill(eng, ids):
    async for _ in eng.generate({"prompt_token_ids": list(ids)},
                                SamplingParams(temperature=0, max_tokens=1),
                                f"ce-mini-{uuid.uuid4().hex[:8]}"):
        pass


async def _fill_holes(eng, compact, hole_blocks):
    """洞块精确重算：升序逐块，mini-prefill 终点 = 洞块边界。"""
    if not compact or not hole_blocks:
        return
    bs = await _get_bs(eng)
    for j in sorted(hole_blocks):
        end = min((j + 1) * bs, len(compact))
        if end > 0:
            await _mini_prefill(eng, compact[:end])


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
    降级），span 覆盖段文本（含内部尾随 \n；末段 rstrip 与模板 strip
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


# ---------------- 错误与分流 ----------------
def _err(code, msg):
    return {"error": {"message": msg, "type": "cache_edit_error",
                      "code": code},
            "status_code": code}


def is_cache_edit_request(request) -> bool:
    """分流判据：cache_edit_id/session_id/cache_labels 字段存在，或消息
    携带 cache_control 标记 / 退役 text_id，或携带任何退役顶层字段
    （cache_edits/window_blocks/tombstone/defer——必须进托管路径显式
    400，不得静默走原生；客户端误以为删除已生效是最危险状态）。
    无任何扩展 → 100% 原生路径。"""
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


def _tools_to_dicts(tools):
    """pydantic tools 参数 → dict 形态（物化层烘焙进 system 用）。"""
    if not tools:
        return tools
    return [t if isinstance(t, dict) else t.model_dump(exclude_none=True)
            for t in tools]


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
async def _catchup(eng, tok, sid, request, messages, chain, local,
                   carried_local, catchup):
    """追平手术：本地态物化定位 → 前缀比对守卫 → delete_spans。

    坐标同源守卫：span 在"同步前本地态"的物化里定位（append-only 下
    其前缀恰为旧链——共享态渲染里追平目标不存在，无从表达）。
    守卫不过 / 手术失败 → False（调用方退全量，注册表不动）。
    成功 → 注册表更新为（压缩链, local ∪ catchup），返回 True。
    """
    ctk = getattr(request, "chat_template_kwargs", None) or {}
    msgs_local, segs_local = materialize.materialize(
        messages, tools=_tools_to_dicts(request.tools),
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
    rec = await _rpc_async(eng, {"op": "delete_spans", "ids": list(chain),
                                 "spans": span_list, "skip_blocks": 0})
    if rec.get("status") != "ok":
        raise RuntimeError(f"catchup surgery failed: {rec.get('error')}")
    compact = rec.get("compact_ids") or []
    await _fill_holes(eng, compact, rec.get("hole_blocks"))
    _REGISTRY.record(sid, compact, set(local) | set(catchup))
    _log(f"catchup session={sid}: spans={sorted(catchup)} "
         f"chain {len(chain)} -> {len(compact)} tokens, "
         f"surgery {rec.get('surgery_ms', 0):.1f}ms")
    return True


# ---------------- fresh 手术（生成后，作用于当前请求链）----------------
async def _execute_fresh(eng, ids, fresh_spans, segments):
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


# ---------------- chat 托管主入口 ----------------
async def handle_chat(serving_chat, request, raw_request=None):
    """带在位删除标记的 /v1/chat/completions 处理（先答后删 + 多实例）。

    返回：非流式 → 完整响应 dict；流式 → StreamingResponse（SSE）；
    错误 → _err dict（api_router 转 4xx）。
    """
    if not API_ENABLED:
        return _err(
            400,
            "cache-edit API is internal-only and disabled on this deployment "
            "(set CACHE_EDIT_API=1 to enable); the request carried cache-edit "
            "extension fields, so it is rejected explicitly instead of being "
            "silently ignored")

    eng = serving_chat.engine_client
    tok = _get_tokenizer(serving_chat)
    if tok is None:
        return _err(500, "tokenizer unavailable (cache_edit init failed)")

    sid = request.cache_edit_id or request.session_id or "default"
    model = request.model or "default"
    if request.cache_labels:
        _log("cache_labels is deprecated and ignored (in-place "
             "cache_control marks are the contract now)")

    messages = [m if isinstance(m, dict) else dict(m)
                for m in (request.messages or [])]
    body_max_tokens = (request.max_completion_tokens
                       if request.max_completion_tokens is not None
                       else request.max_tokens)
    max_tokens = int(body_max_tokens) if body_max_tokens else None
    temperature = float(request.temperature
                        if request.temperature is not None else 0.0)

    # ---- 1) 契约校验：退役字段显式拒绝；标记扫描（非法值/挂法 400）----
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
        try:
            await _catchup(eng, tok, sid, request, messages, chain, local,
                           carried_local, catchup)
        except Exception as e:
            _log(f"catchup failed -> full prefill: {e!r}")

    # ---- 4) 有效 prompt（共享态物化：carried 剥离、fresh 保留渲染）----
    strip_all = set(carried_local) | set(catchup)
    ctk = getattr(request, "chat_template_kwargs", None) or {}
    if materialize.is_managed(messages):
        try:
            msgs_eff, segments = materialize.materialize(
                messages, tools=_tools_to_dicts(request.tools),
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
    rid = f"chatce-{uuid.uuid4().hex[:12]}"
    sampling = SamplingParams(temperature=temperature, max_tokens=max_tokens)

    if request.stream:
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
        eng, ids, fresh_spans, segments)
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
                eng, ids, fresh_spans, segments)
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


def _read_cached(out):
    """RequestOutput 的前缀命中数：直接属性优先，metrics 兜底。"""
    v = getattr(out, "num_cached_tokens", None)
    if v:
        return int(v)
    m = getattr(out, "metrics", None)
    v = getattr(m, "num_cached_tokens", None)
    return int(v) if v else 0
