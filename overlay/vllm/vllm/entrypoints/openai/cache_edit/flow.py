# SPDX-License-Identifier: Apache-2.0
"""Cache Edit —— chat 扩展流程（cache_labels / cache_edits 内联协议）。

原 cache_edit_plugin/serving.py 的聊天路径移植（vLLM 0.23 端到端验证基线）。
与插件版的机制差异（语义完全一致）：

  - 命令通道：ZMQ DEALER→ROUTER 侧信道 → EngineCoreRequestType.UTILITY
    （engine_client.cache_edit_async → EngineCore.cache_edit →
    vllm/v1/core/kv_cache_editor.KVCacheEditor.handle）。
    UTILITY 在引擎主循环线程同步执行——与调度器天然互斥、天然免空闲，
    替代插件时代的 ZMQ 监听线程 + post_step drain + idle 回调 + WAKEUP。
  - 字段解析：HTTP 中间件 body 重读 → pydantic 原生字段
    （chat_completion/protocol.py 的 cache_edit 扩展字段）。
  - tokenizer：API 进程单独 AutoTokenizer → serving_chat.renderer.tokenizer。

无扩展字段的请求 100% 走原生路径（本模块根本不被调用）。

响应在标准字段之外附加：usage.cached_tokens / recomputed_tokens /
cache_deleted_input_tokens、deleted[]（手术回执）、deferred[]、flushed[]、
edit_errors[]、cache_labels_registered。语义边界与错误码（400/404/409）
见 api-optimize/docs/API-REFERENCE.md——HTTP 契约与插件版逐字节一致
（api-optimize 测试套件即等价性验收）。
"""

import asyncio
import json
import os
import time
import uuid

from vllm import SamplingParams

from . import materialize
from .state import SessionRegistry

# ---------------- 配置（env 变量，与插件一致；CacheEditConfig 接线 TODO）----------------
_MERGE_SPANS = os.environ.get("CACHE_EDIT_MERGE_SPANS") == "1"
# 懒删除：chat 内联 delete 指令的累计 token 阈值（0=立即删除，默认）。
_LAZY_THRESHOLD = int(os.environ.get("CACHE_EDIT_LAZY_DELETE", "0") or "0")
# 墓碑（tombstone）：删除段原位替换为服务端模板标记。模板必须以 \n 结尾
#（token 边界安全，探针 P2 实测：无尾 \n 时 "]" 与后继首字符 BPE 合并
# → 替换链零命中）。勿加首 \n（前段尾 \n 会合并成 "\n\n" 单 token）。
_TOMBSTONE_DEFAULT = os.environ.get("CACHE_EDIT_TOMBSTONE") == "1"
_TOMBSTONE_TEMPLATE = os.environ.get(
    "CACHE_EDIT_TOMBSTONE_TEMPLATE",
    "[tool_result {ref} 已删除，数据不可用]\n")
# 摘要墓碑（三层设计）：edit 可选携带 "summary"——有摘要的 ref 用三层
# 模板包装（①摘要=合法出处 ②边界=其余明细不可用 ③出口=需要时重调用）。
_TOMBSTONE_SUMMARY_TEMPLATE = os.environ.get(
    "CACHE_EDIT_TOMBSTONE_SUMMARY_TEMPLATE",
    "[tool_result {ref} 已删除 | 摘要: {summary}] 以上为该查询结果删除时"
    "保留的要点；其余明细字段已不可用。如回答需要摘要之外的数据，请重新"
    "调用上方对应的 tool_call 获取最新结果，不要凭印象推断。\n")
_SUMMARY_MAX = int(os.environ.get("CACHE_EDIT_SUMMARY_MAX", "500"))

# ---------------- API 进程侧状态 ----------------
_REGISTRY = SessionRegistry()   # 会话键控链注册表（含 WAL 持久化）
_BLOCK_SIZE = None
_TOKENIZER = None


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
    """cache-edit op → EngineCore.cache_edit（UTILITY，引擎主循环串行）。"""
    if timeout is not None:
        return await asyncio.wait_for(eng.cache_edit_async(cmd), timeout)
    return await eng.cache_edit_async(cmd)


async def _get_bs(eng):
    global _BLOCK_SIZE
    if _BLOCK_SIZE is None:
        r = await _rpc_async(eng, {"op": "probe"})
        _BLOCK_SIZE = r.get("block_size", 1536)
    return _BLOCK_SIZE


def _register_chain(sid, ids, labels):
    _REGISTRY.register_chain(sid, ids, labels)


# ---------------- 删除执行（chat 内联与托管路径共用）----------------
def _record_subst(sid, refs, tombstone, texts=None):
    """删除消费成功后记录托管替换依据（server-managed-context）。"""
    t = texts or {}
    for r in refs:
        if tombstone and t.get(r):
            _REGISTRY.record_substitution(sid, r, "tombstone", t[r])
        else:
            _REGISTRY.record_substitution(sid, r, "pure")


def _tombstone_markers(refs, summaries=None, tok=None):
    """服务端模板生成墓碑：{ref: (text, token_ids)}。"""
    tok = tok or _get_tokenizer()
    summ = summaries or {}
    out = {}
    for r in refs:
        s = summ.get(r)
        if s:
            text = _TOMBSTONE_SUMMARY_TEMPLATE.replace(
                "{ref}", str(r)).replace("{summary}", str(s).strip())
        else:
            text = _TOMBSTONE_TEMPLATE.replace("{ref}", str(r))
        if not text.endswith("\n"):
            text += "\n"
        out[r] = (text, tok.encode(text, add_special_tokens=False))
    return out


_IM_END_ID = None


def _marker_for_context(mark_pair, chain_ids, end, tok):
    """消息末段语境的墓碑对齐：span 尾紧贴 <|im_end|> 时去尾 \\n。"""
    global _IM_END_ID
    text, ids = mark_pair
    if _IM_END_ID is None:
        _IM_END_ID = tok.encode(
            "<|im_end|>", add_special_tokens=False)[-1]
    at_end = (end >= len(chain_ids)
              or chain_ids[end] == _IM_END_ID)
    if at_end and text != text.rstrip():
        text = text.rstrip()
        ids = tok.encode(text, add_special_tokens=False)
    return text, ids


async def _fill_holes(eng, compact, hole_blocks):
    """墓碑洞块精确重算：升序逐块，mini-prefill 终点 = 洞块边界。"""
    if not compact or not hole_blocks:
        return
    bs = await _get_bs(eng)
    for j in sorted(hole_blocks):
        end = min((j + 1) * bs, len(compact))
        if end > 0:
            await _mini_prefill(eng, compact[:end])


async def _apply_edits(eng, edits, sid, window_blocks=0, repair_tail=False,
                       defer=False, tombstone=False):
    """执行 delete 列表（原子：先全解析，再右到左逐个手术）。

    返回 {"deleted": [...], "deferred": [...], "errors": [...]}。
    - defer（独立端点 + CACHE_EDIT_LAZY_DELETE>0 + 非窗口）：入 pending
      队列不手术，累计达阈值自动 flush（单次合并手术）。坐标安全：立即
      手术压缩同链后 shift_pending 平移队列坐标。
    - tombstone：删除段原位替换为服务端模板标记（替换语义手术）。与
      W 窗口组合暂不支持（W 优先，降级纯删除）。
    """
    for e in edits:
        if e.get("type") != "delete":
            raise ValueError(f"unsupported edit type {e.get('type')!r}")
        if not e.get("cache_reference"):
            raise ValueError("edit needs cache_reference")
    refs = [e["cache_reference"] for e in edits]
    if len(set(refs)) != len(refs):
        raise ValueError("duplicate cache_reference in edits")
    # 摘要墓碑：edit 可选携带 "summary"（非空 str、≤_SUMMARY_MAX）
    summaries = {e["cache_reference"]: e["summary"]
                 for e in edits if e.get("summary") is not None}
    for r, s in summaries.items():
        if not isinstance(s, str) or not s.strip():
            raise ValueError(f"summary for {r!r} must be non-empty str")
        if len(s) > _SUMMARY_MAX:
            raise ValueError(f"summary for {r!r} exceeds {_SUMMARY_MAX} "
                             f"chars (got {len(s)})")
    # 原子 resolve+占用：并发重复删除的后来者在此即失败（409）
    try:
        resolved = _REGISTRY.claim_refs(sid, refs)
    except KeyError as e:
        missing = e.args[0]
        raise LookupError(
            f"cache_reference {missing!r} not tracked"
            + (" (already deleted?)" if _REGISTRY.is_deleted(sid, missing)
               else ""))
    except ValueError as e:
        raise ValueError(str(e))

    if tombstone and window_blocks != 0:
        tombstone = False  # W 窗口优先，降级纯删除（组合留作后续 knob）

    chains = _REGISTRY.chains(sid)
    ci = next(iter(resolved.values()))[0]
    chain_ids = chains[ci]["ids"]

    # ---- 懒删除：入队不手术，达阈值自动 flush ----
    if defer and window_blocks == 0:
        tok = _get_tokenizer()
        markers = _tombstone_markers(refs, summaries, tok) if tombstone else {}
        ch = chains[ci]
        _REGISTRY.enqueue_pending(sid, [
            {"ref": r, "chain_ts": ch["ts"],
             "A": resolved[r][1], "B": resolved[r][2],
             **({"marker": markers[r][0],
                 "marker_tokens": len(markers[r][1])}
                if tombstone else {})}
            for r in refs])
        _REGISTRY.persist(sid)
        _record_subst(sid, refs, tombstone,
                      {r: markers[r][0] for r in refs} if tombstone else None)
        if _LAZY_THRESHOLD > 0 \
                and _REGISTRY.pending_tokens(sid) >= _LAZY_THRESHOLD:
            deleted, errors = await _flush_pending(eng, sid)
            return {"deleted": deleted, "deferred": [], "errors": errors}
        return {"deleted": [],
                "deferred": [{"cache_reference": r,
                              "tokens": resolved[r][2] - resolved[r][1],
                              **({"tombstone_text": markers[r][0]}
                                 if tombstone else {})}
                             for r in refs],
                "errors": []}

    # 合并手术路径（CACHE_EDIT_MERGE_SPANS=1，且非 W 窗口、多段）
    if _MERGE_SPANS and window_blocks == 0 and len(refs) > 1:
        tok = _get_tokenizer()
        markers = _tombstone_markers(refs, summaries, tok) if tombstone else {}
        pairs = sorted((resolved[r][1], resolved[r][2], r) for r in refs)
        spans = [(a, b) for a, b, _ in pairs]
        marks = []
        adj_texts = {}   # ref -> 消息末段语境对齐后的墓碑文本
        for a, b, r in pairs:
            if tombstone:
                mt, mk = _marker_for_context(markers[r], chain_ids, b, tok)
                adj_texts[r] = mt
                marks.append(mk)
            else:
                marks.append(None)
        rec = await _rpc_async(eng, {"op": "delete_spans", "ids": chain_ids,
                                     "spans": spans, "skip_blocks": 0,
                                     **({"markers": marks} if tombstone else {})})
        if rec.get("status") != "ok":
            raise RuntimeError(f"surgery failed: {rec.get('error')}")
        compact = rec.get("compact_ids") or []
        shift_edits = [(a, b, len(m) if m else 0)
                       for (a, b), m in zip(spans, marks)]
        ch = chains[ci]
        if compact:
            ch["ids"] = list(compact)
            for ref2, (a2, b2) in list(ch["labels"].items()):
                s = _shift_span(a2, b2, shift_edits)
                if s is None:
                    ch["labels"].pop(ref2, None)
                else:
                    ch["labels"][ref2] = s
            _REGISTRY.shift_pending(sid, ch["ts"], shift_edits)  # 净平移
        await _fill_holes(eng, compact, rec.get("hole_blocks"))
        if (repair_tail and window_blocks == 0 and compact
                and rec.get("cached_full_blocks", 0)
                < rec.get("compact_full_blocks", 0)):
            await _mini_prefill(eng, compact)  # 尾块补算，恢复完整注入深度
        deleted = []
        marks_len = {r2: len(mk) if mk else 0
                     for (_, _, r2), mk in zip(pairs, marks)}
        _record_subst(sid, refs, tombstone, adj_texts if tombstone else None)
        for r in refs:
            _, A, B = resolved[r]
            deleted.append({"cache_reference": r, "tokens": B - A,
                            "surgery_ms": rec.get("surgery_ms", 0.0),
                            "blocks_injected": rec.get("blocks_injected", 0),
                            "blocks_skipped": 0,
                            **({"tombstone_text": adj_texts.get(
                                    r, markers[r][0]),
                                "marker_tokens": marks_len.get(r, 0)}
                               if tombstone else {})})
        _REGISTRY.persist(sid)
        return {"deleted": deleted, "deferred": [], "errors": []}

    tok = _get_tokenizer()
    markers = _tombstone_markers(refs, summaries, tok) if tombstone else {}
    deleted = []
    for r in sorted(refs, key=lambda x: -resolved[x][1]):  # 右到左
        _, A, B = resolved[r]
        mk = None
        mt = None
        if tombstone:
            mt, mk = _marker_for_context(markers[r], chain_ids, B, tok)
        rec = await _rpc_async(eng, {"op": "delete_span", "ids": chain_ids,
                                     "A": A, "B": B,
                                     "skip_blocks": window_blocks,
                                     **({"marker": mk} if mk else {})})
        if rec.get("status") != "ok":
            raise RuntimeError(f"surgery failed: {rec.get('error')}")
        compact = rec.get("compact_ids") or []
        skipped = rec.get("blocks_skipped", 0)
        L = len(mk) if mk else 0
        # 注册链同步更新：ids←compact，幸存 span 净平移左移
        ch = chains[ci]
        if compact:
            ch["ids"] = list(compact)
            for ref2, (a2, b2) in list(ch["labels"].items()):
                if a2 >= B:
                    ch["labels"][ref2] = (a2 - (B - A - L),
                                          b2 - (B - A - L))
                elif b2 > A:
                    ch["labels"].pop(ref2, None)
            chain_ids = ch["ids"]
            _REGISTRY.shift_pending(sid, ch["ts"], [(A, B, L)])  # 净平移
        await _fill_holes(eng, compact, rec.get("hole_blocks"))
        if window_blocks > 0 and skipped > 0 and compact:
            bs = await _get_bs(eng)
            end = min((A // bs + window_blocks) * bs, len(compact))
            if end > 0:
                await _mini_prefill(eng, compact[:end])
        elif (repair_tail and window_blocks == 0 and compact
              and rec.get("cached_full_blocks", 0)
              < rec.get("compact_full_blocks", 0)):
            await _mini_prefill(eng, chain_ids)  # 尾块补算
        deleted.append({"cache_reference": r, "tokens": B - A,
                        "surgery_ms": rec.get("surgery_ms", 0.0),
                        "blocks_injected": rec.get("blocks_injected", 0),
                        "blocks_skipped": skipped,
                        **({"tombstone_text": mt,
                            "marker_tokens": L}
                           if tombstone else {})})
        _record_subst(sid, [r], tombstone and bool(mt), {r: mt} if mt else None)
    _REGISTRY.persist(sid)
    return {"deleted": deleted, "deferred": [], "errors": []}


async def _flush_pending(eng, sid):
    """执行会话 pending 队列：按链分组，每组一次 delete_spans 合并手术。

    墓碑 pending 项（入队时携带 marker 文本）在 flush 时重建 token 序列
    随 op 下发。失败组（链块被逐出 / 链已淘汰）计入 errors 丢弃——与
    立即删除失败语义一致（409 安全降级），错误对调用方透明。
    """
    pend = _REGISTRY.pop_pending(sid)
    deleted, errors = [], []
    groups = {}
    for p in pend:
        groups.setdefault(p["chain_ts"], []).append(p)
    for cts, items in groups.items():
        ch = _REGISTRY.chain_by_ts(sid, cts)
        if ch is None:
            for p in items:  # 链已被会话内 LRU 淘汰，安全跳过
                errors.append({"cache_reference": p["ref"],
                               "error": "chain evicted from registry"})
            continue
        pairs = sorted(items, key=lambda p: (p["A"], p["B"]))
        spans = [(p["A"], p["B"]) for p in pairs]
        has_marker = any(p.get("marker") for p in pairs)
        tok = _get_tokenizer() if has_marker else None
        marks = []
        for p, (a, b) in zip(pairs, spans):
            if p.get("marker"):
                _, mk = _marker_for_context(
                    (p["marker"], tok.encode(p["marker"],
                                             add_special_tokens=False)),
                    ch["ids"], b, tok)
                marks.append(mk)
            else:
                marks.append(None)
        try:
            rec = await _rpc_async(eng, {"op": "delete_spans", "ids": ch["ids"],
                                         "spans": spans, "skip_blocks": 0,
                                         **({"markers": marks}
                                            if has_marker else {})})
            if rec.get("status") != "ok":
                raise RuntimeError(rec.get("error"))
            compact = rec.get("compact_ids") or []
            shift_edits = [(p["A"], p["B"],
                            len(m) if m else 0)
                           for p, m in zip(pairs, marks)]
            if compact:
                ch["ids"] = list(compact)
                for ref2, (a2, b2) in list(ch["labels"].items()):
                    s = _shift_span(a2, b2, shift_edits)
                    if s is None:
                        ch["labels"].pop(ref2, None)
                    else:
                        ch["labels"][ref2] = s
            await _fill_holes(eng, compact, rec.get("hole_blocks"))
            if (compact and rec.get("cached_full_blocks", 0)
                    < rec.get("compact_full_blocks", 0)):
                await _mini_prefill(eng, compact)  # 尾块补算
            for p in pairs:
                deleted.append({"cache_reference": p["ref"],
                                "tokens": p["B"] - p["A"],
                                "surgery_ms": rec.get("surgery_ms", 0.0),
                                "blocks_injected": rec.get("blocks_injected", 0),
                                "blocks_skipped": 0,
                                **({"tombstone_text": p["marker"],
                                    "marker_tokens": p.get("marker_tokens")}
                                   if p.get("marker") else {})})
        except Exception as e:
            for p in items:
                errors.append({"cache_reference": p["ref"],
                               "error": repr(e)})
    _REGISTRY.persist(sid)
    return deleted, errors


async def _mini_prefill(eng, ids):
    async for _ in eng.generate({"prompt_token_ids": list(ids)},
                                SamplingParams(temperature=0, max_tokens=1),
                                f"ce-mini-{uuid.uuid4().hex[:8]}"):
        pass


# ---------------- chat 扩展流程 ----------------
def _find_occurrence(text, content, n):
    """content 第 n 次出现（1-based）的起始下标；不足返回 -1。"""
    pos = -1
    for _ in range(n):
        pos = text.find(content, pos + 1)
        if pos < 0:
            return -1
    return pos


def _shift_span(a, b, edits):
    """删除/替换 edits 后，标签 span (a,b) 的新坐标（替换感知）。

    与 state.shift_span 同构（双实现红线，单测对拍守护）。
    """
    eds = [(ed[0], ed[1], ed[2] if len(ed) > 2 else 0) for ed in edits]
    for A, B, L in eds:
        if a < B and b > A:
            return None
    shift = sum((B - A) - L for A, B, L in eds if B <= a)
    return (a - shift, b - shift)


def _err(code, msg):
    return {"error": {"message": msg, "type": "cache_edit_error",
                      "code": code},
            "status_code": code}


def is_cache_edit_request(request) -> bool:
    """请求是否携带 cache-edit 扩展字段（分流判据，与插件中间件一致）。"""
    return any(getattr(request, f, None)
               for f in ("cache_labels", "cache_edits", "session_id",
                         "cache_edit_id"))


async def handle_chat(serving_chat, request, raw_request=None):
    """带 cache_labels/cache_edits 的 /v1/chat/completions 处理（先答后删）。

    返回：非流式 → 完整响应 dict（api_router 包 JSONResponse）；
    流式 → StreamingResponse（SSE）；错误 → _err dict（api_router 转 4xx）。
    删除指令只做只读预校验（404/409/400 在生成前快速失败，不耗 token）；
    手术本体在**生成完成后**执行（本轮回答基于当前上下文，删除下一轮
    生效——首字/增量时延与不带删除的请求完全一致）。usage 尾帧始终下发
    （回执嵌套于 prompt_tokens_details.cache_deleted_input_tokens）。
    """
    eng = serving_chat.engine_client
    tok = _get_tokenizer(serving_chat)
    if tok is None:
        return _err(500, "tokenizer unavailable (cache_edit init failed)")

    labels = request.cache_labels or []
    edits = request.cache_edits or []
    window = int(request.window_blocks or 0)
    sid = request.cache_edit_id or request.session_id or "default"
    model = request.model or "default"
    tombstone = bool(request.tombstone)
    # defer：缺省跟随 CACHE_EDIT_LAZY_DELETE 阈值开关，请求级布尔覆盖；
    # W 窗口删除恒立即
    d_flag = request.defer
    if d_flag is None:
        defer = _LAZY_THRESHOLD > 0 and window == 0
    else:
        defer = bool(d_flag) and window == 0

    # 消息归一为 dict 形态（pydantic 校验后通常已是 dict；防御性转换）
    messages = [m if isinstance(m, dict) else dict(m)
                for m in (request.messages or [])]
    body_max_tokens = (request.max_completion_tokens
                       if request.max_completion_tokens is not None
                       else request.max_tokens)
    max_tokens = int(body_max_tokens) if body_max_tokens else None
    temperature = float(request.temperature
                        if request.temperature is not None else 0.0)

    # 指令分流：flush 指令从 delete 列表拆出（幂等）；未知 type 留给
    # _apply_edits 校验 400
    del_edits = [e for e in edits if e.get("type") != "flush"]
    flush_req = any(e.get("type") == "flush" for e in edits)

    # 1) 删除指令预校验（只读，快速失败——不耗 token）。手术本体移至生成
    #    完成后执行（先答后删契约：本轮回答基于当前上下文、删除下一轮
    #    生效，首字/增量时延与不带删除的请求完全一致）。校验口径与
    #    _apply_edits 一致（类型/引用/批内重复/summary/追踪态）。
    if del_edits:
        for e in del_edits:
            bad = e.get("type") if isinstance(e, dict) else e
            if not isinstance(e, dict) or e.get("type") != "delete":
                return _err(400, f"unsupported edit type {bad!r}")
            if not e.get("cache_reference"):
                return _err(400, "edit needs cache_reference")
            s = e.get("summary")
            if s is not None:
                if not isinstance(s, str) or not s.strip():
                    return _err(400, f"summary for "
                                     f"{e['cache_reference']!r} must be "
                                     "non-empty str")
                if len(s) > _SUMMARY_MAX:
                    return _err(400, f"summary for "
                                     f"{e['cache_reference']!r} exceeds "
                                     f"{_SUMMARY_MAX} chars (got {len(s)})")
        refs = [e["cache_reference"] for e in del_edits]
        if len(set(refs)) != len(refs):
            return _err(400, "duplicate cache_reference in edits")
        try:
            _REGISTRY.resolve_refs(sid, refs)
        except KeyError as e2:
            missing = e2.args[0]
            gone = _REGISTRY.is_deleted(sid, missing)
            return _err(409 if gone else 404,
                        f"cache_reference {missing!r} not tracked"
                        + (" (already deleted?)" if gone else ""))
        except ValueError as e2:
            return _err(400, str(e2))

    # 1c) 托管物化（server-managed-context）：结构化消息 → 序列化 +
    # 自动标签 + 已删块替换（块级按 tool_use_id）
    msgs_eff = messages
    if materialize.is_managed(msgs_eff):
        try:
            msgs_eff, auto_labels = materialize.materialize(
                msgs_eff, tools=_tools_to_dicts(request.tools),
                substitutions=_REGISTRY.deleted_substitutions(sid))
        except ValueError as e:
            # 未知块类型（vision 等）明确报错——静默丢弃不可接受
            return _err(400, str(e))
        # 显式 cache_labels 覆盖同 ref 的自动标签；不在自动集的追加
        labels = materialize.merge_labels(auto_labels, labels)

    # 2) 渲染 prompt（chat_template_kwargs 透传）
    try:
        ctk = getattr(request, "chat_template_kwargs", None) or {}
        text = tok.apply_chat_template(msgs_eff,
                                       tokenize=False,
                                       add_generation_prompt=True,
                                       **ctk)
    except Exception as e:
        return _err(400, f"chat template render failed: {e}")
    ids = tok.encode(text, add_special_tokens=False)

    # 3) 标签 span 定位（content 须在渲染文本中逐字出现；occurrence 消歧）
    #    token 偏移：全文一次编码 + offset_mapping 二分（O(N)）；slow
    #    tokenizer 不支持 offsets 时降级旧法。
    _tok_starts = None

    def _tok_idx(char_pos):
        """字符位置 → 其前的完整 token 数（label 边界在 token 边界）。"""
        nonlocal _tok_starts
        if _tok_starts is None:
            try:
                enc = tok(text, add_special_tokens=False,
                          return_offsets_mapping=True)
                _tok_starts = [o[0] for o in enc["offset_mapping"]]
            except Exception:
                _tok_starts = False   # 不支持 → 降级逐次编码
        if _tok_starts is False:
            return len(tok.encode(text[:char_pos],
                                  add_special_tokens=False))
        import bisect
        return bisect.bisect_left(_tok_starts, char_pos)

    spans = {}
    for lb in labels:
        ref, content = lb.get("cache_reference"), lb.get("content")
        if not ref or content is None:
            return _err(400, "cache_label needs cache_reference and content")
        occurrence = int(lb.get("occurrence") or 1)
        pos = _find_occurrence(text, content, occurrence)
        if pos < 0:
            # chat template 会 trim 消息尾随空白——标签恰为消息末段时其
            # 尾部 \n 不在渲染文本里；降级用 rstrip 内容再找一次
            stripped = content.rstrip()
            if stripped and stripped != content:
                pos = _find_occurrence(text, stripped, occurrence)
                if pos >= 0:
                    content = stripped
        if pos < 0:
            return _err(400, f"label {ref!r} content not found verbatim in "
                             "rendered prompt (messages 必须含该 tool_result "
                             "全文)")
        spans[ref] = (_tok_idx(pos), _tok_idx(pos + len(content)))

    # 4) 生成
    rid = f"chatce-{uuid.uuid4().hex[:12]}"
    sampling = SamplingParams(temperature=temperature, max_tokens=max_tokens)

    if request.stream:
        return _stream_chat_response(eng, rid, ids, spans, sid, model,
                                     sampling, del_edits, window, tombstone,
                                     defer, flush_req)

    out_text, cached, n_gen = "", 0, 0
    async for out in eng.generate(
            {"prompt_token_ids": ids},
            sampling,
            rid):
        if out.outputs:
            out_text = out.outputs[0].text
            n_gen = len(out.outputs[0].token_ids)
        cached = max(cached, _read_cached(out))

    # 5) 注册新链（下一轮删除的对象；先注册后手术——claim 取最新链坐标，
    #    手术在最新链上执行并平移其余标签）
    _register_chain(sid, ids, spans)

    # 6) 先答后删：生成完成后执行手术（预校验已过的运行期失败 → 回执 200）
    deleted, deferred, flushed, edit_errors = [], [], [], []
    if del_edits:
        try:
            rec = await _apply_edits(eng, del_edits, sid, window,
                                     tombstone=tombstone, defer=defer)
            deleted = rec["deleted"]
            deferred = rec.get("deferred") or []
            edit_errors += rec.get("errors") or []
        except Exception as e:   # 生成后失败不得 5xx（契约：运行期失败→回执 200）
            edit_errors.append({"error": str(e)})
    if flush_req:
        try:
            flushed, ferrs = await _flush_pending(eng, sid)
            edit_errors += ferrs
        except Exception as e:
            edit_errors.append({"error": repr(e)})
    del_tok = sum(d["tokens"] for d in deleted)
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
                  # 契约字段（docs/cache-delete-api.md）：嵌套于
                  # prompt_tokens_details（OpenAI/vLLM 官方既有结构）；
                  # 顶层 cache_deleted_input_tokens 为兼容旧测试保留
                  "prompt_tokens_details": {
                      "cached_tokens": cached,
                      "cache_deleted_input_tokens": del_tok},
                  "cache_deleted_input_tokens": del_tok,
                  "deleted": deleted,
                  "deferred": deferred,
                  "deferred_total_tokens": sum(d["tokens"]
                                               for d in deferred),
                  "flushed": flushed,
                  "flushed_total_tokens": sum(d["tokens"]
                                              for d in flushed),
                  "edit_errors": edit_errors},
        "cache_labels_registered": list(spans.keys()),
    }


def _tools_to_dicts(tools):
    """pydantic tools 参数 → dict 形态（物化层烘焙进 system 用）。"""
    if not tools:
        return tools
    return [t if isinstance(t, dict) else t.model_dump(exclude_none=True)
            for t in tools]


def _stream_chat_response(eng, rid, ids, spans, sid, model, sampling,
                          del_edits=None, window=0, tombstone=False,
                          defer=False, flush_req=False):
    """流式 chat.completion.chunk（SSE）——先答后删契约。

    进入本函数时预校验/标签定位已全部完成；流中仅生成增量。生成正常
    完成后：注册链 → 执行删除手术（回执随 usage 尾帧）→ [DONE]——
    首/增量时延与不带删除的请求完全一致。客户端提前断开：仅注册账本
    （finally 兜底），不执行删除（整轮未完成，agent 会重发含
    cache_edits 的请求）。
    """
    from starlette.responses import StreamingResponse
    del_edits = del_edits or []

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
            # 先答后删：正常完成后注册链 + 执行手术（回执进 usage 尾帧；
            # 预校验已过的运行期失败 → 回执 200）
            _register_chain(sid, ids, spans)
            registered = True
            deleted, deferred, flushed, edit_errors = [], [], [], []
            if del_edits:
                try:
                    rec = await _apply_edits(eng, del_edits, sid, window,
                                             tombstone=tombstone,
                                             defer=defer)
                    deleted = rec["deleted"]
                    deferred = rec.get("deferred") or []
                    edit_errors += rec.get("errors") or []
                except Exception as e:   # 生成后失败不得 5xx（契约：回执 200）
                    edit_errors.append({"error": str(e)})
            if flush_req:
                try:
                    flushed, ferrs = await _flush_pending(eng, sid)
                    edit_errors += ferrs
                except Exception as e:
                    edit_errors.append({"error": repr(e)})
            del_tok = sum(d["tokens"] for d in deleted)
            # 终帧：finish_reason
            yield sse({**base, "choices": [{"index": 0, "delta": {},
                       "finish_reason": finish}]})
            # usage 尾帧（始终下发；契约字段嵌套 prompt_tokens_details +
            # 兼容顶层字段并存）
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
                "deferred": deferred,
                "deferred_total_tokens": sum(d["tokens"]
                                             for d in deferred),
                "flushed": flushed,
                "flushed_total_tokens": sum(d["tokens"]
                                            for d in flushed),
                "edit_errors": edit_errors},
                "cache_labels_registered": list(spans.keys())})
            yield "data: [DONE]\n\n"
        except Exception as e:
            print(f"[cache-edit] stream {rid} aborted: {e!r}", flush=True)
            # 不发 [DONE]：客户端以流异常终止感知错误
        finally:
            if not registered:
                _register_chain(sid, ids, spans)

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
