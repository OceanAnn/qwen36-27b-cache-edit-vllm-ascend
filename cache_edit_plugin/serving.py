# SPDX-License-Identifier: Apache-2.0
"""Cache Edit —— vllm serve 集成层（lmcache 风格：插件自动加载，零命令行改动）。

架构（vllm serve 下 EngineCore 恒为子进程，无法进程内直连）：

   API server 进程                          EngineCore 子进程
   ┌────────────────────────────┐          ┌──────────────────────────────┐
   │ build_app 包装（本插件注入） │   ZMQ    │ EngineCore.__init__ 包装      │
   │  ├ /v1/chat/completions    │  REQ/REP │  └ 命令监听线程               │
   │  │  中间件：cache_labels/   │ ───────→ │     等引擎空闲后在本进程执行   │
   │  │  cache_edits 扩展字段    │          │     SurgeryPlanner.delete_span│
   │  │  （编辑唯一入口，内联）  │          │       └ collective_rpc → 4 worker│
   │  ├ /v1/cache_edits 410 桩  │          │        (NPUWorker 补丁，已有) │
   │  │  /v1/cache_edits/flush  │          │                              │
   │  │  410 桩（端点已移除）    │          │                              │
   │  └ /v1/cache/inspect       │          │                              │
   │     /v1/cache/verify       │          │                              │
   └────────────────────────────┘          └──────────────────────────────┘

   接口保持 OpenAI 兼容：无扩展字段的请求 100% 原生透传；
   带扩展字段的请求走 cache-edit 流程（无状态：客户端每次发全量 messages，
   与生产网关一致；删除对上一链手术，压缩后下一请求按前缀缓存命中）。
   编辑操作内联唯一（独立编辑端点已移除，路由留 410 Gone 过渡桩）。

   扩展字段（chat 请求 body 顶层，标准 OpenAI 客户端忽略）：
     cache_labels:  [{"cache_reference": "toolu_x", "content": "<tool_result 全文>"}]
     cache_edits:   [{"type": "delete", "cache_reference": "toolu_x"}, ...]
                     另支持 {"type": "flush"}——结算本会话懒删除 pending 队列
                     （在全部 delete 处理完毕后执行，幂等）
     defer:         bool（delete 指令懒删除：入 pending 队列，回执 deferred[]；
                     缺省跟随 CACHE_EDIT_LAZY_DELETE，W 窗口下恒立即）
     tombstone:     bool（墓碑删除：段原位替换为服务端标记文本）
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
from . import materialize
from .session_state import SessionRegistry

_ENABLED = os.environ.get("CACHE_EDIT_PLUGIN") == "1"
_RPC_PORT = int(os.environ.get("CACHE_EDIT_RPC_PORT", "25890"))
_RPC_ADDR = f"tcp://127.0.0.1:{_RPC_PORT}"
_MERGE_SPANS = os.environ.get("CACHE_EDIT_MERGE_SPANS") == "1"
_IDLE_WAIT = os.environ.get("CACHE_EDIT_IDLE_WAIT") == "1"
# 懒删除：chat 内联 delete 指令的累计 token 阈值（0=立即删除，默认）。
# >0 时 delete 先入 pending 队列（回执 deferred），达阈值 / 显式 flush 指令 /
# 链被立即手术时才合并执行（单次 delete_spans 手术）。请求级 "defer" 字段
# 可覆盖缺省（原独立端点 defer 语义内联化）。
_LAZY_THRESHOLD = int(os.environ.get("CACHE_EDIT_LAZY_DELETE", "0") or "0")
# 墓碑（tombstone）：删除段原位替换为服务端模板标记，防止数据缺失时模型
# 凭 GDN 残影幻觉。请求级 "tombstone" 字段可覆盖；默认关（行为与旧版
# 完全一致）。模板 {ref} 替换为 cache_reference（多标记唯一化）。
# ⚠ 模板必须以 \n 结尾（token 边界安全，探针 P2 实测）：无尾 \n 时标记
# 的 "]" 与后继内容首字符（如 "["）在客户端重渲染中发生 BPE 合并
# （"][" 单 token），与手术拼接的独立编码错位 → 替换链零命中。尾 \n
# 复现被删段自身的尾随换行（\n 分隔的段构造下原编码已证明该 junction
# 合并安全）。勿加首 \n（前段尾 \n 会与其合并成 "\n\n" 单 token）。
_TOMBSTONE_DEFAULT = os.environ.get("CACHE_EDIT_TOMBSTONE") == "1"
_TOMBSTONE_TEMPLATE = os.environ.get(
    "CACHE_EDIT_TOMBSTONE_TEMPLATE",
    "[tool_result {ref} 已删除，数据不可用]\n")

# 摘要墓碑（三层设计，cache-edit-tombstone-summary）：edit 可选携带
# "summary"（应用层/agent 在删除时提供的要点文本）——有摘要的 ref 用三层
# 模板包装：①摘要=合法出处 ②边界=其余明细不可用 ③出口=需要时重调用。
# 应用层只传裸摘要，边界/出口文本由服务端模板控制（prompt 形状治理）。
# 双占位符 {ref}/{summary}；尾 \n 同样自动补；无 summary 回退默认模板
# （完全向后兼容）。_SUMMARY_MAX 为摘要长度上限（防滥用，超限 400）。
_TOMBSTONE_SUMMARY_TEMPLATE = os.environ.get(
    "CACHE_EDIT_TOMBSTONE_SUMMARY_TEMPLATE",
    "[tool_result {ref} 已删除 | 摘要: {summary}] 以上为该查询结果删除时"
    "保留的要点；其余明细字段已不可用。如回答需要摘要之外的数据，请重新"
    "调用上方对应的 tool_call 获取最新结果，不要凭印象推断。\n")
_SUMMARY_MAX = int(os.environ.get("CACHE_EDIT_SUMMARY_MAX", "500"))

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


# ---------------- 删除执行（chat 内联与托管路径共用）----------------
def _record_subst(sid, refs, tombstone, texts=None):
    """删除消费成功后记录托管替换依据（server-managed-context）。

    mode + 回执口径的 tombstone_text（立即删除=语境修正后的回执文本；
    defer 入队=deferred 回执文本）——托管路径物化时按 tool_use_id 块级
    替换。仅记录**成功删除**的 ref（手术失败/未入队的 ref 保持链上可见
    且可被后续缓存命中，与其消费状态一致）。
    """
    t = texts or {}
    for r in refs:
        if tombstone and t.get(r):
            _REGISTRY.record_substitution(sid, r, "tombstone", t[r])
        else:
            _REGISTRY.record_substitution(sid, r, "pure")


def _tombstone_markers(refs, summaries=None):
    """服务端模板生成墓碑：{ref: (text, token_ids)}。

    文本经回执下发给客户端逐字替换（对齐契约单一事实源）；token 序列
    随 ZMQ op 下发 EngineCore 做替换手术。模板含 ref id 保证多标记唯一。
    尾部 \\n 为 token 边界安全硬约束（自定义模板缺失时自动补）。
    summaries：{ref: 摘要文本}（三层摘要墓碑）——有摘要的 ref 用
    _TOMBSTONE_SUMMARY_TEMPLATE 包装（合法出处+边界+重调用出口），
    截断至 _SUMMARY_MAX；无摘要的 ref 回退默认模板（可混用）。
    """
    tok = _get_tokenizer()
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


def _marker_for_context(mark_pair, chain_ids, end):
    """消息末段语境的墓碑对齐：span 尾紧贴 <|im_end|> 时去尾 \\n。

    chat template 会 strip 消息 content 尾部空白——消息末段的墓碑若带
    尾 \\n，链上（替换注入）有它而客户端重发渲染没有，差 1 token 分叉。
    检测：span 终点后紧跟 <|im_end|>（或到达链尾）即消息末段。返回
    (text, token_ids)，非末段语境原样返回。
    """
    global _IM_END_ID
    text, ids = mark_pair
    if _IM_END_ID is None:
        _IM_END_ID = _get_tokenizer().encode(
            "<|im_end|>", add_special_tokens=False)[-1]
    at_end = (end >= len(chain_ids)
              or chain_ids[end] == _IM_END_ID)
    if at_end and text != text.rstrip():
        text = text.rstrip()
        ids = _get_tokenizer().encode(text, add_special_tokens=False)
    return text, ids


async def _fill_holes(compact, hole_blocks):
    """墓碑洞块精确重算：升序逐块，mini-prefill 终点 = 洞块边界。

    请求结束即在该边界注册 mamba 快照（引擎自带机制），为更深的注入块
    提供命中锚点（与 W 窗口补算同构，见 design D3）。
    """
    if not compact or not hole_blocks:
        return
    bs = await _get_bs()
    for j in sorted(hole_blocks):
        end = min((j + 1) * bs, len(compact))
        if end > 0:
            await _mini_prefill(compact[:end])


async def _apply_edits(edits, sid, window_blocks=0, repair_tail=False,
                       defer=False, tombstone=False):
    """执行 delete 列表（原子：先全解析，再右到左逐个手术）。

    返回 {"deleted": [...], "deferred": [...], "errors": [...]}。
    - defer（独立端点 + CACHE_EDIT_LAZY_DELETE>0 + 非窗口）：入 pending
      队列不手术，累计达阈值自动 flush（单次合并手术）。坐标安全：立即
      手术压缩同链后 shift_pending 平移队列坐标。
    - repair_tail：独立端点置 True——手术注入深度不足（压缩链尾块需源链
      部分块区域，无法行级溯源）时补算压缩链，防止连续删除 avail 级联
      缩水至 409。内联路径不补（客户端重发即等效补算）。
    - tombstone：删除段原位替换为服务端模板标记（替换语义手术）。回执
      每段携带 tombstone_text——客户端下一轮将被删 tool_result 内容替换
      为该文本重发（与替换链逐字对齐）。与 W 窗口组合暂不支持（W 优先，
      降级纯删除，design D4）。
    """
    for e in edits:
        if e.get("type") != "delete":
            raise ValueError(f"unsupported edit type {e.get('type')!r}")
        if not e.get("cache_reference"):
            raise ValueError("edit needs cache_reference")
    refs = [e["cache_reference"] for e in edits]
    if len(set(refs)) != len(refs):
        raise ValueError("duplicate cache_reference in edits")
    # 摘要墓碑：edit 可选携带 "summary"（应用层在删除时提供的要点）。
    # 校验：非空 str、不超 _SUMMARY_MAX（超限 400，防滥用）。
    summaries = {e["cache_reference"]: e["summary"]
                 for e in edits if e.get("summary") is not None}
    for r, s in summaries.items():
        if not isinstance(s, str) or not s.strip():
            raise ValueError(f"summary for {r!r} must be non-empty str")
        if len(s) > _SUMMARY_MAX:
            raise ValueError(f"summary for {r!r} exceeds {_SUMMARY_MAX} "
                             f"chars (got {len(s)})")
    # 原子 resolve+占用：并发重复删除的后来者在此即失败（409），
    # 不会双双进入手术（引擎幂等会放行两次 → 双 200 契约违例）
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
    markers = _tombstone_markers(refs, summaries) if tombstone else {}

    chains = _REGISTRY.chains(sid)
    ci = next(iter(resolved.values()))[0]
    chain_ids = chains[ci]["ids"]

    # ---- 懒删除：入队不手术，达阈值自动 flush（独立端点专用）----
    # （标签已在 claim_refs 原子移除并记 deleted，此处仅入队；墓碑时
    # pending 项携带 marker 文本与 token 数——flush 时重建手术标记，
    # 且立即手术平移队列坐标需按净平移（B−A−L）计算）
    if defer and window_blocks == 0:
        ch = chains[ci]
        _REGISTRY.enqueue_pending(sid, [
            {"ref": r, "chain_ts": ch["ts"],
             "A": resolved[r][1], "B": resolved[r][2],
             **({"marker": markers[r][0],
                 "marker_tokens": len(markers[r][1])}
                if tombstone else {})}
            for r in refs])
        _REGISTRY.persist(sid)
        # 托管替换记录（defer 语义：指令即删除——未手术期间替换生效，
        # 该轮从首个删除点起与未压缩链分叉重算，与旧契约客户端立即修剪
        # 的代价曲线一致）
        _record_subst(sid, refs, tombstone,
                      {r: markers[r][0] for r in refs} if tombstone else None)
        # 阈值自动结算仅在进程级配置了阈值（>0）时生效——显式 defer=true
        # 在默认配置（阈值 0）下必须是纯入队（否则 1600>=0 恒真，defer
        # 退化为立即结算，违背 defer 语义）
        if _LAZY_THRESHOLD > 0 \
                and _REGISTRY.pending_tokens(sid) >= _LAZY_THRESHOLD:
            deleted, errors = await _flush_pending(sid)
            return {"deleted": deleted, "deferred": [], "errors": errors}
        return {"deleted": [],
                "deferred": [{"cache_reference": r,
                              "tokens": resolved[r][2] - resolved[r][1],
                              **({"tombstone_text": markers[r][0]}
                                 if tombstone else {})}
                             for r in refs],
                "errors": []}

    # 合并手术路径（CACHE_EDIT_MERGE_SPANS=1，且非 W 窗口、多段）：
    # 单次 RPC 删全部 span，接缝注入数收窄为 1；回执按段拆分上报。
    if _MERGE_SPANS and window_blocks == 0 and len(refs) > 1:
        pairs = sorted((resolved[r][1], resolved[r][2], r) for r in refs)
        spans = [(a, b) for a, b, _ in pairs]
        marks = []
        adj_texts = {}   # ref -> 消息末段语境对齐后的墓碑文本
        for a, b, r in pairs:
            if tombstone:
                mt, mk = _marker_for_context(markers[r], chain_ids, b)
                adj_texts[r] = mt
                marks.append(mk)
            else:
                marks.append(None)
        rec = await _rpc_async({"op": "delete_spans", "ids": chain_ids,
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
        await _fill_holes(compact, rec.get("hole_blocks"))  # 洞块补算
        if (repair_tail and window_blocks == 0 and compact
                and rec.get("cached_full_blocks", 0)
                < rec.get("compact_full_blocks", 0)):
            await _mini_prefill(compact)  # 尾块补算，恢复完整注入深度
        deleted = []
        # ref → marker token 数（pairs 与 marks 同序对齐；此前回执里误引用
        # 未定义的 m ——合并+墓碑+多段组合首次被内联 priming 触发即 500）
        marks_len = {r2: len(mk) if mk else 0
                     for (_, _, r2), mk in zip(pairs, marks)}
        # 托管替换记录（合并手术成功，回执口径文本）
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
            # 标签/生命周期已在 claim_refs 原子消费，此处仅回执
        _REGISTRY.persist(sid)
        return {"deleted": deleted, "deferred": [], "errors": []}

    deleted = []
    for r in sorted(refs, key=lambda x: -resolved[x][1]):  # 右到左
        _, A, B = resolved[r]
        mk = None
        mt = None
        if tombstone:
            mt, mk = _marker_for_context(markers[r], chain_ids, B)
        rec = await _rpc_async({"op": "delete_span", "ids": chain_ids,
                                "A": A, "B": B, "skip_blocks": window_blocks,
                                **({"marker": mk} if mk else {})})
        if rec.get("status") != "ok":
            raise RuntimeError(f"surgery failed: {rec.get('error')}")
        compact = rec.get("compact_ids") or []
        skipped = rec.get("blocks_skipped", 0)
        L = len(mk) if mk else 0
        # 注册链同步更新：ids←compact，幸存 span 净平移左移（后续编辑用
        # 新坐标；净平移 = B−A−L——墓碑插入抵消部分删除量）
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
        await _fill_holes(compact, rec.get("hole_blocks"))  # 洞块补算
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
                        **({"tombstone_text": mt,
                            "marker_tokens": L}
                           if tombstone else {})})
        # 托管替换记录（单段手术成功；tombstone 被 W 窗口降级时为 pure）
        _record_subst(sid, [r], tombstone and bool(mt), {r: mt} if mt else None)
        # 标签/生命周期已在 claim_refs 原子消费
    _REGISTRY.persist(sid)
    return {"deleted": deleted, "deferred": [], "errors": []}


async def _flush_pending(sid):
    """执行会话 pending 队列：按链分组，每组一次 delete_spans 合并手术。

    墓碑 pending 项（入队时携带 marker 文本）在 flush 时重建 token 序列
    随 op 下发；回执携带 tombstone_text（与入队时的 deferred 明细一致）。
    失败组（链块被逐出 / 链已淘汰）计入 errors 丢弃——与立即删除失败
    语义一致（409 安全降级），错误对调用方透明。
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
                    ch["ids"], b)
                marks.append(mk)
            else:
                marks.append(None)
        try:
            rec = await _rpc_async({"op": "delete_spans", "ids": ch["ids"],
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
            await _fill_holes(compact, rec.get("hole_blocks"))  # 洞块补算
            if (compact and rec.get("cached_full_blocks", 0)
                    < rec.get("compact_full_blocks", 0)):
                await _mini_prefill(compact)  # 尾块补算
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

    edits = [(A, B, L), ...]（升序；L = 该缝插入的 marker token 数，兼容
    旧 2 元组视为 L=0）。完全落入被删段或跨删除边界 → None（该标签作废）；
    否则按 a 之前的净平移左移（累计删除 − 累计插入）。与
    session_state.shift_span 保持同构（双实现红线，单测对拍守护）。
    """
    eds = [(ed[0], ed[1], ed[2] if len(ed) > 2 else 0) for ed in edits]
    for A, B, L in eds:
        if a < B and b > A:
            return None
    shift = sum((B - A) - L for A, B, L in eds if B <= a)
    return (a - shift, b - shift)


async def _chat_with_cache_edit(request, body):
    """带 cache_labels/cache_edits 的 /v1/chat/completions 处理。

    stream=true 走 SSE（chat.completion.chunk）：校验/内联删除/标签定位
    全部在流开始前完成（错误仍以标准 4xx JSON 返回）；流中仅生成增量；
    尾帧附 usage（含 cached_tokens/deleted 回执等扩展字段，始终下发）。
    """
    labels = body.get("cache_labels") or []
    edits = body.get("cache_edits") or []
    window = int(body.get("window_blocks") or 0)
    sid = body.get("session_id") or "default"
    model = body.get("model") or "default"
    tombstone = bool(body.get("tombstone"))  # 内联墓碑删除（替换重发契约同端点）
    # defer（懒删除）内联化：缺省跟随 CACHE_EDIT_LAZY_DELETE 阈值开关，
    # 请求级布尔覆盖（与原独立端点 defer 字段语义一致）；W 窗口删除恒立即
    d_flag = body.get("defer")
    if d_flag is None:
        defer = _LAZY_THRESHOLD > 0 and window == 0
    else:
        defer = bool(d_flag) and window == 0
    # 指令分流：flush 指令从 delete 列表拆出（flush 幂等——首个结算 pending，
    # 后续队列已空自然空转，无需报错）；未知 type 留给 _apply_edits 校验 400
    del_edits = [e for e in edits if e.get("type") != "flush"]
    flush_req = any(e.get("type") == "flush" for e in edits)
    # 未传 max_tokens = 不限制（SamplingParams 默认：生成到 EOS/上下文上限）
    mt = body.get("max_tokens")
    max_tokens = int(mt) if mt else None
    temperature = float(body.get("temperature", 0.0))

    # 1) 内联删除（对上一链手术；本请求 messages 应已是删除/替换后的形态）
    #    defer 时入 pending 队列（回执 deferred），达阈值自动合并结算
    deleted, deferred, flushed, edit_errors = [], [], [], []
    if del_edits:
        try:
            rec = await _apply_edits(del_edits, sid, window,
                                     tombstone=tombstone, defer=defer)
            deleted = rec["deleted"]
            deferred = rec.get("deferred") or []
            edit_errors += rec.get("errors") or []
        except LookupError as e:
            msg = str(e)
            return _err(409 if "already deleted" in msg else 404, msg)
        except ValueError as e:
            return _err(400, str(e))
        except RuntimeError as e:
            # 手术目标不在缓存（链块被逐出/链不足一块）——冲突态而非内部错误
            return _err(409, str(e))
    # 1b) flush 指令：结算本会话 pending 队列（在全部 delete 处理完毕后
    #     执行，覆盖"删这批并立刻结算"意图）。尽力而为：失败组（链逐出/
    #     淘汰）计入 edit_errors，HTTP 保持 200（与原 flush 端点口径一致）
    if flush_req:
        try:
            flushed, ferrs = await _flush_pending(sid)
            edit_errors += ferrs
        except Exception as e:
            edit_errors.append({"error": repr(e)})

    # 1c) 托管物化（server-managed-context）：结构化消息 → 序列化 +
    #     自动标签 + 已删块替换（块级按 tool_use_id）。在删除指令之后
    #     执行——本请求刚删除的 ref 即刻替换（与旧契约"删除后形态重发"
    #     逐字同构，只是形态构造移到服务端）。客户端零契约：不发送
    #     cache_labels、不参与修剪，永远重发全量原始历史。
    msgs_eff = body.get("messages") or []
    if materialize.is_managed(msgs_eff):
        try:
            msgs_eff, auto_labels = materialize.materialize(
                msgs_eff, tools=body.get("tools"),
                substitutions=_REGISTRY.deleted_substitutions(sid))
        except ValueError as e:
            # 未知块类型（vision 等）明确报错——静默丢弃不可接受
            return _err(400, str(e))
        # 显式 cache_labels 覆盖同 ref 的自动标签；不在自动集的追加
        labels = materialize.merge_labels(auto_labels, labels)

    # 2) 渲染 prompt（托管路径用物化后的有效 messages → chat template；
    #    chat_template_kwargs 透传——如 {"enable_thinking": false} 关思考）
    tok = _get_tokenizer(model)
    try:
        ctk = body.get("chat_template_kwargs") or {}
        text = tok.apply_chat_template(msgs_eff,
                                       tokenize=False,
                                       add_generation_prompt=True,
                                       **ctk)
    except Exception as e:
        return _err(400, f"chat template render failed: {e}")
    ids = tok.encode(text, add_special_tokens=False)

    # 3) 标签 span 定位（content 须在渲染文本中逐字出现；occurrence 消歧）
    #    token 偏移：优先全文一次编码 + offset_mapping 二分（O(N)，
    #    替代逐 label 两次前缀编码的 O(N×labels)——23K tok × 5 label
    #    曾耗 ~300ms，是插件路径 TTFT 的主要中间件开销）；slow
    #    tokenizer 不支持 offsets 时降级旧法。
    _tok_starts = None

    def _tok_idx(char_pos):
        """字符位置 → 其前的完整 token 数（与 len(encode(text[:p])) 等
        价：label 边界在 token 边界——消息由模板特殊 token 分隔）。"""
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
    from vllm import SamplingParams
    eng = _get_engine_client(request)
    rid = f"chatce-{uuid.uuid4().hex[:12]}"
    sampling = SamplingParams(temperature=temperature, max_tokens=max_tokens)

    if body.get("stream"):
        return _stream_chat_response(eng, rid, ids, spans, sid, model,
                                     sampling, deleted, deferred, flushed,
                                     edit_errors)

    out_text, cached, n_gen = "", 0, 0
    async for out in eng.generate(
            {"prompt_token_ids": ids},
            sampling,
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


def _stream_chat_response(eng, rid, ids, spans, sid, model, sampling,
                          deleted, deferred=None, flushed=None,
                          edit_errors=None):
    """流式 chat.completion.chunk（SSE）。

    进入本函数时校验/内联删除/标签定位已全部完成——流开始后不再有
    4xx 时机（中途异常：日志 + 无 [DONE] 直接断流，客户端可感知异常
    终止）。usage 尾帧始终下发（choices=[] + 扩展字段 cached_tokens/
    deleted/deferred/flushed/edit_errors 回执，与非流式响应口径一致；
    比 OpenAI 的 include_usage 约定更宽松，cache-edit 客户端依赖命中数
    做调度）。链注册放在 finally：客户端提前断开也保留账本（后续删除按
    "链块缺失"安全降级 409）。
    """
    from starlette.responses import StreamingResponse
    deferred, flushed = deferred or [], flushed or []
    edit_errors = edit_errors or []

    async def gen():
        base = {"id": rid, "object": "chat.completion.chunk",
                "created": int(time.time()), "model": model}
        out_text, cached, n_gen, finish = "", 0, 0, None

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
            # 终帧：finish_reason
            yield sse({**base, "choices": [{"index": 0, "delta": {},
                       "finish_reason": finish}]})
            # usage 尾帧（始终下发，含扩展字段）
            yield sse({**base, "choices": [], "usage": {
                "prompt_tokens": len(ids),
                "completion_tokens": n_gen,
                "total_tokens": len(ids) + n_gen,
                "cached_tokens": cached,
                "recomputed_tokens": len(ids) - cached,
                "cache_deleted_input_tokens": sum(d["tokens"]
                                                  for d in deleted),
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
            print(f"[cache-edit-serve] stream {rid} aborted: {e!r}",
                  flush=True)
            # 不发 [DONE]：客户端以流异常终止感知错误
        finally:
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

    # ---- 410 Gone 过渡桩（inline-only-cache-edits）----
    # 独立编辑端点已移除：编辑操作唯一入口是 /v1/chat/completions body 的
    # cache_edits 指令块（delete / flush）。桩保留一个版本给迁移期自诊断，
    # 之后删除。
    @router.post("/v1/cache_edits")
    async def cache_edits_gone():
        return JSONResponse(status_code=410, content={
            "error": {"type": "cache_edit_removed",
                      "message": "POST /v1/cache_edits has been removed; "
                                 "edits are inline-only: send cache_edits "
                                 '({"type":"delete",...} / {"type":"flush"}) '
                                 "in the /v1/chat/completions request body"}})

    @router.post("/v1/cache_edits/flush")
    async def cache_edits_flush_gone():
        return JSONResponse(status_code=410, content={
            "error": {"type": "cache_edit_removed",
                      "message": "POST /v1/cache_edits/flush has been "
                                 "removed; use cache_edits "
                                 '[{"type":"flush"}] in the '
                                 "/v1/chat/completions request body "
                                 "(rides on any turn; max_tokens=1 is "
                                 "fine)"}})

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
                           "ts": c["ts"], "engine_cached_blocks": None}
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
        # 已删 ref 透出托管替换状态（server-managed-context）：mode +
        # tombstone_text（墓碑回执口径）；无替换记录的旧删除视为 pure
        subst = _REGISTRY.deleted_substitutions(sid)
        deleted = {k: {"ts": v,
                       "mode": (subst.get(k) or {}).get("mode", "pure"),
                       "tombstone_text": (subst.get(k) or {})
                       .get("tombstone_text")}
                   for k, v in refs["deleted"].items()}
        return {"session_id": sid,
                "registered": {k: list(v)
                               for k, v in refs["registered"].items()},
                "deleted": deleted}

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
                    "workers": core.get("workers"),
                    "rpc_port": _RPC_PORT,
                    "sessions": len(_REGISTRY.all_sessions()),
                    # 生效配置发布（客户端预计算墓碑 marker 用，D4）：
                    # 模板为环境变量覆盖后的实际文本；回执 tombstone_text
                    # 仍是权威文本（含消息末段去尾语境修正）
                    "tombstone_template": _TOMBSTONE_TEMPLATE,
                    "tombstone_summary_template": _TOMBSTONE_SUMMARY_TEMPLATE,
                    "lazy_delete_threshold": _LAZY_THRESHOLD,
                    "compat": compat.get_report()}
        except Exception as e:
            return {"ok": False, "error": str(e), "rpc_port": _RPC_PORT,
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
                                or "cache_edits" in body
                                or "session_id" in body):
                            # 原生请求：直接透传（session_id 也是扩展字段——
                            # 托管客户端每个请求都携带以获得替换/物化服务；
                            # 完全无扩展字段仍 100% 原生）。body 已被读取并
                            # 缓存在 Starlette _CachedRequest 上
                            # （self._body），wrapped_receive 状态机会自动
                            # 向下游回放一次，之后转发原始 receive 等
                            # http.disconnect——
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
                        if not isinstance(result, dict):
                            # StreamingResponse（stream=true 路径）直通
                            return result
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

    def _delete_span_impl(msg):
        t0 = time.time()
        r = planner().delete_span(msg["ids"], msg["A"], msg["B"],
                                  skip_blocks=int(msg.get("skip_blocks") or 0),
                                  marker_ids=msg.get("marker"))
        r.pop("verify", None)
        r["status"] = "ok"
        r["surgery_ms"] = round((time.time() - t0) * 1000, 1)
        return r

    def _delete_spans_impl(msg):
        t0 = time.time()
        r = planner().delete_spans(msg["ids"], msg["spans"],
                                   skip_blocks=int(msg.get("skip_blocks") or 0),
                                   markers=msg.get("markers"))
        r.pop("verify", None)
        r["status"] = "ok"
        r["surgery_ms"] = round((time.time() - t0) * 1000, 1)
        return r

    def _uncache_impl(msg):
        return {"status": "ok",
                "uncached_entries": planner().uncache(msg["ids"])}

    def handle(msg):
        op = msg.get("op")
        if op == "probe":
            p = planner()
            out = {"status": "ok", "block_size": p.bs,
                   "free_blocks": p.bp.free_block_queue.num_free_blocks,
                   "hash_map_size": len(p.bp.cached_block_hash_to_block)}
            # worker 布局探针：各 TP rank 的 kv_caches 张量形状/dtype
            # （跨环境部署诊断用——手术索引数学按 0.23 pip 构建硬编码，
            # 源码 nightly 布局可能不同，health 端点透出以便核对）。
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
        if op == "delete_span":
            return _run_in_engine(lambda: _delete_span_impl(msg))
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
                if cmd.get("op") in ("delete_span", "delete_spans", "uncache"):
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
