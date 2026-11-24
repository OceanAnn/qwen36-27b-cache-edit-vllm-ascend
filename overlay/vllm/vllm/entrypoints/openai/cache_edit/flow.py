# SPDX-License-Identifier: Apache-2.0
"""Cache Edit —— chat 托管流程（契约 v2：purge-legacy-contract）。

每请求管线（先答后删 + 三态分类 + 追平）：

    1. 契约校验（标记扫描——非法值/挂法 400）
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
天然互斥）——引擎侧零改动，手术复用 delete_spans 机器（纯删除语义，
契约 v2 已移除 marker/skip_blocks 洞块补洞机器）。
"""

import dataclasses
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


def _compact_walk(ids, spans):
    """spans [(A, B)] → (C_un, src_un, delta_un)：纯拼接压缩流 + 删除型映射
    （与引擎侧 _compact_map/_build_compact 同一游走语义）。"""
    spans = sorted(spans)
    src_un, delta_un = [], []
    i, cumdel = 0, 0
    for A, B in spans:
        while i < A:
            src_un.append(i)
            delta_un.append(cumdel)
            i += 1
        cumdel += B - A
        i = B
    while i < len(ids):
        src_un.append(i)
        delta_un.append(cumdel)
        i += 1
    C_un, pos = [], 0
    for A, B in spans:
        C_un.extend(ids[pos:A])
        pos = B
    C_un.extend(ids[pos:])
    return C_un, src_un, delta_un


def _match_merged(C_un, compact_ids, i, j, tok):
    """在 [i, i+k) 尝试 k-token BPE 合并（k=2..5）：命中返回 (k, m)，
    否则 None（k 超出 C_un 尾部即止）。"""
    n_un, n_ret = len(C_un), len(compact_ids)
    for k in range(2, 6):
        if i + k > n_un:
            break
        merged = tok.encode(tok.decode(C_un[i:i + k]),
                            add_special_tokens=False)
        if j + len(merged) <= n_ret \
                and merged == compact_ids[j:j + len(merged)]:
            return k, len(merged)
    return None


def _remap_retok(C_un, compact_ids, src_un, delta_un, tok):
    """C_un → compact_ids 对齐，重建 src_of/delta_of。

    重 tokenize 只合并不拆分：逐位置对齐，命中合并（k 个旧 token →
    m 个新 token）则后续位置的源映射与旋转量顺延 +(k-m)（extra 累计）；
    对不齐时防御性退化（理论不可达）。
    """
    src_of, delta_of = [], []
    i = j = extra = 0
    n_un = len(C_un)
    while i < n_un:
        if j < len(compact_ids) and C_un[i] == compact_ids[j]:
            src_of.append(src_un[i])
            delta_of.append(delta_un[i] + extra)
            i += 1
            j += 1
            continue
        merged = _match_merged(C_un, compact_ids, i, j, tok)
        if merged is None:
            # 理论不可达（重 tokenize 只合并不拆分）；防御性退化
            src_of.append(src_un[i])
            delta_of.append(delta_un[i] + extra)
            i += 1
            j += 1
            continue
        k, m = merged
        for _ in range(m):
            src_of.append(src_un[i])
            delta_of.append(delta_un[i] + extra)
        extra += k - m
        i += k
        j += m
    return src_of, delta_of


def _recompact(ids, spans, tok):
    """删除 spans 后重 tokenize 边界，返回 (compact_ids, src_of, delta_of)。

    引擎侧 _build_compact 是纯 token 列表拼接：删 span 后，边界两侧相邻
    token（如空 tool 壳两侧的 '\n' + '\n'）在全新 tokenize 下会
    被 BPE 合并成一个 token（'\n\n'）。若 compact 链沿用拼接结果，块哈希
    与下一轮物化剥离（content=""）的 fresh tokenization 不一致 → t2 首块
    miss（cached=0，hermes 无壳故无此问题）。

    这里对拼接结果 decode→encode 一次，得到对齐新 tokenization 的
    compact_ids；并按 C_un→C_retok 的合并关系重建 src_of/delta_of
    （游走/合并探测/重映射分别见 _compact_walk/_match_merged/_remap_retok）。
    """
    C_un, src_un, delta_un = _compact_walk(ids, spans)
    compact_ids = tok.encode(tok.decode(C_un), add_special_tokens=False)
    src_of, delta_of = _remap_retok(C_un, compact_ids, src_un, delta_un, tok)
    return compact_ids, src_of, delta_of


# ---------------- 错误与分流 ----------------
def _err(code, msg):
    return {"error": {"message": msg, "type": "cache_edit_error",
                      "code": code},
            "status_code": code}


def is_cache_edit_request(request) -> bool:
    """分流判据（契约 v2）：顶层 session_id 存在，或消息携带 cache_control
    标记（任意取值——非法值也要分流进托管路径，在标记扫描处得到显式
    400，不得静默走原生）。无任何扩展 → 100% 原生路径。"""
    if request.session_id:
        return True
    try:
        msgs = [m if isinstance(m, dict) else dict(m)
                for m in (request.messages or [])]
    except Exception:
        return False
    return materialize.has_marks(msgs)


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
    守卫不过 / 手术失败 / 标记全部越出守卫区 → False（调用方退全量，
    注册表不动）。成功 → 注册表更新为（压缩链, local ∪ 已应用的
    追平标记），返回 True；越出守卫区 [0, hist_len] 的标记跳过留痕
    （多实例陈旧视图防护，见下方注释）。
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
    # 多实例/多 API 进程陈旧视图防护：本地链可能落后于共享态（本请求
    # 渲染含他处已服务、本地未记录的新轮内容），追平标记可能定位到
    # [hist_len, ∞) 区——前缀守卫只认证 [0, hist_len)，该区的渲染坐
    # 标不映射到本地链（链内对应位置是旧脚手架/不存在的内容）：越出
    # 链尾的 span 必被引擎 _validate_spans 拒绝（ValueError: bad
    # span），落在 [hist_len, len(chain)) 的更会静默错删。只信守卫区
    # 内的 span；链外标记跳过留痕（其内容本就不在本链，prompt 侧仍按
    # strip 剥离、阶段 7 record 追平本地视图），全空则退全量（与守卫
    # 不过同语义）。
    in_chain = {p: sp for p, sp in spans.items() if sp[1] <= hist_len}
    oob = sorted(set(catchup) - set(in_chain))
    if oob:
        _log(f"catchup session={sid}: {len(oob)} mark(s) beyond guard "
             f"region {oob} — stale local view (served elsewhere?), "
             f"skipped (chain re-syncs at settle)")
    if not in_chain:
        return False
    span_list = sorted(in_chain.values())
    compact_ids, src_of, delta_of = _recompact(list(chain), span_list, tok)
    rec = await _rpc_async(eng, {"op": "delete_spans", "ids": list(chain),
                                 "spans": span_list,
                                 "compact_ids": compact_ids,
                                 "src_of": src_of,
                                 "delta_of": delta_of})
    if rec.get("status") != "ok":
        raise RuntimeError(f"catchup surgery failed: {rec.get('error')}")
    compact = rec.get("compact_ids") or []
    _REGISTRY.record(sid, compact, set(local) | set(in_chain))
    _log(f"catchup session={sid}: spans={sorted(in_chain)} "
         f"chain {len(chain)} -> {len(compact)} tokens, "
         f"surgery {rec.get('surgery_ms', 0):.1f}ms "
         f"mamba_degraded={rec.get('mamba_groups_degraded') or 0}")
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
        tok = _get_tokenizer()
        compact_ids, src_of, delta_of = _recompact(list(ids), span_list, tok)
        rec = await _rpc_async(eng, {"op": "delete_spans", "ids": list(ids),
                                     "spans": span_list,
                                     "compact_ids": compact_ids,
                                     "src_of": src_of,
                                     "delta_of": delta_of})
        if rec.get("status") != "ok":
            raise RuntimeError(f"surgery failed: {rec.get('error')}")
        compact = rec.get("compact_ids") or []
        degraded = rec.get("mamba_groups_degraded") or 0
        deleted = [{"ref": refs.get(p, p),
                    "tokens": B - A,
                    "surgery_ms": rec.get("surgery_ms", 0.0),
                    "blocks_injected": rec.get("blocks_injected", 0),
                    "mamba_degraded": degraded}
                   for p, (A, B) in sorted(fresh_spans.items())]
        return deleted, [], compact
    except Exception as e:
        _log(f"fresh surgery failed ({e!r}); ledger still records the "
             f"deletion (next-turn catchup heals the KV)")
        return [], [{"error": str(e)}], None


# ---------------- 输出侧 tool parser（qwen3_xml 等方言） ----------------
def _tool_parser_ctx(serving_chat, request, tok, ctk):
    """构造输出侧 parser（与原生 chat serving 同款机器/门控）。

    未配置 parser / 不带 tools / tool_choice=none → None（原始文本路径）。
    parser.init 失败 → None + 日志（降级不报错）。
    """
    pc = getattr(serving_chat, "parser_cls", None)
    auto = getattr(serving_chat, "enable_auto_tools", False)
    if pc is None or not auto or not request.tools:
        return None
    if request.tool_choice == "none":
        return None
    try:
        return pc(tok, request.tools,
                  chat_template_kwargs=dict(ctk or {}),
                  model_config=getattr(serving_chat, "model_config", None))
    except Exception as e:
        _log(f"tool parser init failed ({e!r}); raw content path")
        return None


def _tool_calls_wire(calls):
    """parser.parse 的 ToolFunction 列表 → OpenAI wire 形态 tool_calls。"""
    out = []
    for tc in calls or []:
        fn = getattr(tc, "function", None) or tc
        out.append({
            "id": getattr(tc, "id", None)
                  or f"chatcmpl-tool-{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {"name": getattr(fn, "name", "") or "",
                         "arguments": getattr(fn, "arguments", "") or ""},
        })
    return out


def _dm_dump(tc):
    """pydantic 增量对象 → dict（exclude_unset/None）；非 pydantic 或
    dump 失败 → None（调用方走 dict() 兜底——parse_delta 的增量对象
    可能半构造，dump 失败不能炸流，但必须留痕）。"""
    if not hasattr(tc, "model_dump"):
        return None
    try:
        return tc.model_dump(exclude_unset=True, exclude_none=True)
    except Exception as e:
        _log(f"tool_call model_dump failed ({e!r}); dict() fallback")
        return None


def _dm_tool_calls_wire(tcs):
    """parse_delta 的 ChoiceDeltaToolCall 列表 → 可 JSON 化 dict 列表。"""
    out = []
    for tc in tcs or []:
        d = _dm_dump(tc)
        out.append(d if d is not None
                   else (tc if isinstance(tc, dict) else dict(tc)))
    return out


# ---------------- chat 托管主入口 ----------------
def _request_max_tokens(request):
    """采样参数解析：max_completion_tokens 优先，缺省 max_tokens；
    空/None → None（SamplingParams 默认）。"""
    body_max = (request.max_completion_tokens
                if request.max_completion_tokens is not None
                else request.max_tokens)
    return int(body_max) if body_max else None


def _request_temperature(request):
    """采样参数解析：temperature 缺省 0.0。"""
    return float(request.temperature
                 if request.temperature is not None else 0.0)


async def _classify_freshness(sid, marks, local):
    """三态分类（账本读）：本地记录 → carried-local；候选标记 → 查共享
    账本一次 → carried-locally-missing（catchup）/ fresh；账本不可达 →
    候选当 fresh（降级自愈）。返回 (catchup, fresh)。"""
    candidates = sorted(p for p in marks if p not in local)
    if not candidates:
        return [], []
    shared = await _LEDGER.read(sid)     # None = 不可达（降级）
    if shared is None:
        _log(f"ledger unreachable; treating {len(candidates)} "
             f"candidate mark(s) as fresh (degraded, self-healing)")
        return [], candidates
    catchup = [p for p in candidates if p in shared]
    fresh = [p for p in candidates if p not in shared]
    return catchup, fresh


async def _classify_and_catchup(eng, tok, sid, request, messages, marks):
    """阶段 2-3：三态分类 + 漏带告警 + 追平（prefill 前，作用于本地旧链）。

    追平失败仅记日志退全量（注册表不动）。返回 (carried_local, catchup,
    fresh)。
    """
    chain, local = _REGISTRY.get(sid)
    carried_local = sorted(p for p in marks if p in local)
    catchup, fresh = await _classify_freshness(sid, marks, local)
    _warn_dropped(sid, local, marks, len(messages))
    _log(f"session={sid}: marks={sorted(marks)} "
         f"carried_local={carried_local} catchup={catchup} fresh={fresh}")
    if catchup and chain:
        try:
            await _catchup(eng, tok, sid, request, messages, chain, local,
                           carried_local, catchup)
        except Exception as e:
            _log(f"catchup failed -> full prefill: {e!r}")
    return carried_local, catchup, fresh


def _tools_template_kwargs(request, ctk):
    """非托管直通渲染的 tools 注入（与原生 online_renderer 口径对齐）。

    原生路径把 request.tools 经 tool_dicts 合并进模板 kwargs（默认值
    语义——客户端 chat_template_kwargs 显式携带 "tools" 键时以客户端
    为准）。缺此注入时 qwen3.6 模板不渲染 "# Tools" 前言 → 模型看不
    到工具定义 → 带工具的会话首轮永不产生 tool_calls（2026-11-16 复现：
    fresh 首轮 + tools → finish=stop、tool_calls 空、prompt_tokens 缺
    270+ tok 工具前言；修复后与原生/托管分支渲染逐字节一致）。
    """
    if "tools" in ctk or not request.tools:
        return {}
    return {"tools": _tools_to_dicts(request.tools)}


def _effective_prompt(tok, request, messages, strip_all, fresh):
    """阶段 4：有效 prompt（共享态物化：carried 剥离、fresh 保留渲染——
    先答后删）。返回 (ids, segments, fresh_spans)；非法形态/标记段无法
    逐字定位 → ValueError（调用方转 400）。

    非托管直通渲染（纯字符串消息）同样注入 tools（原生口径）——托管
    分支由 materialize._tools_text 烘焙 system，两分支渲染逐字节一致
    （render parity 红线），否则 raw→managed 跨轮链前缀分叉。
    """
    ctk = getattr(request, "chat_template_kwargs", None) or {}
    if materialize.is_managed(messages):
        msgs_eff, segments = materialize.materialize(
            messages, tools=_tools_to_dicts(request.tools),
            strip_positions=strip_all)
        text = tok.apply_chat_template(
            msgs_eff, tokenize=False, add_generation_prompt=True, **ctk)
    else:
        segments = []
        kw = dict(ctk)
        kw.update(_tools_template_kwargs(request, ctk))
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **kw)
    ids = tok.encode(text, add_special_tokens=False)
    fresh_spans = _locate_segments(segments, fresh, text, tok)
    return ids, segments, fresh_spans


async def _generate_plain(eng, rid, ids, sampling):
    """阶段 5（非流式）：生成——fresh 内容在本轮上下文，TTFT 与不带
    删除的请求一致。返回 (out_text, cached, n_gen, gen_ids)。"""
    out_text, cached, n_gen, gen_ids = "", 0, 0, []
    async for out in eng.generate({"prompt_token_ids": ids}, sampling, rid):
        if out.outputs:
            out_text = out.outputs[0].text
            n_gen = len(out.outputs[0].token_ids)
            gen_ids = list(out.outputs[0].token_ids)
        cached = max(cached, _read_cached(out))
    return out_text, cached, n_gen, gen_ids


def _parse_tool_calls(tparser, out_text, gen_ids, request, serving_chat):
    """阶段 6（非流式）：输出侧 tool parser（qwen3_xml 等方言）。
    解析成功且带调用 → (tool_calls wire, 解析后 content, "tool_calls")；
    未配置/无调用/解析失败 → (None, 原始文本, "stop")（降级不报错）。"""
    if tparser is None:
        return None, out_text, "stop"
    try:
        _reasoning, c_parsed, calls = tparser.parse(
            out_text, request,
            enable_auto_tools=getattr(serving_chat, "enable_auto_tools",
                                      False),
            model_output_token_ids=gen_ids)
        if calls:
            return _tool_calls_wire(calls), c_parsed or "", "tool_calls"
    except Exception as e:
        _log(f"tool parse failed ({e!r}); raw content fallback")
    return None, out_text, "stop"


def _record_chain(sid, ids, fresh, strip_all, compact):
    """轮末原子注册（链 + 本地记录）：compact 为 None（手术失败）时
    注册全量 ids（下轮追平自愈 KV）。"""
    new_local = set(strip_all) | (set(fresh) if compact is not None else set())
    _REGISTRY.record(sid, compact if compact is not None else list(ids),
                     new_local)


@dataclasses.dataclass
class _ChatCtx:
    """handle_chat 的编排产物（生成/收尾阶段的公共请求上下文）。

    阶段函数（_settle_after_gen / _plain_chat_response /
    _stream_generator / _stream_chat_response）共用 14+ 个请求级量，
    收敛为单对象传递（单函数形参 ≤10 规约）。字段在 handle_chat 完成
    分类/追平/有效 prompt 后一次性装配，此后只读。
    """
    eng: object
    serving_chat: object
    request: object
    rid: str
    sid: str
    model: str
    ids: list
    segments: list
    fresh_spans: dict
    sampling: object
    strip_all: set
    fresh: list
    carried_local: list
    catchup: list
    tparser: object


async def _settle_after_gen(ctx):
    """阶段 7：术后收尾——fresh 手术（先答后删的第二半）+ 注册。
    返回 (deleted 回执, edit_errors, compact_ids 或 None)。手术失败也
    完成注册（claim 语义）；账本写透由调用方在响应前完成。"""
    deleted, edit_errors, compact = await _execute_fresh(
        ctx.eng, ctx.ids, ctx.fresh_spans, ctx.segments)
    _record_chain(ctx.sid, ctx.ids, ctx.fresh, ctx.strip_all, compact)
    return deleted, edit_errors, compact


def _usage_body(ids, n_gen, cached, deleted, edit_errors):
    """usage 负载（非流式 usage 字段与流式尾帧同构；删除量 = Σtokens）。"""
    return {
        "prompt_tokens": len(ids),
        "completion_tokens": n_gen,
        "total_tokens": len(ids) + n_gen,
        "cached_tokens": cached,
        "recomputed_tokens": len(ids) - cached,
        "prompt_tokens_details": {
            "cached_tokens": cached,
            "cache_deleted_input_tokens": sum(d["tokens"] for d in deleted)},
        "deleted": deleted,
        "edit_errors": edit_errors,
    }


def _marks_body(fresh, carried_local, catchup):
    """cache_marks 回执（三态齐全——catchup 轮不再显示为空 marks，
    2026-10-30 事故的可观测性修复）。"""
    return {"fresh": sorted(fresh),
            "carried_local": sorted(carried_local),
            "caught_up": sorted(catchup)}


async def _plain_chat_response(ctx):
    """非流式路径（阶段 5-8）：生成 → tool 解析 → fresh 手术 → 注册/
    账本写透 → 回执。进入本函数时分类/追平/有效 prompt 已完成。"""
    out_text, cached, n_gen, gen_ids = await _generate_plain(
        ctx.eng, ctx.rid, ctx.ids, ctx.sampling)
    tool_calls, content_out, finish = _parse_tool_calls(
        ctx.tparser, out_text, gen_ids, ctx.request, ctx.serving_chat)
    deleted, edit_errors, _compact = await _settle_after_gen(ctx)
    if ctx.fresh:
        await _LEDGER.append(ctx.sid, set(ctx.fresh))
    message = {"role": "assistant", "content": content_out}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": ctx.rid, "object": "chat.completion",
        "created": int(time.time()), "model": ctx.model,
        "choices": [{"index": 0, "finish_reason": finish,
                     "message": message}],
        "usage": _usage_body(ctx.ids, n_gen, cached, deleted, edit_errors),
        "cache_marks": _marks_body(ctx.fresh, ctx.carried_local,
                                   ctx.catchup),
    }



def _gate_error():
    """internal-only 总开关拒绝响应（文案即契约：显式拒绝而非静默
    忽略——客户端误以为会话/删除已生效是最危险状态）。"""
    return _err(
        400,
        "cache-edit API is internal-only and disabled on this deployment "
        "(set CACHE_EDIT_API=1 to enable); the request carried cache-edit "
        "extension fields, so it is rejected explicitly instead of being "
        "silently ignored")


def _sampling_params(request):
    """SamplingParams（cache-edit 口径：temperature / max_tokens 解析）。"""
    return SamplingParams(temperature=_request_temperature(request),
                          max_tokens=_request_max_tokens(request))


async def handle_chat(serving_chat, request, raw_request=None):
    """带在位删除标记的 /v1/chat/completions 处理（先答后删 + 多实例）。

    返回：非流式 → 响应 dict；流式 → StreamingResponse（SSE）；错误 →
    _err dict（api_router 转 4xx）。阶段实现见 _classify_and_catchup 等。
    """
    if not API_ENABLED:
        return _gate_error()
    eng = serving_chat.engine_client
    tok = _get_tokenizer(serving_chat)
    if tok is None:
        return _err(500, "tokenizer unavailable (cache_edit init failed)")
    sid = request.session_id or "default"
    model = request.model or "default"
    messages = [m if isinstance(m, dict) else dict(m)
                for m in (request.messages or [])]

    # ---- 1) 契约校验：标记扫描（非法值/挂法 400）----
    try:
        marks = materialize.scan_marks(messages)
    except ValueError as e:
        return _err(400, str(e))

    # ---- 2) 三态分类 + 3) 追平（prefill 前）----
    carried_local, catchup, fresh = await _classify_and_catchup(
        eng, tok, sid, request, messages, marks)

    # ---- 4) 有效 prompt（共享态物化：carried 剥离、fresh 保留渲染）----
    strip_all = set(carried_local) | set(catchup)
    try:
        ids, segments, fresh_spans = _effective_prompt(
            tok, request, messages, strip_all, fresh)
    except ValueError as e:
        return _err(400, str(e))

    # ---- 5/6) 生成（先答后删：fresh 内容在本轮上下文）----
    rid = f"chatce-{uuid.uuid4().hex[:12]}"
    ctk = getattr(request, "chat_template_kwargs", None) or {}
    sampling = _sampling_params(request)
    # 输出侧 tool parser（qwen3_xml 等；与原生 chat serving 同款机器/门控）
    tparser = _tool_parser_ctx(serving_chat, request, tok, ctk)
    ctx = _ChatCtx(eng=eng, serving_chat=serving_chat, request=request,
                   rid=rid, sid=sid, model=model, ids=ids,
                   segments=segments, fresh_spans=fresh_spans,
                   sampling=sampling, strip_all=strip_all,
                   fresh=sorted(fresh), carried_local=carried_local,
                   catchup=catchup, tparser=tparser)
    if request.stream:
        return _stream_chat_response(ctx)
    return await _plain_chat_response(ctx)



# ---------------- 流式路径 ----------------
def _sse_frame(obj):
    """SSE 帧（data: JSON + 空行；ensure_ascii=False 保 CJK 原字符）。"""
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


def _choice_frame(base, delta, finish_reason=None):
    """单个 choice 增量帧（delta dict + finish_reason）。"""
    return _sse_frame({**base, "choices": [
        {"index": 0, "delta": delta, "finish_reason": finish_reason}]})


def _stream_delta_state(out_text, o, prev_ntok):
    """输出增量切分：文本按前缀延续口径取差分（非延续整段重发）、token
    序列取本步新增。返回 (delta_text, dtok, prev_ntok)。"""
    if o.text.startswith(out_text):
        delta = o.text[len(out_text):]
    else:
        delta = o.text
    return delta, list(o.token_ids)[prev_ntok:], len(o.token_ids)


async def _iter_stream_outputs(eng, rid, ids, sampling):
    """引擎流归一化迭代器：yield (delta_text, dtok, o, cached, n_gen)——
    前缀命中累计对每个引擎输出（包括无 outputs 的）都做。"""
    out_text, prev_ntok, cached, n_gen = "", 0, 0, 0
    async for out in eng.generate({"prompt_token_ids": ids}, sampling, rid):
        cached = max(cached, _read_cached(out))
        if not out.outputs:
            continue
        o = out.outputs[0]
        n_gen = len(o.token_ids)
        delta, dtok, prev_ntok = _stream_delta_state(out_text, o, prev_ntok)
        out_text = o.text
        yield delta, dtok, o, cached, n_gen


def _parsed_delta_frames(tp, base, delta, dtok, o, request, ids):
    """parse_delta 增量驱动：单个输出 → SSE 帧列表。

    content 照常流出；工具调用文本被抑制、以 delta.tool_calls 增量
    下发；解析失败 → ([], False, None)——本输出增量不回放，后续输出
    走原始文本路径（降级不报错）。返回 (frames, tools_seen, tp)。
    """
    try:
        dm = tp.parse_delta(
            delta_text=delta, delta_token_ids=dtok,
            request=request, prompt_token_ids=list(ids),
            finished=o.finish_reason is not None)
    except Exception as e:
        _log(f"parse_delta failed ({e!r}); raw stream")
        return [], False, None
    frames, tools_seen = [], False
    c = getattr(dm, "content", None)
    if c:
        frames.append(_choice_frame(base, {"content": c}))
    tcs = getattr(dm, "tool_calls", None)
    if tcs:
        tools_seen = True
        frames.append(_choice_frame(
            base, {"tool_calls": _dm_tool_calls_wire(tcs)}))
    return frames, tools_seen, tp


def _final_finish(finish, tools_seen):
    """finish 收敛：无 finish_reason → stop；已下发 tool_calls 且 stop →
    tool_calls。"""
    if finish is None:
        finish = "stop"
    if tools_seen and finish == "stop":
        finish = "tool_calls"
    return finish


def _usage_frame(base, ids, n_gen, cached, deleted, edit_errors, fresh,
                 carried_local, catchup):
    """usage 尾帧（choices 空 + usage + cache_marks，SSE 流收口）。"""
    return _sse_frame({**base, "choices": [],
                       "usage": _usage_body(ids, n_gen, cached, deleted,
                                            edit_errors),
                       "cache_marks": _marks_body(fresh, carried_local,
                                                  catchup)})


async def _stream_generator(ctx):
    """SSE 生成器（原 _stream_chat_response 内嵌 gen 提升为模块级）。

    正常完成后：fresh 手术 → 注册 → 账本写透 → usage 尾帧 → [DONE]；
    提前断开：finally 兜底注册（ids, strip_all），下轮按 fresh 重来。
    """
    base = {"id": ctx.rid, "object": "chat.completion.chunk",
            "created": int(time.time()), "model": ctx.model}
    cached, n_gen, finish = 0, 0, None
    registered = False
    # 首帧：role delta（OpenAI 惯例）
    yield _choice_frame(base, {"role": "assistant", "content": ""})
    try:
        # 闭包陷阱规避：tp 作循环局部变量（降级赋值致作用域误判）
        tp = ctx.tparser
        tools_seen = False
        async for delta, dtok, o, cached, n_gen in _iter_stream_outputs(
                ctx.eng, ctx.rid, ctx.ids, ctx.sampling):
            if tp is not None:
                # parse_delta 增量驱动：content 照常流出，工具调用文本
                # 被抑制、以 delta.tool_calls 增量下发
                frames, seen, tp = _parsed_delta_frames(
                    tp, base, delta, dtok, o, ctx.request, ctx.ids)
                tools_seen = tools_seen or seen
                for f in frames:
                    yield f
            elif delta:
                yield _choice_frame(base, {"content": delta})
            if o.finish_reason:
                finish = o.finish_reason
                break
        finish = _final_finish(finish, tools_seen)
        # 先答后删：正常完成后执行 fresh 手术（回执进 usage 尾帧）
        deleted, edit_errors, _compact = await _settle_after_gen(ctx)
        registered = True
        if ctx.fresh:
            await _LEDGER.append(ctx.sid, set(ctx.fresh))
        yield _choice_frame(base, {}, finish)
        yield _usage_frame(base, ctx.ids, n_gen, cached, deleted,
                           edit_errors, ctx.fresh, ctx.carried_local,
                           ctx.catchup)
        yield "data: [DONE]\n\n"
    except Exception as e:
        _log(f"stream {ctx.rid} aborted: {e!r}")
        # 不发 [DONE]：客户端以流异常终止感知错误
    finally:
        if not registered:
            _REGISTRY.record(ctx.sid, list(ctx.ids), set(ctx.strip_all))



def _stream_chat_response(ctx):
    """流式 chat.completion.chunk（SSE）——先答后删 + 追平/回执契约。

    尾帧 cache_marks 与非流式对齐（fresh / carried_local / caught_up
    三态齐全）。输出侧 tool parser（qwen3_xml 等）：parse_delta 增量
    驱动（与原生同款）——content 照常流式，工具调用文本被抑制并以
    delta.tool_calls 增量下发；解析失败降级回原始文本流。帧序/收尾
    语义见 _stream_generator。
    """
    from starlette.responses import StreamingResponse
    return StreamingResponse(
        _stream_generator(ctx),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"})



def _read_cached(out):
    """RequestOutput 的前缀命中数：直接属性优先，metrics 兜底。"""
    v = getattr(out, "num_cached_tokens", None)
    if v:
        return int(v)
    m = getattr(out, "metrics", None)
    v = getattr(m, "num_cached_tokens", None)
    return int(v) if v else 0
