#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""AMORTIZE Cache Edit 服务 —— vLLM-Ascend 版（Qwen3.6-27B, TP=4, in-proc）。

接口契约与 HF 版（amortize/service.py）完全一致：
  POST /v1/session/reset   {system}
  POST /v1/chat            content 块：text / 打标（cache_reference|tool_result，
                           content 兼容字符串与 text 块数组）/ 内联 edit 指令块
                           （原子、先删后喂）；响应含 cache_deleted_input_tokens
  POST /v1/cache_edits     {edits:[...], window_blocks?}（原子）
  GET  /v1/session         会话账本
  GET  /v1/cache/inspect   块级审计（会话链的物理块映射 + 哈希表规模）
  POST /v1/verify          A/B：手术缓存续算 vs 从零重算（同 prompt 双算）

语义（与 HF 版一致）：
  - AMORTIZE：attention 层后缀 K δ-rotation 校准 + 行拷贝到新块；GDN 状态
    整槽复用（残影）；哈希链注入 → 压缩流按普通 prefix-cache 命中。
  - window_blocks=k（W 旋钮）：跳过注入接缝后 k 个块，由一次 mini-prefill
    重算（fresh KV 按链哈希自动注册）；k 覆盖全部后缀块 = EXACT 语义。

运行：CACHE_EDIT_PLUGIN=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 python3 vllm_service.py
"""

import json
import os
import re
import sys
import threading
import time
from typing import List, Optional, Union

os.environ["ASCEND_RT_VISIBLE_DEVICES"] = os.environ.get("QWEN36_DEVICES", "0,1,2,3")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["CACHE_EDIT_PLUGIN"] = "1"

from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

MODEL = "/models/Qwen3.6-27B"
MAX_LEN = int(os.environ.get("QWEN36_MAX_LEN", "16384"))
DEFAULT_SYSTEM = "You are a helpful assistant."
GEN_MAX = 256
# 停止串只保留 "\nUser"（防幻觉新用户轮）。
# ⚠ 不能加 "<tool"/"[tool"：会掐断 <tool_call> 的第一个 token —— 工具调用
#   型轨迹的响应以 tool_call 为主（生产 stop_reason=tool_use），掐了就全空。
STOP_SUBSTRS = ("\nUser",)

USER_PREFIX = "<|im_start|>user\n"
USER_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
SYSTEM_PREFIX = "<|im_start|>system\n"
TURN_CLOSER = "<|im_end|>\n"
LABEL_TYPES = ("cache_reference", "tool_result")

# 引擎对象（_init_engine 内构造 —— 必须在 __main__ 守卫内调用，
# 否则 spawn 的 worker 子进程 re-import 本模块时会重复建引擎）
_tok = None
_llm = None
_planner = None
_core = None
_bs = None
_lock = threading.Lock()


def _init_engine():
    global _tok, _llm, _core, _planner, _bs
    eager = os.environ.get("QWEN36_EAGER", "1") == "1"
    print(f"loading vLLM engine (TP=4, prefix caching on, "
          f"enforce_eager={eager}) ...", flush=True)
    _tok = AutoTokenizer.from_pretrained(MODEL)
    _llm = LLM(model=MODEL, max_model_len=MAX_LEN, gpu_memory_utilization=0.85,
               enable_prefix_caching=True, enforce_eager=eager,
               tensor_parallel_size=4, max_num_seqs=4, trust_remote_code=True)
    from cache_edit_plugin.surgery_planner import SurgeryPlanner
    _core = getattr(_llm.llm_engine.engine_core, "engine_core",
                    _llm.llm_engine.engine_core)
    _planner = SurgeryPlanner(_core)
    _bs = _planner.bs
    print(f"engine ready (block_size={_bs})", flush=True)


# ---------------- 会话 ----------------
class Session:
    def __init__(self):
        self.tokens: List[int] = []
        self.segments: List[dict] = []  # {ref, start, end, deleted, text}
        self._system = DEFAULT_SYSTEM

    def reset(self, system: str):
        self.tokens = _tok.encode(f"{SYSTEM_PREFIX}{system}{TURN_CLOSER}",
                                  add_special_tokens=False)
        self.segments = []
        self._system = system


_session = Session()


def _block_text(b) -> str:
    if isinstance(b.content, str):
        return b.content
    parts = []
    for p in b.content:
        if p.type != "text":
            raise HTTPException(
                400, f"cache_reference content 只支持 text 块，得到 {p.type!r}")
        parts.append(p.text)
    return "".join(parts)


def _find_segment(ref):
    return next((s for s in _session.segments
                 if s["ref"] == ref and not s["deleted"]), None)


def _validate_edits(edits):
    """全有或全无（含批内流序幂等）。"""
    will = set()
    for e in edits:
        if e.type != "delete":
            raise HTTPException(400, f"unsupported edit type {e.type!r}")
        if e.cache_reference in will:
            raise HTTPException(
                409, f"cache_reference {e.cache_reference!r} already deleted")
        seg = _find_segment(e.cache_reference)
        if seg is None:
            known = any(s["ref"] == e.cache_reference
                        for s in _session.segments)
            raise HTTPException(
                409 if known else 404,
                f"cache_reference {e.cache_reference!r}"
                f"{' already deleted' if known else ' unknown'}")
        will.add(e.cache_reference)


def _apply_edits(edits, window_blocks=0):
    """执行已校验的 edits（从右到左，保证左侧 span 不失效）。

    返回 deleted 明细；对每次手术做 W 窗口 mini-prefill（如启用）。
    """
    deleted = []
    for e in sorted(edits, key=lambda x: -_find_segment(x.cache_reference)["start"]):
        seg = _find_segment(e.cache_reference)
        A, B = seg["start"], seg["end"]
        t0 = time.time()
        r = _planner.delete_span(_session.tokens, A, B,
                                 skip_blocks=window_blocks)
        surg_ms = round((time.time() - t0) * 1000, 1)
        compact = r["compact_ids"]
        if window_blocks > 0 and r["blocks_skipped"] > 0:
            # W 窗口：mini-prefill 压缩流前缀，重算被跳过的块
            end = min((A // _bs + window_blocks) * _bs, len(compact))
            if end > 0:
                _llm.generate({"prompt_token_ids": compact[:end]},
                              sampling_params=SamplingParams(
                                  temperature=0, max_tokens=1),
                              use_tqdm=False)
        _session.tokens = list(compact)
        seg["deleted"] = True
        for s in _session.segments:  # 右侧段落 span 左移
            if not s["deleted"] and s["start"] >= B:
                s["start"] -= B - A
                s["end"] -= B - A
        deleted.append({"cache_reference": e.cache_reference,
                        "tokens": B - A,
                        "surgery_ms": surg_ms,
                        "blocks_injected": r["blocks_injected"],
                        "blocks_skipped": r["blocks_skipped"]})
    return deleted


def _reply_text(text):
    cut = min((text.find(s) for s in STOP_SUBSTRS if s in text), default=-1)
    if cut >= 0:
        text = text[:cut]
    return re.sub(r"</?think>", "", text).strip()


def _gen(prompt_ids, max_tokens):
    t0 = time.time()
    out = _llm.generate({"prompt_token_ids": prompt_ids},
                        sampling_params=SamplingParams(
                            temperature=0, max_tokens=max_tokens,
                            stop=list(STOP_SUBSTRS)),
                        use_tqdm=False)
    o = out[0]
    cached = int(getattr(o, "num_cached_tokens", 0) or 0)
    return (list(o.outputs[0].token_ids), cached,
            time.time() - t0)


# ---------------- API models ----------------
class TextPart(BaseModel):
    type: str = "text"
    text: str = ""


class DeleteEdit(BaseModel):
    type: str
    cache_reference: str


class Block(BaseModel):
    type: str = "text"
    cache_reference: Optional[str] = None
    content: Optional[Union[str, List[TextPart]]] = None
    edits: Optional[List[DeleteEdit]] = None
    window_blocks: Optional[int] = 0


class ChatRequest(BaseModel):
    content: Union[str, List[Block]]
    max_tokens: int = 128
    # 轨迹回放模式：给定时跳过生成，灌入录制的 assistant 回复
    # （仍做 1-token 探测以测量前缀命中并预热缓存；探测 token 丢弃，
    #   其 KV 落在未注册的部分尾块，下一轮自然重算，无污染）
    recorded_reply: Optional[str] = None


class CacheEditsRequest(BaseModel):
    edits: List[DeleteEdit]
    mode: str = "amortize"
    window_blocks: int = 0


class ResetRequest(BaseModel):
    system: str = DEFAULT_SYSTEM


class VerifyRequest(BaseModel):
    text: str = "Question: what is x plus 5? Answer with a number only."
    max_tokens: int = 96


app = FastAPI(title="Qwen3.6-27B AMORTIZE Cache Edit (vLLM-Ascend)")


@app.post("/v1/session/reset")
def reset(req: ResetRequest):
    with _lock:
        _session.reset(req.system)
    return {"ok": True, "system_tokens": len(_session.tokens)}


@app.get("/v1/session")
def session_info():
    return {
        "num_tokens": len(_session.tokens),
        "segments": [
            {"cache_reference": s["ref"], "span": [s["start"], s["end"]],
             "tokens": s["end"] - s["start"], "deleted": s["deleted"],
             "preview": s["text"][:40]}
            for s in _session.segments
        ],
    }


@app.get("/v1/cache/inspect")
def cache_inspect():
    """块级审计：会话链的物理块映射 + 哈希表规模 + 空闲块数。"""
    with _lock:
        blocks = _planner.block_ids_of(_session.tokens)
        return {
            "num_tokens": len(_session.tokens),
            "block_size": _bs,
            "full_blocks": len(blocks),
            "session_chain_block_ids": blocks,
            "hash_map_size": len(_planner.bp.cached_block_hash_to_block),
            "free_blocks": _planner.bp.free_block_queue.num_free_blocks,
            "segments": [
                {"cache_reference": s["ref"],
                 "span_blocks": [s["start"] // _bs, (s["end"] + _bs - 1) // _bs],
                 "deleted": s["deleted"]}
                for s in _session.segments
            ],
        }


@app.post("/v1/chat")
def chat(req: ChatRequest):
    blocks = ([Block(type="text", content=req.content)]
              if isinstance(req.content, str) else req.content)
    refs = [b.cache_reference for b in blocks if b.type in LABEL_TYPES]
    inline_edits = [e.cache_reference for b in blocks if b.type == "edit"
                    for e in (b.edits or [])]
    print(f"[req] /v1/chat blocks={len(blocks)} refs={refs} "
          f"edits={inline_edits} max_tokens={req.max_tokens}", flush=True)
    with _lock:
        # ---- 1) 静态校验（全有或全无） ----
        all_edits: List[DeleteEdit] = []
        window = 0
        for b in blocks:
            if b.type == "edit":
                if not b.edits:
                    raise HTTPException(400, "edit block needs edits")
                all_edits.extend(b.edits)
                window = max(window, b.window_blocks or 0)
            elif b.type in LABEL_TYPES:
                if not b.cache_reference:
                    raise HTTPException(400, f"{b.type} needs cache_reference")
                if b.content is None:
                    raise HTTPException(400, f"{b.type} needs content")
                if any(s["ref"] == b.cache_reference for s in _session.segments):
                    raise HTTPException(
                        400, f"reference {b.cache_reference!r} 已存在")
            elif b.type == "text":
                if b.content is None:
                    raise HTTPException(400, "text block needs content")
            else:
                raise HTTPException(400, f"unknown block type {b.type!r}")
        _validate_edits(all_edits)

        # ---- 2) edits（先删，右到左，原子） ----
        deleted = []
        if all_edits:
            deleted = _apply_edits(all_edits, window_blocks=window)

        # ---- 3) 喂入新内容（chat template 包一个 user 轮） ----
        before = len(_session.tokens)
        declared = []
        pending: List[int] = []
        if any(b.type != "edit" for b in blocks):
            pending += _tok.encode(USER_PREFIX, add_special_tokens=False)
            for b in blocks:
                if b.type == "edit":
                    continue
                text = _block_text(b)
                ids = _tok.encode(text, add_special_tokens=False)
                if b.type in LABEL_TYPES:
                    start = len(_session.tokens) + len(pending)
                    declared.append({"ref": b.cache_reference,
                                     "start": start, "end": start + len(ids),
                                     "deleted": False, "text": text})
                pending.extend(ids)
            pending += _tok.encode(USER_SUFFIX, add_special_tokens=False)
        _session.segments.extend(declared)

        # ---- 4) 生成（或回放） ----
        prompt = _session.tokens + pending
        if req.recorded_reply is not None:
            # 回放：探测必须覆盖 prompt+录制回复+收尾 —— 整条会话真正 prefill
            # 入缓存。否则录制回复区域的块从未计算 KV，当回复把会话顶过块
            # 边界时，删除手术查源块会失败（"original block N not in prefix
            # cache"），且下一请求本就要重算该尾区——一次算完更省。
            reply_ids = _tok.encode(req.recorded_reply,
                                    add_special_tokens=False)
            closer_ids = _tok.encode(TURN_CLOSER, add_special_tokens=False)
            full = prompt + reply_ids + closer_ids
            _, cached, gen_s = _gen(full, 1)
            _session.tokens = full
            return {
                "reply": req.recorded_reply,
                "replayed": True,
                "prompt_tokens": len(full),
                "cached_tokens": cached,
                "recomputed_tokens": len(full) - cached,
                "total_tokens": len(full),
                "declared": [d["ref"] for d in declared],
                "cache_deleted_input_tokens": sum(d["tokens"] for d in deleted),
                "deleted": deleted,
                "timing": {"gen_s": round(gen_s, 2)},
            }
        reply_ids, cached, gen_s = _gen(prompt, req.max_tokens)
        _session.tokens = prompt + reply_ids + _tok.encode(
            TURN_CLOSER, add_special_tokens=False)

        return {
            "reply": _reply_text(_tok.decode(reply_ids,
                                             skip_special_tokens=True)),
            "prompt_tokens": len(prompt),
            "cached_tokens": cached,           # 前缀命中（零重算证据）
            "recomputed_tokens": len(prompt) - cached,
            "total_tokens": len(_session.tokens),
            "declared": [d["ref"] for d in declared],
            "cache_deleted_input_tokens": sum(d["tokens"] for d in deleted),
            "deleted": deleted,
            "timing": {"gen_s": round(gen_s, 2)},
        }


@app.post("/v1/cache_edits")
def cache_edits(req: CacheEditsRequest):
    if req.mode != "amortize":
        raise HTTPException(400, f"unsupported mode {req.mode!r}")
    print(f"[req] /v1/cache_edits edits={[(e.type, e.cache_reference) for e in req.edits]} "
          f"window={req.window_blocks}", flush=True)
    with _lock:
        _validate_edits(req.edits)
        t0 = time.time()
        deleted = _apply_edits(req.edits, window_blocks=req.window_blocks)
        return {
            "cache_deleted_input_tokens": sum(d["tokens"] for d in deleted),
            "deleted": deleted,
            "total_ms": round((time.time() - t0) * 1000, 1),
            "total_tokens_after": len(_session.tokens),
            "note": "AMORTIZE: attention δ-rotation + 哈希注入（普通 prefix-cache 命中）；"
                    "GDN 状态保留（残影）；window_blocks 重算接缝后 N 块",
        }


@app.post("/v1/verify")
def verify(req: VerifyRequest):
    """A/B：手术缓存续算 vs 从零重算（同 token 流双算）。

    A: session.tokens + probe → 命中手术链 → genA / cached / 计时
    B: uncache(A 链) 后同 prompt 重发 → 全量重算 → genB / 计时
    （B 的重算会重新注册同链哈希，会话后续轮次照常命中。）
    """
    with _lock:
        probe = _tok.encode(USER_PREFIX + req.text + USER_SUFFIX,
                            add_special_tokens=False)
        prompt = _session.tokens + probe
        gA, cA, tA = _gen(prompt, req.max_tokens)
        textA = _reply_text(_tok.decode(gA, skip_special_tokens=True))
        n_pop = _planner.uncache(prompt)
        gB, cB, tB = _gen(prompt, req.max_tokens)
        textB = _reply_text(_tok.decode(gB, skip_special_tokens=True))
        m = 0
        for x, y in zip(gA, gB):
            if x != y:
                break
            m += 1
        return {
            "A": {"cached_tokens": cA, "total_s": round(tA, 2),
                  "text": textA[:120]},
            "B": {"cached_tokens": cB, "total_s": round(tB, 2),
                  "text": textB[:120]},
            "token_match": m,
            "gen_len": len(gA),
            "uncached_entries": n_pop,
            "note": "A=手术链命中续算；B=同流从零重算。平台存在跨运行数值"
                    "发散（混沌放大），token_match 为参考；语义以 A/B 文本"
                    "一致性为准。",
        }


if __name__ == "__main__":
    _init_engine()
    _session.reset(DEFAULT_SYSTEM)
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")
