# SPDX-License-Identifier: Apache-2.0
"""Cache Edit —— 运维/调试端点（契约 v2：purge-legacy-contract）。

端点（internal-only，受 CACHE_EDIT_API 门禁）：

  POST /v1/chat/completions + cache_control 标记   编辑唯一入口（flow.py）
  POST /v1/cache/reset                      清空引擎 prefix cache + 本实例注册表
                                            （账本不动——单实例冷启动模拟）
  GET  /v1/cache/inspect                    本实例链账本 + 引擎块级审计（实例局部视图）
  GET  /v1/cache/refs?session_id=           本地记录 + 共享账本对账（debug）
  POST /v1/cache/verify                     自包含 A/B 命中验证（debug）
  POST /v1/cache/uncache                    定向弹出会话链注册键（debug，
                                            gids=fa/mamba；逐出发散态注入）
  POST /v1/cache/surgery                    会话链直调 delete_spans（debug，
                                            跳过 chat/prefill 自愈窗口）
  GET  /v1/cache/edit/health                健康检查 + 账本后端发布

命令通道：app.state.engine_client.cache_edit_async（UTILITY）。
"""

import time
import uuid

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from vllm import SamplingParams

from . import flow
from .flow import _rpc_async, _read_cached

router = APIRouter()


def _eng(request: Request):
    return request.app.state.engine_client


def _tok(request: Request):
    sc = getattr(request.app.state, "openai_serving_chat", None)
    return flow._get_tokenizer(sc)


@router.post("/v1/cache/reset")
async def cache_reset(request: Request):
    """清空引擎 prefix cache 与本实例注册表（账本不动）。

    用途：测试隔离 / 单实例冷启动模拟——重启语义（KV 冷 + 链丢弃），
    删除状态由共享账本保住（下一请求按账本物化剥离，零复活）。
    """
    try:
        rec = await _rpc_async(_eng(request), {"op": "reset_cache"},
                               timeout=60)
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": repr(e)})
    if rec.get("status") != "ok":
        return JSONResponse(status_code=500, content=rec)
    flow._REGISTRY.clear()
    return rec


@router.get("/v1/cache/inspect")
async def cache_inspect(request: Request):
    """本实例视图（instance-local）：链账本 + 引擎块级审计。"""
    eng = _eng(request)
    try:
        core = await _rpc_async(eng, {"op": "inspect"})
    except Exception as e:
        core = {"error": str(e)}
    sessions = {}
    for sid, info in flow._REGISTRY.all_sessions().items():
        chain = flow._REGISTRY.chain(sid)
        out = {"chain_tokens": info["chain_tokens"],
               "deleted_local": info["deleted"], "engine_cached_blocks": None}
        if chain:
            try:
                rec = await _rpc_async(eng, {"op": "inspect", "ids": chain})
                out["engine_cached_blocks"] = rec.get("full_blocks")
                out["chain_block_ids"] = rec.get("chain_block_ids")
            except Exception as e:
                out["engine_cached_blocks"] = f"error:{e}"
        sessions[sid] = out
    return {"block_size": (core.get("block_size")
                           if isinstance(core, dict) else None),
            "engine": core,
            "ledger": flow._LEDGER.describe(),
            "note": "instance-local view; the deletion truth is the shared "
                    "ledger (see /v1/cache/refs)",
            "sessions": sessions}


@router.get("/v1/cache/refs")
async def cache_refs(request: Request):
    """会话对账：本实例本地记录 vs 共享账本（debug）。"""
    sid = request.query_params.get("session_id") or "default"
    chain, local = flow._REGISTRY.get(sid)
    ledger = await flow._LEDGER.read(sid)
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
    tok = _tok(request)
    eng = _eng(request)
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
    await _rpc_async(eng, {"op": "uncache", "ids": ids})
    b = await gen()                    # B: 从零重算
    match = 0
    for x, y in zip(a["text"], b["text"]):
        if x != y:
            break
        match += 1
    return {"A": a, "B": b, "char_match": match}


@router.post("/v1/cache/uncache")
async def cache_uncache(request: Request):
    """弹出会话链的注册键（debug，取证/确定性注入）。

    body：{"session_id": sid, "gids": "mamba"|"fa"|null(=全部)}。
    gids="mamba" 定向弹出 mamba 组键，构造"FA 存活而 mamba 快照
    全失"的逐出发散态（混合模型块压力下上游承认的发散态），用于
    删除手术降级路径的确定性验证与现场诊断；张量保留（块回普通
    free 态）。按 session_id 取本实例注册链，键空间与手术目标恒
    对齐。
    """
    body = await request.json()
    sid = body.get("session_id") or "default"
    chain = flow._REGISTRY.chain(sid)
    if not chain:
        return JSONResponse(status_code=404,
                            content={"error": f"session {sid!r} not "
                                    "registered locally"})
    rec = await _rpc_async(
        _eng(request), {"op": "uncache", "ids": list(chain),
                        "gids": body.get("gids")})
    return {"session_id": sid, "chain_tokens": len(chain), **rec}


@router.post("/v1/cache/surgery")
async def cache_surgery(request: Request):
    """对会话链直调 delete_spans 手术（debug，跳过 chat/prefill）。

    body：{"session_id": sid, "spans": [[A, B], ...]}。纯手术通道：
    无 prefill 自愈窗口，用于逐出发散态的确定性验证（uncache
    gids="mamba" 注入后原版应 500 "mamba state block missing"、
    修复版应 200 + mamba_groups_degraded 留痕）与手术回执取证。
    注意：不更新注册表/账本（链账本以 flow 正常路径为准）。
    """
    body = await request.json()
    sid = body.get("session_id") or "default"
    chain = flow._REGISTRY.chain(sid)
    if not chain:
        return JSONResponse(status_code=404,
                            content={"error": f"session {sid!r} not "
                                    "registered locally"})
    spans = body.get("spans")
    if not isinstance(spans, list) or not spans:
        return JSONResponse(status_code=400, content={
            "error": "spans must be a non-empty list of [start, end]"})
    try:
        rec = await _rpc_async(
            _eng(request), {"op": "delete_spans", "ids": list(chain),
                            "spans": [tuple(s) for s in spans]})
    except Exception as e:
        return JSONResponse(status_code=500,
                            content={"error": repr(e), "session_id": sid})
    if rec.get("status") != "ok":
        return JSONResponse(status_code=500, content=rec)
    return {"session_id": sid, **rec}


@router.get("/v1/cache/edit/health")
async def health(request: Request):
    try:
        core = await _rpc_async(_eng(request), {"op": "probe"}, timeout=10)
        return {"ok": True, "engine_core": "up",
                "block_size": core.get("block_size"),
                "workers": core.get("workers"),
                "sessions_local": len(flow._REGISTRY.all_sessions()),
                "ledger": flow._LEDGER.describe(),
                "mode": "native"}
    except Exception as e:
        return {"ok": False, "error": str(e),
                "sessions_local": len(flow._REGISTRY.all_sessions()),
                "ledger": flow._LEDGER.describe(),
                "mode": "native"}


def attach_router(app):
    """build_app 挂载（vllm 0.25 attach_router 惯例）。"""
    app.include_router(router)
