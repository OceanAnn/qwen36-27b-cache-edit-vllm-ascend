# SPDX-License-Identifier: Apache-2.0
"""Cache Edit —— 运维/调试端点（原 cache_edit_plugin/serving.py::_build_router 移植）。

端点（与插件版契约一致；api-optimize 测试套件即验收）：

  POST /v1/chat/completions + cache_edits   编辑唯一入口（flow.py 处理）
  POST /v1/cache/reset                      清空引擎 prefix cache
  GET  /v1/cache/inspect                    链账本 + 引擎块级审计
  GET  /v1/cache/refs?session_id=           会话在册/已删 ref
  POST /v1/cache/verify                     自包含 A/B 命中验证（debug）
  GET  /v1/cache/edit/health                健康检查 + 生效配置发布
  POST /v1/cache_edits[/flush]              410 Gone 过渡桩（端点已移除）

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


# ---- 410 Gone 过渡桩（inline-only-cache-edits）----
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
async def cache_reset(request: Request):
    """清空引擎 prefix cache（基准测试臂间隔离用；不影响账本/WAL）。"""
    try:
        rec = await _rpc_async(_eng(request), {"op": "reset_cache"},
                               timeout=60)
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": repr(e)})
    if rec.get("status") != "ok":
        return JSONResponse(status_code=500, content=rec)
    return rec


@router.get("/v1/cache/inspect")
async def cache_inspect(request: Request):
    eng = _eng(request)
    try:
        core = await _rpc_async(eng, {"op": "inspect"})
    except Exception as e:
        core = {"error": str(e)}
    sessions = {}
    for sid in flow._REGISTRY.all_sessions():
        chains = flow._REGISTRY.chains(sid)
        out_chains = [{"num_tokens": len(c["ids"]),
                       "labels": {k: list(v)
                                  for k, v in c["labels"].items()},
                       "ts": c["ts"], "engine_cached_blocks": None}
                      for c in chains]
        # 对账：仅最新链查引擎侧命中（full_blocks = 仍缓存的整块数）
        if out_chains:
            try:
                rec = await _rpc_async(eng, {"op": "inspect",
                                             "ids": chains[-1]["ids"]})
                out_chains[-1]["engine_cached_blocks"] = rec.get(
                    "full_blocks")
            except Exception as e:
                out_chains[-1]["engine_cached_blocks"] = f"error:{e}"
        refs = flow._REGISTRY.list_refs(sid)
        sessions[sid] = {"chains": out_chains,
                         "deleted": sorted(refs["deleted"]),
                         "pending": flow._REGISTRY.pending(sid)}
    return {"block_size": flow._BLOCK_SIZE, "engine": core,
            "sessions": sessions}


@router.get("/v1/cache/refs")
async def cache_refs(request: Request):
    sid = request.query_params.get("session_id") or "default"
    refs = flow._REGISTRY.list_refs(sid)
    # 已删 ref 透出托管替换状态（server-managed-context）
    subst = flow._REGISTRY.deleted_substitutions(sid)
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
    tok = _tok(request)
    eng = _eng(request)
    # 种子前缀 ~2 块，不依赖任何在册链（删除操作后仍可运行）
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

    # 种子：把前缀块种进缓存（1 token 生成即可）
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


@router.get("/v1/cache/edit/health")
async def health(request: Request):
    try:
        core = await _rpc_async(_eng(request), {"op": "probe"}, timeout=10)
        return {"ok": True, "engine_core": "up",
                "block_size": core.get("block_size"),
                "workers": core.get("workers"),
                "sessions": len(flow._REGISTRY.all_sessions()),
                # 生效配置发布（客户端预计算墓碑 marker 用）：
                # 模板为环境变量覆盖后的实际文本；回执 tombstone_text
                # 仍是权威文本（含消息末段去尾语境修正）
                "tombstone_template": flow._TOMBSTONE_TEMPLATE,
                "tombstone_summary_template": flow._TOMBSTONE_SUMMARY_TEMPLATE,
                "lazy_delete_threshold": flow._LAZY_THRESHOLD,
                "mode": "native"}
    except Exception as e:
        return {"ok": False, "error": str(e),
                "sessions": len(flow._REGISTRY.all_sessions()),
                "mode": "native"}


def attach_router(app):
    """build_app 挂载（vllm 0.25 attach_router 惯例）。"""
    app.include_router(router)
