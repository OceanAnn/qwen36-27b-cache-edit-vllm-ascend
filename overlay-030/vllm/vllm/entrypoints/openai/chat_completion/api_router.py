# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


from http import HTTPStatus

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from vllm.entrypoints.openai.chat_completion.batch_serving import OpenAIServingChatBatch
from vllm.entrypoints.openai.chat_completion.protocol import (
    BatchChatCompletionRequest,
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.entrypoints.serve.utils.api_utils import (
    load_aware_call,
    validate_json_request,
    with_cancellation,
)
from vllm.entrypoints.serve.utils.orca_metrics import metrics_header
from vllm.entrypoints.serve.utils.sse_keep_alive import with_sse_keep_alive
from vllm.logger import init_logger

logger = init_logger(__name__)

router = APIRouter()
ENDPOINT_LOAD_METRICS_FORMAT_HEADER_LABEL = "endpoint-load-metrics-format"


def chat(request: Request) -> OpenAIServingChat | None:
    return request.app.state.openai_serving_chat


def batch_chat(request: Request) -> OpenAIServingChatBatch | None:
    return request.app.state.openai_serving_chat_batch


async def _cache_edit_response(handler, request, raw_request,
                                metrics_header_format):
    """Cache Edit 扩展字段分流（cache-edit-invasive）。

    带扩展字段的请求走 cache_edit 托管流程（渲染/打标/内联删除/手术
    回执），其余请求 100% 原生路径。返回值三态与 flow 契约对齐：
      dict → JSONResponse（含扩展 usage 字段，wire format 与插件版一致）
      StreamingResponse → 直通（SSE）
      _err dict → 4xx JSONResponse
    非托管请求返回 None（调用方走原生路径）。
    """
    from vllm.entrypoints.openai.cache_edit import flow as _cache_edit_flow

    if not _cache_edit_flow.is_cache_edit_request(request):
        return None
    result = await _cache_edit_flow.handle_chat(handler, request,
                                                raw_request)
    if isinstance(result, dict):
        if "status_code" in result:  # _err
            return JSONResponse(content=result["error"],
                                status_code=result["status_code"])
        return JSONResponse(
            content=result,
            headers=metrics_header(metrics_header_format))
    if isinstance(result, StreamingResponse):
        return result
    # ErrorResponse（引擎错误形态兜底）
    if hasattr(result, "model_dump"):
        return JSONResponse(content=result.model_dump(),
                            status_code=getattr(
                                getattr(result, "error", None),
                                "code", 500))
    return JSONResponse(content={"error": repr(result)}, status_code=500)


@router.post(
    "/v1/chat/completions",
    dependencies=[Depends(validate_json_request)],
    responses={
        HTTPStatus.OK.value: {"content": {"text/event-stream": {}}},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.NOT_FOUND.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
        HTTPStatus.NOT_IMPLEMENTED.value: {"model": ErrorResponse},
    },
)
@with_cancellation
@load_aware_call
async def create_chat_completion(request: ChatCompletionRequest, raw_request: Request):
    metrics_header_format = raw_request.headers.get(
        ENDPOINT_LOAD_METRICS_FORMAT_HEADER_LABEL, ""
    )
    handler = chat(raw_request)
    if handler is None:
        raise NotImplementedError("The model does not support Chat Completions API")

    # ---- Cache Edit 扩展字段分流（cache-edit-invasive）----
    # 带扩展字段（session_id / cache_control 标记）的请求走托管流程，
    # 其余请求 100% 原生路径（分流实现与三态返回值处理见
    # _cache_edit_response）。
    ce_response = await _cache_edit_response(
        handler, request, raw_request, metrics_header_format)
    if ce_response is not None:
        return ce_response

    generator = await handler.create_chat_completion(request, raw_request)

    if isinstance(generator, ErrorResponse):
        return JSONResponse(
            content=generator.model_dump(), status_code=generator.error.code
        )

    elif isinstance(generator, ChatCompletionResponse):
        return JSONResponse(
            content=generator.model_dump(),
            headers=metrics_header(metrics_header_format),
        )

    args = getattr(raw_request.app.state, "args", None)
    keep_alive_interval = getattr(args, "sse_keep_alive_interval", 0)
    return StreamingResponse(
        content=with_sse_keep_alive(generator, float(keep_alive_interval)),
        media_type="text/event-stream",
    )


@router.post(
    "/v1/chat/completions/batch",
    dependencies=[Depends(validate_json_request)],
    responses={
        HTTPStatus.OK.value: {},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.NOT_FOUND.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
        HTTPStatus.NOT_IMPLEMENTED.value: {"model": ErrorResponse},
    },
)
@with_cancellation
@load_aware_call
async def create_batch_chat_completion(
    request: BatchChatCompletionRequest, raw_request: Request
):
    handler = batch_chat(raw_request)
    if handler is None:
        raise NotImplementedError("The model does not support Chat Completions API")

    result = await handler.create_batch_chat_completion(request, raw_request)

    if isinstance(result, ErrorResponse):
        return JSONResponse(content=result.model_dump(), status_code=result.error.code)

    return JSONResponse(content=result.model_dump())


def attach_router(app: FastAPI):
    app.include_router(router)
