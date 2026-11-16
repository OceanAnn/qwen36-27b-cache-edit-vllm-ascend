#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""构建 overlay-030：vllm 0.30.0 / vllm-ascend 0.30.0 基线的 cache-edit rebase。

策略（对照 overlay-026 先例）：
  - async_llm.py / worker.py：git apply 单文件 patch（0.30 上上下文匹配已实证）
  - core.py / core_client.py / api_router.py / launchers routers.py：
    0.30 原版 + 锚点插入（插入块内容逐字取自 0.25 patch 的 + 行）
  - protocol.py：上游 0.30 已原生提供 session_id 字段（语义与契约 v2 一致），
    消息级 cache_control 走 extra=allow（实测通过）——不进 overlay-030
  - 新文件 9 个：与 0.25 overlay 完全共用（引擎/worker API 符号级探测全过）

产物：/vllm-workspace 两棵树应用完成（可直接起服务）+
      /workspace/invasive-cache-edit/overlay-030/ 固化文件集。
"""
import ast
import shutil
import subprocess
from pathlib import Path

WS_V = Path("/vllm-workspace/vllm")
WS_A = Path("/vllm-workspace/vllm-ascend")
OV = Path("/workspace/invasive-cache-edit/overlay-030")
SRC = Path("/workspace/invasive-cache-edit/overlay")
PATCH_V = "/workspace/invasive-cache-edit/diffs/vllm-cache-edit.patch"
PATCH_A = "/workspace/invasive-cache-edit/diffs/vllm-ascend-cache-edit.patch"


def run(cmd, cwd):
    print("$", cmd)
    subprocess.run(cmd, cwd=str(cwd), check=True, shell=True)


def insert(text, anchor, block, where, expect=1):
    """在 anchor（必须唯一）前/后插入 block。返回新文本。"""
    n = text.count(anchor)
    if n != expect:
        raise SystemExit(f"anchor count={n} (expect {expect}): {anchor[:70]!r}")
    if where == "after":
        return text.replace(anchor, anchor + block, 1)
    return text.replace(anchor, block + anchor, 1)


def edit_file(path, edits):
    text = Path(path).read_text(encoding="utf-8")
    for anchor, block, where in edits:
        text = insert(text, anchor, block, where)
    Path(path).write_text(text, encoding="utf-8", newline="")
    ast.parse(text)  # 语法即检
    print(f"  edited+parsed OK: {path}")


# ---------------- 0) 幂等：重置两棵树 ----------------
run("git checkout -- . && git clean -fdq", WS_V)
run("git checkout -- . && git clean -fdq", WS_A)

# ---------------- 1) 自动 patch：async_llm / worker ----------------
run(f"git apply --include=vllm/v1/engine/async_llm.py {PATCH_V}", WS_V)
run(f"git apply --include=vllm_ascend/worker/worker.py {PATCH_A}", WS_A)
print("git apply: async_llm.py + worker.py OK")

# ---------------- 2) core.py：hunk1 + hunk2 ----------------
CORE = WS_V / "vllm/v1/engine/core.py"
edit_file(CORE, [
    (
        "        self.async_scheduling = vllm_config.scheduler_config.async_scheduling",
        "\n\n        # Cache edit surgery（cache-edit-invasive）：惰性构造，见\n"
        "        # _get_cache_editor / cache_edit（UTILITY 通道目标方法）。\n"
        "        self._cache_editor = None",
        "after",
    ),
    (
        "        return self.model_executor.collective_rpc(method, timeout, args, kwargs)",
        "\n\n    # ------------------------------------------------------------------\n"
        "    # Cache edit surgery（cache-edit-invasive）。\n"
        "    # 调用通道：EngineCoreRequestType.UTILITY → getattr(self, \"cache_edit\")\n"
        "    # ——UTILITY 在引擎主循环线程同步执行（_invoke_utility_method），\n"
        "    # 手术与调度器天然互斥、天然免空闲。协议/语义见\n"
        "    # vllm/v1/core/kv_cache_editor.py（api-optimize 插件移植）。\n"
        "    # ------------------------------------------------------------------\n"
        "    def cache_edit(self, payload: dict) -> dict:\n"
        "        \"\"\"Cache-edit op dispatch（probe/delete_spans/inspect/uncache/\n"
        "        reset_cache）。payload 为纯 dict（msgspec 直传）。\"\"\"\n"
        "        editor = self._get_cache_editor()\n"
        "        return editor.handle(payload)\n"
        "\n"
        "    def _get_cache_editor(self):\n"
        "        # 惰性构造：未启用 cache-edit 的部署零开销（方法从不被调用）。\n"
        "        # request_block_hasher 仅在 prefix caching/connector 开启时存在，\n"
        "        # 构造时缺失即为配置错误，明确报错。\n"
        "        if getattr(self, \"_cache_editor\", None) is None:\n"
        "            from vllm.v1.core.kv_cache_editor import KVCacheEditor\n"
        "            if self.request_block_hasher is None:\n"
        "                raise RuntimeError(\n"
        "                    \"cache_edit requires prefix caching to be enabled \"\n"
        "                    \"(request_block_hasher unavailable)\")\n"
        "            self._cache_editor = KVCacheEditor(self)\n"
        "        return self._cache_editor",
        "after",
    ),
])

# ---------------- 3) core_client.py：hunk1-4 ----------------
CC = WS_V / "vllm/v1/engine/core_client.py"
ABC_ANCHOR = (
    "    def collective_rpc(\n"
    "        self,\n"
    "        method: str | Callable[..., _R],\n"
    "        timeout: float | None = None,\n"
    "        args: tuple = (),\n"
    "        kwargs: dict[str, Any] | None = None,\n"
    "    ) -> list[_R]:\n"
    "        raise NotImplementedError"
)
ABC_BLOCK = (
    "\n\n    def cache_edit(self, payload: dict) -> dict:\n"
    "        \"\"\"Cache-edit surgery op（UTILITY 通道；见 EngineCore.cache_edit）。\n"
    "\n"
    "        payload: {\"op\": \"probe\"|\"delete_spans\"|\"inspect\"|\n"
    "                       \"uncache\"|\"reset_cache\", ...}——协议见\n"
    "        vllm/v1/core/kv_cache_editor.py。\n"
    "        \"\"\"\n"
    "        raise NotImplementedError\n"
    "\n"
    "    async def cache_edit_async(self, payload: dict) -> dict:\n"
    "        \"\"\"Async 版 cache_edit。\"\"\"\n"
    "        raise NotImplementedError"
)
edit_file(CC, [
    # hunk1: ABC（collective_rpc 的 NotImplementedError 之后）
    (
        ABC_ANCHOR,
        ABC_BLOCK,
        "after",
    ),
    # hunk2: InprocClient
    (
        "        return self.engine_core.collective_rpc(method, timeout, args, kwargs)",
        "\n\n    def cache_edit(self, payload: dict) -> dict:\n"
        "        return self.engine_core.cache_edit(payload)",
        "after",
    ),
    # hunk3: SyncMPClient
    (
        "        return self.call_utility(\"collective_rpc\", method, timeout, args, kwargs)",
        "\n\n    def cache_edit(self, payload: dict) -> dict:\n"
        "        return self.call_utility(\"cache_edit\", payload)",
        "after",
    ),
    # hunk4: AsyncMPClient（get_status 之后、DPAsyncMPClient 之前）
    (
        "    async def get_status(self):\n"
        "        return {\n"
        "            \"schema_version\": 1,\n"
        "            \"total_engines\": len(self.engine_ranks_managed),\n"
        "            \"engines\": list(self._engine_status.values()),\n"
        "        }",
        "\n\n    async def cache_edit_async(self, payload: dict) -> dict:\n"
        "        # DP（多引擎）下按 session 路由到持有该会话链的引擎是后续工作\n"
        "        # （单引擎部署已可用）；当前走默认引擎。\n"
        "        return await self.call_utility_async(\"cache_edit\", payload)",
        "after",
    ),
])

# ---------------- 4) api_router.py：helper + 分流 ----------------
AR = WS_V / "vllm/entrypoints/openai/chat_completion/api_router.py"
HELPER = (
    "\n\n\nasync def _cache_edit_response(handler, request, raw_request,\n"
    "                                metrics_header_format):\n"
    "    \"\"\"Cache Edit 扩展字段分流（cache-edit-invasive）。\n"
    "\n"
    "    带扩展字段的请求走 cache_edit 托管流程（渲染/打标/内联删除/手术\n"
    "    回执），其余请求 100% 原生路径。返回值三态与 flow 契约对齐：\n"
    "      dict → JSONResponse（含扩展 usage 字段，wire format 与插件版一致）\n"
    "      StreamingResponse → 直通（SSE）\n"
    "      _err dict → 4xx JSONResponse\n"
    "    非托管请求返回 None（调用方走原生路径）。\n"
    "    \"\"\"\n"
    "    from vllm.entrypoints.openai.cache_edit import flow as _cache_edit_flow\n"
    "\n"
    "    if not _cache_edit_flow.is_cache_edit_request(request):\n"
    "        return None\n"
    "    result = await _cache_edit_flow.handle_chat(handler, request,\n"
    "                                                raw_request)\n"
    "    if isinstance(result, dict):\n"
    "        if \"status_code\" in result:  # _err\n"
    "            return JSONResponse(content=result[\"error\"],\n"
    "                                status_code=result[\"status_code\"])\n"
    "        return JSONResponse(\n"
    "            content=result,\n"
    "            headers=metrics_header(metrics_header_format))\n"
    "    if isinstance(result, StreamingResponse):\n"
    "        return result\n"
    "    # ErrorResponse（引擎错误形态兜底）\n"
    "    if hasattr(result, \"model_dump\"):\n"
    "        return JSONResponse(content=result.model_dump(),\n"
    "                            status_code=getattr(\n"
    "                                getattr(result, \"error\", None),\n"
    "                                \"code\", 500))\n"
    "    return JSONResponse(content={\"error\": repr(result)}, status_code=500)"
)
ROUTING = (
    "    # ---- Cache Edit 扩展字段分流（cache-edit-invasive）----\n"
    "    # 带扩展字段（session_id / cache_control 标记）的请求走托管流程，\n"
    "    # 其余请求 100% 原生路径（分流实现与三态返回值处理见\n"
    "    # _cache_edit_response）。\n"
    "    ce_response = await _cache_edit_response(\n"
    "        handler, request, raw_request, metrics_header_format)\n"
    "    if ce_response is not None:\n"
    "        return ce_response\n"
    "\n"
)
edit_file(AR, [
    (
        "def batch_chat(request: Request) -> OpenAIServingChatBatch | None:\n"
        "    return request.app.state.openai_serving_chat_batch",
        HELPER,
        "after",
    ),
    (
        "    generator = await handler.create_chat_completion(request, raw_request)",
        ROUTING,
        "before",
    ),
])

# ---------------- 5) launchers/api_server/routers.py：挂载块 ----------------
# 0.25 的 api_server.py 挂载点在 0.30 迁移到 launchers/api_server/routers.py
RT = WS_V / "vllm/entrypoints/launchers/api_server/routers.py"
MOUNT = (
    "\n\n    # Cache Edit 运维/调试端点（cache-edit-invasive）：inspect/verify/\n"
    "    # health/reset/refs + 410 桩。internal-only——仅 CACHE_EDIT_API=1 时\n"
    "    # 挂载（默认不挂载，外部部署 404，见 cache_edit/__init__.py 开放范围）。\n"
    "    # 命令走 app.state.engine_client 的 UTILITY 通道——engine_client 未\n"
    "    # 就绪前挂载不影响（惰性使用）。\n"
    "    from vllm.entrypoints.openai.cache_edit import API_ENABLED as _cache_edit_on\n"
    "\n"
    "    if _cache_edit_on:\n"
    "        from vllm.entrypoints.openai.cache_edit.api import (\n"
    "            attach_router as register_cache_edit_api_router,\n"
    "        )\n"
    "\n"
    "        register_cache_edit_api_router(app)"
)
edit_file(RT, [
    ("    register_vllm_serve_api_routers(app)", MOUNT, "after"),
])

# ---------------- 6) 新文件 9 个：共用 ----------------
new_files = [
    # vllm 树
    ("vllm/v1/core/kv_cache_editor.py", WS_V / "vllm/v1/core/kv_cache_editor.py"),
    ("vllm/entrypoints/openai/cache_edit/__init__.py",
     WS_V / "vllm/entrypoints/openai/cache_edit/__init__.py"),
    ("vllm/entrypoints/openai/cache_edit/api.py",
     WS_V / "vllm/entrypoints/openai/cache_edit/api.py"),
    ("vllm/entrypoints/openai/cache_edit/flow.py",
     WS_V / "vllm/entrypoints/openai/cache_edit/flow.py"),
    ("vllm/entrypoints/openai/cache_edit/ledger.py",
     WS_V / "vllm/entrypoints/openai/cache_edit/ledger.py"),
    ("vllm/entrypoints/openai/cache_edit/materialize.py",
     WS_V / "vllm/entrypoints/openai/cache_edit/materialize.py"),
    ("vllm/entrypoints/openai/cache_edit/state.py",
     WS_V / "vllm/entrypoints/openai/cache_edit/state.py"),
    # vllm-ascend 树
    ("vllm_ascend/worker/cache_edit_ops.py",
     WS_A / "vllm_ascend/worker/cache_edit_ops.py"),
]
for rel, dst in new_files:
    srcp = SRC / "vllm" / rel if "cache_edit_ops" not in rel else SRC / "vllm-ascend" / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(srcp, dst)
    ast.parse(dst.read_text(encoding="utf-8"))
    print(f"  copied+parsed OK: {dst}")

# ---------------- 7) 固化 overlay-030 ----------------
overlay_files = [
    # 改文件（0.30 基线重打）
    ("vllm/v1/engine/core.py", WS_V),
    ("vllm/v1/engine/core_client.py", WS_V),
    ("vllm/v1/engine/async_llm.py", WS_V),
    ("vllm/entrypoints/openai/chat_completion/api_router.py", WS_V),
    ("vllm/entrypoints/launchers/api_server/routers.py", WS_V),
    # 新文件
    ("vllm/v1/core/kv_cache_editor.py", WS_V),
    ("vllm/entrypoints/openai/cache_edit/__init__.py", WS_V),
    ("vllm/entrypoints/openai/cache_edit/api.py", WS_V),
    ("vllm/entrypoints/openai/cache_edit/flow.py", WS_V),
    ("vllm/entrypoints/openai/cache_edit/ledger.py", WS_V),
    ("vllm/entrypoints/openai/cache_edit/materialize.py", WS_V),
    ("vllm/entrypoints/openai/cache_edit/state.py", WS_V),
    # ascend
    ("vllm_ascend/worker/worker.py", WS_A),
    ("vllm_ascend/worker/cache_edit_ops.py", WS_A),
]
for rel, wsroot in overlay_files:
    dst = OV / ("vllm" if "vllm_ascend" not in rel else "vllm-ascend") / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(wsroot / rel, dst)

print("\n=== overlay-030 built ===")
for p in sorted(OV.rglob("*.py")):
    print("  ", p.relative_to(OV))

# ---------------- 8) 树内 git 状态汇总 ----------------
run("git status --short", WS_V)
run("git status --short", WS_A)
print("\nBUILD-030 DONE")
