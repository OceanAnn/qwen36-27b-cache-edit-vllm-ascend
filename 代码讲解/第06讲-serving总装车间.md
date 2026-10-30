# 第 6 讲：serving.py —— 总装车间（API 集成 + 引擎命令通道）

> 对应文件：`cache_edit_plugin/serving.py`（1349 行，全插件最大）
> 前置知识：第 1-5 讲全部（本文件把所有零件串起来）
> 本讲地位：**双面文件**——上半部分在 API server 进程跑（HTTP 中间件/路由/请求流水线），下半部分在 EngineCore 子进程跑（ZMQ 命令通道/手术调度）。两个半区由一条 ZMQ 管道连接

---

## 6.0 全文地图（先建立目录感）

```
serving.py 1349 行
├─ 1-83     文档字符串（架构图）+ 配置环境变量 + 墓碑模板
├─ 85-149   API进程侧状态 + tokenizer + ZMQ 客户端 + 块大小探测
├─ 152-231  删除执行支撑：_record_subst / _tombstone_markers /
│           _marker_for_context / _fill_holes
├─ 234-430  ★_apply_edits：删除编排（defer/合并/逐段三条路径）
├─ 433-528  _flush_pending / _mini_prefill / _get_engine_client
├─ 531-555  _find_occurrence / _shift_span（与 session_state 同构的孪生）
├─ 558-734  ★_chat_with_cache_edit：chat 请求七步流水线
├─ 737-829  _stream_chat_response（SSE 流式）+ 辅助
├─ 843-994  路由：410桩 / reset / inspect / refs / verify / health
├─ 998-1106 ★patch_build_app：包装 build_app 挂中间件
├─ 1110-1138 patch_engine_core：钩 get_supported_tasks
├─ 1133-1338 ★_start_core_listener：EngineCore 侧 ZMQ ROUTER + 免空闲手术调度
└─ 1344-1349 register_serving：两半各自的入口
```

---

## 6.1 配置层（38-83 行）

```python
_ENABLED = os.environ.get("CACHE_EDIT_PLUGIN") == "1"      # 总开关（与 __init__ 同款）
_RPC_PORT = int(os.environ.get("CACHE_EDIT_RPC_PORT", "25890"))
_MERGE_SPANS = os.environ.get("CACHE_EDIT_MERGE_SPANS") == "1"   # 多段合并手术
_IDLE_WAIT = os.environ.get("CACHE_EDIT_IDLE_WAIT") == "1"       # 手术调度回退开关
_LAZY_THRESHOLD = int(os.environ.get("CACHE_EDIT_LAZY_DELETE", "0") or "0")  # 懒删除阈值
_TOMBSTONE_DEFAULT = os.environ.get("CACHE_EDIT_TOMBSTONE") == "1"
_TOMBSTONE_TEMPLATE = os.environ.get(
    "CACHE_EDIT_TOMBSTONE_TEMPLATE",
    "[tool_result {ref} 已删除，数据不可用]\n")
```

**墓碑模板的尾 `\n` 硬约束**（62-66 行注释，探针 P2 实测的血泪）：模板必须以 `\n` 结尾——无尾 `\n` 时标记的 `"]"` 会和后继内容首字符（如 `"["`）发生 **BPE 合并**（`"]["` 成单 token），与手术拼接的独立编码错位 → 替换链零命中。也不能加首 `\n`（会与前段尾 `\n` 合并成 `"\n\n"`）。

**摘要墓碑**（74-83 行）：edit 可带 `"summary"` 字段，有摘要的 ref 用三层模板包装——①摘要=合法出处 ②边界=其余明细不可用 ③出口=需要时重调用。应用层只传裸摘要，边界/出口文本由服务端模板控制（prompt 形状治理——防止应用层随手写的提示词污染上下文）。

## 6.2 ZMQ 客户端（112-144 行）

```python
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
            ...
        raise TimeoutError(...)
    finally:
        sock.close(0)

async def _rpc_async(cmd, timeout=180.0):
    return await asyncio.to_thread(_rpc, cmd, timeout)
```

- **每次调用独立 socket**：多个请求并发调用互不串扰（共享一个 socket 会收错对方的回复）
- `_rpc` 是同步阻塞的 → `_rpc_async` 用 `asyncio.to_thread` 丢进线程池——**不阻塞事件循环**（第 2 讲说的"claim 之后随便 await"就是指这些）
- `_get_bs`（139-144 行）：启动后第一次用时 `probe` 拿块大小（1536），全局缓存

## 6.3 墓碑生成的两道修正（169-216 行）

### _tombstone_markers：模板实例化

```python
def _tombstone_markers(refs, summaries=None):
    tok = _get_tokenizer()
    out = {}
    for r in refs:
        s = summ.get(r)
        if s:
            text = _TOMBSTONE_SUMMARY_TEMPLATE.replace("{ref}", ...).replace("{summary}", ...)
        else:
            text = _TOMBSTONE_TEMPLATE.replace("{ref}", str(r))
        if not text.endswith("\n"):
            text += "\n"                       # 尾\n硬约束兜底（自定义模板缺失时自动补）
        out[r] = (text, tok.encode(text, add_special_tokens=False))
    return out
```

产出 `{ref: (文本, token序列)}` **双形态**：文本走回执给客户端逐字替换（单一事实源契约），token 序列走 ZMQ 给 EngineCore 做替换手术。模板含 `{ref}` 保证多个墓碑标记互不相同。

### _marker_for_context：消息末段语境修正

```python
def _marker_for_context(mark_pair, chain_ids, end):
    """span 尾紧贴 <|im_end|> 时去尾 \\n。"""
    text, ids = mark_pair
    ...
    at_end = (end >= len(chain_ids) or chain_ids[end] == _IM_END_ID)
    if at_end and text != text.rstrip():
        text = text.rstrip()
        ids = _get_tokenizer().encode(text, add_special_tokens=False)
    return text, ids
```

**问题**：chat template 会 strip 消息 content 尾部空白。如果被删段是一条消息的**末段**，墓碑带尾 `\n` 的话：链上（手术注入）有这个 `\n`，客户端重发渲染出来没有 → **差 1 token 分叉**。**判定**：span 终点后面紧跟 `<|im_end|>`（或到链尾）= 末段语境 → 把墓碑的尾 `\n` 去掉。回执里给的是修正后的文本——客户端拿到的永远是"与链逐字对齐"的版本。

## 6.4 洞块补算与 mini-prefill（219-231、507-513 行）

```python
async def _mini_prefill(ids):
    from vllm import SamplingParams
    eng = _get_engine_client()
    async for _ in eng.generate({"prompt_token_ids": list(ids)},
                                SamplingParams(temperature=0, max_tokens=1),
                                f"ce-mini-{uuid.uuid4().hex[:8]}"):
        pass
```

**mini-prefill = 借道正常推理做精确计算**：把 token 流喂给引擎、只生成 1 个 token——代价几乎只有 prefill 本身，而引擎会**顺带把沿途所有块的 KV 算出并注册进前缀缓存**（含 mamba 状态在请求结束时落快照）。

```python
async def _fill_holes(compact, hole_blocks):
    """墓碑洞块精确重算：升序逐块，mini-prefill 终点 = 洞块边界。"""
    bs = await _get_bs()
    for j in sorted(hole_blocks):
        end = min((j + 1) * bs, len(compact))
        if end > 0:
            await _mini_prefill(compact[:end])
```

洞块（第 4 讲：含 marker 无法行级注入）在这里补算。**为什么逐块、升序、终点=洞块边界**：每次 mini-prefill 的终点就是"mamba 快照落地的位置"（引擎自带机制）——前一个洞块算完、快照注册好，后一个洞块的 prefill 就能命中它之前的所有内容，只算增量。这是"W 窗口补算"的同构复用（design D3）。

## 6.5 _apply_edits —— 删除编排，三条路径（234-430 行）

这是 API 侧最复杂的函数。骨架：

```
校验 edits → claim_refs（原子占用）→ 分流：
  ├─ defer 路径：入 pending 队列（不手术）
  ├─ 合并路径（_MERGE_SPANS=1 且多段）：一次 delete_spans
  └─ 默认路径：逐段右到左 delete_span
每条路径都要：手术 → 更新链 ids → 平移幸存标签 → 平移 pending → 补洞 → 回执
```

### 校验（250-279 行）

```python
    for e in edits:
        if e.get("type") != "delete":
            raise ValueError(f"unsupported edit type {e.get('type')!r}")   # → 400
        if not e.get("cache_reference"):
            raise ValueError("edit needs cache_reference")
    refs = [e["cache_reference"] for e in edits]
    if len(set(refs)) != len(refs):
        raise ValueError("duplicate cache_reference in edits")             # 批内重复拒绝
    # summary 校验：非空 str、≤500 字符（防滥用 → 400）
    ...
    try:
        resolved = _REGISTRY.claim_refs(sid, refs)     # ★第 2 讲的原子占用
    except KeyError as e:
        raise LookupError(... "already deleted?" ...)   # → 404 / 409
    except ValueError as e:
        raise ValueError(str(e))                        # 跨链 → 400
```

错误码语义（`_chat_with_cache_edit` 里翻译）：**404** not tracked（没这个标签）/ **409** already deleted 或手术目标不在缓存 / **400** 请求格式问题。

```python
    if tombstone and window_blocks != 0:
        tombstone = False    # W 窗口优先，墓碑降级为纯删除（组合留作后续 knob）
```

### 路径 A：defer 懒删除（289-321 行）

```python
    if defer and window_blocks == 0:
        ch = chains[ci]
        _REGISTRY.enqueue_pending(sid, [
            {"ref": r, "chain_ts": ch["ts"],
             "A": resolved[r][1], "B": resolved[r][2],
             **({"marker": markers[r][0], "marker_tokens": len(markers[r][1])}
                if tombstone else {})}
            for r in refs])
        _record_subst(sid, refs, tombstone, ...)      # 替换记录立即生效
        if _LAZY_THRESHOLD > 0 \
                and _REGISTRY.pending_tokens(sid) >= _LAZY_THRESHOLD:
            deleted, errors = await _flush_pending(sid)   # 达阈值自动结算
            return {...}
        return {"deleted": [], "deferred": [...], "errors": []}
```

三个语义要点：

1. **指令即删除**：defer 入队时标签已被 claim（占用）、subst 已记录——托管路径的替换**立即生效**。该轮请求从第一个删除点起与未压缩链分叉重算，与旧契约"客户端立即修剪"的代价曲线一致
2. **墓碑 pending 项携带 marker 文本与 token 数**：flush 时重建 token 序列（此时重算 `_marker_for_context` 语境修正）；`shift_pending` 平移按净平移 B−A−L
3. **阈值自动结算的坑**（311-313 行注释）：只在**进程级配置了阈值**（>0）时才自动结算——显式 `defer=true` 在默认配置（阈值 0）下必须纯入队（否则 `1600>=0` 恒真，defer 退化为立即结算，违背语义）。这是 git 历史上修过的 bug

### 路径 B：合并手术（325-379 行）

```python
    if _MERGE_SPANS and window_blocks == 0 and len(refs) > 1:
        pairs = sorted((resolved[r][1], resolved[r][2], r) for r in refs)
        spans = [(a, b) for a, b, _ in pairs]
        marks = [...]   # 逐段 _marker_for_context 语境修正
        rec = await _rpc_async({"op": "delete_spans", "ids": chain_ids,
                                "spans": spans, "skip_blocks": 0, ...})
        ...
        shift_edits = [(a, b, len(m) if m else 0) for (a, b), m in zip(spans, marks)]
        ch["ids"] = list(compact)
        for ref2, (a2, b2) in list(ch["labels"].items()):
            s = _shift_span(a2, b2, shift_edits)      # 幸存标签平移
            ...
        _REGISTRY.shift_pending(sid, ch["ts"], shift_edits)
        await _fill_holes(compact, rec.get("hole_blocks"))
        ...
        marks_len = {r2: len(mk) if mk else 0
                     for (_, _, r2), mk in zip(pairs, marks)}    # ← 见下
```

**一次 RPC 删全部段**（接缝注入收窄为 1），回执按段拆分。`marks_len` 那行的注释记录了一个真实 bug：此前回执里误引用未定义的 `m`——合并+墓碑+多段组合**首次**被内联路径触发时直接 500。教训：组合爆炸下，没被测试覆盖的组合路径就是雷。

### 路径 C：逐段右到左（381-430 行，默认路径）

```python
    deleted = []
    for r in sorted(refs, key=lambda x: -resolved[x][1]):   # 右到左！
        _, A, B = resolved[r]
        mt, mk = (_marker_for_context(markers[r], chain_ids, B)
                  if tombstone else (None, None))
        rec = await _rpc_async({"op": "delete_span", "ids": chain_ids,
                                "A": A, "B": B, "skip_blocks": window_blocks, ...})
        ...
        if compact:
            ch["ids"] = list(compact)
            for ref2, (a2, b2) in list(ch["labels"].items()):
                if a2 >= B:
                    ch["labels"][ref2] = (a2 - (B - A - L), b2 - (B - A - L))  # 净平移
                elif b2 > A:
                    ch["labels"][ref2].pop(...)   # 实际是 pop 掉作废标签
            chain_ids = ch["ids"]
            _REGISTRY.shift_pending(sid, ch["ts"], [(A, B, L)])
        await _fill_holes(compact, rec.get("hole_blocks"))
        if window_blocks > 0 and skipped > 0 and compact:
            bs = await _get_bs()
            end = min((A // bs + window_blocks) * bs, len(compact))
            await _mini_prefill(compact[:end])    # W 窗口内立即补算
        elif (repair_tail and ... and cached_full_blocks < compact_full_blocks):
            await _mini_prefill(chain_ids)        # 尾块补算恢复注入深度
        deleted.append({...回执...})
        _record_subst(sid, [r], tombstone and bool(mt), {r: mt} if mt else None)
```

- **右到左**（按 A 降序）：先删右边的段，左边的段坐标不受影响——反之每删一段前面的坐标全要平移
- **净平移手写版** `a2 - (B-A-L)`：墓碑插入抵消部分删除量（与 `_shift_span` 同公式，单段场景的展开）
- **W 窗口补算**：窗口内跳过的块**立即** mini-prefill 补上（不等下一请求），窗口语义 = "接缝处宁可现在重算也要精确"
- **repair_tail**：注入深度不足（压缩链尾块需源链部分块区域）时补算整条压缩链，防止连续删除 avail 级联缩水。**内联路径不补**（客户端重发即等效补算），独立端点时代才用——现在主要是历史路径

## 6.6 _flush_pending —— 懒删除结算（433-504 行）

```python
    pend = _REGISTRY.pop_pending(sid)          # 取出清空
    groups = {}
    for p in pend:
        groups.setdefault(p["chain_ts"], []).append(p)   # 按链分组
    for cts, items in groups.items():
        ch = _REGISTRY.chain_by_ts(sid, cts)
        if ch is None:
            errors.append(... "chain evicted from registry")   # 链淘汰 → 安全跳过
            continue
        # 重建墓碑 token（含语境修正）→ 一次 delete_spans 合并手术
        # → 链更新 + 标签平移 + 洞块补算 + 尾块补算 → 回执逐项
        try:
            ...
        except Exception as e:
            for p in items:
                errors.append({...})           # 失败组计入 errors 丢弃
```

设计语义：**flush 尽力而为**——失败组（链被逐出/淘汰）计入 `edit_errors`，HTTP 仍是 200（与"删除失败安全降级 409"同族：错误对调用方透明，客户端看 edit_errors 数组即可）。

## 6.7 _chat_with_cache_edit —— chat 请求七步流水线（558-734 行）

这是**每个带扩展字段的 chat 请求**的完整处理路径。骨架：

```
0. 解析 body 扩展字段（labels/edits/window/sid/tombstone/defer/max_tokens）
1.  内联删除（cache_edits 的 delete 指令 → _apply_edits）
1b. flush 指令（在全部 delete 之后执行，幂等）
1c. 托管物化（is_managed → materialize → merge_labels）
2.  渲染 chat template → encode → token ids
3.  标签 span 定位（字符位置 → token 偏移）
4.  生成（流式/非流式）
5.  注册新链 + 组装响应（usage 扩展回执）
```

### 第 0 步的细节（565-584 行）

```python
    del_edits = [e for e in edits if e.get("type") != "flush"]   # 指令分流
    flush_req = any(e.get("type") == "flush" for e in edits)
    d_flag = body.get("defer")
    if d_flag is None:
        defer = _LAZY_THRESHOLD > 0 and window == 0     # 缺省跟随进程配置
    else:
        defer = bool(d_flag) and window == 0            # 请求级覆盖；W 窗口恒立即
```

flush 从 delete 列表里拆出来单独处理（**在全部 delete 之后**执行，覆盖"删这批并立刻结算"的意图；幂等——队列已空自然空转）。

### 第 3 步：span 定位与 TTFT 优化（645-688 行）

```python
    pos = _find_occurrence(text, content, occurrence)     # 第 n 次出现（含重叠）
    if pos < 0:
        stripped = content.rstrip()                       # 模板 strip 兜底：末段降级再找
        ...
    spans[ref] = (_tok_idx(pos), _tok_idx(pos + len(content)))
```

`_tok_idx`（652-667 行）是**性能关键**：字符位置 → token 偏移。

```python
    def _tok_idx(char_pos):
        nonlocal _tok_starts
        if _tok_starts is None:
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            _tok_starts = [o[0] for o in enc["offset_mapping"]]
        ...
        import bisect
        return bisect.bisect_left(_tok_starts, char_pos)
```

- 旧法：每个 label 做两次前缀编码 `len(tok.encode(text[:p]))`——O(N×labels)。**23K token × 5 label 曾耗 ~300ms，是插件路径 TTFT 的主要中间件开销**
- 新法：全文**一次**编码拿 offset_mapping，之后每个查询二分——O(N + labels·logN)。slow tokenizer 不支持 offsets 时自动降级旧法
- 前提："label 边界在 token 边界"（消息由模板特殊 token 分隔）——bisect 才精确

## 6.8 _stream_chat_response —— SSE 流式（737-819 行）

```python
    async def gen():
        yield sse({**base, "choices": [{"delta": {"role": "assistant", "content": ""}, ...}]})  # 首帧
        async for out in eng.generate(...):
            cached = max(cached, _read_cached(out))
            if o.text.startswith(out_text):        # o.text 是累积文本
                delta = o.text[len(out_text):]     # 增量 = 尾部差分
            else:
                delta = o.text                     # 异常收缩则全量重发
            ...
            if o.finish_reason:
                break
        yield sse({... "finish_reason": finish})   # 终帧
        yield sse({**base, "choices": [], "usage": {...cached_tokens, deleted, deferred, ...}})
        yield "data: [DONE]\n\n"
    ...
    finally:
        _register_chain(sid, ids, spans)           # ★链注册放 finally
```

四个设计点：

1. **所有校验在流开始前完成**（进入本函数时 4xx 时机已过）——流中途异常：日志 + **不发 [DONE] 直接断流**，客户端以流异常终止感知错误
2. **usage 尾帧始终下发**（choices=[] + 全部扩展字段）——比 OpenAI 的 `include_usage` 约定更宽松，因为 cache-edit 客户端依赖命中数做调度
3. **增量 = 累积文本尾部差分**（vLLM 输出是累积的，不是增量）
4. **链注册放 `finally`**：客户端提前断开也保留账本（后续删除按"链块缺失"安全降级 409）——账本的健壮性优先于请求的完整性

## 6.9 路由表（843-994 行）

| 端点 | 方法 | 作用 |
|---|---|---|
| `/v1/cache_edits`、`/v1/cache_edits/flush` | POST | **410 Gone 过渡桩**：独立编辑端点已移除（编辑唯一入口=chat body 的 cache_edits），桩保留一个版本给迁移期自诊断 |
| `/v1/cache/reset` | POST | 清空引擎 prefix cache（基准测试臂间隔离用；**不影响账本/WAL**） |
| `/v1/cache/inspect` | GET | 引擎状态 + 全部会话（链/标签/已删/pending + 最新链的 engine_cached_blocks 对账） |
| `/v1/cache/refs?session_id=` | GET | 某会话 registered/deleted 全集 + subst 的 mode/tombstone_text |
| `/v1/cache/verify` | POST | **自包含 A/B 双算**：种前缀入缓存→A 命中续算→uncache→B 从零重算→char_match。验证命中路径与重算路径的一致性 |
| `/v1/cache/edit/health` | GET | ok/引擎/块大小/worker 布局探针/生效配置发布/compat 报告 |

health 端点的**配置发布**（984-988 行）：把环境变量覆盖后的实际墓碑模板透出——**客户端预计算墓碑 marker 用**（bench 的 BS 臂在删除前先读 health 拿模板，本地预计算标记文本，与回执口径一致，design D4 单一事实源）。

## 6.10 patch_build_app —— 中间件注入（998-1106 行）

### 覆盖三条构建路径（1007-1023 行）

```python
    for mod_path in ("vllm.entrypoints.api_server",
                     "vllm.entrypoints.openai.api_server"):
        ...targets[mod_path] = m
    main_mod = sys.modules.get("__main__")
    if ... "api_server" in main_file:
        targets["__main__"] = main_mod    # python -m 直跑
```

为什么三条：`vllm serve` CLI、规范导入路径、以及 `python -m vllm.entrypoints.openai.api_server` 直跑——**`__main__` 身份执行的模块和规范名导入的副本是两个不同对象**，补丁必须落在 `__main__` 的命名空间上才生效。

### 包装 build_app + 中间件（1025-1085 行）

```python
        def build_app_with_cache_edit(*a, _orig=orig_build, **kw):
            app = _orig(*a, **kw)
            app.include_router(_build_router())
            async def cache_edit_chat_mw(request, call_next):
                global _APP_STATE
                _APP_STATE = request.app.state
                if request.url.path != "/v1/chat/completions":
                    return await call_next(request)
                raw = await request.body()
                body = json.loads(raw) ...
                if not isinstance(body, dict) or not (
                        "cache_labels" in body or "cache_edits" in body
                        or "session_id" in body):
                    return await call_next(request)     # 原生请求透传
                result = await _chat_with_cache_edit(request, body)
                ...
            app.middleware("http")(cache_edit_chat_mw)
```

三个坑与解法：

1. **透传条件含 `session_id`**：托管客户端每个请求都带 session_id（为了获得替换/物化服务），所以它是扩展字段；**完全无扩展字段仍 100% 原生**
2. **body 回放坑**（1052-1059 行注释）：中间件读了 `request.body()`，Starlette 的 `_CachedRequest` 会缓存 body 并在下游自动回放一次——**切勿自行覆盖 `request._receive`**：那条路径不经过缓存，会把 body 泄给 `listen_for_disconnect`（下游收到半截/错误数据）
3. **装饰器失败回退**（1076-1084 行）：`vllm serve` CLI 先启动 app 再补路由，此时装饰器路径被 Starlette 拒绝（"after an application has started"）→ 手动 `user_middleware.insert(0, ...)` + `build_middleware_stack()` 重建中间件栈

## 6.11 EngineCore 侧：patch_engine_core + _start_core_listener（1110-1338 行）

### 为什么钩 get_supported_tasks（1113-1115 行注释）

> 插件在 EngineCore.__init__ 内部才加载，直接补丁 __init__ 对当次构造无效——必须钩 post-init 方法。

`get_supported_tasks` 是启动握手必经、且在构造完成后调用——完美的抓实例时机。钩住它，第一次被调用时 `_start_core_listener(self)` 拿到 EngineCore 实例并起监听。

### 免空闲手术（D1）：闭包投递到主循环线程（1140-1203 行）

**问题**：手术要动块池和哈希表，而引擎主循环（调度器）随时在动它们——并发访问会竞态。笨办法是"等引擎完全空闲再手术"（旧版 `_IDLE_WAIT` 路径：轮询 `has_requests()` + sleep）。

**聪明办法**：

```python
    _surgeries = []                 # [(fn, result_slot)]
    def _drain_surgeries():
        """主循环线程：执行排队手术并回填结果。"""
        with _surgery_lock:
            jobs = list(_surgeries); _surgeries.clear()
        for fn, slot in jobs:
            try:
                slot["result"] = fn()
            except Exception as e:
                slot["result"] = {"status": "error", "error": repr(e)}
            slot["event"].set()

    def _patch_post_step():
        orig_pp = core.post_step
        def pp_with_drain(model_executed):
            r = orig_pp(model_executed)
            _drain_surgeries()      # 每个调度步后排水
            return r
        core.post_step = pp_with_drain
```

主循环单线程（step_fn + post_step）→ **在 post_step 里 drain 手术队列 = 与调度器天然互斥**（同一线程顺序执行）。引擎忙时每步间隙执行，引擎闲时经 `_idle_state_callbacks` + WAKEUP 消息唤醒再 drain：

```python
    def _run_in_engine(fn, timeout=180.0):
        slot = {"event": threading.Event(), "result": None}
        with _surgery_lock:
            _surgeries.append((fn, slot))
        core._idle_state_callbacks.append(lambda c: _drain_surgeries())
        _wake_engine()                       # WAKEUP 消息戳醒主循环
        if not slot["event"].wait(timeout):
            raise RuntimeError("surgery dispatch timed out")
        return slot["result"]
```

ZMQ 监听线程收到手术命令 → 包装成闭包投递 → 等待 Event → 回复。**手术永远在主循环线程执行，ZMQ 线程只做转发**。

### ZMQ ROUTER 线程模型（1291-1338 行）

```python
    def worker():
        sock = ctx.socket(zmq.ROUTER)
        sock.bind(_RPC_ADDR)                 # EngineCore 是服务端
        while True:
            identity, frame = ...
            if cmd.get("op") in ("delete_span", "delete_spans", "uncache"):
                threading.Thread(target=_surgery_worker, ...).start()   # 慢op→子线程
            else:
                _reply(identity, handle(cmd))                            # 快op→内联回复
```

- **慢操作（手术）每命令一个线程**：读下一个命令不被正在进行的手术阻塞（D3 并发化）——多个删除请求可以并行排队到主循环
- 快操作（probe/inspect/reset）直接算直接回

### op 分发表（1240-1289 行）

| op | 处理 | 备注 |
|---|---|---|
| `probe` | block_size / free_blocks / hash_map_size + **worker 布局探针** | worker 探针也要经 `_run_in_engine`（timeout=8）：`collective_rpc` 与手术共用响应队列，**并发会交叉读响应**（手术误收 probe 输出 → 假 409）——所以必须串行。超时降级为 `workers:{error}`，health 本身保持 ok |
| `delete_span` / `delete_spans` | `_run_in_engine` 包裹 planner 调用 | 回执加 `surgery_ms`，`verify` 字段弹出（serving 不需要） |
| `inspect` | 链块对账 | 只读，直接执行 |
| `uncache` | planner.uncache | verify 端点用 |
| `reset_cache` | `bp.reset_prefix_cache()` | 基准臂间隔离 |

`planner()`（1207-1214 行）：SurgeryPlanner 的懒单例（双重检查锁）——第一次手术命令时才构造。

## 6.12 register_serving（1344-1349 行）

```python
def register_serving():
    if not _ENABLED:
        return
    patch_engine_core()   # 仅在 EngineCore 子进程生效（其他进程 import 失败即跳过）
    patch_build_app()     # 仅在 API server 进程生效
```

两个 patch 在每个进程都会尝试，但各自的目标模块只存在于对应进程里——**自然的角色分派**，不需要显式判断"我是谁"。

## 6.13 本讲心智模型

> `serving.py` = **总装车间 + 调度塔台**。API 侧：中间件是门卫（认扩展字段的放进来，其他原样放行），`_chat_with_cache_edit` 是流水线（删→物化→渲染→定位→生成→记账），墓碑/懒删/合并/W 窗口是流水线上的可组合工位。EngineCore 侧：ZMQ ROUTER 是收发室，`_run_in_engine` 是"手术必须在主循环线程做"的传送带——免空闲、互斥、可并发排队。
>
> **贯穿的设计纪律**：错误显式化（4xx 语义分明）、账本健壮性优先（finally 注册）、失败降级不炸服（409/编辑errors）、单事实源（模板发布/回执文本）。

## 最终讲预告

第 7 讲：外围体系——`bench_lazy_delete.py`（客户端参照实现 build_msgs 与四臂基准）、测试矩阵（冒烟/边界/并发/agent流/引擎级e2e）、openspec 规范目录、运行脚本与文档地图。
