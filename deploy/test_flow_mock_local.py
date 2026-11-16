# -*- coding: utf-8 -*-
"""flow.py 重构（商用规范 R1/R2）本地等价性回归——mock 引擎全链路。

无需 vllm/远端：stub vllm.SamplingParams + 相对导入，按 test_local_units.py
的 file-location 方式加载 cache_edit 包。覆盖：
  1. fresh 删除（非流式）：回执/usage/cache_marks/注册表/账本写透
  2. carried-local：剥离渲染 + 空 marks 分类
  3. catchup 追平：守卫通过 → delete_spans RPC → 注册表更新
  4. 幂等全缓存：RPC 不被调用（already_cached 链路）
  5. 流式：帧序（role/content/finish/usage/[DONE]）与先答后删收尾
  6. tool parser（非流式 parse + 流式 parse_delta 增量）
  7. 账本不可达降级（候选当 fresh）
  8. _recompact 与旧版逐位一致（含 BPE 合并路径）
  9. tools 模板注入（2026-11-16 缺陷回归：非托管直通渲染丢 tools
     → tool_calls 恒空；含客户端 kwargs 优先级/托管分支烘焙对拍）

用法：python deploy/test_flow_mock_local.py   期望 RESULT: N PASS / 0 FAIL
"""
import asyncio
import importlib.util
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..", "overlay", "vllm", "vllm", "entrypoints",
                   "openai", "cache_edit")

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    PASS, FAIL = PASS + bool(cond), FAIL + (not cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}"
          f"{('  ' + str(detail)[:300]) if (detail and not cond) else ''}",
          flush=True)


def load(name):
    spec = importlib.util.spec_from_file_location(
        "ce_pkg." + name, os.path.join(PKG, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ce_pkg." + name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_pkg():
    """伪包环境：stub vllm + ce_pkg 包（API_ENABLED=True）。"""
    os.environ["CACHE_EDIT_API"] = "1"
    os.environ["CACHE_EDIT_LEDGER_BACKEND"] = "memory"
    vllm = types.ModuleType("vllm")

    class SamplingParams:
        def __init__(self, **kw):
            self.kw = kw
    vllm.SamplingParams = SamplingParams
    sys.modules["vllm"] = vllm
    pkg = types.ModuleType("ce_pkg")
    pkg.__path__ = [PKG]
    pkg.API_ENABLED = True
    sys.modules["ce_pkg"] = pkg
    return pkg


class FakeTok:
    """确定性 1-char tokenizer（含 '\\n\\n' BPE 合并——逼出重映射路径）。"""

    MERGE = {("\n", "\n"): 1000}

    def __call__(self, text, add_special_tokens=False,
                 return_offsets_mapping=False):
        return {"offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def encode(self, text, add_special_tokens=False):
        out, i = [], 0
        while i < len(text):
            if i + 1 < len(text) and (text[i], text[i + 1]) in self.MERGE:
                out.append(self.MERGE[(text[i], text[i + 1])])
                i += 2
                continue
            out.append(ord(text[i]))
            i += 1
        return out

    def decode(self, ids):
        out = ""
        for t in ids:
            out += "\n\n" if t == 1000 else chr(t)
        return out

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        text = "".join(f"<{m.get('role', 'user')}>"
                       f"{m.get('content', '')}" for m in msgs)
        if add_generation_prompt:
            text += "<gen>"
        return text


class TokRecorder(FakeTok):
    """apply_chat_template 调用记录器（tools 注入回归——2026-11-16）。

    记录 (msgs, kwargs)：既断言模板收到了 tools kwarg，也断言托管
    分支把 tools 烘焙进了 system 消息（渲染文本含 "# Tools"）。
    """

    def __init__(self):
        super().__init__()
        self.tpl_calls = []

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        self.tpl_calls.append(([dict(m) for m in msgs], dict(kw)))
        return super().apply_chat_template(
            msgs, tokenize, add_generation_prompt, **kw)


class FakeEngine:
    """mock engine：cache_edit_async / generate 全记录可断言。"""

    def __init__(self, tok, gen_text="answer text."):
        self.tok = tok
        self.gen_text = gen_text
        self.rpc_calls = []

    async def cache_edit_async(self, cmd):
        self.rpc_calls.append(cmd)
        if cmd["op"] == "delete_spans":
            return {"status": "ok",
                    "compact_ids": list(cmd.get("compact_ids") or []),
                    "surgery_ms": 1.25, "blocks_injected": 2}
        return {"status": "ok"}

    def generate(self, prompt, sampling, rid):
        return self._gen(prompt, rid)

    async def _gen(self, prompt, rid):
        text = self.gen_text
        ids = self.tok.encode(text)
        for i in range(2):
            last = i == 1
            chunk = text if last else text[:3]
            yield _mk_out(chunk, ids[:len(chunk)],
                          finish_reason="stop" if last else None,
                          cached=7 if last else 0)


class _Unit:
    def __init__(self, text, token_ids, finish_reason, cached):
        self.text, self.token_ids = text, token_ids
        self.finish_reason = finish_reason
        self.num_cached_tokens = cached


def _mk_out(text, ids, finish_reason, cached):
    class _O:
        def __init__(self):
            self.outputs = [_Unit(text, ids, finish_reason, cached)]
    return _O()


class FakeReq:
    def __init__(self, messages, tools=None, stream=False, session_id="s1"):
        self.messages = messages
        self.tools = tools
        self.tool_choice = "auto"
        self.stream = stream
        self.session_id = session_id
        self.model = "qwen36-27b"
        self.temperature = 0.0
        self.max_completion_tokens = None
        self.max_tokens = 16
        self.chat_template_kwargs = None


class FakeServingChat:
    def __init__(self, eng, tok, parser_cls=None):
        self.engine_client = eng
        self.renderer = types.SimpleNamespace(tokenizer=tok)
        self.parser_cls = parser_cls
        self.enable_auto_tools = parser_cls is not None
        self.model_config = None


class FakeToolParser:
    """qwen3_xml parser 形态桩：parse / parse_delta 各返回固定结果。"""

    def __init__(self, tok, tools, chat_template_kwargs=None,
                 model_config=None):
        pass

    def parse(self, text, request, enable_auto_tools=False,
              model_output_token_ids=None):
        content, calls = "parsed", None
        if "toolplease" in text:
            calls = [types.SimpleNamespace(
                id="call_1", function=types.SimpleNamespace(
                    name="get_weather", arguments='{"city": "X"}'))]
            content = ""
        return "reason", content, calls

    def parse_delta(self, delta_text="", delta_token_ids=None, request=None,
                    prompt_token_ids=None, finished=False):
        dm = types.SimpleNamespace(content=delta_text, tool_calls=None)
        if "toolplease" in delta_text:
            dm.content = None
            dm.tool_calls = [types.SimpleNamespace(
                model_dump=lambda **kw: {"index": 0, "id": "call_1"})]
        return dm


MARK = {"type": "delete"}


def msg_user(txt, mark=False):
    m = {"role": "user", "content": txt}
    if mark:
        m["cache_control"] = MARK
    return m


# ---------------- 8) _recompact 与旧版逐位一致 ----------------
def old_recompact(ids, spans, tok):
    """重构前的实现（v2 之前的原函数体，逐行保留）——对拍基准。"""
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
    compact_ids = tok.encode(tok.decode(C_un), add_special_tokens=False)
    src_of, delta_of = [], []
    i = j = 0
    extra = 0
    n_un, n_ret = len(C_un), len(compact_ids)
    while i < n_un:
        if j < n_ret and C_un[i] == compact_ids[j]:
            src_of.append(src_un[i])
            delta_of.append(delta_un[i] + extra)
            i += 1
            j += 1
            continue
        merged_at = False
        for k in range(2, 6):
            if i + k > n_un:
                break
            merged = tok.encode(tok.decode(C_un[i:i + k]),
                                add_special_tokens=False)
            if j + len(merged) <= n_ret and merged == compact_ids[j:j + len(merged)]:
                m = len(merged)
                for _ in range(m):
                    src_of.append(src_un[i])
                    delta_of.append(delta_un[i] + extra)
                extra += k - m
                i += k
                j += m
                merged_at = True
                break
        if not merged_at:
            src_of.append(src_un[i])
            delta_of.append(delta_un[i] + extra)
            i += 1
            j += 1
    return compact_ids, src_of, delta_of


def test_recompact_parity(flow):
    tok = FakeTok()
    # 覆盖：无合并 / 相邻 \n 合并 / 多 span / 连续 \n\n\n / 尾部 span
    cases = [
        ([104, 105, 106, 107], [(1, 3)]),
        ([104, 10, 10, 105], [(1, 2)]),          # 删中间 → 两侧 \n 相邻合并
        ([104, 10, 105, 10, 10, 10, 106], [(2, 4)]),  # 删后三连 \n
        ([104, 10, 10, 105, 10, 10, 106], [(2, 5)]),
        ([10, 10, 104, 105, 10, 10], [(4, 6)]),   # 尾部 span
        ([104, 10, 105, 107, 108, 10, 10, 109], [(2, 4), (5, 7)]),
    ]
    for k, (ids, spans) in enumerate(cases):
        a = flow._recompact(list(ids), [tuple(s) for s in spans], tok)
        b = old_recompact(list(ids), spans, tok)
        check(f"recompact parity case{k}", a == b,
              f"new={a[:2]} old={b[:2]}")


# ---------------- E2E 全链路 ----------------
def test_e2e(flow, state):
    tok = FakeTok()
    eng = FakeEngine(tok)
    sc = FakeServingChat(eng, tok)
    sid = "mock-e2e"
    flow._REGISTRY.drop(sid)

    # ---- 1) fresh 非流式 ----
    msgs = [msg_user("hello "), msg_user("to-delete-abc", mark=True)]
    req = FakeReq(msgs, session_id=sid)
    r = asyncio.run(flow.handle_chat(sc, req))
    check("fresh: dict 返回", isinstance(r, dict) and "usage" in r, r)
    u = r["usage"]
    seg_txt = "to-delete-abc"
    check("fresh: 删除量对账",
          u["prompt_tokens_details"]["cache_deleted_input_tokens"]
          == len(seg_txt), u)
    check("fresh: deleted 回执 ref/tokens",
          u.get("deleted") and u["deleted"][0]["tokens"] == len(seg_txt),
          u.get("deleted"))
    check("fresh: cache_marks 三态",
          r["cache_marks"] == {"fresh": ["1"], "carried_local": [],
                               "caught_up": []}, r["cache_marks"])
    check("fresh: finish=stop", r["choices"][0]["finish_reason"] == "stop")
    chain, local = flow._REGISTRY.get(sid)
    check("fresh: 注册表链非空", chain is not None and len(chain) > 0)
    check("fresh: 本地记录含标记位", "1" in local, local)
    check("fresh: RPC delete_spans 一次",
          len(eng.rpc_calls) == 1 and eng.rpc_calls[0]["op"] == "delete_spans",
          eng.rpc_calls)

    # ---- 2) carried-local（同标记重发：剥离渲染，无新手术）----
    n_rpc = len(eng.rpc_calls)
    r2 = asyncio.run(flow.handle_chat(sc, FakeReq(msgs, session_id=sid)))
    check("carried: marks 全 carried",
          r2["cache_marks"] == {"fresh": [], "carried_local": ["1"],
                                "caught_up": []}, r2["cache_marks"])
    check("carried: 本轮零删除",
          r2["usage"]["prompt_tokens_details"]["cache_deleted_input_tokens"]
          == 0)
    check("carried: 不再 RPC（幂等已缓存）", len(eng.rpc_calls) == n_rpc,
          eng.rpc_calls[n_rpc:])
    # 剥离渲染：compact 链应短于原渲染（段文本被剥离）
    _, local2 = flow._REGISTRY.get(sid)
    check("carried: 本地记录保持", "1" in local2)

    # ---- 3) catchup：本地链有、本地记录无、账本有 → 追平手术 ----
    # 伪造"别处执行"态：链 = 本地态全量渲染（含被删内容）、记录为空。
    msgs_local, _ = flow.materialize.materialize(msgs)
    text_local = tok.apply_chat_template(
        msgs_local, tokenize=False, add_generation_prompt=True)
    full_ids = tok.encode(text_local, add_special_tokens=False)
    flow._REGISTRY.record(sid, list(full_ids), set())
    n_rpc = len(eng.rpc_calls)
    r3 = asyncio.run(flow.handle_chat(sc, FakeReq(msgs, session_id=sid)))
    check("catchup: caught_up 分类",
          r3["cache_marks"] == {"fresh": [], "carried_local": [],
                                "caught_up": ["1"]}, r3["cache_marks"])
    check("catchup: 追平 RPC 发出",
          len(eng.rpc_calls) == n_rpc + 1
          and eng.rpc_calls[-1]["op"] == "delete_spans",
          eng.rpc_calls[n_rpc:])
    chain3, local3 = flow._REGISTRY.get(sid)
    check("catchup: 注册表更新为压缩链", len(chain3) < len(full_ids),
          (len(chain3), len(full_ids)))
    check("catchup: 本地记录并入", "1" in local3, local3)

    # ---- 4) 流式：帧序 + 先答后删 ----
    sid4 = "mock-stream"
    flow._REGISTRY.drop(sid4)
    eng4 = FakeEngine(tok)
    sc4 = FakeServingChat(eng4, tok)
    msgs4 = [msg_user("q "), msg_user("gone-segment", mark=True)]
    req4 = FakeReq(msgs4, stream=True, session_id=sid4)
    resp = asyncio.run(flow.handle_chat(sc4, req4))
    body = asyncio.run(_drain(resp))
    frames = [ln for ln in body.split("\n\n") if ln.startswith("data: ")]
    first = json.loads(frames[0][6:])
    check("stream: 首帧 role delta",
          first["choices"][0]["delta"].get("role") == "assistant"
          and first["choices"][0]["finish_reason"] is None, first)
    mids = [json.loads(f[6:]) for f in frames[1:-1]]
    contents = "".join(c["choices"][0]["delta"].get("content", "")
                      for c in mids if c["choices"])
    check("stream: 内容帧拼接完整", "answer text." in contents, contents)
    fin = [c for c in mids if c["choices"] and
           c["choices"][0].get("finish_reason")]
    check("stream: finish 帧 stop", fin and fin[0]["choices"][0]["finish_reason"]
          == "stop", fin)
    usage = [c for c in mids if not c["choices"]]
    check("stream: usage 尾帧三态",
          usage and usage[0]["cache_marks"]["fresh"] == ["1"]
          and usage[0]["usage"]["prompt_tokens_details"]
          ["cache_deleted_input_tokens"] == len("gone-segment"), usage)
    check("stream: [DONE] 收尾", body.rstrip().endswith("data: [DONE]"))
    check("stream: 流式后注册表有链", flow._REGISTRY.chain(sid4) is not None)

    # ---- 5) tool parser（非流式 + 流式增量）----
    sid5 = "mock-tools"
    flow._REGISTRY.drop(sid5)
    eng5 = FakeEngine(tok, gen_text="use toolplease")
    sc5 = FakeServingChat(eng5, tok, parser_cls=FakeToolParser)
    msgs5 = [msg_user("use toolplease")]
    req5 = FakeReq(msgs5, tools=[{"type": "function", "function": {
        "name": "get_weather", "parameters": {}}}], session_id=sid5)
    r5 = asyncio.run(flow.handle_chat(sc5, req5))
    m5 = r5["choices"][0]["message"]
    check("tools: tool_calls wire",
          m5.get("tool_calls")
          and m5["tool_calls"][0]["function"]["name"] == "get_weather", m5)
    check("tools: finish=tool_calls",
          r5["choices"][0]["finish_reason"] == "tool_calls")
    # 流式 parse_delta：工具文本抑制 + delta.tool_calls 下发
    sid5b = "mock-tools-stream"
    flow._REGISTRY.drop(sid5b)
    eng5b = FakeEngine(tok, gen_text="use toolplease")
    sc5b = FakeServingChat(eng5b, tok, parser_cls=FakeToolParser)
    resp5b = asyncio.run(flow.handle_chat(
        sc5b, FakeReq(msgs5, tools=[{"type": "function", "function": {
            "name": "get_weather", "parameters": {}}}],
            stream=True, session_id=sid5b)))
    body5b = asyncio.run(_drain(resp5b))
    frames5b = [json.loads(f[6:]) for f in body5b.split("\n\n")
                if f.startswith("data: ") and f != "data: [DONE]"]
    tc_frames = [f for f in frames5b if f["choices"] and
                 f["choices"][0]["delta"].get("tool_calls")]
    check("tools-stream: delta.tool_calls 增量帧", len(tc_frames) >= 1,
          body5b)
    fin5b = [f for f in frames5b if f["choices"] and
             f["choices"][0].get("finish_reason")]
    check("tools-stream: finish=tool_calls",
          fin5b and fin5b[0]["choices"][0]["finish_reason"] == "tool_calls",
          fin5b)

    # ---- 6) 账本不可达降级：候选当 fresh ----
    sid6 = "mock-degrade"
    flow._REGISTRY.drop(sid6)

    class DeadLedger:
        async def read(self, sid):
            return None

        async def append(self, sid, pos):
            pass

        def describe(self):
            return "dead"
    orig_ledger = flow._LEDGER
    flow._LEDGER = DeadLedger()
    try:
        r6 = asyncio.run(flow.handle_chat(sc, FakeReq(
            [msg_user("x "), msg_user("degrade-seg", mark=True)],
            session_id=sid6)))
        check("degrade: 候选当 fresh",
              r6["cache_marks"]["fresh"] == ["1"], r6["cache_marks"])
    finally:
        flow._LEDGER = orig_ledger

    # ---- 7) tools 模板注入（缺陷回归 2026-11-16：非托管直通渲染丢
    #          tools → 模型看不到工具定义 → tool_calls 恒空）----
    sid7 = "mock-tools-kwarg"
    tok7 = TokRecorder()
    eng7 = FakeEngine(tok7)
    flow._TOKENIZER = None       # 模块级缓存：换成 TokRecorder 才可观测
    sc7 = FakeServingChat(eng7, tok7)
    tools7 = [{"type": "function", "function": {
        "name": "get_weather", "parameters": {}}}]
    msgs7 = [msg_user("weather?")]     # 纯字符串消息 → 非托管直通分支
    flow._REGISTRY.drop(sid7)
    asyncio.run(flow.handle_chat(sc7, FakeReq(
        msgs7, tools=tools7, session_id=sid7)))
    check("tools-kwarg: 非托管分支注入模板 tools",
          tok7.tpl_calls and tok7.tpl_calls[-1][1].get("tools") == tools7,
          tok7.tpl_calls)
    req7b = FakeReq(msgs7, tools=tools7, session_id=sid7 + "b")
    req7b.chat_template_kwargs = {"tools": ["client"]}
    flow._REGISTRY.drop(sid7 + "b")
    asyncio.run(flow.handle_chat(sc7, req7b))
    check("tools-kwarg: 客户端 chat_template_kwargs.tools 优先",
          tok7.tpl_calls[-1][1].get("tools") == ["client"],
          tok7.tpl_calls[-1][1])
    flow._REGISTRY.drop(sid7 + "c")
    asyncio.run(flow.handle_chat(sc7, FakeReq(
        msgs7, session_id=sid7 + "c")))
    check("tools-kwarg: 无 tools 请求零注入",
          "tools" not in tok7.tpl_calls[-1][1], tok7.tpl_calls[-1][1])
    flow._REGISTRY.drop(sid7 + "d")
    asyncio.run(flow.handle_chat(sc7, FakeReq(
        [msg_user("a "), msg_user("seg-x", mark=True)], tools=tools7,
        session_id=sid7 + "d")))
    m7d, kw7d = tok7.tpl_calls[-1]
    check("tools-kwarg: 托管分支 kwargs 不带 tools（materialize 烘焙）",
          "tools" not in kw7d, kw7d)
    check("tools-kwarg: 托管分支 system 烘焙 '# Tools'",
          m7d and m7d[0].get("role") == "system"
          and "# Tools" in m7d[0].get("content", ""), m7d[:1])


async def _drain(resp):
    class _Iter:
        def __init__(self, gen):
            self.gen = gen
            self._buf = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def __aiter__(self):
            self._iter = self.gen.__aiter__()
            return self

        async def __anext__(self):
            return await self._iter.__anext__()
    parts = []
    gen = resp.body_iterator
    async for chunk in gen:
        if isinstance(chunk, bytes):
            chunk = chunk.decode("utf-8")
        parts.append(chunk)
    return "".join(parts)


def main():
    pkg = build_pkg()
    flow = load("flow")
    test_recompact_parity(flow)
    test_e2e(flow, None)
    print(f"\nRESULT: {PASS} PASS / {FAIL} FAIL")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
