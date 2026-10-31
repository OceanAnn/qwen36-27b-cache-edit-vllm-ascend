# -*- coding: utf-8 -*-
"""本地渲染逐字节对拍：托管物化 + jinja 渲染 vs 原生消息 + jinja 渲染。

qwen3_xml 方言验收（2026-10-31 迁移起替代 legacy hermes 对拍——
test_materialize_parity.py / legacy_materialize_v1.py 已退役）：
  - 权威规格 = deploy/qwen36_chat_template.jinja（容器
    /models/Qwen3.6-27B/chat_template.jinja 的逐字节快照，base64 传输
    校验过——显示链路会吞标签，勿用肉眼对拍）；
  - 本地复刻 transformers 的 chat template 环境（ImmutableSandboxed
    + trim_blocks/lstrip_blocks + tojson=json.dumps(ensure_ascii=False)
    + ChainableUndefined）；
  - 场景：完整链 / 压缩链（保壳）/ 剥离≡手术 / 无 system + tools /
    双 tool_call + 连续 tool 消息 / user 消息与块级（parts）剥离 /
    真实语料 t1_delete.json。

容器侧逐 token 版：deploy/diag_render_diff.py（真实 tokenizer）。

运行：python deploy/test_render_parity_local.py（需 jinja2；缺失则 SKIP）
"""
import base64
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..", "overlay", "vllm", "vllm", "entrypoints",
                   "openai", "cache_edit")
TMPL_PATH = os.path.join(HERE, "qwen36_chat_template.jinja")

try:
    import jinja2
    from jinja2.sandbox import ImmutableSandboxedEnvironment
except ImportError:
    print("SKIP: jinja2 不可用（本地渲染对拍需要）")
    sys.exit(0)


def tojson(x, ensure_ascii=False, indent=None, separators=None,
           sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent,
                      separators=separators, sort_keys=sort_keys)


env = ImmutableSandboxedEnvironment(
    trim_blocks=True, lstrip_blocks=True,
    undefined=jinja2.ChainableUndefined)
env.filters["tojson"] = tojson
env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(
    jinja2.TemplateError(m))
tmpl = env.from_string(open(TMPL_PATH, encoding="utf-8").read())


def render(messages, tools=None):
    kw = dict(messages=messages, add_generation_prompt=True,
              enable_thinking=False)
    if tools is not None:
        kw["tools"] = tools
    return tmpl.render(**kw)


def norm_for_template(msgs):
    """OpenAI 原始消息 → 模板可食形态（content None 去键；tool_calls
    .arguments JSON 串转 dict——vLLM 原生渲染前同款归一）。"""
    out = []
    for m in msgs:
        m = {k: v for k, v in m.items() if v is not None}
        for c in m.get("tool_calls") or []:
            a = c["function"].get("arguments")
            if isinstance(a, str):
                try:
                    c["function"]["arguments"] = json.loads(a)
                except Exception:
                    pass
        out.append(m)
    return out


spec = importlib.util.spec_from_file_location(
    "materialize", os.path.join(PKG, "materialize.py"))
mat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mat)

PASS = FAIL = 0


def check(name, expect, got):
    global PASS, FAIL
    ok = expect == got
    PASS, FAIL = PASS + ok, FAIL + (not ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}"
          f"  (native {len(expect)} vs managed {len(got)} chars)")
    if not ok:
        print("   native  b64: " + base64.b64encode(
            expect.encode("utf-8")).decode()[:4000])
        print("   managed b64: " + base64.b64encode(
            got.encode("utf-8")).decode()[:4000])


MARK = {"type": "delete"}
SMALL = [
    {"role": "system", "content": "你是助手。"},
    {"role": "user", "content": "查天气"},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function",
         "function": {"name": "weather",
                      "arguments": "{\"city\": \"北京\"}"}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "晴，25度",
     "cache_control": MARK},
    {"role": "user", "content": "总结一下"},
]
TOOLS = [{"type": "function", "function": {
    "name": "weather", "description": "查询天气",
    "parameters": {"type": "object",
                   "properties": {"city": {"type": "string"}}}}}]

# [1] 完整链：托管物化渲染 == 原生渲染（逐字节）
eff_full, _ = mat.materialize(SMALL, tools=TOOLS)
t_managed_full = render(eff_full)
t_native_full = render(norm_for_template(SMALL), tools=TOOLS)
check("[1] 完整链：托管 == 原生", t_native_full, t_managed_full)

# [2] 压缩链（剥离 B=3）vs 原生保壳（空 content 的 tool 消息）
eff_comp, _ = mat.materialize(SMALL, tools=TOOLS, strip_positions={"3"})
t_managed_comp = render(eff_comp)
shell = [dict(m) for m in SMALL]
shell[3] = {"role": "tool", "tool_call_id": "c1", "content": ""}
t_native_shell = render(norm_for_template(shell), tools=TOOLS)
check("[2] 压缩链 == 原生保壳", t_native_shell, t_managed_comp)

# [3] 剥离≡手术：完整渲染删去 B 段 == 压缩链
check("[3] 剥离≡手术", t_managed_comp,
      t_managed_full.replace("晴，25度", "", 1))

# [4] 无 system 消息 + tools：preamble 独立成块
NO_SYS = [m for m in SMALL if m.get("role") != "system"]
eff_ns, _ = mat.materialize(NO_SYS, tools=TOOLS)
t_managed_ns = render(eff_ns)
t_native_ns = render(norm_for_template(NO_SYS), tools=TOOLS)
check("[4] 无 system + tools：托管 == 原生", t_native_ns, t_managed_ns)

# [5] 多 tool_calls（双块、\n 连接）+ content 前置 \n\n + 连续 tool 消息
multi = [
    {"role": "system", "content": "s"},
    {"role": "user", "content": "Q"},
    {"role": "assistant", "content": "好的", "tool_calls": [
        {"id": "a1", "type": "function",
         "function": {"name": "f1", "arguments": "{}"}},
        {"id": "a2", "type": "function",
         "function": {"name": "f2",
                      "arguments": "{\"k\": 4, \"b\": true}"}}]},
    {"role": "tool", "tool_call_id": "a1", "content": "R1",
     "cache_control": MARK},
    {"role": "tool", "tool_call_id": "a2", "content": "R2",
     "cache_control": MARK},
    {"role": "user", "content": "总结"},
]
eff_m, _ = mat.materialize(multi, tools=TOOLS)
t_managed_m = render(eff_m)
t_native_m = render(norm_for_template(multi), tools=TOOLS)
check("[5] 双 tool_call + 连续 tool 消息", t_native_m, t_managed_m)

# [6] 双 tool_call 剥离其一（pos "4" = R2）：保壳 + 剥离≡手术
eff_m2, _ = mat.materialize(multi, tools=TOOLS, strip_positions={"4"})
t_managed_m2 = render(eff_m2)
shell2 = [dict(m) for m in multi]
shell2[4] = {"role": "tool", "tool_call_id": "a2", "content": ""}
t_native_m2 = render(norm_for_template(shell2), tools=TOOLS)
check("[6] 双 tool 剥离其一：压缩 == 原生保壳", t_native_m2, t_managed_m2)
check("[6b] 剥离≡手术（R2）", t_managed_m2,
      t_managed_m.replace("R2", "", 1))

# [7] 未标记 user 消息级（字符串）剥离保壳
u7 = [
    {"role": "system", "content": "s"},
    {"role": "user", "content": "keep0"},
    {"role": "user", "content": "DROP", "cache_control": MARK},
    {"role": "user", "content": "keep1"},
]
eff_u, _ = mat.materialize(u7, strip_positions={"2"})
t_managed_u = render(eff_u)
shellu = [dict(m) for m in u7]
shellu[2] = {"role": "user", "content": ""}
t_native_u = render(norm_for_template(shellu))
check("[7] user 保壳：压缩 == 原生空壳", t_native_u, t_managed_u)
check("[7b] 剥离≡手术（DROP）", t_managed_u,
      render(mat.materialize(u7)[0]).replace("DROP", "", 1))

# [8] 块级（parts 数组）剥离 + 剥离≡手术（段含尾随 \n）
p8 = [
    {"role": "system", "content": "s"},
    {"role": "user", "content": [
        {"type": "text", "text": "HEAD"},
        {"type": "text", "text": "GONE", "cache_control": MARK},
        {"type": "text", "text": "TAIL"}]},
    {"role": "user", "content": "next"},
]
eff_p, _ = mat.materialize(p8, strip_positions={"1.1"})
t_managed_p = render(eff_p)
check("[8] 块级剥离 ≡ 手术（GONE）", t_managed_p,
      render(mat.materialize(p8)[0]).replace("GONE\n", "", 1))

# [9] 真实语料（t1_delete.json：B=3 为 tool 消息）
with open(os.path.join(HERE, "edit_bodies", "t1_delete.json"),
          encoding="utf-8") as f:
    t1 = json.load(f)
eff_f, _ = mat.materialize(t1["messages"])
t_f = render(eff_f)
eff_c, _ = mat.materialize(t1["messages"], strip_positions={"3"})
t_c = render(eff_c)
shell9 = [dict(m) for m in t1["messages"]]
shell9[3] = {"role": "tool",
             "tool_call_id": t1["messages"][3]["tool_call_id"],
             "content": ""}
t_n = render(norm_for_template(shell9))
t_native_f9 = render(norm_for_template(
    [dict(m) for m in t1["messages"]]))
check("[9] 语料 t1：完整链 == 原生", t_native_f9, t_f)
check("[9b] 语料 t1：压缩链 == 原生保壳", t_n, t_c)
seg_txt = t1["messages"][3]["content"].strip()
check("[9c] 语料 t1：剥离≡手术", t_c, t_f.replace(seg_txt, "", 1))

print(f"\nRESULT: {PASS} PASS / {FAIL} FAIL", flush=True)
sys.exit(1 if FAIL else 0)
