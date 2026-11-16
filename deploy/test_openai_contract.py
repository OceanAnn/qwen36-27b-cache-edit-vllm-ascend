# -*- coding: utf-8 -*-
"""multi-instance-cache-edit 契约冒烟（在位标记 + 先答后删 + 三态分类）。

⚠ 数据规模：块=1536 token（混合 Mamba align 模式）——链须 ≥2 完整块
  才有手术对象（不足一块时引擎无可操作缓存，勿随意缩小测试数据）。
  本冒烟总 prompt ~7.3K token（4.8 块），删除量 ~4.2K token。

验证（deploy 契约文档口径）：
  S0  纯 OpenAI 请求（无扩展）→ 原生路径不受影响
  S1  在位标记托管：cache_marks 回执口径、嵌套删除回执字段存在且为 0
  S2  先答后删（tool 消息标记 + 块级 part 标记）：本轮回答基于全文
      （prompt 含被删内容、前缀高命中）、回执 deleted[].ref = tool_call_id
  S2b 删除 token 数对账：回执 cache_deleted_input_tokens（总量 + 逐段）
      == fresh 段文本经容器内 tokenizer 独立编码的 token 数
      （容差 ±2/段，吸收 span 边界 BPE 合并差）
  S3  下一轮生效：prompt 压缩、回执 0、标记转 carried_local
  S3b 重发恢复命中（重算后的稳定态）
  S4  旧字段干净退役（契约 v2）：cache_edits / text_id / tombstone /
      defer / window_blocks 携带不再分流、不再报错（200）
  S5  非法 cache_control 形态 → 400（契约 v1 裸常量 / ephemeral / 复合值）；
      额外键忽略 → 合法
  S6  消息级简写（字符串 content）→ 删除 → 下一轮压缩
  S7  流式：先答后删，usage 尾帧携带嵌套回执
  S8  幂等：标记持续携带，重复重发不复活（prompt 保持压缩）
  S9  摘要=普通消息：删除 + 摘要随行 → 下一轮摘要仍在上下文
  S10 批量：一轮两个 fresh 删除（多段合并手术）

运行（容器内）: python /workspace/invasive-cache-edit/deploy/test_openai_contract.py
"""
import copy
import importlib.util
import json
import os
import random
import string
import sys
import urllib.error
import urllib.request

# 共享机多实例：端口可覆盖（默认 8915 = run_vllm_serve.sh 标准部署）
HOST = os.environ.get("TEST_HOST", "http://localhost:8915")
BASE = HOST + "/v1/chat/completions"
MODEL = "qwen36-27b"
NONCE = "".join(random.choices(string.ascii_lowercase, k=10))

# 删除量对账用：与服务端同一份 materialize（契约 v2 纯 OpenAI 路径）。
# 双形态自识别：health 端点 mode 字段——plugin = api-optimize 插件包，
# native = 侵入式 overlay；两份实现逐字节一致，取运行形态那份为准。
def _load_ce_materialize():
    _mode = "native"
    try:
        with urllib.request.urlopen(
                HOST + "/v1/cache/edit/health",
                timeout=5) as _r:
            _mode = json.loads(_r.read()).get("mode") or "native"
    except Exception:
        pass
    if _mode == "plugin":
        sys.path.insert(0, "/workspace/api-optimize")
        from cache_edit_plugin import materialize as _m
        return _m
    _spec = importlib.util.spec_from_file_location(
        "ce_materialize",
        "/workspace/invasive-cache-edit/overlay/vllm/vllm/entrypoints/openai/"
        "cache_edit/materialize.py")
    _m = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_m)
    return _m


_ce_mat = _load_ce_materialize()

_PASSED = 0
_FAILED = 0


def check(name, ok, detail=""):
    global _PASSED, _FAILED
    if ok:
        _PASSED += 1
        print(f"  PASS  {name}")
    else:
        _FAILED += 1
        print(f"  FAIL  {name}  {detail}")


def chat(body, timeout=300):
    body = dict(body)
    # thinking 关闭：输出确定性（录制/断言口径；不影响历史字节）
    body.setdefault("chat_template_kwargs", {"enable_thinking": False})
    req = urllib.request.Request(
        BASE, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except Exception:
            return e.code, {}


def http(method, path, timeout=60):
    """通用运维端点探活（GET/POST，非 chat）。"""
    req = urllib.request.Request(HOST + path,
                                 method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except Exception:
            return e.code, {}


def chat_stream(body, timeout=300):
    """SSE → (拼接文本, usage 尾帧, 尾帧 cache_marks)。"""
    body = dict(body)
    body.setdefault("chat_template_kwargs", {"enable_thinking": False})
    req = urllib.request.Request(
        BASE, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    text, usage, marks = "", None, None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
                marks = obj.get("cache_marks")
            for ch in obj.get("choices") or []:
                d = (ch.get("delta") or {}).get("content")
                if d:
                    text += d
    return text, usage, marks


# ---- 数据规模对齐块=1536：总链 ~7.3K token，删除量 ~4.2K token ----
BIG = "".join(
    f"terminal row {i:03d}: online status ok, load {'x' * 40}, "
    f"latency fine, uptime {'y' * 30}, session stable\n"
    for i in range(120))                                   # ~3.4K tok
NOTE = ("NOTE: the dataset refreshes daily at 02:00; VIP terminals are "
        "counted by role membership and the retention window is 90 days. "
        + "policy detail line with retention escalation vendor window and "
        "quarterly review checklist item. " * 60)            # ~0.8K tok
EXTRA = ("analysis context follows below for the operations team. "
         + "historical baseline metric and configuration record entry with "
         "indexed fields and per-site aggregates. " * 155)   # ~3.2K tok
# ⚠ EXTRA 规模与 S3「冷启动首轮命中」直接相关：保留段必须把 S2 链推过
#   5 个完整块（≥7680 tok）——C' 块 0 的源行最深 ≈6880，须落在
#   avail×1536 覆盖内，否则注入深度合法受限（手术不注块 0，S3 冷启动
#   cached=0；暖引擎因上一轮 S3 自身 prefill 的同内容残留块而"假绿"——
#   2026-11-03 冷启动对拍实测）。缩小 EXTRA 前先读
#   deploy/diag_compact_vs_strip.py 与 README Phase 11 注记。
SUMMARY = ("SUMMARY: terminal fleet online 9311/68722, dataset refreshes "
           "daily at 02:00, retention 90 days.")             # ~30 tok

# 消息下标：0 sys / 1 user / 2 assistant / 3 tool(BIG, 标记→"3")
# / 4 user parts[NOTE(标记→"4.0"), EXTRA]
msgs = [
    {"role": "system", "content": "You are a terse test assistant."},
    {"role": "user", "content": "query terminals"},
    {"role": "assistant", "content": "running query", "tool_calls": [
        {"id": "call_001", "type": "function",
         "function": {"name": "query",
                      "arguments": json.dumps({"k": "vip"})}}]},
    {"role": "tool", "tool_call_id": "call_001", "content": BIG,
     "cache_control": {"type": "delete"}},
    {"role": "user", "content": [
        {"type": "text", "text": NOTE, "cache_control": {"type": "delete"}},
        {"type": "text", "text": EXTRA}]},
]

print("== S0 纯 OpenAI 请求（无扩展字段，原生路径）==")
st, r = chat({"model": MODEL,
              "messages": [{"role": "user", "content": "say hi"}],
              "max_tokens": 8, "temperature": 0})
check("S0 200 + choices", st == 200 and r.get("choices"),
      f"status={st} body={str(r)[:200]}")

print("== S0b 运维端点探活（inspect：200 + 会话视图 + block_size）==")
# block_size 与 health 端点动态对账（硬件无关：910=1536 / 310P=896）
_st_h, _r_h = http("GET", "/v1/cache/edit/health")
_bs_ref = _r_h.get("block_size") if isinstance(_r_h, dict) else None
st, r = http("GET", "/v1/cache/inspect")
check("S0b inspect 200 + sessions 视图", st == 200
      and isinstance(r.get("sessions"), dict)
      and isinstance(_bs_ref, int) and r.get("block_size") == _bs_ref,
      f"status={st} health_block_size={_bs_ref} body={str(r)[:200]}")

print("== S1 在位标记托管（无删除轮：注册链 + 回执口径）==")
sid = "smoke-mi-01-" + NONCE
msgs1 = copy.deepcopy(msgs)                   # deepcopy：防 S1 摘标变异共享 parts
for m in msgs1:                               # 首轮不带标记（注册轮）
    m.pop("cache_control", None)
    for b in (m.get("content") or []):
        if isinstance(b, dict):
            b.pop("cache_control", None)
st, r1 = chat({"model": MODEL, "session_id": sid, "messages": msgs1,
               "max_tokens": 16, "temperature": 0})
u1 = (r1.get("usage") or {})
ptd1 = (u1.get("prompt_tokens_details") or {})
check("S1 200", st == 200, f"status={st} {str(r1)[:200]}")
check("S1 嵌套回执字段存在且为 0",
      ptd1.get("cache_deleted_input_tokens") == 0, str(u1)[:300])
check("S1 cache_marks 口径（fresh/carried 为空）",
      (r1.get("cache_marks") or {}).get("fresh") == []
      and (r1.get("cache_marks") or {}).get("carried_local") == [],
      str(r1.get("cache_marks")))
pt_s1 = u1.get("prompt_tokens") or 0
check("S1 prompt ≥ 3 块（>4608）", pt_s1 > 4608, f"pt={pt_s1}")

print("== S2 先答后删（tool 消息标记 + 块级 part 标记，本轮不生效）==")
msgs2 = msgs + [{"role": "user", "content": "summarize the status"}]
st, r2 = chat({"model": MODEL, "session_id": sid, "messages": msgs2,
               "max_tokens": 16, "temperature": 0})
u2 = (r2.get("usage") or {})
ptd2 = (u2.get("prompt_tokens_details") or {})
d2 = ptd2.get("cache_deleted_input_tokens")
mk2 = r2.get("cache_marks") or {}
check("S2 200 + 有回答（先答）", st == 200
      and (r2.get("choices") or [{}])[0].get("message", {}).get("content"),
      f"status={st} {str(r2)[:200]}")
check("S2 删除回执 > 0（嵌套字段）", (d2 or 0) > 0, str(u2)[:300])
check("S2 顶层字段已退役（仅 prompt_tokens_details 内）",
      "cache_deleted_input_tokens" not in u2, str(u2)[:300])
check("S2 fresh = ['3', '4.0']（消息下标/块下标）",
      mk2.get("fresh") == ["3", "4.0"], str(mk2))
check("S2 deleted[].ref = tool_call_id（tool 块身份）",
      any(d.get("ref") == "call_001" for d in (u2.get("deleted") or [])),
      str(u2.get("deleted"))[:200])
check("S2 本轮 prompt 仍含被删内容（先答后删）",
      (u2.get("prompt_tokens") or 0) > pt_s1,
      f"s1={pt_s1} s2={u2.get('prompt_tokens')}")
check("S2 本轮前缀高命中（≥ 前链 - 1 块边界）",
      (u2.get("cached_tokens") or 0) >= pt_s1 - 1600,
      f"cached={u2.get('cached_tokens')} vs s1={pt_s1}")
check("S2 无 edit_errors", not u2.get("edit_errors"),
      str(u2.get("edit_errors"))[:300])
ans2 = (r2.get("choices") or [{}])[0].get("message", {}).get("content") or ""
del_tok = d2 or 0

print("== S2b 删除 token 数对账（回执 = 被删段真实 token 数）==")
# 正确性验收（2026-10-30 用户要求）：回执删除量必须等于被删段的真实
# token 数。口径：fresh 段文本来自与服务端同一份 materialize（msgs2 即
# 发送的消息，无 carried → 不剥离），用容器内 tokenizer 独立编码；
# 回执口径 = 本轮 fresh span 的 B-A（_locate_segments 的字符区间内
# 起始的 token 数）。span 边界的 BPE 合并可致 ±1~2 token/段。
_tok = None
for _cand in ("/models/Qwen3.6-27B", "/models/Qwen3.6-27B-W8A8"):
    if os.path.isdir(_cand):
        from transformers import AutoTokenizer as _AT
        _tok = _AT.from_pretrained(_cand, trust_remote_code=True)
        break
if _tok is None:
    check("S2b 容器内 tokenizer 可用", False,
          "no /models/Qwen3.6-27B* dir found")
else:
    _segs2 = _ce_mat.materialize(msgs2, tools=None)[1]
    _exp_total = sum(len(_tok.encode(s["text"])) for s in _segs2)
    check("S2b 总量对账：回执 == fresh 段独立编码 token 数（±2/段）",
          abs(del_tok - _exp_total) <= 2 * len(_segs2) + 2,
          f"receipt={del_tok} expected={_exp_total} "
          f"segs={[(s['pos'], s['ref']) for s in _segs2]}")
    _seg_by_ref = {s["ref"]: s for s in _segs2}
    for _d in (u2.get("deleted") or []):
        _seg = _seg_by_ref.get(_d.get("ref"))
        if _seg is None:
            continue
        _exp_span = len(_tok.encode(_seg["text"]))
        check(f"S2b 逐段对账 ref={_d.get('ref')}（±2）",
              abs((_d.get("tokens") or 0) - _exp_span) <= 2,
              f"receipt={_d.get('tokens')} expected={_exp_span} "
              f"text_head={_seg['text'][:60]!r}")

print("== S3 下一轮生效（压缩 + 立即命中）==")
# 手术对 compact 链重 tokenize 后，删除轮注入的紧凑块首轮即可命中
#（cached > 0）；S3b（重发）应保持命中。下方断言 cached > 0 锁定修复。
msgs3 = msgs2 + [{"role": "assistant", "content": ans2},
                 {"role": "user", "content": "what else"}]
st, r3 = chat({"model": MODEL, "session_id": sid, "messages": msgs3,
               "max_tokens": 16, "temperature": 0})
u3 = (r3.get("usage") or {})
ptd3 = (u3.get("prompt_tokens_details") or {})
mk3 = r3.get("cache_marks") or {}
check("S3 200", st == 200, f"status={st}")
check("S3 prompt 压缩（较 S2 下降 ≥ 删除量的 2/3）",
      (u3.get("prompt_tokens") or 0)
      < (u2.get("prompt_tokens") or 0) - del_tok * 2 // 3,
      f"s2={u2.get('prompt_tokens')} s3={u3.get('prompt_tokens')} del={del_tok}")
check("S3 嵌套回执为 0（追平/剥离不计）",
      ptd3.get("cache_deleted_input_tokens") == 0, str(u3)[:300])
check("S3 标记转 carried_local = ['3', '4.0']",
      mk3.get("carried_local") == ["3", "4.0"] and mk3.get("fresh") == [],
      str(mk3))
check("S3 恢复前缀命中（cached > 0，紧凑块首轮命中）",
      (u3.get("cached_tokens") or 0) > 0, str(u3)[:300])

print("== S3b 重发恢复命中（重算后的稳定态）==")
st, r3b = chat({"model": MODEL, "session_id": sid, "messages": msgs3,
                "max_tokens": 16, "temperature": 0})
u3b = (r3b.get("usage") or {})
check("S3b 恢复前缀命中（cached > 0）",
      (u3b.get("cached_tokens") or 0) > 0,
      f"pt={u3b.get('prompt_tokens')} cached={u3b.get('cached_tokens')}")

print("== S4 旧字段干净退役（不再识别、不再分流）==")
# 契约 v2：旧字段既不报错也不分流——无 session_id/标记 → 原生路径 200；
# 带旧字段 + session_id → 托管路径正常服务（字段语义忽略）。
st, r = chat({"model": MODEL,
              "cache_edits": [{"type": "delete",
                               "cache_reference": "call_001"}],
              "tombstone": True, "defer": True, "window_blocks": 1,
              "cache_labels": [{"k": "v"}],
              "messages": [{"role": "user", "content": "x"}],
              "max_tokens": 8})
check("S4 仅带旧顶层字段（无 session_id/标记）→ 原生路径 200",
      st == 200 and (r.get("choices") or [{}])[0]
      .get("message", {}).get("content") is not None,
      f"status={st} {str(r)[:150]}")
st, r = chat({"model": MODEL, "session_id": sid,
              "cache_edits": [{"type": "delete",
                               "cache_reference": "call_001"}],
              "window_blocks": 1,
              "messages": [{"role": "user", "content": "x"},
                           {"role": "user", "content": "y",
                            "text_id": "note_01"}],
              "max_tokens": 8})
check("S4 旧字段 + session_id → 托管路径 200（字段忽略、text_id 不报错）",
      st == 200 and (r.get("choices") or [{}])[0]
      .get("message", {}).get("content") is not None
      and (r.get("cache_marks") or {}).get("fresh") == [],
      f"status={st} {str(r)[:150]}")

print("== S5 非法 cache_control 形态 → 400；额外键忽略 ==")
for label, value in [
        ("契约 v1 裸常量 'delete'", "delete"),
        ("非法值 'pending'", "pending"),
        ("复合值/轮次戳", "delete@42"),
        ("对象 type 非 delete", {"type": "ephemeral"}),
]:
    st, r5 = chat({"model": MODEL, "session_id": sid,
                   "messages": [{"role": "user", "content": "x",
                                 "cache_control": value}],
                   "max_tokens": 4})
    check(f"S5 {label} → 400（唯一合法形态为对象 delete）",
          st == 400, f"status={st} {str(r5)[:150]}")
st, r5 = chat({"model": MODEL, "session_id": sid,
               "messages": [{"role": "user", "content": "x",
                             "cache_control": {"type": "delete",
                                               "ttl": "1h"}}],
               "max_tokens": 8})
check("S5 额外键忽略 → 合法（200 + fresh=['0']）",
      st == 200 and (r5.get("cache_marks") or {}).get("fresh") == ["0"],
      f"status={st} {str(r5.get('cache_marks'))[:120]}")

print("== S6 消息级简写（字符串 content）==")
sid6 = "smoke-mi-06-" + NONCE
memo = ("MEMO: customer A requires escalation for all outages above "
        "severity two; the on-call rota covers weekends only; vendor "
        "maintenance windows are announced two weeks ahead. "
        + "escalation chain contact and approval requirement detail line "
        "with duty manager and shift handover notes. " * 95)
m6 = [
    {"role": "system", "content": "You are a terse test assistant."},
    {"role": "user", "content": memo, "cache_control": {"type": "delete"}},
    {"role": "user", "content": EXTRA},
]
st, r6a = chat({"model": MODEL, "session_id": sid6, "messages": m6,
                "max_tokens": 16, "temperature": 0})
mk6a = r6a.get("cache_marks") or {}
u6a = (r6a.get("usage") or {})
d6a = ((u6a.get("prompt_tokens_details") or {})
       .get("cache_deleted_input_tokens") or 0)
check("S6a 消息级标记 fresh = ['1']", mk6a.get("fresh") == ["1"],
      str(mk6a))
check("S6a 首轮即删（回执 > 0，先答后删）", d6a > 0, str(u6a)[:300])
pt6a = u6a.get("prompt_tokens") or 0
m6b = m6 + [{"role": "user", "content": "confirm you kept it"}]
st, r6b = chat({"model": MODEL, "session_id": sid6, "messages": m6b,
                "max_tokens": 16, "temperature": 0})
u6b = (r6b.get("usage") or {})
ptd6b = (u6b.get("prompt_tokens_details") or {})
mk6b = r6b.get("cache_marks") or {}
check("S6b 标记转 carried（分类口径）", mk6b.get("carried_local") == ["1"]
      and mk6b.get("fresh") == [], str(mk6b))
check("S6b 下一轮压缩（memo 剥离，prompt < 首轮 - 1000）",
      (u6b.get("prompt_tokens") or 0) < pt6a - 1000,
      f"s6a={pt6a} s6b={u6b.get('prompt_tokens')}")
check("S6b carried 回执为 0",
      ptd6b.get("cache_deleted_input_tokens") == 0, str(u6b)[:300])
check("S6b 无 edit_errors", not u6b.get("edit_errors"),
      str(u6b.get("edit_errors"))[:300])
ans6 = (r6b.get("choices") or [{}])[0].get("message", {}).get("content") or ""
st, r6c = chat({"model": MODEL, "session_id": sid6,
                "messages": m6b + [{"role": "assistant", "content": ans6},
                                   {"role": "user", "content": "again"}],
                "max_tokens": 16, "temperature": 0})
u6c = (r6c.get("usage") or {})
check("S6c 稳定态不复活（prompt ≈ S6b + 小增量）",
      0 <= (u6c.get("prompt_tokens") or 0)
      - (u6b.get("prompt_tokens") or 0) <= 60,
      f"s6b={u6b.get('prompt_tokens')} s6c={u6c.get('prompt_tokens')}")
check("S6c 恢复前缀命中（摊销重算后的稳定态）",
      (u6c.get("cached_tokens") or 0) > 0,
      f"pt={u6c.get('prompt_tokens')} cached={u6c.get('cached_tokens')}")

print("== S7 流式（先答后删，尾帧嵌套回执）==")
sid7 = "smoke-mi-07-" + NONCE
st7, r7a = chat({"model": MODEL, "session_id": sid7,
                 "messages": msgs1, "max_tokens": 16, "temperature": 0})
m7b = msgs + [{"role": "user", "content": "summarize now"}]
text7, u7, mk7 = chat_stream({"model": MODEL, "session_id": sid7,
                              "messages": m7b, "max_tokens": 16,
                              "temperature": 0, "stream": True})
check("S7 流式有回答", bool(text7), text7[:80])
ptd7 = ((u7 or {}).get("prompt_tokens_details") or {})
check("S7 尾帧嵌套回执 > 0",
      (ptd7.get("cache_deleted_input_tokens") or 0) > 0, str(u7)[:300])
check("S7 尾帧 fresh 口径",
      (mk7 or {}).get("fresh") == ["3", "4.0"], str(mk7))

print("== S8 幂等（标记持续携带，重复重发不复活）==")
st, r8 = chat({"model": MODEL, "session_id": sid, "messages": msgs3,
               "max_tokens": 16, "temperature": 0})
u8 = (r8.get("usage") or {})
st, r8b = chat({"model": MODEL, "session_id": sid, "messages": msgs3,
                "max_tokens": 16, "temperature": 0})
u8b = (r8b.get("usage") or {})
check("S8 重发 prompt 保持压缩（不复活）",
      (u8b.get("prompt_tokens") or 0) == (u8.get("prompt_tokens") or 0)
      and (u8b.get("prompt_tokens") or 0) < (u2.get("prompt_tokens") or 0),
      f"s8={u8.get('prompt_tokens')} s8b={u8b.get('prompt_tokens')} "
      f"s2={u2.get('prompt_tokens')}")

print("== S9 摘要 = 普通消息（删除 + 摘要随行 → 下一轮摘要仍在）==")
sid9 = "smoke-mi-09-" + NONCE
st, r9a = chat({"model": MODEL, "session_id": sid9, "messages": msgs1,
                "max_tokens": 16, "temperature": 0})
m9b = msgs + [{"role": "user", "content": SUMMARY},
              {"role": "user", "content": "answer from the summary"}]
st, r9b = chat({"model": MODEL, "session_id": sid9, "messages": m9b,
                "max_tokens": 16, "temperature": 0})
u9b = (r9b.get("usage") or {})
ptd9b = (u9b.get("prompt_tokens_details") or {})
check("S9b 删除回执 > 0（摘要随行不影响删除）",
      (ptd9b.get("cache_deleted_input_tokens") or 0) > 0, str(u9b)[:300])
ans9 = (r9b.get("choices") or [{}])[0].get("message", {}).get("content") or ""
m9c = m9b + [{"role": "assistant", "content": ans9},
             {"role": "user", "content": "repeat the summary"}]
st, r9c = chat({"model": MODEL, "session_id": sid9, "messages": m9c,
                "max_tokens": 32, "temperature": 0})
u9c = (r9c.get("usage") or {})
check("S9c 下一轮压缩但仍含摘要（压缩量 < 全删量）",
      (u9c.get("prompt_tokens") or 0)
      < (u9b.get("prompt_tokens") or 0)
      - (ptd9b.get("cache_deleted_input_tokens") or 0) * 2 // 3
      + 100,
      f"s9b={u9b.get('prompt_tokens')} s9c={u9c.get('prompt_tokens')} "
      f"del={ptd9b.get('cache_deleted_input_tokens')}")
ans9c = ((r9c.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
check("S9c 摘要在上下文中生效（回答含 9311）", "9311" in ans9c,
      ans9c[:150])

print("== S10 批量：一轮两个 fresh（多段合并手术）==")
sid10 = "smoke-mi-10-" + NONCE
st, r10a = chat({"model": MODEL, "session_id": sid10,
                 "messages": msgs1, "max_tokens": 16, "temperature": 0})
st, r10b = chat({"model": MODEL, "session_id": sid10, "messages": msgs2,
                 "max_tokens": 16, "temperature": 0})
u10b = (r10b.get("usage") or {})
d10 = ((u10b.get("prompt_tokens_details") or {})
       .get("cache_deleted_input_tokens") or 0)
check("S10 两个 fresh 一次回执（回执 ≈ S2 同量级）",
      d10 > del_tok * 0.8, f"del={d10} vs s2={del_tok}")
check("S10 无 edit_errors（合并手术一次成功）",
      not u10b.get("edit_errors"), str(u10b.get("edit_errors"))[:300])

print(f"\nRESULT: {_PASSED} PASS / {_FAILED} FAIL")
sys.exit(1 if _FAILED else 0)
