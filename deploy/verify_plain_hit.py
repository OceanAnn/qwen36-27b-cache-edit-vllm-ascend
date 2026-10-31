#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""普通（原生）请求能否命中"删除 B 后的压缩链"——双场景验证 + 渲染对账。

问题（2026-10-30 用户验收）：
  1. 托管请求（带 session_id）发 ABCD —— 注册链；
  2. 托管请求标记删除 B —— 术后压缩，链剩 ACD；
  3. 此时发一个【普通请求】（无 session_id、无任何标记）内容恰为 ACD
     —— 应当命中吗？

  KV 前缀缓存按内容寻址、与请求形态无关——命中的唯一条件是：
  普通请求的原生模板渲染字节 == 托管压缩链字节。两个场景：

  场景 1（tool 形态，edit_bodies 语料）：B 是 tool 结果。qwen3_xml 方言
    （2026-10-31 迁移）起托管物化与原生模板逐字节一致：
    - 普通请求保留空 content 的 tool 消息（保壳——与手术后链同构）→
      渲染逐字节一致 → 命中压缩链全部完整块；
    - 普通请求整条丢弃 B 消息 → 差一个空 wrapper 壳 → 分叉于壳所在块
      （参考口径，不作为验收）。

  场景 2（纯文本形态，无 tool_calls）：B 是 user 消息 content parts 中
    的一个 text part（块级标记）。托管剥离该 part 后消息内容 = 其余
    parts 拼接，与客户端"去掉该段后的普通请求"渲染一致 → 可命中。

  观测口径：vLLM 原生 usage 不含 cached_tokens（prompt_tokens_details
  为 null）——普通请求的命中以【第 2 次重复请求的引擎前缀命中】与
  渲染对账共同判定；托管轮的命中直接读回执。

用法（容器内）：python3 verify_plain_hit.py [--base-url http://localhost:8915]
"""
import argparse
import json
import os
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BODIES = os.path.join(HERE, "edit_bodies")
BASE = "http://localhost:8915"
MODEL = "qwen36-27b"


def call(path, payload=None, timeout=600):
    url = BASE + path
    if payload is None:
        req = urllib.request.Request(url)
    else:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except Exception:
            return e.code, {}


def load(name):
    with open(os.path.join(BODIES, name), encoding="utf-8") as f:
        return json.load(f)


def chat(body):
    b = dict(body)
    b.pop("stream", None)
    b.pop("stream_options", None)
    return call("/v1/chat/completions", b)


def mrep(tag, st, r):
    u = r.get("usage") or {}
    ptd = u.get("prompt_tokens_details") or {}
    print(f"  {tag}: st={st} prompt={u.get('prompt_tokens')} "
          f"cached={u.get('cached_tokens', ptd.get('cached_tokens'))}")
    return u


def norm_for_template(msgs):
    """OpenAI 原始消息 → 模板可食形态（content None 去键；tool_calls
    .arguments JSON 串转 dict——vLLM 渲染前同款归一）。"""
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


def render_pair(tok, plain_msgs, managed_msgs, strip_pos):
    """原生渲染 vs 托管 strip 渲染 → (text_native, text_managed)。"""
    from vllm.entrypoints.openai.cache_edit import materialize
    kw = dict(tokenize=False, add_generation_prompt=True,
              enable_thinking=False)
    tn = tok.apply_chat_template(norm_for_template(plain_msgs), **kw)
    msgs_eff, _ = materialize.materialize(
        managed_msgs, tools=None, strip_positions=strip_pos)
    tm = tok.apply_chat_template(msgs_eff, **kw)
    return tn, tm


def diff_report(tag, tn, tm):
    ids_n = len(tn)
    ids_m = len(tm)
    d = next((i for i in range(min(len(tn), len(tm)))
              if tn[i] != tm[i]),
             None if len(tn) == len(tm) else min(len(tn), len(tm)))
    if d is None:
        print(f"  [{tag}] 渲染逐字节一致（{ids_n} chars）")
    else:
        print(f"  [{tag}] 首个分歧 @ char {d}")
        print(f"    原生: {tn[max(0, d-60):d+60]!r}")
        print(f"    托管: {tm[max(0, d-60):d+60]!r}")


def scene1_tool(tok):
    print("=" * 64)
    print("场景 1（tool 形态）：B = tool 结果，删除后普通 ACD 是否命中")
    print("=" * 64)
    t0b = load("t0_register.json")
    t1b = load("t1_delete.json")
    call("/v1/cache/reset", payload={})

    b0 = dict(t0b)
    b0["session_id"] = "s1-tool"
    st, r = chat(b0)
    mrep("1a 注册轮 ABC", st, r)

    b1 = dict(t1b)
    b1["session_id"] = "s1-tool"
    st, r = chat(b1)
    u = mrep("1b 删除轮（fresh 手术）", st, r)
    ptd = u.get("prompt_tokens_details") or {}
    print(f"      回执（嵌套）= {ptd.get('cache_deleted_input_tokens')} "
          f"顶层 = {u.get('cache_deleted_input_tokens')}（应为 None）")

    # 保壳口径（主验收）：普通请求保留空 content 的 tool 消息——
    # 与手术后链同构，渲染应逐字节一致
    shell_msgs = [dict(m) for m in t1b["messages"]]
    shell_msgs[3] = {"role": "tool",
                     "tool_call_id": t1b["messages"][3]["tool_call_id"],
                     "content": ""}
    plain = {"model": MODEL, "messages": shell_msgs,
             "max_tokens": 8, "temperature": 0,
             "chat_template_kwargs": {"enable_thinking": False}}
    st, r = chat(plain)
    mrep("1c 普通 ACD·保壳 第1次", st, r)
    st, r = chat(plain)
    mrep("1c 普通 ACD·保壳 第2次", st, r)
    print("      （原生 usage 不报 cached_tokens——命中性见下方对账）")

    tn, tm = render_pair(tok, shell_msgs, t1b["messages"], {"3"})
    print(f"      原生 {len(tn)} chars vs 托管压缩链 {len(tm)} chars")
    diff_report("tool 形态·保壳", tn, tm)

    # 参考口径：整条丢弃 B（客户端直接删消息）→ 差一个空 wrapper 壳
    drop_msgs = [m for i, m in enumerate(t1b["messages"]) if i != 3]
    plain_d = {"model": MODEL, "messages": drop_msgs,
               "max_tokens": 8, "temperature": 0,
               "chat_template_kwargs": {"enable_thinking": False}}
    st, r = chat(plain_d)
    mrep("1d 普通 ACD·整删（参考）", st, r)
    tn2, tm2 = render_pair(tok, drop_msgs, t1b["messages"], {"3"})
    diff_report("tool 形态·整删（参考，分叉于空壳所在块）", tn2, tm2)


def scene2_plain_parts(tok):
    print("=" * 64)
    print("场景 2（纯文本形态）：B = user parts 里的 text part，无 tool_calls")
    print("=" * 64)
    seg_a = "alpha 记录 000: 基线指标与逐站点聚合。\n" * 160      # ~1.3 块
    seg_b = "bravo 明细 000: 终端行数据负载与延迟观测。\n" * 160   # 被删段 ~1.3 块
    seg_c = "charlie 摘要 000: 关键结论与告警清单。\n" * 60        # ~0.5 块
    msgs = [
        {"role": "system", "content": "你是简洁的测试助手。"},
        {"role": "user", "content": seg_a},
        {"role": "user", "content": [
            {"type": "text", "text": seg_b,
             "cache_control": {"type": "delete"}},
            {"type": "text", "text": seg_c}]},
        {"role": "user", "content": "总结一下"},
    ]
    plain_msgs = [
        {"role": "system", "content": "你是简洁的测试助手。"},
        {"role": "user", "content": seg_a},
        {"role": "user", "content": seg_c},
        {"role": "user", "content": "总结一下"},
    ]
    call("/v1/cache/reset", payload={})

    b0 = {"model": MODEL, "session_id": "s2-parts",
          "messages": msgs, "max_tokens": 8, "temperature": 0,
          "chat_template_kwargs": {"enable_thinking": False}}
    st, r = chat(b0)
    u0 = mrep("2a 注册轮 ABCD", st, r)

    b1 = {"model": MODEL, "session_id": "s2-parts",
          "messages": msgs, "max_tokens": 8, "temperature": 0,
          "chat_template_kwargs": {"enable_thinking": False}}
    st, r = chat(b1)
    u1 = mrep("2b 删除轮（标记 B part）", st, r)
    ptd = u1.get("prompt_tokens_details") or {}
    print(f"      回执（嵌套）= {ptd.get('cache_deleted_input_tokens')} "
          f"deleted={u1.get('deleted')}")

    plain = {"model": MODEL, "messages": plain_msgs,
             "max_tokens": 8, "temperature": 0,
             "chat_template_kwargs": {"enable_thinking": False}}
    # 判定（铁证）：普通请求前后 hash_map 差分——不涨 = 复用压缩链块
    # = 命中压缩链全部完整块（原生 usage 不报 cached_tokens，故用差分）
    st, insp0 = call("/v1/cache/inspect")
    st, r = chat(plain)
    up1 = mrep("2c 普通 ACD 第1次", st, r)
    st, insp1 = call("/v1/cache/inspect")
    st, r = chat(plain)
    up2 = mrep("2c 普通 ACD 第2次", st, r)
    st, insp2 = call("/v1/cache/inspect")
    h0 = (insp0.get("engine") or {}).get("hash_map_size")
    h1 = (insp1.get("engine") or {}).get("hash_map_size")
    h2 = (insp2.get("engine") or {}).get("hash_map_size")
    verdict = ("命中 ✓（hash_map 不涨，普通请求复用压缩链块）"
               if h0 == h1 == h2 else
               f"未命中（hash_map {h0}→{h1}→{h2}，注册了新块）")
    print(f"      判定: {verdict}")

    # 判定：普通请求是否与压缩链同内容 → 看第 2 次是否命中第 1 次
    # （原生 usage 无 cached_tokens，用引擎 inspect 的全局 hash_map/
    #  free 变化 + 渲染对账交叉验证）
    tn, tm = render_pair(tok, plain_msgs, msgs, {"2.0"})
    print(f"      原生 {len(tn)} chars / 托管压缩链 {len(tm)} chars")
    diff_report("纯文本形态", tn, tm)
    st, insp = call("/v1/cache/inspect")
    eng = insp.get("engine") or {}
    print(f"      引擎 hash_map={eng.get('hash_map_size')} "
          f"free={eng.get('free_blocks')}")


def main():
    global BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=BASE)
    args = ap.parse_args()
    BASE = args.base_url

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        "/models/Qwen3.6-27B", trust_remote_code=True)

    scene1_tool(tok)
    print()
    scene2_plain_parts(tok)


if __name__ == "__main__":
    main()
