#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""原生模板 vs 托管物化：删除工具调用后的逐 token 对照（CPU 即可，无需 serve）。

三个渲染体、两两对照：
  [1] 物化·完整（ABCD）        —— 删除前，KV 链的原始内容
  [2] 物化·压缩链（ACD）       —— 删除手术后 KV 链实际剩下的内容
  [3] 原生模板（同逻辑 ACD）   —— 普通请求（无 session_id）会渲染出的内容

对照 1：[1] vs [2] —— 手术删掉的正是 B 的 token（删除机制保真性）；
对照 2：[2] vs [3] —— 压缩链与原生渲染逐 token 分歧在哪（跨管线命中性）。
外加真实语料（edit_bodies，块=1536）的数字版结论。

用法（容器内）：python3 diag_render_diff.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------- 小例子（可读版） ----------------
SMALL = [
    {"role": "system", "content": "你是助手。"},
    {"role": "user", "content": "查天气"},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function",
         "function": {"name": "weather",
                      "arguments": "{\"city\": \"北京\"}"}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "晴，25度",
     "cache_control": {"type": "delete"}},
    {"role": "user", "content": "总结一下"},
]
TOOL_MSG_IDX = 3                      # 被删除的 B = tool 消息（下标 3）

TOOLS = [{"type": "function", "function": {
    "name": "weather", "description": "查询天气",
    "parameters": {"type": "object",
                   "properties": {"city": {"type": "string"}}}}}]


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


def main():
    from transformers import AutoTokenizer
    from vllm.entrypoints.openai.cache_edit import materialize

    tok = AutoTokenizer.from_pretrained(
        "/models/Qwen3.6-27B", trust_remote_code=True)
    kw = dict(tokenize=False, add_generation_prompt=True,
              enable_thinking=False)
    enc = lambda t: tok.encode(t, add_special_tokens=False)
    toks = lambda ids: [repr(tok.decode([i])) for i in ids]

    # [1] 物化·完整（ABCD）
    eff_full, segs = materialize.materialize(SMALL, tools=TOOLS)
    text_full = tok.apply_chat_template(eff_full, **kw)
    ids_full = enc(text_full)

    # [2] 物化·压缩链（ACD，strip B）
    eff_comp, _ = materialize.materialize(
        SMALL, tools=TOOLS, strip_positions={str(TOOL_MSG_IDX)})
    text_comp = tok.apply_chat_template(eff_comp, **kw)
    ids_comp = enc(text_comp)

    # [3] 原生模板（同逻辑 ACD：B 保壳——保留空 content 的 tool 消息；
    #     手术后的 KV 链与普通请求渲染必须逐字节一致——qwen3_xml 验收）
    plain_msgs = [dict(m) for m in SMALL]
    plain_msgs[TOOL_MSG_IDX] = {
        "role": "tool", "tool_call_id": SMALL[TOOL_MSG_IDX]["tool_call_id"],
        "content": ""}
    text_native = tok.apply_chat_template(
        norm_for_template(plain_msgs), tools=TOOLS, **kw)
    ids_native = enc(text_native)

    # [3b] 原生模板（B 整条丢弃——客户端若直接删消息会渲染成什么样；
    #      与压缩链差一个空壳块，仅参考）
    plain_drop = [m for i, m in enumerate(SMALL) if i != TOOL_MSG_IDX]
    text_drop = tok.apply_chat_template(
        norm_for_template(plain_drop), tools=TOOLS, **kw)
    ids_drop = enc(text_drop)

    # B 段独立编码（被删内容的 token）
    b_text = SMALL[TOOL_MSG_IDX]["content"]
    ids_b = enc(b_text)

    def dump(title, text, ids):
        print(f"--- {title}（{len(text)} chars / {len(ids)} tokens） ---")
        print(text)
        print()

    print("=" * 70)
    print("小例子：A=system+提问+工具调用  B=tool结果  C=总结  D=（同消息）")
    print("=" * 70)
    dump("[1] 物化·完整渲染 ABCD（删除前的链）", text_full, ids_full)
    print(f"    被删 B 段 token（{len(ids_b)} 个，手术将从链中移除）：")
    print(f"    {toks(ids_b)}")
    print()
    dump("[2] 物化·压缩链 ACD（手术后 KV 里实际剩下的）", text_comp, ids_comp)
    dump("[3] 原生模板渲染 ACD（普通请求会渲染成的样子）",
         text_native, ids_native)

    # 对照 1：[1] vs [2]
    print("=" * 70)
    print("对照 1：[1] 完整 vs [2] 压缩链 —— 删除的保真性")
    n = min(len(ids_full), len(ids_comp))
    pre = next((i for i in range(n) if ids_full[i] != ids_comp[i]), n)
    suf = 0
    while (suf < n - pre and
           ids_full[len(ids_full) - 1 - suf] == ids_comp[len(ids_comp) - 1 - suf]):
        suf += 1
    print(f"  共同前缀 {pre} tok + 共同后缀 {suf} tok；"
          f"中间被移除 {len(ids_full) - len(ids_comp)} tok ≈ B 段"
          f"（{len(ids_b)}）——删除保真：仅 B 的内容消失，其余逐字节不动")

    # 对照 2：[2] vs [3] —— 压缩链与原生渲染逐 token 分歧在哪（跨管线命中性）。
    # 验收口径：保壳语义下 [2] ≡ [3]（逐字节一致）；[3b] 整条丢弃仅参考。
    print()
    print("=" * 70)
    print("对照 2：[2] 压缩链 vs [3] 原生渲染（B 保壳）—— 跨管线命中性")
    n2 = min(len(ids_comp), len(ids_native))
    d = next((i for i in range(n2) if ids_comp[i] != ids_native[i]), n2)
    print(f"  共同前缀：{d} token；分歧点后首个 8 token 对照：")
    print(f"  {'idx':>4}  {'[2]物化压缩链':<26}  {'[3]原生模板':<26}  同?")
    t_c, t_n = toks(ids_comp), toks(ids_native)
    for i in range(max(0, d - 2), min(n2, d + 8)):
        same = "✓" if i < d else ("✗" if i == d else "")
        print(f"  {i:>4}  {t_c[i]:<26}  {t_n[i]:<26}  {same}")
    ok = (ids_comp == ids_native)
    print(f"  验收：压缩链 ≡ 原生保壳渲染 → "
          f"{'PASS（逐字节一致）' if ok else 'FAIL（见上方分歧点）'}")
    nd = min(len(ids_comp), len(ids_drop))
    dd = next((i for i in range(nd) if ids_comp[i] != ids_drop[i]), nd)
    print(f"  参考：[3b] B 整条丢弃 → 共同前缀 {dd} token（差一个空壳）")

    # ---------------- 真实语料（数字版） ----------------
    print()
    print("=" * 70)
    print("真实语料（deploy/edit_bodies/t1_delete.json，块=1536）")
    print("=" * 70)
    with open(os.path.join(HERE, "edit_bodies", "t1_delete.json"),
              encoding="utf-8") as f:
        t1 = json.load(f)
    eff_f, _ = materialize.materialize(t1["messages"], tools=None)
    t_f = tok.apply_chat_template(eff_f, **kw)
    i_f = enc(t_f)
    eff_c, segs_c = materialize.materialize(
        t1["messages"], tools=None, strip_positions={"3"})
    t_c2 = tok.apply_chat_template(eff_c, **kw)
    i_c2 = enc(t_c2)
    # 原生·保壳（空 content 的 tool 消息——验收必须与压缩链逐字节一致）
    msgs_shell = [dict(m) for m in t1["messages"]]
    msgs_shell[3] = {"role": "tool",
                     "tool_call_id": t1["messages"][3]["tool_call_id"],
                     "content": ""}
    t_n2 = tok.apply_chat_template(norm_for_template(msgs_shell), **kw)
    i_n2 = enc(t_n2)
    n3 = min(len(i_c2), len(i_n2))
    d3 = next((i for i in range(n3) if i_c2[i] != i_n2[i]), n3)
    print(f"  物化·完整 ABCD : {len(i_f)} tokens")
    print(f"  物化·压缩链 ACD: {len(i_c2)} tokens（删除 {len(i_f)-len(i_c2)}）")
    print(f"  原生·渲染 ACD  : {len(i_n2)} tokens")
    ok3 = (i_c2 == i_n2)
    print(f"  [2]vs[3] 共同前缀 {d3} token → 可命中完整块 {d3 // 1536}"
          f"（{d3 % 1536} token 不足一块）")
    print(f"  验收：压缩链 ≡ 原生保壳渲染 → "
          f"{'PASS（逐字节一致）' if ok3 else 'FAIL'}")


if __name__ == "__main__":
    main()
