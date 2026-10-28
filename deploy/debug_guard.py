# -*- coding: utf-8 -*-
"""追平守卫分叉定位：客户端侧重演 T2/T4 渲染 + 手术紧凑化。

复用服务端同款 materialize + tokenizer：
  T2 链 = tokenize(render(m2)) 删 B_STR span（服务端手术的逐字模拟）
  T4 本地态 = tokenize(render(m4, strip={'4'}))
  找 T4 本地态与 T2 链的首个分叉 token → 定位守卫拒绝的根因。
"""
import importlib.util
import json
import sys

_spec = importlib.util.spec_from_file_location(
    "ce_mat",
    "/workspace/invasive-cache-edit/overlay/vllm/vllm/entrypoints/openai/"
    "cache_edit/materialize.py")
mat = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mat)

from transformers import AutoTokenizer          # noqa: E402

TOK = AutoTokenizer.from_pretrained(
    "/models/Qwen3.6-27B", trust_remote_code=True)

A_STR = ("site manifest baseline record with indexed fields and "
         "per-site aggregates for the operations team. " * 130)
B_STR = "".join(
    f"terminal row {i:03d}: online status ok, load {'x' * 40}, "
    f"latency fine, uptime {'y' * 30}, session stable\n"
    for i in range(120))
C_STR = ("analysis context follows below for the operations team. "
         + "historical baseline metric and configuration record entry with "
         "indexed fields and per-site aggregates. " * 145)

base_msgs = [
    {"role": "system", "content": "You are a terse test assistant."},
    {"role": "user", "content": A_STR},
    {"role": "user", "content": "query terminals"},
    {"role": "assistant", "content": "running query", "tool_calls": [
        {"id": "call_001", "type": "function",
         "function": {"name": "query", "arguments": json.dumps({"k": "vip"})}}]},
    {"role": "tool", "tool_call_id": "call_001", "content": B_STR},
    {"role": "user", "content": C_STR},
]


def marked(msgs, positions):
    out = json.loads(json.dumps(msgs))
    for p in positions:
        out[int(p)]["cache_control"] = "delete"
    return out


def render(msgs, strip=None):
    m2, segs = mat.materialize(msgs, strip_positions=strip)
    text = TOK.apply_chat_template(
        m2, tokenize=False, add_generation_prompt=True,
        enable_thinking=False)
    return text, segs


# ---- T2：fresh '4'（渲染全文 → 删 span = 服务端手术逐字模拟）----
m_t2 = marked(base_msgs, ["4"]) + [{"role": "user", "content": "summarize"}]
text_t2, segs_t2 = render(m_t2)
ids_t2 = TOK.encode(text_t2, add_special_tokens=False)
seg4 = [s for s in segs_t2 if s["pos"] == "4"][0]
A_tok = TOK.encode(text_t2[:text_t2.find(seg4["text"], 1000)],
                   add_special_tokens=False)
B_tok = TOK.encode(seg4["text"], add_special_tokens=False)
rest_tok = TOK.encode(
    text_t2[text_t2.find(seg4["text"], 1000) + len(seg4["text"]):],
    add_special_tokens=False)
chain_t2 = A_tok + rest_tok            # 手术紧凑链（服务端 compact_ids）
print(f"T2 full={len(ids_t2)} seg4_chars={len(seg4['text'])} "
      f"compact_chain={len(chain_t2)}")

# ---- T4：carried '4'（本地态渲染，strip）----
m_t4 = marked(base_msgs, ["1", "4"]) + [
    {"role": "user", "content": "summarize"},
    {"role": "assistant", "content": "ok"},
    {"role": "user", "content": "what else"},
    {"role": "assistant", "content": "fine"},
    {"role": "user", "content": "final question"}]
text_t4, segs_t4 = render(m_t4, strip={"4"})
ids_t4 = TOK.encode(text_t4, add_special_tokens=False)
print(f"T4 local render={len(ids_t4)}  (strip '4', '1' 保留渲染)")

# ---- 守卫模拟：T4[:len(chain_t2)] == chain_t2 ? ----
seg_t4 = len(chain_t2)
head_t4 = ids_t4[:seg_t4]
if head_t4 == chain_t2:
    print("GUARD PASS: T4 local prefix == T2 compact chain")
else:
    diff_at = next(i for i, (x, y) in enumerate(zip(head_t4, chain_t2))
                   if x != y) if head_t4 != chain_t2 else -1
    print(f"GUARD FAIL: first diff at token {diff_at} "
          f"(len head={len(head_t4)}, chain={len(chain_t2)})")
    print(f"  T4  tokens[{max(0, diff_at-8)}:{diff_at+8}] = "
          f"{TOK.convert_ids_to_tokens(head_t4[max(0, diff_at-8):diff_at+8])}")
    print(f"  T2c tokens[{max(0, diff_at-8)}:{diff_at+8}] = "
          f"{TOK.convert_ids_to_tokens(chain_t2[max(0, diff_at-8):diff_at+8])}")
    print(f"  T4  text  around: {text_t4[max(0, diff_at*3-120):diff_at*3+60]!r}")
    # 全文比对：找字符级分叉
    full_t2c = TOK.decode(chain_t2)
    p = 0
    while p < min(len(full_t2c), len(text_t4)) and full_t2c[p] == text_t4[p]:
        p += 1
    print(f"  char-level divergence at {p}:")
    print(f"    T2c: {full_t2c[max(0, p-80):p+80]!r}")
    print(f"    T4 : {text_t4[max(0, p-80):p+80]!r}")
