# -*- coding: utf-8 -*-
"""账本数据实例演示：真实跑「注册 → 删除 → 漂移」，逐步 dump 两个账本。

会话（5 条消息，tool 消息下标 = 3）：
  [0] system   [1] user 提问   [2] assistant tool_call
  [3] tool BIG结果（打 cache_control: "delete"）   [4] user 总结一下

每步打印：
  - 共享账本原文（GET <ledger>:8930/ledger/<sid>）
  - 实例 A / B 的本地账本（GET /v1/cache/refs —— chain_tokens + deleted_local）
  - 引擎侧链规模（/v1/cache/inspect）
  - 本轮回执 cache_marks（三态分类）
最后客户端重演 chain 内容（materialize + tokenizer 同款口径），
把"链里到底装的 token"展示出来。
"""
import importlib.util as ilu
import json
import random
import string
import urllib.request

A, B, LEDGER = "http://localhost:8915", "http://localhost:8916", "http://localhost:8930"
MODEL = "qwen36-27b"
NONCE = "".join(random.choices(string.ascii_lowercase, k=6))
SID = f"demo-ledger-{NONCE}"


def chat(base, body):
    rq = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(rq, timeout=600) as r:
        return json.loads(r.read())


def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.loads(r.read())


def dump(step):
    print(f"\n{'=' * 62}\n【{step}】两个账本的当前内容  sid={SID}\n{'=' * 62}")
    print(f"共享账本（http 后端）原文 "
          f"GET {LEDGER}/ledger/{SID} →")
    print(f"  {json.dumps(get(f'{LEDGER}/ledger/{SID}'), ensure_ascii=False)}")
    for name, base in (("A", A), ("B", B)):
        r = get(f"{base}/v1/cache/refs?session_id={SID}")
        print(f"实例 {name} 本地账本（registry 内存 dict）:")
        print(f"  chain（token 数）: {r['chain_tokens']}")
        print(f"  deleted（位置集合）: {r['deleted_local']}")
        print(f"  对账 missing_locally: {r['missing_locally']}")


# ---- 会话数据（tool 结果 ~3.4K token，够 2+ 块让手术有对象）----
BIG = "".join(
    f"terminal row {i:03d}: online ok, load {'x' * 40}, "
    f"latency fine, uptime {'y' * 30}\n"
    for i in range(120))

msgs = [
    {"role": "system", "content": "你是简洁的测试助手。"},
    {"role": "user", "content": "查询终端状态"},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_001", "type": "function",
         "function": {"name": "query",
                      "arguments": json.dumps({"k": "vip"})}}]},
    {"role": "tool", "tool_call_id": "call_001", "content": BIG},
]

# ================= T1 → A：注册轮（不带标记） =================
print(f"\n######## T1 → 实例 A（注册轮，消息原样、无 cache_control）########")
r1 = chat(A, {"model": MODEL, "cache_edit_id": SID, "messages": msgs,
              "max_tokens": 8, "temperature": 0,
              "chat_template_kwargs": {"enable_thinking": False}})
u1 = r1["usage"]
print(f"回执: prompt_tokens={u1['prompt_tokens']}  "
      f"cache_marks={json.dumps(r1['cache_marks'], ensure_ascii=False)}")
dump("T1 后")

# ================= T2 → A：删除轮（tool 消息打标记，下标 3） =================
print(f"\n######## T2 → 实例 A（删除轮：消息[3] tool 结果打 cache_control 标记）########")
msgs_t2 = [dict(m) for m in msgs]
msgs_t2[3]["cache_control"] = "delete"          # ← 位置键 = "3"（消息下标）
msgs_t2.append({"role": "user", "content": "总结一下"})
r2 = chat(A, {"model": MODEL, "cache_edit_id": SID, "messages": msgs_t2,
              "max_tokens": 8, "temperature": 0,
              "chat_template_kwargs": {"enable_thinking": False}})
u2 = r2["usage"]
d2 = u2["prompt_tokens_details"]["cache_deleted_input_tokens"]
print(f"回执: prompt_tokens={u2['prompt_tokens']}（含被删内容，先答后删）")
print(f"      cache_deleted_input_tokens={d2}  deleted={u2['deleted']}")
print(f"      cache_marks={json.dumps(r2['cache_marks'], ensure_ascii=False)}")
dump("T2 后（fresh 已执行并写透账本）")

# ================= T3 → B：漂移轮（同会话路由到实例 B） =================
print(f"\n######## T3 → 实例 B（漂移：B 从没见过这个会话，标记原样携带）########")
ans2 = r2["choices"][0]["message"]["content"]
msgs_t3 = msgs_t2 + [{"role": "assistant", "content": ans2},
                     {"role": "user", "content": "还有什么"}]
r3 = chat(B, {"model": MODEL, "cache_edit_id": SID, "messages": msgs_t3,
              "max_tokens": 8, "temperature": 0,
              "chat_template_kwargs": {"enable_thinking": False}})
u3 = r3["usage"]
print(f"回执: prompt_tokens={u3['prompt_tokens']}（B 物化剥离了 BIG，零复活）")
print(f"      cache_deleted_input_tokens="
      f"{u3['prompt_tokens_details']['cache_deleted_input_tokens']}（carried 不计）")
print(f"      cache_marks={json.dumps(r3['cache_marks'], ensure_ascii=False)}")
dump("T3 后（B 从账本学到 '3' 已删；账本本身零写）")

# ================= chain 内容展示（客户端同口径重演） =================
print(f"\n{'=' * 62}\n【chain 到底装的是什么 token？】（materialize+tokenizer 同口径重演）\n{'=' * 62}")
_spec = ilu.spec_from_file_location(
    "mat", "/workspace/invasive-cache-edit/overlay/vllm/vllm/entrypoints/"
           "openai/cache_edit/materialize.py")
mat = ilu.module_from_spec(_spec)
_spec.loader.exec_module(mat)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/models/Qwen3.6-27B", trust_remote_code=True)

full, _ = mat.materialize(msgs_t2)                     # T2 实际渲染（含 BIG）
compact, _ = mat.materialize(msgs_t2, strip_positions={"3"})  # 术后紧凑链
t_full = tok.apply_chat_template(full, tokenize=False,
                                 add_generation_prompt=True,
                                 enable_thinking=False)
t_compact = tok.apply_chat_template(compact, tokenize=False,
                                    add_generation_prompt=True,
                                    enable_thinking=False)
ids_full = tok.encode(t_full, add_special_tokens=False)
ids_compact = tok.encode(t_compact, add_special_tokens=False)
print(f"T2 全量链（手术对象）  : {len(ids_full)} 个 token id")
print(f"  头 12 个 id : {ids_full[:12]}")
print(f"  解码开头    : {tok.decode(ids_full[:12])!r}")
print(f"T2 术后紧凑链（= A 的 chain）: {len(ids_compact)} 个 token id")
print(f"  头 12 个 id : {ids_compact[:12]}")
print(f"  解码开头    : {tok.decode(ids_compact[:12])!r}")
print(f"  （BIG 的 {d2} 个 token 已不在链中，消息壳保留）")
print(f"\n结论：本地账本的 chain = {len(ids_compact)} 个 int 的 list；"
      f"共享账本全文 = {{\"positions\": [\"3\"]}}")
