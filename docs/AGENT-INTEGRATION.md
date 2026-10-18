# Agent 侧集成指南（Cache Edit 插件 · 托管零契约 + 手动契约）

> 面向把删除能力接入真实 agent/网关的开发者。协议概念见
> [DESIGN-SIMPLE.md](DESIGN-SIMPLE.md) §6；接口字段见 [API-REFERENCE.md](API-REFERENCE.md)。
> **编辑操作唯一入口 = chat body 的 `cache_edits` 指令块**（独立编辑端点
> 已移除，见 API-REFERENCE §8 迁移映射）。
> **推荐新集成用托管形态（§1，零契约）**；手动契约（§2 起）为高级/兼容
> 形态——需要显式控制渲染文本或复用既有序列化管线时使用。
> **为什么契约长这样**：定位/修改/命中三大机制的推导见
> [DESIGN-DETAILED.md](DESIGN-DETAILED.md) §2——尤其 §2.3 命中机制解释了
> "为什么 1 token 不对齐就全崩"。
> 手动契约的参考客户端代码与测试基准（bench_lazy_delete.build_msgs →
> 插件 materialize 薄封装）语义**逐位一致**，可直接复制改造。

## 0. 前置条件

- serve 已运行且插件挂载：`curl -s http://<host>:8915/v1/cache/edit/health`
  → `{"ok":true,...}`（响应含 `tombstone_template` 等生效配置，删除轮
  预计算 marker 用——仅手动契约需要）
- agent 会话内 tool_result 携带唯一 `tool_use_id`
- （可选，BS 臂质量增强）为将来要删除的 tool_result 预生成摘要
  （≤100 字要点：结论数字 + 关键属性 + 时间范围）

## 1. 托管形态（server-managed-context，推荐 · 零契约）

```
① 每轮 chat：原始结构化 messages（tool_result/tool_use 块原样全量
   重发）+ session_id +（可选）body.tools——服务端自动序列化 + 打标
② 删除时：chat body 附 cache_edits（delete 指令，可带 tombstone/
   defer/flush）——与手动契约完全一致
③ 删除后：什么都不用做——继续原样全量重发，服务端按 tool_use_id
   块级替换被删段（墓碑回执文本 / 空壳）
```

参考客户端（~30 行，可直接复制）：

```python
"""managed_client.py — 托管形态参考客户端（零契约）。

服务端负责：序列化（含 tools 烘焙）/ 自动打标（occurrence v2）/
已删 tool_result 块替换。客户端只做一件事：原始消息全量重发 +
按需下发删除指令。字段协议见 API-REFERENCE §2b。
"""
import json, urllib.request

BASE = "http://localhost:8915"

def chat(session, messages, tools=None, delete=None,
         tombstone=True, max_tokens=2048):
    body = {"model": "qwen36-27b", "session_id": session,   # 托管触发字段
            "messages": messages, "temperature": 0, "max_tokens": max_tokens}
    if tools:
        body["tools"] = tools              # 服务端烘焙进 system
    if delete:
        body["cache_edits"] = [{"type": "delete",
                                "cache_reference": t} for t in delete]
        body["tombstone"] = tombstone      # 推荐开（防残影幻觉）
    req = urllib.request.Request(
        BASE + "/v1/chat/completions", json.dumps(body).encode(),
        {"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())

# agent 循环：history 即原始结构化消息（永不修剪）
# history = [{"role":"user","content":[{"type":"tool_result",
#              "tool_use_id":"toolu_01","content":<工具结果>}, ...]}, ...]
# r1 = chat("sess-1", history, tools=TOOLS)          # 自动打标
# r2 = chat("sess-1", history + [new_round], delete=["toolu_01"])
#     # 之后 history 里 toolu_01 块继续原样发——服务端替换，命中不断
```

边界：消息含未知块类型（vision 等）→ 400（当前托管路径仅
text / tool_result / tool_use）；会话 LRU 淘汰后替换停止（该会话
已删块按原文渲染——按 `CACHE_EDIT_MAX_SESSIONS` 规划容量）。

## 2. 手动契约形态（高级 / 兼容）

## 2.0 集成三步

```
① 每轮 chat：messages + cache_labels（段全文 + occurrence）
② 删除时：下一轮 chat 的 body 附 cache_edits（delete 指令，可带
   tombstone/defer/flush），messages 为删除/替换后形态
③ 删除后重发：被删段位置回填回执 tombstone_text、空壳保留、
   末条 user 消息尾部追加摘要段；之后摘要随历史，不再重复加
```

### 2.1 参考客户端（可直接复制）

```python
"""cache_edit_client.py — Cache Edit 协议参考客户端（手动契约）。

与 bench_lazy_delete.build_msgs（实测基准）语义逐位一致：
  - 标签 content 与渲染文本逐字一致（消息首段 lstrip / 末段 rstrip）
  - occurrence = 段自身位置之前全文出现次数 + 1（嵌套出现计入）
  - 删除轮：marker 按 health 生效模板本地预计算原位预置（D4，删除轮
    即全命中）；回执 tombstone_text 为权威文本，后续轮以回执回填
  - 重发：墓碑逐字回填、空消息壳保留、摘要尾部追加
"""
import json
import urllib.request

BASE = "http://localhost:8915"
SEP = "\x00"      # 消息边界分隔符（标签不可能跨消息匹配，等价模板标记隔断）
TOMB_TPL = None   # health 发布的生效墓碑模板（fetch_config 缓存）


def fetch_config():
    """启动时读 health：生效墓碑模板（marker 预计算）等。"""
    global TOMB_TPL
    with urllib.request.urlopen(BASE + "/v1/cache/edit/health",
                                timeout=10) as r:
        h = json.loads(r.read())
    TOMB_TPL = h.get("tombstone_template") or \
        "[tool_result {ref} 已删除，数据不可用]\n"
    return h


def marker_for(tid, summary=None):
    """本地预计算墓碑 marker（与回执对账；消息末段语境服务端会去尾 \n，
    建议 marker 后接说明文字规避该边缘）。"""
    if summary:
        tpl = ("[tool_result {ref} 已删除 | 摘要: {summary}] 以上为该查询"
               "结果删除时保留的要点；其余明细字段已不可用。如回答需要"
               "摘要之外的数据，请重新调用上方对应的 tool_call 获取最新"
               "结果，不要凭印象推断。\n")
        return tpl.replace("{ref}", tid).replace("{summary}", summary.strip())
    return TOMB_TPL.replace("{ref}", tid)


def _ser_tool_result(b):
    c = b.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(x.get("text", "") for x in c
                       if isinstance(x, dict) and x.get("type") == "text")
    return json.dumps(c, ensure_ascii=False)


def _ser_assistant(m):
    c = m.get("content")
    if isinstance(c, str):
        return c
    parts = []
    for b in c or []:
        t = b.get("type")
        if t == "text":
            parts.append(b.get("text", ""))
        elif t == "tool_use":
            raw = b.get("input")
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except Exception:
                args = raw
            parts.append("<tool_call>\n%s\n</tool_call>"
                         % json.dumps({"name": b.get("name"), "arguments": args},
                                      ensure_ascii=False))
    return "\n".join(p for p in parts if p)


def prepare_request(messages, deleted=None, tombstones=None,
                    summaries=None):
    """构造 (可发送 messages, cache_labels)。

    messages: OpenAI 风格；user 的 content 为块数组，tool_result 块含
              tool_use_id；assistant 可为字符串或块数组（自动序列化）
    deleted:  已删除 tid 集合（重发剔除/墓碑回填）
    tombstones: {tid: 墓碑文本}——预计算（删除轮）或回执（后续轮）文本
    summaries: {tid: 摘要}——仅在删除后第一次重发传入，之后勿再传
    """
    deleted, tomb = set(deleted or {}), tombstones or {}
    out, marks, seen = [], [], set()
    for m in messages:
        if m["role"] == "assistant":
            out.append({"role": "assistant", "content": _ser_assistant(m)})
            continue
        c = m.get("content")
        if m["role"] == "system":
            out.append({"role": "system", "content": c})
            continue
        if isinstance(c, str):
            out.append({"role": m["role"], "content": c + "\n"})
            continue
        segs, dropped = [], False
        for b in c or []:
            if b.get("type") == "tool_result":
                tid = b.get("tool_use_id")
                if tid in deleted:
                    dropped = True
                    if tid in tomb:            # 墓碑原位回填（逐字）
                        segs.append([tomb[tid], None])
                    continue
                segs.append([_ser_tool_result(b) + "\n", tid])
            elif b.get("type") == "text":
                segs.append([b.get("text", "") + "\n", None])
        # 首尾空白对齐渲染（chat template 会 strip 消息 content 首尾）
        while segs and not segs[0][0].strip():
            segs.pop(0)
        if segs:
            segs[0][0] = segs[0][0].lstrip()
        while segs and not segs[-1][0].strip():
            segs.pop()
        if segs:
            segs[-1][0] = segs[-1][0].rstrip()
        if segs:
            off = 0
            for txt, tid in segs:
                if tid and tid not in seen:
                    seen.add(tid)
                    marks.append((len(out), off, txt, tid))
                off += len(txt)
            out.append({"role": m["role"],
                        "content": "".join(t for t, _ in segs)})
        elif dropped:
            out.append({"role": m["role"], "content": ""})  # 空壳，勿跳过
    # occurrence v2：渲染全文出现序（与服务端 _find_occurrence 同为 pos+1 步进）
    full = SEP.join(x["content"] for x in out)
    base, acc = [], 0
    for x in out:
        base.append(acc)
        acc += len(x["content"]) + len(SEP)
    labels = []
    for mi, off, txt, tid in marks:
        own = base[mi] + off
        cnt, p = 0, full.find(txt)
        while 0 <= p < own:
            cnt += 1
            p = full.find(txt, p + 1)
        lb = {"cache_reference": tid, "content": txt}
        if cnt + 1 > 1:
            lb["occurrence"] = cnt + 1
        labels.append(lb)
    # 摘要尾段（新增 token 区，不碰链内对齐）
    if summaries:
        note = ("\n[已删除数据摘要] 以下要点来自本会话已清理的历史工具查询"
                "结果（原文已删除，明细不可用；如需摘要之外的数据，请重新"
                "调用对应 tool_call 获取）：\n"
                + "\n".join("- " + s for s in summaries.values()))
        if out and out[-1]["role"] == "user":
            out[-1]["content"] += note
        else:
            out.append({"role": "user", "content": note})
    return out, labels


def chat(messages, labels, sid, max_tokens=1024, stream=False,
         edits=None, tombstone=None, defer=None):
    body = {"messages": messages, "session_id": sid,
            "cache_labels": labels, "max_tokens": max_tokens,
            "temperature": 0}
    if edits:
        body["cache_edits"] = edits
    if tombstone is not None:
        body["tombstone"] = tombstone
    if defer is not None:
        body["defer"] = defer
    if stream:
        body["stream"] = True
        # 流式按 SSE 解析，略——与普通 OpenAI 流式一致
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def delete_inline(messages, labels, sid, tids, tombstone=True,
                  defer=False, summary=None, max_tokens=16):
    """内联删除（编辑唯一入口）：messages 为删除/替换后形态（墓碑时
    marker 已按模板预置——prepare_request 传 tombstones 预计算值），
    删除随本请求执行。返回 (resp, {tid: tombstone_text})。"""
    edits = [{"type": "delete", "cache_reference": t} for t in tids]
    if summary:
        for e, t in zip(edits, tids):
            e["summary"] = summary[t]
    resp = chat(messages, labels, sid, max_tokens=max_tokens,
                edits=edits, tombstone=tombstone, defer=defer)
    u = resp.get("usage", {})
    if u.get("edit_errors"):
        raise RuntimeError(u["edit_errors"])
    texts = {d["cache_reference"]: d.get("tombstone_text")
             for d in u.get("deleted", []) + u.get("deferred", [])}
    return resp, texts
```

### 2.2 典型 agent 循环接入

```python
history = [...]                       # agent 自己维护的原始会话结构
tomb, deleted, pending_summaries = {}, set(), {}

fetch_config()                        # 启动时取生效模板（marker 预计算）

def on_turn(user_msg, to_delete=None):
    """正常对话轮；to_delete 非空 = 本轮同时删除这些 tid（内联）。"""
    if to_delete:
        deleted |= set(to_delete)
        tomb.update({t: marker_for(t) for t in to_delete})  # 预计算预置
    msgs, labels = prepare_request(history, deleted, tomb)
    if to_delete:
        resp, texts = delete_inline(  # 删除随本轮请求执行
            msgs, labels, sid="sess-1", to_delete,
            tombstone=True, defer=False)
        tomb.update(texts)            # 回执权威文本覆盖预计算
        pending_summaries.update(...)  # 删除后第一次重发进入上下文
        return resp
    return chat(msgs, labels, sid="sess-1")
```

## 3. 契约清单（违反即 404 / 命中崩 0，全部有实测教训）

| # | 规则 | 违反后果（真实案例） |
|---|---|---|
| 1 | label content 与渲染文本**逐字一致**（首段 lstrip / 末段 rstrip） | 前导 `\n` 错借模板换行 → 链与重发差 1 token → B 臂命中 0% |
| 2 | occurrence 按**渲染全文出现序**（嵌套出现计入） | 前缀嵌套数据（截断/回显）→ 锚点整体错位 → not tracked 404 + 手术错靶 |
| 3 | 被删段重发 = 回执 `tombstone_text` **逐字**回填 | 自行改写墓碑文本 → 分叉 → 命中从该块清零 |
| 4 | 段全删的消息保留**空壳**（content=""） | 跳过空消息 → ask 序列与链分叉 → 命中崩到全重算水平 |
| 5 | 摘要只加一次（删除后第一次重发），之后随历史 | 重复追加 = 冗余 token（不致命，但浪费） |
| 6 | 删除轮 messages 已是删除/替换后形态（墓碑 marker 按 health 模板预置） | 删除轮与压缩链分叉 → 该轮后缀全重算 |

## 4. 错误处理

| 现象 | 含义 | 处理 |
|---|---|---|
| 400 content not found | 标签文本与渲染不一致 / occurrence 越界 | 检查契约 1、2；`tools_nest_dump.py` 定位 |
| 404 not tracked | ref 未注册 / 被先前手术丢弃（错锚征兆）| `GET /v1/cache/refs?session_id=` 查在册；跑数据预检（§5） |
| 409 already deleted | 重复删除 | 幂等忽略 |
| 409 ambiguous | 批次跨多条链 | 拆分调用 |
| 410 cache_edit_removed | 调用了已移除的独立编辑端点 | 迁移到内联（API-REFERENCE §8） |
| 删除 200 但下轮命中暴跌 | 重发与链分叉（契约 1/3/4/6 违反） | `tools_diag_align.py` 找首个分叉 token |

## 5. 上线前数据预检（对轨迹文件跑，无 NPU）

```bash
python3 -X utf8 tools_prefix_check.py <轨迹目录>   # 前缀嵌套（客户端须实现契约2）
python3 -X utf8 tools_dup_check.py <轨迹目录>      # 重复 tid / occurrence 错位 / 404 仿真
python3 -X utf8 tools_nest_dump.py <文件>          # 嵌套段落原文 dump + 锚定验证
```

## 6. 验收测试

```bash
# 冒烟（22 项协议检查：17 手动契约 + T7 托管组 5 项）
python3 -X utf8 test_serve_mode.py
# 三臂基准（你的数据；BS 臂需 abstract/<同名>.jsonl 摘要文件）
python3 -X utf8 tools_make_abstract.py --dataset <数据目录> --abstract-dir abstract
python3 -X utf8 bench_lazy_delete.py --dataset <数据目录> --arms A,B,BS \
    --port 8915 --out-dir results_check --abstract-dir abstract
python3 -X utf8 visualize_bench.py results_check
# 零契约影子（托管形态逐轮生成对比；--zero-contract 即 §1 客户端形态）
python3 -X utf8 agent_rhythm_shadow_test.py <数据目录> --base-url http://localhost:8915 \
    --abstract-dir abstract --out-dir results_shadow --zero-contract
# 物化位对齐（无 NPU：托管渲染 ≡ 手动契约渲染，逐字节）
python3 -X utf8 test_materialize_align.py <数据目录>
```

通过标准：0 错误、无 not tracked；B 臂命中 ≥96%（实测 98.9-99.9%）；
BS 臂 ≥93%（实测 96.3-96.8%）；B/BS 的 TTFT 与 A 同量级（0.5-1.5s）；
零契约影子 BS 命中与手动契约同级（.88 量级）。

## 7. FAQ

**Q：删除后模型还会"记得"被删数据吗？**
纯删除（B 臂）下 GDN 递推状态有残影，高重复数值可能被"回忆"出来（实测：
109 条失败记录被引用）。这是模型固有性质，prompt 压制无效。**必须用
墓碑（BT/BS）+ 摘要**：墓碑给出"数据不可用"信号，摘要给出合法出处，
回答内容完全跟随摘要（实测零编造）。

**Q：摘要什么时候进上下文？**
删除后的**第一次重发**，追加在当时末条 user 消息尾部（新 token 区）；
之后随历史自动重发。多次删除各自的摘要各自进入。

**Q：occurrence 什么时候 > 1？**
同一 tool_result 文本在 prompt 里出现多次时：完全相同的重复段（第 k 个
occurrence=k）；文本嵌在其他段内（嵌套出现也计数）。参考客户端已自动
计算，无需手工传。

**Q：能不能不传 cache_labels？**
能——用托管形态（§1）：发结构化消息（tool_result 块数组），服务端按
tool_use_id 自动打标，无 cache_labels 也能删。手动契约下不打标的段
无法删除。

**Q：serve 重启会怎样？**
账本经 WAL 自动重建（会话/链/标签/懒删除队列/替换记录——旧 WAL 无
mode 字段视为 pure）；引擎 KV 缓存清空，后续请求自然重新填充。删除
操作不需要重放。

---

相关文档：[DESIGN-SIMPLE.md](DESIGN-SIMPLE.md) · [DESIGN-DETAILED.md](DESIGN-DETAILED.md)
（含完整场景用例）· [API-REFERENCE.md](API-REFERENCE.md) · [LAZY-BENCH-GUIDE.md](LAZY-BENCH-GUIDE.md)（部署）
