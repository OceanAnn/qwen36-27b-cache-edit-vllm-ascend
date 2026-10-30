# [RETIRED 2026-10-30] v1 契约（cache_labels/cache_edits/tombstone/defer）冒烟——契约 v2（plugin-port-v2）下已退役。
替换：/workspace/invasive-cache-edit/deploy/test_openai_contract.py（45 项，双形态自识别）。
# ——以下原内容保留作历史参考，勿在 v2 部署上运行。
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""serve 模式冒烟测试：验证 vllm serve + 插件的 cache edit 全链路。

前置：bash run_vllm_serve.sh 已启动且 /v1/cache/edit/health ok。

覆盖（inline-only 协议：编辑操作唯一入口 = chat body 的 cache_edits）：
  T1 原生接口透传：无扩展字段的 /v1/chat/completions 走原生路径
  T2 打标 chat（cache_labels）+ 前缀命中（第二轮 cached>0）
  T3 内联删除（cache_edits）+ 下一轮命中压缩链
  T4 内联删除 toolu_b + 重复删除 409 + inspect 审计
  T4b 410 Gone 桩（独立编辑端点已移除，返回迁移指引）
  T4c 内联 defer 入队 + flush 指令结算（懒删除内联化）
  T5 /v1/cache/edit/health / verify（debug 端点可用）
  T6 内联墓碑删除（marker 按 health 模板预计算）+ 替换重发命中
  T7 托管路径（server-managed-context）：结构化消息零契约——
     自动打标（无 cache_labels）/ 墓碑删除后全量重发不复活且命中 /
     被删数据不可见 / defer+flush 托管口径 / refs 可观测 mode
"""
import json
import os
import sys
import time
import urllib.request

BASE = f"http://localhost:{os.environ.get('BENCH_PORT', '8000')}"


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
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except Exception:
            return e.code, {}


PASS, FAIL = [], []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def chat(messages, **extra):
    body = {"model": "qwen36-27b", "messages": messages, "max_tokens": 64,
            "temperature": 0}
    body.update(extra)
    return call("/v1/chat/completions", body)


def main():
    print("== T0 health ==")
    st, h = call("/v1/cache/edit/health")
    check("health", st == 200 and h.get("ok"), json.dumps(h)[:100])
    if not h.get("ok"):
        sys.exit(1)
    # worker 布局探针输出（跨环境部署诊断：手术索引数学按 vllm-ascend
    # 0.23 pip 构建硬编码，源码 nightly 布局可能不同）
    wk = h.get("workers")
    if isinstance(wk, list) and wk:
        print(f"  [T0] worker kv_caches 布局（rank0）: "
              f"{json.dumps(wk[0].get('kv_caches'), ensure_ascii=False)[:300]}",
              flush=True)
    elif wk is not None:
        print(f"  [T0] worker probe 不可用: {json.dumps(wk)[:200]}", flush=True)

    # T0 顺带取生效墓碑模板（T6 客户端预计算 marker 用，D4）
    tomb_tpl = h.get("tombstone_template") or \
        "[tool_result {ref} 已删除，数据不可用]\n"

    print("== T1 原生接口透传（无扩展字段）==")
    st, r = chat([{"role": "user",
                   "content": "1+1等于几？只回答数字。"}], max_tokens=16)
    ok = (st == 200 and r.get("choices")
          and "cache_deleted_input_tokens" not in r.get("usage", {}))
    check("native chat passthrough", ok,
          f"st={st} reply={r.get('choices', [{}])[0].get('message', {}).get('content', '')[:30]!r}")

    print("== T2 打标 chat + 前缀命中 ==")
    # ⚠ 标签 content 必须含尾随分隔符——删除 span 后剩余文本与客户端
    # 重发的（去掉了已删 tool_result 的）messages 逐字对齐，前缀才能命中
    seg1 = ("[tool result A] 区域销售明细行 " * 300 +
            "aggregate: 华东 7,460.1 万 (rank 1)\n")
    seg2 = "[tool result B] 区域成本明细行 " * 250 + "aggregate: 西南 38.5%\n"
    st, r1 = chat(
        [{"role": "user", "content": seg1 + seg2 +
          "\n数据入库。简短确认。"}],
        cache_labels=[{"cache_reference": "toolu_a", "content": seg1},
                      {"cache_reference": "toolu_b", "content": seg2}])
    check("labeled chat T1", st == 200 and
          r1["usage"].get("cache_deleted_input_tokens") == 0,
          f"st={st} labels={r1.get('cache_labels_registered')}")
    st, r2 = chat(
        [{"role": "user", "content": seg1 + seg2 +
          "\n数据入库。简短确认。"},
         {"role": "assistant",
          "content": r1["choices"][0]["message"]["content"]},
         {"role": "user", "content": "销售最高的区域？"}],
        cache_labels=[{"cache_reference": "toolu_a", "content": seg1},
                      {"cache_reference": "toolu_b", "content": seg2}])
    check("second turn prefix hit", st == 200 and
          r2["usage"]["cached_tokens"] > 0,
          f"cached={r2['usage'].get('cached_tokens')}/"
          f"{r2['usage'].get('prompt_tokens')}")

    print("== T3 内联删除（删 toolu_a）+ 压缩链命中 ==")
    # 删除 seg1 后客户端重发：content 恰为 seg2 起头（与压缩链逐字对齐）
    st, r3 = chat(
        [{"role": "user", "content": seg2 +
          "\n数据入库。简短确认。"},                       # toolu_a 已从客户端上下文移除
         {"role": "assistant", "content": "已确认。"},
         {"role": "user", "content": "成本毛利率最高的区域？"}],
        cache_labels=[{"cache_reference": "toolu_b", "content": seg2}],
        cache_edits=[{"type": "delete", "cache_reference": "toolu_a"}])
    u = r3.get("usage", {})
    check("inline delete + next hit", st == 200 and
          u.get("cache_deleted_input_tokens", 0) > 0 and
          u.get("cached_tokens", 0) > 0,
          f"deleted={u.get('cache_deleted_input_tokens')} "
          f"cached={u.get('cached_tokens')}/{u.get('prompt_tokens')} "
          f"receipt={u.get('deleted')}")

    print("== T4 内联删除 toolu_b + inspect 审计 ==")
    st, r4 = chat(
        [{"role": "user", "content": "数据入库完成。简短确认。"}],
        cache_edits=[{"type": "delete", "cache_reference": "toolu_b"}],
        max_tokens=16)
    u4 = r4.get("usage", {})
    check("inline delete toolu_b", st == 200 and
          u4.get("cache_deleted_input_tokens", 0) > 0,
          f"st={st} deleted={u4.get('cache_deleted_input_tokens')} "
          f"receipt={u4.get('deleted')}")
    st, r5 = chat(
        [{"role": "user", "content": "数据入库完成。简短确认。"}],
        cache_edits=[{"type": "delete", "cache_reference": "toolu_b"}],
        max_tokens=16)
    check("re-delete -> 409", st == 409, f"st={st}")
    st, ins = call("/v1/cache/inspect")
    check("inspect", st == 200 and ins.get("engine", {}).get("status") == "ok",
          f"chains={len(ins.get('registry_chains', []))} "
          f"deleted={ins.get('known_deleted')}")

    print("== T4b 410 Gone 桩（独立编辑端点已移除）==")
    st, r410 = call("/v1/cache_edits", {"edits": []})
    check("removed /v1/cache_edits -> 410", st == 410 and
          (r410.get("error") or {}).get("type") == "cache_edit_removed",
          f"st={st} {json.dumps(r410)[:120]}")
    st, r410f = call("/v1/cache_edits/flush", {})
    check("removed /v1/cache_edits/flush -> 410", st == 410 and
          (r410f.get("error") or {}).get("type") == "cache_edit_removed",
          f"st={st}")

    print("== T4c 内联 defer 入队 + flush 指令结算 ==")
    seg_e = "[tool result E] 明细行 " * 200 + "aggregate: e 123\n"
    seg_f = "[tool result F] 明细行 " * 180 + "aggregate: f 456\n"
    st, r1l = chat(
        [{"role": "user", "content": seg_e + seg_f + "\n数据入库。简短确认。"}],
        cache_labels=[{"cache_reference": "toolu_e", "content": seg_e},
                      {"cache_reference": "toolu_f", "content": seg_f}],
        session_id="lazy", max_tokens=16)
    check("lazy labeled chat", st == 200,
          f"st={st} labels={r1l.get('cache_labels_registered')}")
    # 请求级 defer=true（不依赖进程级 CACHE_EDIT_LAZY_DELETE 配置）：
    # 入队不手术，回执 deferred[] 明细
    st, r2l = chat(
        [{"role": "user", "content": seg_f + "\n数据入库。简短确认。"}],
        cache_edits=[{"type": "delete", "cache_reference": "toolu_e"}],
        defer=True, session_id="lazy", max_tokens=16)
    u2l = r2l.get("usage", {})
    check("inline defer enqueue", st == 200 and
          u2l.get("deferred") and u2l.get("deferred_total_tokens", 0) > 0 and
          not u2l.get("deleted"),
          f"st={st} deferred={u2l.get('deferred_total_tokens')} "
          f"detail={u2l.get('deferred')}")
    # flush 指令结算（纯 flush 搭载最小生成）
    st, r3l = chat(
        [{"role": "user", "content": "继续。"}],
        cache_edits=[{"type": "flush"}],
        session_id="lazy", max_tokens=1)
    u3l = r3l.get("usage", {})
    check("inline flush directive", st == 200 and
          u3l.get("flushed") and u3l.get("flushed_total_tokens", 0) > 0 and
          not u3l.get("deferred") and not u3l.get("edit_errors"),
          f"st={st} flushed={u3l.get('flushed_total_tokens')} "
          f"errors={u3l.get('edit_errors')}")

    print("== T5 verify（debug）==")
    st, v = call("/v1/cache/verify", {"text": "刚才讨论了什么？",
                                      "max_tokens": 64})
    check("verify A/B", st == 200 and v.get("A", {}).get("cached_tokens", 0) > 0
          and v.get("B", {}).get("cached_tokens") == 0,
          f"A cached={v.get('A', {}).get('cached_tokens')} "
          f"B cached={v.get('B', {}).get('cached_tokens')} "
          f"match={v.get('char_match')}")

    print("== T6 内联墓碑删除（tombstone）+ 替换重发命中 ==")
    # 独立会话隔离；两段打标 → 内联 tombstone 删 toolu_c。marker 按 health
    # 发布的生效模板本地预计算（D4，非消息末段语境无去尾修正）——删除轮
    # 即与替换链对齐；回执 tombstone_text 与预计算逐字对账（单一事实源）
    seg_c = "[tool result C] 在线终端明细行 " * 260 + "aggregate: online 68722\n"
    seg_d = "[tool result D] 离线终端明细行 " * 240 + "aggregate: offline 1218445\n"
    st, r1 = chat(
        [{"role": "user", "content": seg_c + seg_d + "\n数据入库。简短确认。"}],
        cache_labels=[{"cache_reference": "toolu_c", "content": seg_c},
                      {"cache_reference": "toolu_d", "content": seg_d}],
        session_id="tomb")
    check("tombstone labeled chat", st == 200 and
          r1["usage"].get("cache_deleted_input_tokens") == 0,
          f"st={st} labels={r1.get('cache_labels_registered')}")
    marker = tomb_tpl.replace("{ref}", "toolu_c")
    st, d1 = chat(
        [{"role": "user", "content": marker + seg_d + "\n数据入库。简短确认。"},
         {"role": "assistant", "content": "已确认。"},
         {"role": "user", "content": "离线终端数是多少？只回答数字。"}],
        cache_labels=[{"cache_reference": "toolu_d", "content": seg_d}],
        cache_edits=[{"type": "delete", "cache_reference": "toolu_c"}],
        tombstone=True, session_id="tomb")
    u1 = d1.get("usage", {})
    ds = u1.get("deleted") or []
    tomb_text = (ds[0].get("tombstone_text") if ds else "") or ""
    check("inline tombstone delete + receipt text", st == 200 and
          u1.get("cache_deleted_input_tokens", 0) > 0 and
          "toolu_c" in tomb_text and tomb_text == marker,
          f"st={st} deleted={u1.get('cache_deleted_input_tokens')} "
          f"text={tomb_text!r} pre={marker!r}")
    # 替换重发（回执文本逐字）→ 命中替换链
    st, r2 = chat(
        [{"role": "user", "content": tomb_text + seg_d + "\n数据入库。简短确认。"},
         {"role": "assistant", "content": "已确认。"},
         {"role": "user", "content": "在线终端数减去零还是多少？只回答数字。"}],
        cache_labels=[{"cache_reference": "toolu_d", "content": seg_d}],
        session_id="tomb")
    u2 = r2.get("usage", {})
    check("tombstone replace-resend hit", st == 200 and
          u2.get("cached_tokens", 0) > 0,
          f"st={st} cached={u2.get('cached_tokens')}/"
          f"{u2.get('prompt_tokens')}")

    print("== T7 托管路径（server-managed-context 零契约）==")
    # 客户端只发结构化消息（tool_result 块带 tool_use_id）+ 删除指令：
    # 无 cache_labels、不修剪、全量重发——物化/打标/替换全在服务端。
    # seg_m1 含特征数字 9302571（被删后不可见断言用）。
    # 会话 id 加运行后缀：托管自动打标跳过已删 ref（不重复注册），
    # 固定会话名在重跑（serve 不重启）时会被上轮 deleted 记录污染
    run7 = str(int(time.time()) % 1000000)
    sid_mgd, sid_mgd2 = f"mgd-{run7}", f"mgd2-{run7}"
    seg_m1 = ("[managed M1] 认证失败明细行，特征数字 9302571。 "
              * 120 + "aggregate: m1 汇总完成\n")
    seg_m2 = "[managed M2] 在线终端明细行 " * 220 + "aggregate: m2 汇总\n"
    tools_demo = [{"type": "function",
                   "function": {"name": "query",
                                "parameters": {"type": "object"}}}]

    def mgd_msgs(upto_users):
        """托管形态消息：system + 结构化 user/assistant 全量历史。"""
        hist = [
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_m1",
                 "content": seg_m1},
                {"type": "tool_result", "tool_use_id": "toolu_m2",
                 "content": seg_m2},
                {"type": "text", "text": "数据入库。简短确认。"}]},
            {"role": "assistant", "content": "已确认。"},
        ][:upto_users]
        return ([{"role": "system", "content": "托管测试 system。"}] + hist)

    # T7a 自动打标：结构化消息（无 cache_labels）→ 自动注册
    st, r7a = chat(mgd_msgs(1), session_id=sid_mgd, tools=tools_demo,
                   max_tokens=8)
    st7, refs7 = call("/v1/cache/refs?session_id=" + sid_mgd)
    reg7 = (refs7.get("registered") or {})
    check("managed auto-label（无 cache_labels 自动注册）",
          st == 200 and st7 == 200
          and set(reg7) >= {"toolu_m1", "toolu_m2"},
          f"st={st} registered={sorted(reg7)}")

    # T7b 托管墓碑删除：全量重发（含原始 toolu_m1 块）+ 删除指令 →
    # 服务端替换为墓碑 → 本轮即命中压缩链；回执含 tombstone_text
    st, r7b = chat(
        mgd_msgs(2) + [{"role": "user",
                        "content": "M2 的 aggregate 是多少？"}],
        session_id=sid_mgd, tools=tools_demo,
        cache_edits=[{"type": "delete", "cache_reference": "toolu_m1"}],
        tombstone=True, max_tokens=32)
    u7b = r7b.get("usage", {})
    d7b = (u7b.get("deleted") or [{}])[0]
    check("managed tombstone delete（全量重发即对齐）", st == 200 and
          u7b.get("cache_deleted_input_tokens", 0) > 0
          and "toolu_m1" in (d7b.get("tombstone_text") or "")
          and u7b.get("cached_tokens", 0) > 0,
          f"st={st} deleted={u7b.get('cache_deleted_input_tokens')} "
          f"cached={u7b.get('cached_tokens')}/{u7b.get('prompt_tokens')}")

    # T7c 删除后再全量重发：被删块原样发送 → 服务端替换 → 不复活且命中
    st, r7c = chat(
        mgd_msgs(2) + [{"role": "user",
                        "content": "M1 结果里提到的特征数字是多少？"
                                   "如数据不可用请明确说明。"}],
        session_id=sid_mgd, tools=tools_demo, max_tokens=64)
    u7c = r7c.get("usage", {})
    ans7c = (r7c.get("choices") or [{}])[0].get("message", {}).get(
        "content", "") or ""
    check("managed resend：被删数据不可见 + 命中", st == 200 and
          u7c.get("cached_tokens", 0) > 0 and "9302571" not in ans7c,
          f"st={st} cached={u7c.get('cached_tokens')}/"
          f"{u7c.get('prompt_tokens')} ans={ans7c[:60]!r}")

    # T7d refs 可观测：mode/tombstone_text
    st, refs7d = call("/v1/cache/refs?session_id=" + sid_mgd)
    del7 = (refs7d.get("deleted") or {}).get("toolu_m1") or {}
    check("managed refs mode/tombstone_text", st == 200 and
          del7.get("mode") == "tombstone"
          and "toolu_m1" in (del7.get("tombstone_text") or ""),
          f"deleted.toolu_m1={del7}")

    # T7e 托管 defer + flush：零契约下懒删除/结算指令语义不变。
    # 段尺寸须使整链 ≥2 完整块（块=1536 tok）——链不足一块时引擎
    # 无块可手术，defer 入队（纯账本）成功但 flush 报 evicted（安全
    # 降级路径，与立即删除 409 口径一致），非本用例目标
    seg_m3 = "[managed M3] 明细行 " * 300 + "aggregate: m3 汇总\n"
    m3_hist = [{"role": "system", "content": "托管测试 system。"},
               {"role": "user", "content": [
                   {"type": "tool_result", "tool_use_id": "toolu_m3",
                    "content": seg_m3},
                   {"type": "text", "text": "数据入库。简短确认。"}]}]
    st, _ = chat(m3_hist, session_id=sid_mgd2, tools=tools_demo, max_tokens=8)
    st, r7e = chat(
        m3_hist + [{"role": "user", "content": "继续。"}],
        session_id=sid_mgd2, tools=tools_demo, defer=True,
        cache_edits=[{"type": "delete", "cache_reference": "toolu_m3"}],
        tombstone=True, max_tokens=8)
    u7e = r7e.get("usage", {})
    ok_defer = (st == 200 and u7e.get("deferred")
                and u7e.get("deferred_total_tokens", 0) > 0)
    st, r7f = chat(
        m3_hist + [{"role": "user", "content": "继续。"}],
        session_id=sid_mgd2, tools=tools_demo, max_tokens=1,
        cache_edits=[{"type": "flush"}])
    u7f = r7f.get("usage", {})
    ok_flush = (st == 200 and u7f.get("flushed")
                and u7f.get("flushed_total_tokens", 0) > 0
                and not u7f.get("edit_errors"))
    check("managed defer + flush 指令", ok_defer and ok_flush,
          f"defer={u7e.get('deferred_total_tokens')} "
          f"flush={u7f.get('flushed_total_tokens')} "
          f"errors={u7f.get('edit_errors')}")

    print(f"\nSUMMARY: {len(PASS)} PASS / {len(FAIL)} FAIL")
    if FAIL:
        print("FAILED:", FAIL)
    sys.exit(0 if not FAIL else 1)


if __name__ == "__main__":
    main()
