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

    print(f"\nSUMMARY: {len(PASS)} PASS / {len(FAIL)} FAIL")
    if FAIL:
        print("FAILED:", FAIL)
    sys.exit(0 if not FAIL else 1)


if __name__ == "__main__":
    main()
