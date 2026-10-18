# -*- coding: utf-8 -*-
"""托管路径边界探针（server-managed-context 边界行为，9 项）。

  B1 未知块类型（vision）→ 400（不静默丢弃）
  B2 删除未注册 ref → 404
  B3 重复删除 → 409
  B4 非法 edit type → 400
  B5 显式 cache_labels 与自动标签共存（同 ref 显式覆盖）+ text 块段删除
  B6 W 窗口（window_blocks=2）托管删除 + 重发命中
  B7 defer 入队 + flush 结算 + 重发命中（托管口径）
  B8 delete 带 summary → 回执墓碑含摘要文本 → 重发替换（refs 可观测）
     + 模型回答引用摘要要点（不编造）
  B9 空消息/纯 text 块数组托管请求正常（非 tool_result 也能走托管渲染）

运行：BENCH_PORT=8915 python3 -X utf8 test_managed_boundary.py
期望：SUMMARY: 9 PASS / 0 FAIL
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE = f"http://localhost:{os.environ.get('BENCH_PORT', '8915')}"
RUN = str(int(time.time()) % 1000000)

PASS, FAIL = [], []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def call(path, payload=None, timeout=300):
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


def chat(messages, **extra):
    body = {"model": "qwen36-27b", "messages": messages,
            "max_tokens": 64, "temperature": 0,
            # 关思考模式（Qwen 模板 <think> 预置——不关则思考文本吃掉
            # max_tokens，答案断言失配）
            "chat_template_kwargs": {"enable_thinking": False}}
    body.update(extra)
    return call("/v1/chat/completions", body)


def seg(tag, n=260):
    """~2600 tok 的可删除段（≥2 完整块：块=1536 tok）。"""
    return f"[boundary {tag}] 明细数据行，特征数字 {tag}-9302。 " * n


def hist(s1, s2):
    """标准两段托管历史。"""
    return [
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_b1",
             "content": s1},
            {"type": "tool_result", "tool_use_id": "toolu_b2",
             "content": s2},
            {"type": "text", "text": "数据入库。简短确认。"}]},
        {"role": "assistant", "content": "已确认。"}]


def main():
    st, h = call("/v1/cache/edit/health")
    if st != 200 or not h.get("ok"):
        print(f"serve not ok: {st}")
        sys.exit(1)
    s1, s2 = seg("S1"), seg("S2")

    print("== B1 未知块类型（vision）→ 400 ==")
    st, r = chat(
        [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "data": "xx"}},
            {"type": "text", "text": "看图。"}]}],
        session_id=f"bb1-{RUN}")
    check("vision block rejected 400", st == 400, f"st={st} "
          f"err={str(r.get('detail') or r.get('error'))[:60]!r}")

    print("== B2 删除未注册 ref → 404 ==")
    st, r = chat(hist(s1, s2) + [{"role": "user", "content": "继续。"}],
                 session_id=f"bb2-{RUN}",
                 cache_edits=[{"type": "delete",
                               "cache_reference": "toolu_nope"}])
    check("unknown ref 404", st == 404, f"st={st}")

    print("== B3 重复删除 → 409 ==")
    sid = f"bb3-{RUN}"
    chat(hist(s1, s2), session_id=sid, max_tokens=8)
    st, r = chat(hist(s1, s2) + [{"role": "user", "content": "继续。"}],
                 session_id=sid, tombstone=True,
                 cache_edits=[{"type": "delete",
                               "cache_reference": "toolu_b1"}])
    st2, r2 = chat(hist(s1, s2) + [{"role": "user", "content": "再继续。"}],
                   session_id=sid,
                   cache_edits=[{"type": "delete",
                                 "cache_reference": "toolu_b1"}])
    check("double delete 409", st == 200 and st2 == 409, f"st={st} st2={st2}")

    print("== B4 非法 edit type → 400 ==")
    st, r = chat(hist(s1, s2) + [{"role": "user", "content": "继续。"}],
                 session_id=f"bb4-{RUN}",
                 cache_edits=[{"type": "explode",
                               "cache_reference": "toolu_b1"}])
    check("bad edit type 400", st == 400, f"st={st}")

    print("== B5 显式标签与自动共存（text 块段 + 覆盖同 ref）==")
    sid = f"bb5-{RUN}"
    guide = ("运维操作指引：日常巡检先看告警再看流量，紧急变更须双人复核，"
             "特征口令 556677。" * 40)
    st, r = chat(
        [{"role": "user", "content": [
            {"type": "text", "text": guide},
            {"type": "tool_result", "tool_use_id": "toolu_b5",
             "content": s1},
            {"type": "text", "text": "数据入库。简短确认。"}]},
         {"role": "assistant", "content": "已确认。"}],
        session_id=sid,
        cache_labels=[
            # text 块段（目录式内容）显式打标——内容寻址不挑块类型；
            # toolu_b5 留给自动打标（显式/自动标签同请求共存）
            {"cache_reference": "ops-guide",
             "content": guide.strip()}])
    st2, r2 = chat(
        [{"role": "user", "content": [
            {"type": "text", "text": guide},
            {"type": "tool_result", "tool_use_id": "toolu_b5",
             "content": s1},
            {"type": "text", "text": "数据入库。简短确认。"}]},
         {"role": "assistant", "content": "已确认。"},
         {"role": "user", "content": "继续。"}],
        session_id=sid, tombstone=True,
        cache_edits=[{"type": "delete", "cache_reference": "ops-guide"}])
    st3, refs = call(f"/v1/cache/refs?session_id={sid}")
    delg = (refs.get("deleted") or {}).get("ops-guide") or {}
    ok = (st == 200 and st2 == 200
          and (r2.get("usage") or {}).get("cache_deleted_input_tokens", 0) > 0
          and delg.get("mode") == "tombstone")
    check("text 段显式打标可删（同 ref 覆盖共存）", ok,
          f"st={st} st2={st2} del={r2.get('usage', {}).get('cache_deleted_input_tokens')}")

    print("== B6 W 窗口托管删除 + 重发命中 ==")
    sid = f"bb6-{RUN}"
    chat(hist(s1, s2), session_id=sid, max_tokens=8)
    st, r = chat(hist(s1, s2) + [{"role": "user", "content": "继续。"}],
                 session_id=sid, window_blocks=2,
                 cache_edits=[{"type": "delete",
                               "cache_reference": "toolu_b1"}])
    st2, r2 = chat(hist(s1, s2) + [{"role": "user", "content": "再继续。"}],
                   session_id=sid, max_tokens=8)
    u2 = r2.get("usage", {})
    check("W=2 纯删 + 重发命中", st == 200 and
          (r.get("usage") or {}).get("cache_deleted_input_tokens", 0) > 0
          and u2.get("cached_tokens", 0) > 0,
          f"del={r.get('usage', {}).get('cache_deleted_input_tokens')} "
          f"cached={u2.get('cached_tokens')}/{u2.get('prompt_tokens')}")

    print("== B7 defer + flush + 重发命中 ==")
    sid = f"bb7-{RUN}"
    chat(hist(s1, s2), session_id=sid, max_tokens=8)
    st, r = chat(hist(s1, s2) + [{"role": "user", "content": "继续。"}],
                 session_id=sid, defer=True, tombstone=True,
                 cache_edits=[{"type": "delete",
                               "cache_reference": "toolu_b1"}])
    st2, r2 = chat(hist(s1, s2) + [{"role": "user", "content": "再继续。"}],
                   session_id=sid, max_tokens=1,
                   cache_edits=[{"type": "flush"}])
    st3, r3 = chat(hist(s1, s2) + [{"role": "user", "content": "最后。"}],
                   session_id=sid, max_tokens=8)
    u, u2, u3 = (r.get("usage", {}), r2.get("usage", {}),
                 r3.get("usage", {}))
    check("defer→flush→重发命中", st == 200 and u.get("deferred")
          and u2.get("flushed") and u3.get("cached_tokens", 0) > 0,
          f"defer={u.get('deferred_total_tokens')} "
          f"flush={u2.get('flushed_total_tokens')} "
          f"cached={u3.get('cached_tokens')}")

    print("== B8 delete 带 summary：墓碑含摘要 + 重发替换 + 模型引用 ==")
    sid = f"bb8-{RUN}"
    chat(hist(s1, s2), session_id=sid, max_tokens=8)
    summ = "该段共 260 行明细，特征数字 S1-9302，结论：全部失败码 20406。"
    st, r = chat(hist(s1, s2) + [{"role": "user", "content": "继续。"}],
                 session_id=sid, tombstone=True,
                 cache_edits=[{"type": "delete",
                               "cache_reference": "toolu_b1",
                               "summary": summ}])
    u = r.get("usage", {})
    d = (u.get("deleted") or [{}])[0]
    tt = d.get("tombstone_text") or ""
    st2, r2 = chat(
        hist(s1, s2) + [{"role": "user", "content":
                         "toolu_b1 段的结论是什么？失败码是多少？"
                         "如不可用请明确说明。"}],
        session_id=sid, max_tokens=96)
    ans = (r2.get("choices") or [{}])[0].get("message", {}).get(
        "content", "") or ""
    st3, refs = call(f"/v1/cache/refs?session_id={sid}")
    delg = (refs.get("deleted") or {}).get("toolu_b1") or {}
    ok = (st == 200 and "摘要" in tt and "20406" in tt
          and st2 == 200 and (r2.get("usage") or {}).get("cached_tokens", 0) > 0
          and delg.get("tombstone_text") == tt and "20406" in ans)
    check("summary 墓碑：回执含摘要 → 重发替换 + 模型引用要点", ok,
          f"tt={tt[:60]!r} cached="
          f"{r2.get('usage', {}).get('cached_tokens')} ans={ans[:50]!r}")

    print("== B9 纯 text 块数组托管请求（无 tool_result）==")
    st, r = chat(
        [{"role": "user", "content": [
            {"type": "text", "text": "1+1 等于几？"},
            {"type": "text", "text": "只回答数字。"}]}],
        session_id=f"bb9-{RUN}", max_tokens=16)
    ans = (r.get("choices") or [{}])[0].get("message", {}).get(
        "content", "") or ""
    check("纯 text 块数组托管渲染", st == 200 and "2" in ans[:8],
          f"st={st} ans={ans[:20]!r}")

    print(f"\nSUMMARY: {len(PASS)} PASS / {len(FAIL)} FAIL")
    if FAIL:
        print("FAILED:", FAIL)
    sys.exit(0 if not FAIL else 1)


if __name__ == "__main__":
    main()
