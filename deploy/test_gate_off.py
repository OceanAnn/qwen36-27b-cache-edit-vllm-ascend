# -*- coding: utf-8 -*-
"""CACHE_EDIT_API 未开启（internal-only 关）部署的负向验收。

前提：服务以 CACHE_EDIT_API=0 启动（docker exec -e CACHE_EDIT_API=0 ...
run_vllm_serve.sh）。验收四件事：
  1. 运维/调试端点全部不挂载（404，用各端点的正确方法探测）；
  2. 携带现行扩展（session_id / cache_control 标记）的
     /v1/chat/completions 显式 400（含指引信息），流式同样 400——
     绝不静默走原生（客户端误以为删除已生效是最危险状态）；
  3. 旧扩展字段（契约 v2 退役：cache_edit_id/cache_edits/cache_labels）
     不再分流——请求 200 原生（干净切换语义）；
  4. 普通请求（无扩展字段）100% 原生：200、标准 usage、响应中
     无 cache-edit 扩展回执字段。

运行（容器内）：
  python /workspace/invasive-cache-edit/deploy/test_gate_off.py
  python /workspace/invasive-cache-edit/deploy/test_gate_off.py --stream
"""
import argparse
import json
import sys
import urllib.error
import urllib.request

BASE = "http://localhost:8915"
MODEL = "qwen36-27b"

PASS = FAIL = 0


def call(method, path, body=None, timeout=300):
    rq = urllib.request.Request(
        BASE + path, method=method,
        data=json.dumps(body).encode("utf-8") if body is not None else None,
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(rq, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        try:
            return e.code, e.read().decode("utf-8", "replace")
        except Exception:
            return e.code, ""


def check(name, cond, detail=""):
    global PASS, FAIL
    PASS, FAIL = PASS + bool(cond), FAIL + (not cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}"
          f"{('  ' + detail) if detail else ''}", flush=True)


def main():
    global BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=BASE)
    ap.add_argument("--stream", action="store_true",
                    help="额外验收流式扩展字段请求也 400")
    args = ap.parse_args()
    BASE = args.base_url

    # ---- 0) 服务在（模型列表走原生路由）----
    st, body = call("GET", "/v1/models")
    check("GET /v1/models -> 200 (原生路由不受门禁影响)", st == 200,
          f"(got {st})")

    # ---- 1) 调试/运维端点不挂载（404）----
    endpoints = [
        ("GET", "/v1/cache/edit/health"),
        ("GET", "/v1/cache/inspect"),
        ("GET", "/v1/cache/refs"),
        ("POST", "/v1/cache/verify"),
        ("POST", "/v1/cache/reset"),
        ("POST", "/v1/cache_edits"),          # 契约 v2 已删除的端点 → 恒 404
        ("POST", "/v1/cache_edits/flush"),
    ]
    for method, path in endpoints:
        st, _ = call(method, path, body={} if method == "POST" else None)
        check(f"{method} {path} -> 404 (未挂载)", st == 404, f"(got {st})")

    # ---- 2) 扩展字段显式拒绝（400）----
    plain = {"model": MODEL,
             "messages": [{"role": "user", "content": "你好"}],
             "max_tokens": 1, "temperature": 0}
    variants = [
        ("session_id", {"session_id": "gate-off-probe"}),
        ("cache_control-mark", {"messages": [
            {"role": "user", "content": "标记内容",
             "cache_control": {"type": "delete"}},
            {"role": "user", "content": "你好"}]}),
    ]
    for field, extra in variants:
        body = dict(plain, **extra)
        st, resp = call("POST", "/v1/chat/completions", body)
        ok = st == 400
        hint = ""
        if ok:
            try:
                j = json.loads(resp)
                # wire format 与插件版一致为扁平形态；兼容 OpenAI 包装形态
                msg = ((j.get("error") or {}).get("message")
                       or j.get("message") or "")
                ok = "CACHE_EDIT_API" in msg or "internal" in msg
                hint = "→ 指引信息在" if ok else f"→ 响应体异常: {resp[:120]}"
            except Exception:
                ok = False
                hint = "→ 响应非标准 error 形态"
        check(f"chat + {field} -> 400 (显式拒绝+指引)", ok,
              f"(got {st}) {hint}")

    if args.stream:
        body = dict(plain, session_id="gate-off-probe", stream=True)
        st, resp = call("POST", "/v1/chat/completions", body)
        check("chat(stream) + session_id -> 400", st == 400,
              f"(got {st})")

    # ---- 2b) 旧扩展字段干净退役：不再分流 → 200 原生 ----
    for field, extra in [
            ("cache_edit_id", {"cache_edit_id": "gate-off-probe"}),
            ("cache_edits", {"cache_edits": [
                {"type": "delete", "cache_reference": "nope"}]}),
            ("cache_labels", {"cache_labels": [
                {"cache_reference": "nope"}]}),
            ("window_blocks", {"window_blocks": 1}),
    ]:
        body = dict(plain, **extra)
        st, resp = call("POST", "/v1/chat/completions", body)
        ok = st == 200
        detail = f"(got {st})"
        if ok:
            j = json.loads(resp)
            u = j.get("usage") or {}
            ok = bool(u.get("prompt_tokens")) \
                and "cache_deleted_input_tokens" not in u
            detail = ("(200 原生，无扩展回执)" if ok
                      else f"(意外扩展回执: {sorted(u)})")
        check(f"chat + 旧字段 {field} -> 200 原生（不再分流）", ok, detail)

        # ---- 3) 普通请求 100% 原生 ----
    st, resp = call("POST", "/v1/chat/completions", plain)
    ok = st == 200
    detail = f"(got {st})"
    if ok:
        j = json.loads(resp)
        u = j.get("usage") or {}
        ptd = u.get("prompt_tokens_details") or {}
        has_receipt = ("cache_deleted_input_tokens" in ptd
                       or "cache_deleted_input_tokens" in u
                       or "recomputed_tokens" in u)
        ok = not has_receipt and bool(u.get("prompt_tokens"))
        detail = ("(标准 usage，无扩展回执)"
                  if ok else f"(意外扩展回执: {sorted(ptd)})")
    check("chat 普通请求 -> 200 原生 usage（无 cache-edit 回执）", ok, detail)

    print(f"\nRESULT: {PASS} PASS / {FAIL} FAIL", flush=True)
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
