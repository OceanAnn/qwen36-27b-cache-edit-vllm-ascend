#!/bin/bash
# 接口边界行为实测（侵入式栈，端口 8915）
set -u
python3 - <<'PYEOF'
import json, urllib.request, urllib.error

BASE = "http://localhost:8915"

def post(path, body, timeout=180):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except Exception:
            return e.code, None

print("== [1] 正常扩展请求（打标）——响应字段清单 ==")
seg = "[edge test A] 明细行 " * 200 + "total: 1\n"
st, r = post("/v1/chat/completions", {
    "model": "qwen36-27b",
    "messages": [{"role": "user", "content": seg + "简短确认。"}],
    "max_tokens": 16, "temperature": 0,
    "session_id": "edge",
    "cache_labels": [{"cache_reference": "ea", "content": seg}]})
u = r.get("usage", {})
print(f"st={st}")
print(f"usage keys: {sorted(u.keys())}")
print(f"top-level keys: {sorted(k for k in r.keys() if k != 'usage')}")
print(f"choices[0] keys: {sorted(r['choices'][0].keys())}")

print("== [2] 原生请求 + 未知额外字段（extra=allow 验证）==")
st, r = post("/v1/chat/completions", {
    "model": "qwen36-27b",
    "messages": [{"role": "user", "content": "你好"}],
    "max_tokens": 8,
    "my_custom_field": {"whatever": 1}})
print(f"st={st} finish={r.get('choices',[{}])[0].get('finish_reason')}")

print("== [3] 畸形扩展字段：cache_labels 传字符串 ==")
st, r = post("/v1/chat/completions", {
    "model": "qwen36-27b",
    "messages": [{"role": "user", "content": "hi"}],
    "max_tokens": 4, "cache_labels": "not-a-list"})
print(f"st={st} body[:200]={json.dumps(r, ensure_ascii=False)[:200] if r else None}")

print("== [4] session_id 传整数（类型强制）==")
st, r = post("/v1/chat/completions", {
    "model": "qwen36-27b",
    "messages": [{"role": "user", "content": "hi"}],
    "max_tokens": 4, "session_id": 12345})
print(f"st={st} body[:150]={json.dumps(r, ensure_ascii=False)[:150] if r else None}")

print("== [5] 未声明 ref 删除 → 404 形状 ==")
st, r = post("/v1/chat/completions", {
    "model": "qwen36-27b",
    "messages": [{"role": "user", "content": "hi"}],
    "max_tokens": 4,
    "cache_edits": [{"type": "delete", "cache_reference": "no_such_ref"}]})
print(f"st={st} body={json.dumps(r, ensure_ascii=False)[:200] if r else None}")

print("== [6] stream=true 扩展请求——SSE 帧序 ==")
import urllib.request as ur
req = ur.Request(BASE + "/v1/chat/completions",
    json.dumps({"model": "qwen36-27b",
                "messages": [{"role": "user", "content": seg + "简短确认。"}],
                "max_tokens": 8, "temperature": 0, "stream": True,
                "session_id": "edge2",
                "cache_labels": [{"cache_reference": "eb", "content": seg}]}).encode(),
    {"Content-Type": "application/json"})
with ur.urlopen(req, timeout=180) as resp:
    frames = []
    for raw in resp:
        line = raw.decode().strip()
        if line.startswith("data: "):
            frames.append(line[6:])
    kinds = []
    for f in frames:
        if f == "[DONE]":
            kinds.append("DONE"); continue
        d = json.loads(f)
        ch = d.get("choices")
        if not ch:
            kinds.append("usage")
        elif ch[0].get("finish_reason"):
            kinds.append("finish")
        elif "role" in (ch[0].get("delta") or {}):
            kinds.append("role")
        else:
            kinds.append("delta")
    print(f"帧序: {kinds}")
    last = json.loads(frames[-2]) if len(frames) >= 2 else {}
    print(f"usage 帧字段: {sorted(last.get('usage', {}).keys())}")
PYEOF
