#!/bin/bash
# 三路径对比复现：纯删 / 墓碑 / defer+flush —— 确认 0.25 注册断点影响面
set -u
cd /workspace/api-optimize
export BENCH_PORT=8915
python3 - <<'PYEOF'
import json, os, urllib.request

BASE = f"http://localhost:{os.environ.get('BENCH_PORT', '8915')}"

def chat(messages, **kw):
    body = {"model": "qwen36-27b", "messages": messages,
            "max_tokens": kw.pop("max_tokens", 16), "temperature": 0, **kw}
    req = urllib.request.Request(BASE + "/v1/chat/completions",
                                 json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())

def seg(tag, n):
    return f"[tool result {tag}] 明细行 " * n + f"aggregate: {tag} 42\n"

def report(name, st, r):
    u = r.get("usage", {})
    d = (u.get("deleted") or [{}])[0]
    pd = u.get("prompt_tokens_details") or {}
    print(f"{name}: st={st} deleted_tok={pd.get('cache_deleted_input_tokens')} "
          f"injected={d.get('blocks_injected')} err={r.get('message', '')[:150]}")

# ---- 路径1：纯删（单段 delete_span） ----
s1, s2 = seg("P1", 220), seg("P2", 200)
chat([{"role": "user", "content": s1 + s2 + "\n确认。"}],
     cache_labels=[{"cache_reference": "p1", "content": s1},
                   {"cache_reference": "p2", "content": s2}])
st, r = chat([{"role": "user", "content": s2 + "\n确认。"}],
             cache_edits=[{"type": "delete", "cache_reference": "p1"}])
report("PURE-DELETE", st, r)

# ---- 路径2：墓碑（delete_span + marker） ----
s3, s4 = seg("T1", 220), seg("T2", 200)
st, _ = chat([{"role": "user", "content": s3 + s4 + "\n确认。"}],
             cache_labels=[{"cache_reference": "t1", "content": s3},
                           {"cache_reference": "t2", "content": s4}])
print("tomb-label:", st)
st, r = chat([{"role": "user", "content": s3 + s4 + "\n确认。"}],   # 原文重发（先删后答）
             cache_edits=[{"type": "delete", "cache_reference": "t1"}],
             tombstone=True)
report("TOMBSTONE", st, r)

# ---- 路径3：defer + flush（delete_spans 合并） ----
s5, s6 = seg("D1", 220), seg("D2", 200)
chat([{"role": "user", "content": s5 + s6 + "\n确认。"}],
     session_id="dfl",
     cache_labels=[{"cache_reference": "d1", "content": s5},
                   {"cache_reference": "d2", "content": s6}])
st, r = chat([{"role": "user", "content": s6 + "\n确认。"}],
             session_id="dfl", defer=True,
             cache_edits=[{"type": "delete", "cache_reference": "d1"}])
u = r.get("usage", {})
print(f"DEFER: st={st} deferred={u.get('deferred_total_tokens')}")
st, r = chat([{"role": "user", "content": "继续。"}],
             session_id="dfl", max_tokens=8,
             cache_edits=[{"type": "flush"}])
u = r.get("usage", {})
fl = (u.get("flushed") or [{}])[0]
print(f"FLUSH: st={st} flushed_tok={u.get('flushed_total_tokens')} "
      f"injected={fl.get('blocks_injected')} errs={u.get('edit_errors')}")
PYEOF
