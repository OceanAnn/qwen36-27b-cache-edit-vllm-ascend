#!/bin/bash
# T3 纯删除失败复现（完整错误输出）——定位 0.25 漂移断点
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

seg1 = "[tool result A] 明细行 " * 220 + "aggregate: a 42\n"
seg2 = "[tool result B] 明细行 " * 200 + "aggregate: b 99\n"

# T1: 打标注册
st, r1 = chat([{"role": "user", "content": seg1 + seg2 + "\n数据入库。简短确认。"}],
              cache_labels=[{"cache_reference": "repro_a", "content": seg1},
                            {"cache_reference": "repro_b", "content": seg2}])
print("T1:", st, r1.get("usage", {}).get("cache_labels_registered") or r1)

# T2: 二轮命中
st, r2 = chat([{"role": "user", "content": seg1 + seg2 + "\n数据入库。简短确认。"},
               {"role": "assistant", "content": r1["choices"][0]["message"]["content"]},
               {"role": "user", "content": "销售最高的区域？"}],
              cache_labels=[{"cache_reference": "repro_a", "content": seg1},
                            {"cache_reference": "repro_b", "content": seg2}])
print("T2:", st, "cached=", r2.get("usage", {}).get("cached_tokens"))

# T3: 纯删除 repro_a —— 完整错误打印
st, r3 = chat([{"role": "user", "content": seg2 + "\n数据入库。简短确认。"},
               {"role": "assistant", "content": "已确认。"},
               {"role": "user", "content": "成本毛利率最高的区域？"}],
              cache_labels=[{"cache_reference": "repro_b", "content": seg2}],
              cache_edits=[{"type": "delete", "cache_reference": "repro_a"}])
print("T3 STATUS:", st)
print("T3 FULL:", json.dumps(r3, ensure_ascii=False)[:2000])
PYEOF
