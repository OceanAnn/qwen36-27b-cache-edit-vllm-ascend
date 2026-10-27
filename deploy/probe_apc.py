# -*- coding: utf-8 -*-
"""APC 探针：分辨前缀缓存命中失败的全局性 vs 托管路径特有。"""
import json
import urllib.request as u


def chat(body):
    req = u.Request("http://localhost:8915/v1/chat/completions",
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"})
    with u.urlopen(req, timeout=180) as r:
        return json.loads(r.read())


long_v = "vanilla prefix probe " + "filler content 0123456789 " * 20
long_m = "managed prefix probe " + "managed filler 0123456789 " * 20

print("== vanilla（原生路径，两次相同请求）==")
for i in range(2):
    r = chat({"model": "qwen36-27b",
              "messages": [{"role": "system", "content": "probe-sys-v"},
                           {"role": "user", "content": long_v}],
              "max_tokens": 4, "temperature": 0})
    print("vanilla", i, json.dumps(r.get("usage")))

print("== managed（cache_edit_id 托管路径，两次相同请求）==")
for i in range(2):
    r = chat({"model": "qwen36-27b", "cache_edit_id": "probe-apc-managed",
              "messages": [{"role": "system", "content": "probe-sys-m"},
                           {"role": "user", "content": long_m}],
              "max_tokens": 4, "temperature": 0})
    print("managed", i, json.dumps(r.get("usage")))

print("== managed 再来一轮（第三次，测跨请求命中）==")
r = chat({"model": "qwen36-27b", "cache_edit_id": "probe-apc-managed",
          "messages": [{"role": "system", "content": "probe-sys-m"},
                       {"role": "user", "content": long_m},
                       {"role": "assistant", "content": "ok"},
                       {"role": "user", "content": long_m}],
          "max_tokens": 4, "temperature": 0})
print("managed-3", json.dumps(r.get("usage")))
