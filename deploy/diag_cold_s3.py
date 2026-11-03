# -*- coding: utf-8 -*-
"""冷启动 S3 miss 现场诊断：inspect 拿失败会话的链 + 引擎块审计。"""
import json
import urllib.request

BASE = "http://localhost:8915"


def get(path):
    return json.loads(urllib.request.urlopen(BASE + path, timeout=120).read())


r = get("/v1/cache/inspect")
for sid, v in r["sessions"].items():
    if "smoke-mi-01" in sid:
        print("session:", sid)
        print("  chain_tokens:", v["chain_tokens"])
        print("  deleted_local:", v["deleted_local"])
        print("  engine_cached_blocks:", v["engine_cached_blocks"])
        ids = v.get("chain_block_ids")
        if ids:
            print("  chain_block_ids[:6]:", ids[:6])
eng = r.get("engine") or {}
print("engine free_blocks:", eng.get("free_blocks"),
      "hash_map_size:", eng.get("hash_map_size"),
      "block_size:", eng.get("block_size"))
