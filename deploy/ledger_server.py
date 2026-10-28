# -*- coding: utf-8 -*-
"""Mini 共享删除账本服务（multi-instance 双实例测试用）。

多实例测试的最小共享存储：vLLM 实例的 http 账本后端指向本服务。
纯内存 + 滑动 TTL + janitor 清扫；协议与 ledger.py 的 _HttpLedger 对应：

    POST /ledger/{sid}/append   {"positions": [...]}   幂等并集追加
    GET  /ledger/{sid}          → {"positions": [...]} 读（滑动续期）

运行（容器内，默认端口 8930）：
    python /workspace/invasive-cache-edit/deploy/ledger_server.py --port 8930
"""
import argparse
import os
import threading
import time

from fastapi import FastAPI
import uvicorn

app = FastAPI()
_S = {}            # sid -> {"pos": set, "ts": float}
_LOCK = threading.Lock()
TTL = float(os.environ.get("CACHE_EDIT_LEDGER_TTL", "604800"))


@app.post("/ledger/{sid}/append")
async def append(sid: str, body: dict):
    with _LOCK:
        e = _S.setdefault(sid, {"pos": set(), "ts": time.time()})
        e["pos"] |= set(body.get("positions") or [])
        e["ts"] = time.time()
    return {"ok": True, "count": len(_S[sid]["pos"])}


@app.get("/ledger/{sid}")
async def read(sid: str):
    with _LOCK:
        e = _S.get(sid)
        if e is None:
            return {"positions": []}
        e["ts"] = time.time()
        return {"positions": sorted(e["pos"])}


@app.get("/stats")
async def stats():
    with _LOCK:
        return {"sessions": len(_S),
                "positions": sum(len(e["pos"]) for e in _S.values())}


def _janitor():
    while True:
        time.sleep(300)
        now = time.time()
        with _LOCK:
            for sid in list(_S):
                if now - _S[sid]["ts"] > TTL:
                    _S.pop(sid, None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8930)
    args = ap.parse_args()
    threading.Thread(target=_janitor, daemon=True).start()
    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="warning")
