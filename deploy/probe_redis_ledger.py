# -*- coding: utf-8 -*-
"""redis 账本后端验证（容器内）：客户端可用性 + 构造 + 不可达降级。"""
import asyncio
import importlib.util as ilu

spec = ilu.spec_from_file_location(
    "ledger",
    "/workspace/invasive-cache-edit/overlay/vllm/vllm/entrypoints/openai/"
    "cache_edit/ledger.py")
led = ilu.module_from_spec(spec)
spec.loader.exec_module(led)

rl = led._RedisLedger("redis://localhost:16379/0")   # 无服务端口 → 不可达


async def main():
    print("redis client:", "OK" if rl._r is not None else "IMPORT-FAILED")
    r = await rl.append("s1", {"3", "4.0"})
    print("append unreachable:", "no-raise" if r is None else r)
    v = await rl.read("s1")
    print("read unreachable -> None (degrade-to-fresh):", v is None)
    print("describe:", rl.describe())


asyncio.run(main())
print("PASS" if rl._r is not None else "FALLBACK-MEMORY")
