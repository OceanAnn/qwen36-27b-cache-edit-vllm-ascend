#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""cache-edit 基准 serve 管理（纯 Python，无需 bash）。

用法：
  python3 serve_ctl.py start   [--port 8915] [--model /models/Qwen3.6-27B]
                               [--cards 4,5,6,7] [--gpu-util 0.78]
  python3 serve_ctl.py status  [--port 8915]
  python3 serve_ctl.py stop
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

# 直连 localhost，免疫 http_proxy（否则 502）
urllib.request.install_opener(
    urllib.request.build_opener(urllib.request.ProxyHandler({})))


def health(port, timeout=3):
    try:
        with urllib.request.urlopen(
                f"http://localhost:{port}/v1/cache/edit/health",
                timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except Exception as e:
        return None, {"error": str(e)}


def sh(cmd):
    subprocess.run(cmd, shell=True)


def pkill_all():
    for p in ("vllm serve", "VLLM::", "spawn_main"):
        subprocess.run(["pkill", "-9", "-f", p],
                       stderr=subprocess.DEVNULL)


def cmd_start(a):
    print("== 卡状态（应为基线占用）==")
    sh("npu-smi info 2>/dev/null | grep 0000:")
    print("== 清理残留 ==")
    pkill_all()
    time.sleep(3)
    env = dict(os.environ,
               CACHE_EDIT_PLUGIN="1",
               ASCEND_RT_VISIBLE_DEVICES=a.cards,
               VLLM_WORKER_MULTIPROC_METHOD="spawn",
               CACHE_EDIT_RPC_PORT=str(a.rpc_port),
               QWEN36_MAX_LEN=str(a.max_len),
               CACHE_EDIT_MERGE_SPANS="1")
    cmd = ["vllm", "serve", a.model,
           "--served-model-name", "qwen36-27b",
           "--tensor-parallel-size", str(a.tp),
           "--max-model-len", str(a.max_len),
           "--gpu-memory-utilization", str(a.gpu_util),
           "--enable-prefix-caching",
           "--trust-remote-code",
           "--port", str(a.port)]
    log = open("/tmp/vllm_serve.log", "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log,
                            stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL,
                            start_new_session=True)
    print(f"serve 启动 pid={proc.pid} port={a.port} "
          f"model={a.model} cards={a.cards} TP={a.tp} "
          f"max_len={a.max_len}（加载约 5-8 分钟）")
    for _ in range(120):
        st, h = health(a.port)
        if st == 200 and h.get("ok"):
            print(f"READY: http://localhost:{a.port}")
            return 0
        time.sleep(5)
    print("ERROR: 500s 未就绪，查 /tmp/vllm_serve.log")
    return 1


def cmd_status(a):
    st, h = health(a.port, timeout=10)
    if st == 200 and h.get("ok"):
        print(f"OK http://localhost:{a.port} "
              f"{json.dumps(h, ensure_ascii=False)[:300]}")
        return 0
    print(f"NOT READY: {json.dumps(h, ensure_ascii=False)[:300]}")
    return 1


def cmd_stop(a):
    print("== 停 serve 释放卡 ==")
    pkill_all()
    time.sleep(5)
    r = subprocess.run(
        "ps aux | grep -E 'vllm serve|spawn_main' | grep -v grep | wc -l",
        shell=True, capture_output=True, text=True)
    print(f"残留进程: {r.stdout.strip()}")
    sh("npu-smi info 2>/dev/null | grep 0000:")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--port", type=int, default=8915)
    p1 = sub.add_parser("start", parents=[common])
    # 三处可覆盖：命令行参数 > 环境变量（MODEL_PATH/CARDS/MAX_LEN/TP）
    # > 默认值（远程容器路径）
    p1.add_argument("--model",
                    default=os.environ.get("MODEL_PATH",
                                           "/models/Qwen3.6-27B"))
    p1.add_argument("--cards", default=os.environ.get("CARDS", "4,5,6,7"))
    p1.add_argument("--tp", type=int,
                    default=int(os.environ.get("TP", "4")))
    p1.add_argument("--max-len", type=int,
                    default=int(os.environ.get("MAX_LEN", "32768")),
                    help="上下文长度（--max-model-len 与 QWEN36_MAX_LEN）")
    p1.add_argument("--gpu-util", default="0.78")
    p1.add_argument("--rpc-port", type=int, default=25890)
    p2 = sub.add_parser("status", parents=[common])
    sub.add_parser("stop")
    a = ap.parse_args()
    sys.exit({"start": cmd_start, "status": cmd_status,
              "stop": cmd_stop}[a.cmd](a))


if __name__ == "__main__":
    main()
