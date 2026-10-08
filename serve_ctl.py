#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""cache-edit 基准 serve 管理（纯 Python，无需 bash）。

用法：
  python3 serve_ctl.py start   [--port 8915] [--model /models/Qwen3.6-27B]
                               [--cards 4,5,6,7] [--gpu-util 0.78]
                               [--max-len 131072] [--capture-sizes 1,2,4,8,16]
  python3 serve_ctl.py status  [--port 8915]
  python3 serve_ctl.py stop

默认：max-len 128K（131072）；就绪等待 1000s；入图 capture 裁剪为
1,2,4,8,16（启动加速；none 回退 vllm 默认全列表）；通信网卡自动绑定
默认路由接口（Gloo/TP/DP/HCCL_SOCKET_IFNAME + VLLM_HOST_IP——跳过
多网卡环境 Gloo 逐接口 connect 探测的启动慢）。env 覆盖：
MODEL_PATH / CARDS / TP / MAX_LEN / CAPTURE_SIZES / IFNAME（或直设
GLOO_SOCKET_IFNAME 等本脚本不覆盖）。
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


def _parse_sizes(s):
    """入图 capture 尺寸参数：'1,2,4,8,16' → [1,2,4,8,16]；none/空 → []（不传，vllm 默认全列表）。"""
    s = (s or "").strip()
    if not s or s.lower() == "none":
        return []
    return [int(x) for x in s.split(",") if x.strip()]


def _ifname_ip(want=None):
    """解析通信网卡名 + IPv4（默认路由自动探测；want 显式指定优先）。

    Gloo/vLLM 的通信端点在多网卡/虚拟网卡（docker veth、bond、IB）环境
    下逐接口 connect 探测，超时叠加可拖慢启动数分钟——绑定默认路由网卡
    可跳过全部探测（Gloo 一直 connect 的启动慢即此问题；测试容器共享
    宿主 netns 有 8 个物理网口，正是此场景）。用 /proc/net/route +
    SIOCGIFADDR ioctl 探测（不依赖 ip 命令——容器里常没有）；探测失败
    返回 (None, None)（不干预，保持 vllm 原行为）。"""
    try:
        ifname = want
        if not ifname:
            # /proc/net/route: Destination=00000000 即默认路由，多条时
            # 取 Metric 最小者；十六进制小端无符号整数
            best = None  # (metric, ifname)
            try:
                with open("/proc/net/route") as f:
                    for line in f:
                        parts = line.split()
                        if (len(parts) >= 8 and parts[1] == "00000000"
                                and parts[0] != "Iface"):
                            try:
                                m = int(parts[6])
                            except ValueError:
                                m = 0
                            if best is None or m < best[0]:
                                best = (m, parts[0])
            except OSError:
                pass
            ifname = best[1] if best else None
        if not ifname:
            return None, None
        ip = None
        try:
            import fcntl
            import socket as _socket
            import struct
            s = _socket.socket(_socket.AF_INET, _socket.SOCK_DGRAM)
            try:
                ip = _socket.inet_ntoa(fcntl.ioctl(
                    s.fileno(), 0x8915,  # SIOCGIFADDR
                    struct.pack("256s",
                                ifname[:15].encode()))[20:24])
            finally:
                s.close()
        except Exception:
            pass
        return ifname, ip
    except Exception:
        return None, None


def _net_env(a):
    """通信接口绑定 env（Gloo/HCCL/vLLM）。

    注入 GLOO/TP/DP/HCCL_SOCKET_IFNAME + VLLM_HOST_IP；用户已设的环境
    变量**不覆盖**（专家直设优先）；--ifname / IFNAME env 显式指定优先；
    自动探测失败则不注入任何变量（安全 no-op）。"""
    ifname, ip = _ifname_ip(a.ifname or os.environ.get("IFNAME"))
    out = {}
    if ifname:
        for k in ("GLOO_SOCKET_IFNAME", "TP_SOCKET_IFNAME",
                  "DP_SOCKET_IFNAME", "HCCL_SOCKET_IFNAME"):
            if k not in os.environ:
                out[k] = ifname
    if ip and "VLLM_HOST_IP" not in os.environ:
        out["VLLM_HOST_IP"] = ip
    return out


def cmd_start(a):
    print("== 卡状态（应为基线占用）==")
    sh("npu-smi info 2>/dev/null | grep 0000:")
    print("== 清理残留 ==")
    pkill_all()
    time.sleep(3)
    extra = _net_env(a)
    env = dict(os.environ,
               CACHE_EDIT_PLUGIN="1",
               ASCEND_RT_VISIBLE_DEVICES=a.cards,
               VLLM_WORKER_MULTIPROC_METHOD="spawn",
               CACHE_EDIT_RPC_PORT=str(a.rpc_port),
               QWEN36_MAX_LEN=str(a.max_len),
               CACHE_EDIT_MERGE_SPANS="1",
               **extra)
    cmd = ["vllm", "serve", a.model,
           "--served-model-name", "qwen36-27b",
           "--tensor-parallel-size", str(a.tp),
           "--max-model-len", str(a.max_len),
           "--gpu-memory-utilization", str(a.gpu_util),
           "--enable-prefix-caching",
           "--trust-remote-code",
           "--port", str(a.port)]
    if a.capture_sizes:
        # 入图尺寸裁剪：默认 33 档（1..256）捕获耗时长，裁到关键 5 档
        # 显著加快启动（解码 batch >16 的场景请自行调大）
        cmd += ["--compilation-config",
                json.dumps({"cudagraph_capture_sizes": a.capture_sizes})]
    log = open("/tmp/vllm_serve.log", "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log,
                            stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL,
                            start_new_session=True)
    cap = (f" 入图={a.capture_sizes}" if a.capture_sizes
           else " 入图=vllm默认")
    net = (f" ifname={extra.get('GLOO_SOCKET_IFNAME')}"
           f"({extra.get('VLLM_HOST_IP')})" if extra else " ifname=未绑定")
    print(f"serve 启动 pid={proc.pid} port={a.port} "
          f"model={a.model} cards={a.cards} TP={a.tp} "
          f"max_len={a.max_len}{cap}{net}（128K 加载+入图可能 8-16 分钟）")
    for _ in range(200):          # 200 × 5s = 1000s 就绪等待
        st, h = health(a.port)
        if st == 200 and h.get("ok"):
            print(f"READY: http://localhost:{a.port}")
            return 0
        if proc.poll() is not None:
            # vllm serve 主进程已死（如卡被占/显存不足）——快速失败并
            # 直接给出日志尾部，不再傻等满 1000s
            print(f"ERROR: vllm serve 已退出（code={proc.returncode}），"
                  f"日志尾部：")
            sh("tail -25 /tmp/vllm_serve.log")
            return 1
        time.sleep(5)
    print("ERROR: 1000s 未就绪，查 /tmp/vllm_serve.log")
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
                    default=int(os.environ.get("MAX_LEN", "131072")),
                    help="上下文长度（--max-model-len 与 QWEN36_MAX_LEN；"
                         "默认 128K=131072）")
    p1.add_argument("--gpu-util", default="0.78")
    p1.add_argument("--capture-sizes", type=_parse_sizes,
                    default=_parse_sizes(os.environ.get(
                        "CAPTURE_SIZES", "1,2,4,8,16")),
                    help="入图 capture 尺寸（逗号分隔，默认 1,2,4,8,16；"
                         "none=用 vllm 默认全列表。裁剪显著加快启动）")
    p1.add_argument("--ifname", default=os.environ.get("IFNAME", ""),
                    help="通信网卡绑定（Gloo/HCCL/vLLM 连接固定走该网卡，"
                         "跳过多网卡环境逐接口 connect 探测——Gloo 一直 "
                         "connect 导致启动慢的解法；默认自动探测默认路由"
                         "网卡；IFNAME env 同效；探测失败不绑定）")
    p1.add_argument("--rpc-port", type=int, default=25890)
    p2 = sub.add_parser("status", parents=[common])
    sub.add_parser("stop")
    a = ap.parse_args()
    sys.exit({"start": cmd_start, "status": cmd_status,
              "stop": cmd_stop}[a.cmd](a))


if __name__ == "__main__":
    main()
