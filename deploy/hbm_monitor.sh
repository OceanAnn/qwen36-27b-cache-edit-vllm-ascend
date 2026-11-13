#!/bin/bash
# HBM 监控：每 5 秒抓一次各 device 占用，12 分钟窗口
LOG=/root/cache-edit-310p/hbm_monitor.log
: > "$LOG"
for i in $(seq 1 144); do
    TS=$(date +%H:%M:%S)
    HBM=$(npu-smi info | grep -oE '[0-9]+ */ *[0-9]+' | awk -F'/' '{gsub(/ /,"",$1); printf "%s ", $1}')
    echo "$TS $HBM" >> "$LOG"
    sleep 5
done
