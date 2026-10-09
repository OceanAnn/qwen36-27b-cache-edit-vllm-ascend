#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""为数据集轨迹生成 abstract/<同名>.jsonl 摘要文件（BS 臂数据源）。

对每条轨迹终态记录中**需要删除**的 tool_result（keep_recent 之外）逐段
调用 serve 生成要点摘要（生产语义：agent 删除时自己写的要点——本脚本
用同一模型离线生成，模拟应用层预生成）。输出格式（BS 臂读取契约）：

    abstract/<basename>.jsonl，每行：
    {"tool_use_id": "<轨迹内 id>", "summary": "<≤100字要点>"}

用法：
    BENCH_PORT=8915 python3 -X utf8 tools_make_abstract.py \
        --dataset error_dataset [--abstract-dir abstract] \
        [--keep-recent 5] [--model qwen36-27b]
"""
import argparse
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BASE = f"http://localhost:{os.environ.get('BENCH_PORT', '8915')}"

SUMMARY_PROMPT = (
    "请用不超过100字概括以下工具调用返回结果的关键要点：保留关键数值、"
    "名称、结论与时间（供会话后续引用），不要输出摘要以外的任何内容"
    "（不要标题、不要解释）。\n\n")


def chat_summarize(content, model):
    body = {
        "model": model,
        "messages": [
            {"role": "user",
             "content": SUMMARY_PROMPT + content[:12000]}],
        "temperature": 0,
        "max_tokens": 220,
        "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=300) as r:
        out = json.loads(r.read())
    txt = ((out.get("choices") or [{}])[0].get("message") or {}
           ).get("content", "")
    return txt.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset",
                    help="轨迹 jsonl/json 文件或目录")
    ap.add_argument("--abstract-dir", default="abstract")
    ap.add_argument("--keep-recent", type=int, default=5)
    ap.add_argument("--model", default="qwen36-27b")
    ap.add_argument("--overwrite", action="store_true",
                    help="已存在的摘要文件也重新生成（默认跳过）")
    args = ap.parse_args()

    from replay_trajectory import load_records
    import bench_lazy_delete as B

    files = args.dataset
    if os.path.isdir(files):
        import glob as _g
        files = sorted(_g.glob(os.path.join(files, "*.json"))
                       + _g.glob(os.path.join(files, "*.jsonl")))
    elif isinstance(files, str):
        files = [files]

    os.makedirs(args.abstract_dir, exist_ok=True)
    t0 = time.time()
    for f in files:
        base = os.path.splitext(os.path.basename(f))[0]
        out_path = os.path.join(args.abstract_dir, base + ".jsonl")
        if os.path.exists(out_path) and not args.overwrite:
            print(f"[skip] {out_path} 已存在（--overwrite 重新生成）")
            continue
        rec = load_records(f)[-1]
        rec["_system"] = B.system_text(rec)
        tids = [t for t, _ in B.tool_refs(rec)]
        del_tids = tids[:-args.keep_recent] if len(tids) > args.keep_recent \
            else []
        print(f"[gen] {os.path.basename(f)}: 段 {len(tids)}，需删除 "
              f"{len(del_tids)} 段 → {out_path}", flush=True)
        rows = []
        for i, tid in enumerate(del_tids, 1):
            txt = B.seg_text(rec, tid)
            try:
                s = chat_summarize(txt, args.model)
            except Exception as e:
                print(f"    !! 段 {i} 生成失败: {e!r}，启发式兜底",
                      flush=True)
                s = B.seg_summary(rec, tid)
            rows.append({"tool_use_id": tid, "summary": s})
            print(f"    [{i}/{len(del_tids)}] {tid[:26]}: "
                  f"{s[:50].replace(chr(10), ' ')}", flush=True)
        with open(out_path, "w", encoding="utf-8") as fo:
            for r in rows:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[done] {out_path}（{len(rows)} 条）", flush=True)
    print(f"全部完成，用时 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
