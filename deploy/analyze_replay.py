# -*- coding: utf-8 -*-
"""A 臂精度报告深挖：成熟轮（排除 turn 0）聚合 + 失配样本特征化。"""
import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "/workspace/replay_openai_none.json"
r = json.load(open(path, encoding="utf-8"))

tot = {"tool": 0, "names": 0, "args": 0, "text": 0, "sim": 0.0}
mism = []
for rep in r["reports"]:
    for row in rep.get("rows", []):
        if row.get("status") != 200 or row.get("turn", 0) < 1:
            continue          # 排除 turn 0（格式冷启动，方法论噪音）
        c = row.get("compare") or {}
        if c.get("kind") == "tool_call":
            tot["tool"] += 1
            tot["names"] += bool(c.get("names_match"))
            tot["args"] += bool(c.get("args_match"))
            if not c.get("names_match"):
                mism.append((rep["file"], row["turn"], row))
        else:
            tot["text"] += 1
            tot["sim"] += c.get("similarity") or 0

print("== 成熟轮（turn>=1）聚合 ==")
print("tool names %d/%d (%.1f%%)" % (
    tot["names"], tot["tool"], 100 * tot["names"] / max(1, tot["tool"])))
print("tool args  %d/%d (%.1f%%)" % (
    tot["args"], tot["tool"], 100 * tot["args"] / max(1, tot["tool"])))
print("text sim avg %.3f over %d turns" % (tot["sim"] / max(1, tot["text"]),
                                           tot["text"]))

print("\n== 名称失配样本（%d 例，前 10）==" % len(mism))
for f, t, row in mism[:10]:
    c = row["compare"]
    print(f"-- {f} turn {t} pt={row.get('prompt_tokens')} "
          f"re={row.get('recomputed_tokens')}")
    if c.get("names"):
        print("   gen names:", c["names"][0])
        print("   rec names:", c["names"][1])
    print("   gen:", (row.get("gen_head") or "")[:110].replace("\n", "\\n"))
    print("   rec:", (row.get("rec_head") or "")[:110].replace("\n", "\\n"))

print("\n== 大重算轮（re>4000）的比对（缓存 vs 重算的生成一致性观察）==")
for rep in r["reports"]:
    for row in rep.get("rows", []):
        if row.get("status") == 200 and (row.get("recomputed_tokens") or 0) > 4000:
            c = row.get("compare") or {}
            k = ("tool " + str(int(c.get("names_match", 0))) + "/"
                 + str(int(c.get("args_match", 0)))
                 if c.get("kind") == "tool_call"
                 else "sim " + str(c.get("similarity")))
            print(f"   {rep['file']} turn {row['turn']}: "
                  f"re={row['recomputed_tokens']} cmp={k}")
