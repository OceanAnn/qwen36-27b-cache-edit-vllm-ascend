import sys, os, json
from collections import Counter

sys.path.insert(0, '/workspace/qwen36-27b-cache-edit-vllm-ascend')
os.chdir('/workspace/qwen36-27b-cache-edit-vllm-ascend')
from replay_trajectory import load_records
import bench_lazy_delete as B
system_text = B.system_text

KEEP = 5
def analyze(fn):
    print("=" * 70)
    print("FILE:", fn)
    rec = load_records(fn)[-1]
    rec["_system"] = system_text(rec)
    all_tids = [t for t, _ in B.tool_refs(rec)]
    print("segments:", len(all_tids), "delete:", max(0, len(all_tids) - KEEP))
    tidc = Counter(all_tids)
    dups_tid = {t: n for t, n in tidc.items() if n > 1}
    if dups_tid:
        print("!! DUPLICATE tool_use_id:", dups_tid)
    msgs, labels = B.build_msgs(rec)
    full_text = "\n".join(m["content"] for m in msgs)
    # resolve spans the way the plugin does (occurrence-th find)
    spans = {}
    for lb in labels:
        txt = lb["content"]
        occ = lb.get("occurrence", 1)
        pos, start = -1, 0
        for _ in range(occ):
            pos = full_text.find(txt, start)
            if pos < 0:
                break
            start = pos + 1
        if pos < 0:
            print("!! label not found in prompt:", lb["cache_reference"],
                  "occ", occ, "content head:", txt[:40])
            continue
        spans[lb["cache_reference"]] = (pos, pos + len(txt))
    # duplicate contents among labels
    cc = Counter(lb["content"] for lb in labels)
    dups = {c[:50]: n for c, n in cc.items() if n > 1}
    print("dup label contents:", len(dups))
    for c, n in list(dups.items())[:5]:
        print("   x", n, repr(c))
    # span collisions (two labels with overlapping spans)
    items = sorted(spans.items(), key=lambda kv: kv[1][0])
    for i in range(1, len(items)):
        (t1, (a1, b1)), (t2, (a2, b2)) = items[i-1], items[i]
        if a2 < b1:
            print("!! OVERLAP:", t1, (a1, b1), "vs", t2, (a2, b2))
    # simulate bench delete loop: one ref per request, left-to-right,
    # serving.py per-span label rewrite (pure delete L=0; overlap -> drop)
    keep = set(all_tids[-KEEP:]) if len(all_tids) > KEEP else set(all_tids)
    del_tids = [t for t in all_tids if t not in keep]
    cur = dict(spans)
    events = []
    for t in del_tids:
        if t not in cur:
            events.append(("DELETE-404", t, "not tracked at delete time"))
            continue
        A, Bb = cur.pop(t)
        net = Bb - A
        for t2 in list(cur):
            a2, b2 = cur[t2]
            if a2 >= Bb:
                cur[t2] = (a2 - net, b2 - net)
            elif b2 > A:
                del cur[t2]
                events.append(("LABEL-DROPPED", t2, "dropped while deleting", t))
    for e in events:
        print("!!", *e)
    if not events:
        print("B-arm delete loop simulation: CLEAN (no 404, no dropped labels)")
    # BT arm: ask labels occurrence-shift check (deleted dup + kept dup)
    print("--- BT ask resend label check ---")
    # after tombstone replacement, kept labels re-registered in ask prompt:
    # occurrence numbering must still be valid in the NEW prompt
    msgs2, labels2 = B.build_msgs(rec, drop_ids=set(del_tids),
                                  tombstones={t: "[TOMB]\n" for t in del_tids})
    full2 = "\n".join(m["content"] for m in msgs2)
    for lb in labels2:
        txt = lb["content"]
        occ = lb.get("occurrence", 1)
        n = full2.count(txt)
        if occ > n:
            print("!! BT-ASK label occurrence exceeds prompt:", lb["cache_reference"],
                  "declared occ", occ, "prompt has", n)
    print("BT ask label check done:", len(labels2), "labels")

if __name__ == "__main__":
    # 用法：python3 -X utf8 tools_dup_check.py [文件或目录...]
    # 默认 dataset/ 下的 example*.json。检查轨迹数据是否会触发
    # 删除 404（重复内容 occurrence 错位 / span 重叠 / 标签被手术重写丢弃）
    args = sys.argv[1:] or ["dataset"]
    files = []
    for a in args:
        if os.path.isdir(a):
            import glob as _g
            files += sorted(_g.glob(os.path.join(a, "*.json"))
                            + _g.glob(os.path.join(a, "*.jsonl")))
        else:
            files.append(a)
    for fn in files:
        try:
            analyze(fn)
        except Exception:
            import traceback
            traceback.print_exc()
    print("=" * 70)
    print("checked", len(files), "files")
