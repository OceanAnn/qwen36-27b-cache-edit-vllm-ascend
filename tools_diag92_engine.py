#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""92/B engine-side diagnosis: full receipts + inspect after each phase."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay_trajectory import load_records
import bench_lazy_delete as B

B.BASE = "http://localhost:8915"
SID = "diag92"
KEEP = 5


def core_state():
    st, r = B.call("/v1/cache/inspect")
    if st != 200:
        return "inspect st=%d" % st
    eng = r.get("engine") or {}
    sess = (r.get("sessions") or {}).get(SID) or {}
    chs = sess.get("chains") or []
    chain = ("chain n=%s eng_cached=%s" %
             (chs[-1].get("num_tokens") if chs else None,
              chs[-1].get("engine_cached_blocks") if chs else None)
             ) if chs else "chain none"
    return ("core full=%s hash_map=%s free=%s | %s"
            % (eng.get("full_blocks"), eng.get("hash_map_size"),
               eng.get("free_blocks"), chain))


def main():
    rec = load_records("error_dataset/92.jsonl")[-1]
    rec["_system"] = B.system_text(rec)

    st, r = B.call("/v1/cache/reset", {})
    print("[reset] st=%s %s" % (st, r))
    print("[after reset] %s" % core_state())

    full_msgs, full_labels = B.build_msgs(rec)
    t0 = time.time()
    prep = B.chat(full_msgs, sid=SID, labels=full_labels, max_tokens=1)
    print("[prep] st=%s wall=%.1fs usage=%s"
          % (prep["st"], time.time() - t0,
             json.dumps(prep.get("usage") or {})))
    print("[after prep] %s" % core_state())

    all_tids = [t for t, _ in B.tool_refs(rec)]
    keep = set(all_tids[-KEEP:])
    del_tids = [t for t in all_tids if t not in keep]
    print("[plan] segs=%d del=%d" % (len(all_tids), len(del_tids)))

    for i, t in enumerate(del_tids):
        body = {"session_id": SID,
                "edits": [{"type": "delete", "cache_reference": t}],
                "defer": False}
        t0 = time.time()
        st, r = B.call("/v1/cache_edits", body, timeout=300)
        dl = (r or {}).get("deleted") or []
        errs = (r or {}).get("errors") or []
        d = dl[0] if dl else {}
        print("[%2d] %s st=%s wall=%.1fs tok=%s inj=%s skip=%s ms=%s %s"
              % (i, t[-12:], st, time.time() - t0, d.get("tokens"),
                 d.get("blocks_injected"), d.get("blocks_skipped"),
                 d.get("surgery_ms"),
                 ("ERR:" + json.dumps(errs)[:80]) if errs else ""))
    print("[after deletes] %s" % core_state())

    ask_msgs, ask_labels = B.build_msgs(rec, drop_ids=set(del_tids))
    t0 = time.time()
    res = B.chat_stream(ask_msgs, sid=SID, labels=ask_labels,
                        max_tokens=8, echo=False)
    u = res.get("usage") or {}
    print("[ask] st=%s wall=%.1fs prompt=%s cached=%s"
          % (res.get("st"), time.time() - t0,
             u.get("prompt_tokens"), u.get("cached_tokens")))
    print("[after ask] %s" % core_state())


if __name__ == "__main__":
    main()
