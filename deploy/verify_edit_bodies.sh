#!/usr/bin/env bash
# 手工验证的自动化版（流式）：按 deploy/edit_bodies/README.md 的顺序跑 T0-T3，
# 打印每轮 SSE usage 尾帧 + 关键 inspect，末尾自动 reset。
# 用独立 scratch sid（verify-edit-bodies）——不占用手工用的 manual-edit-demo-s，
# 账本/注册表互不干扰；跑完你照样可以手工跑自己的 sid。
# 用法：bash /workspace/invasive-cache-edit/deploy/verify_edit_bodies.sh
B="$(cd "$(dirname "$0")" && pwd)/edit_bodies"
U=${EDIT_BODIES_URL:-http://localhost:8915}
SID=verify-edit-bodies

usage() {
  python3 - "$B/$1.json" "$SID" "$U" <<'PY'
import json, sys, urllib.request
body = json.load(open(sys.argv[1], encoding="utf-8"))
body["cache_edit_id"] = sys.argv[2]
req = urllib.request.Request(
    sys.argv[3] + "/v1/chat/completions",
    data=json.dumps(body).encode("utf-8"),
    headers={"Content-Type": "application/json"})
u, marks = {}, {}
for line in urllib.request.urlopen(req).read().decode().splitlines():
    if not line.startswith("data: ") or line.strip() == "data: [DONE]":
        continue
    d = json.loads(line[6:])
    if d.get("usage"):
        u, marks = d["usage"], d.get("cache_marks") or {}
pd = u.get("prompt_tokens_details") or {}
print("  prompt=%s cached=%s deleted=%s marks=%s" % (
    u.get("prompt_tokens"), u.get("cached_tokens"),
    pd.get("cache_deleted_input_tokens"),
    {k: v for k, v in marks.items() if v}))
PY
}

insp() {
  curl -s $U/v1/cache/inspect | python3 -c "
import json,sys
d=json.load(sys.stdin)
s=d['sessions'].get('$SID') or {}
e=d['engine']
print('  inspect: chain_tokens=%s blocks=%s block_ids=%s free=%s hash_map=%s' % (
    s.get('chain_tokens'), s.get('engine_cached_blocks'),
    s.get('chain_block_ids'), e['free_blocks'], e['hash_map_size']))
"
}

curl -s -X POST $U/v1/cache/reset > /dev/null
echo "== T0 register =="; usage t0_register; insp
echo "== T1 delete ==";   usage t1_delete;     insp
echo "== T2 next ==";     usage t2_next
echo "== T3 resend ==";   usage t3_resend;     insp
curl -s -X POST $U/v1/cache/reset > /dev/null
echo "== reset done (scratch sid, manual run unaffected) =="
