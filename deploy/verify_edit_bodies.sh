#!/usr/bin/env bash
# 手工验证的自动化版：按 deploy/edit_bodies/README.md 的顺序跑 T0-T3，
# 打印每轮 usage + 关键 inspect，末尾自动 reset（不占用你的手工场次）。
# 用法：bash /workspace/invasive-cache-edit/deploy/verify_edit_bodies.sh
B="$(cd "$(dirname "$0")" && pwd)/edit_bodies"
U=${EDIT_BODIES_URL:-http://localhost:8915}

usage() {
  curl -s $U/v1/chat/completions -H 'Content-Type: application/json' \
    -d @$B/$1.json | python3 -c "
import json,sys
r=json.load(sys.stdin)
u=r['usage']
pd=u.get('prompt_tokens_details') or {}
m=r.get('cache_marks') or {}
print('  prompt=%s cached=%s deleted=%s marks=%s' % (
    u['prompt_tokens'], u.get('cached_tokens'),
    pd.get('cache_deleted_input_tokens'),
    {k:v for k,v in m.items() if v}))
"
}

insp() {
  curl -s $U/v1/cache/inspect | python3 -c "
import json,sys
d=json.load(sys.stdin)
s=d['sessions'].get('manual-edit-demo') or {}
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
echo "== reset done (ready for manual run) =="
