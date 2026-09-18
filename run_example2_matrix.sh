#!/bin/bash
# example2 删除数量矩阵测试：删 1/2/3/4 个 tool_result 的精度对照
# 用法: bash run_example2_matrix.sh [数据文件] [结果目录]
#   GEN_TOKENS=512  生成上限
# 需服务已启动（run_precision_service.sh）
cd "$(dirname "$(readlink -f "$0")")" || exit 1

DATA=${1:-dataset/example2.json}
OUT=${2:-results_example2}
GEN=${GEN_TOKENS:-512}
mkdir -p "$OUT"

if ! curl -s -m 3 http://localhost:8000/v1/session >/dev/null 2>&1; then
  echo "ERROR: service not reachable at localhost:8000 (先运行 run_precision_service.sh)"
  exit 1
fi

for K in 1 2 3 4; do
  echo ""
  echo "============================================================"
  echo "  删除 $K 个 tool_result（最老的 $K 个）"
  echo "============================================================"
  python3 -u precision_test.py "$DATA" --reask --delete-count "$K" \
      --gen-tokens "$GEN" --out-dir "$OUT/del$K" 2>&1 | tee "$OUT/del$K.log"
done

echo ""
echo "============================================================"
echo "  矩阵完成。结果："
echo "    $OUT/del{1,2,3,4}/precision_report.json"
echo "    $OUT/del{1,2,3,4}/precision_summary.txt"
echo "  对比视图："
python3 - "$OUT" <<'EOF'
import json, sys
out = sys.argv[1]
print(f"{'K':>2} {'deleted_tok':>11} {'surgery_ms':>10} "
      f"{'B_hit':>16} {'match':>14}  B_reply_head")
for k in (1, 2, 3, 4):
    try:
        r = json.load(open(f"{out}/del{k}/precision_report.json"))
        x = r["results"][0]
        b = x["arm_B"]
        c = x["compare"]
        verdict = (f"names={c['names_match']},args={c['args_match']}"
                   if c["kind"] == "tool_call"
                   else f"sim={c['similarity']}")
        print(f"{k:>2} {b['deleted_tokens']:>11} {b['surgery_ms']:>10} "
              f"{b['cached']:>7}/{b['prompt']:<8} {verdict:>14}  "
              f"{b['reply'][:40]!r}")
    except Exception as e:
        print(f"{k:>2}  (missing: {e})")
EOF
