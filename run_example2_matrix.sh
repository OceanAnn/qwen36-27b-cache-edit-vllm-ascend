#!/bin/bash
# 真实轨迹终态删除矩阵测试：删 1/2/3/4 个（最老）tool_result 的精度对照
# 用法: bash run_example2_matrix.sh [文件1 文件2 ...] [结果目录]
#   默认文件: dataset/example2.json dataset/example3.json
#   GEN_TOKENS=512 生成上限；KS="1 2 3 4" 可调删除档位
# 需服务已启动（run_precision_service.sh）
cd "$(dirname "$(readlink -f "$0")")" || exit 1

FILES=${*:-}
if [ -z "$FILES" ]; then
  FILES="dataset/example2.json dataset/example3.json"
fi
# 最后一个参数若不含 .json 且是目录/已存在，视为结果目录
OUT=results_matrix
for f in "$@"; do
  case "$f" in
    *.json|*.jsonl) ;;
    *) OUT="$f"; FILES="${FILES% $f}" ;;
  esac
done
GEN=${GEN_TOKENS:-512}
KS=${KS:-"1 2 3 4"}
mkdir -p "$OUT"

if ! curl -s -m 3 http://localhost:8000/v1/session >/dev/null 2>&1; then
  echo "ERROR: service not reachable at localhost:8000 (先运行 run_precision_service.sh)"
  exit 1
fi

for DATA in $FILES; do
  BASE=$(basename "$DATA" .json)
  for K in $KS; do
    echo ""
    echo "============================================================"
    echo "  $BASE : 删除 $K 个 tool_result（最老的 $K 个）"
    echo "============================================================"
    python3 -u precision_test.py "$DATA" --reask --delete-count "$K" \
        --gen-tokens "$GEN" --out-dir "$OUT/${BASE}_del$K" 2>&1 \
        | tee "$OUT/${BASE}_del$K.log"
  done
done

echo ""
echo "============================================================"
echo "  矩阵完成。对比视图："
python3 - "$OUT" <<'EOF'
import glob, json, os, sys
out = sys.argv[1]
rows = sorted(glob.glob(f"{out}/*_del*/precision_report.json"))
print(f"{'file:K':>16} {'del_tok':>7} {'surg_ms':>7} {'B_hit':>14} "
      f"{'verdict':>22}  B_reply_head")
for rp in rows:
    tag = os.path.basename(os.path.dirname(rp)).replace("_del", ":K")
    try:
        r = json.load(open(rp))
        x = r["results"][0]
        b = x["arm_B"]
        c = x["compare"]
        verdict = (f"names={c['names_match']},args={c['args_match']}"
                   if c["kind"] == "tool_call" else f"text_sim={c['similarity']}")
        print(f"{tag:>16} {b['deleted_tokens']:>7} {b['surgery_ms']:>7} "
              f"{b['cached']:>6}/{b['prompt']:<7} {verdict:>22}  "
              f"{b['reply'][:36]!r}")
    except Exception as e:
        print(f"{tag:>16}  (missing: {e})")
EOF
