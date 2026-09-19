#!/bin/bash
# serve 模式真实轨迹删除矩阵：example3，删最老 K 个 tool_result 的精度对照
# 用法: bash run_example3_serve.sh [文件] [结果目录]
#   KS="1 2 3 4" 删除档位；GEN_TOKENS=512 生成上限
# 需 serve 已启动（run_vllm_serve.sh）
cd "$(dirname "$(readlink -f "$0")")" || exit 1

DATA=${1:-dataset/example3.json}
OUT=${2:-results_serve_matrix}
GEN=${GEN_TOKENS:-512}
KS=${KS:-"1 2 3 4"}
mkdir -p "$OUT"

if ! curl -s -m 3 http://localhost:8000/v1/cache/edit/health | grep -q '"ok":true'; then
  echo "ERROR: serve not reachable at localhost:8000 (先运行 run_vllm_serve.sh)"
  exit 1
fi

BASE=$(basename "$DATA" .json)
for K in $KS; do
  echo ""
  echo "============================================================"
  echo "  $BASE (serve) : 删除 $K 个 tool_result（最老的 $K 个）"
  echo "============================================================"
  python3 -u precision_test_serve.py "$DATA" --reask --delete-count "$K" \
      --gen-tokens "$GEN" --out-dir "$OUT/${BASE}_del$K" 2>&1 \
      | tee "$OUT/${BASE}_del$K.log"
done

echo ""
echo "============================================================"
echo "  矩阵完成。对比视图："
python3 - "$OUT" <<'EOF'
import glob, json, os, sys
out = sys.argv[1]
rows = sorted(glob.glob(f"{out}/*_del*/precision_report.json"))
print(f"{'file:K':>16} {'del_tok':>7} {'surg_ms':>8} {'B_hit':>14} "
      f"{'verdict':>24}  B_reply_head")
for rp in rows:
    tag = os.path.basename(os.path.dirname(rp)).replace("_del", ":K")
    try:
        r = json.load(open(rp))
        x = r["results"][0]
        b = x["arm_B"]
        c = x["compare"]
        verdict = (f"names={c['names_match']},args={c['args_match']}"
                   if c["kind"] == "tool_call" else f"text_sim={c['similarity']}")
        print(f"{tag:>16} {b['deleted_tokens']:>7} {b['surgery_ms']:>8} "
              f"{b['cached']:>6}/{b['prompt']:<7} {verdict:>24}  "
              f"{b['reply'][:36]!r}")
    except Exception as e:
        print(f"{tag:>16}  (missing: {e})")
EOF
