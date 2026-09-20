#!/bin/bash
# 真实场景一键测试：启动服务（如未运行）→ 轨迹文件夹批量 A/B 测试 → HTML 可视化
# 用法: bash run_real_scenario.sh [轨迹文件夹] [结果目录]
#   可选环境变量：
#     KEEP_RECENT=5     保留最近 K 个 tool_result（当前代用策略）
#     GEN_TOKENS=640    生成上限
#     DATA_DIR=... / OUT_DIR=...  等价于位置参数
# 产出：$OUT/real_report.json + real_report.txt + real_report.html
cd "$(dirname "$(readlink -f "$0")")" || exit 1

DATA=${1:-${DATA_DIR:-dataset}}
OUT=${2:-${OUT_DIR:-results_real}}
KEEP_RECENT=${KEEP_RECENT:-5}
GEN=${GEN_TOKENS:-2048}
PORT=${VLLM_PORT:-8000}

mkdir -p "$OUT"

# ---------- 1) 服务：检查 → 不在则启动 → 等就绪 ----------
HEALTH="http://localhost:$PORT/v1/cache/edit/health"
if ! curl -s -m 3 "$HEALTH" | grep -q '"ok":true'; then
  echo "== serve 未运行，启动中（首次约 5-8 分钟）..."
  bash run_vllm_serve.sh
  ok=""
  for i in $(seq 1 100); do
    if curl -s -m 3 "$HEALTH" | grep -q '"ok":true'; then ok=1; break; fi
    sleep 5
  done
  if [ -z "$ok" ]; then
    echo "ERROR: serve 启动超时，查 /tmp/vllm_serve.log"; exit 1
  fi
fi
echo "== serve 就绪: $HEALTH"

# ---------- 2) 批量 A/B 测试 ----------
echo "== 批量测试：DATA=$DATA KEEP_RECENT=$KEEP_RECENT GEN=$GEN OUT=$OUT"
python3 -u real_scenario_test.py "$DATA" \
    --base-url "http://localhost:$PORT" \
    --keep-recent "$KEEP_RECENT" --gen-tokens "$GEN" \
    --out-dir "$OUT" 2>&1 | tee "$OUT/run.log"
st=${PIPESTATUS[0]}
if [ "$st" != "0" ]; then
  echo "ERROR: 测试失败（见上 / $OUT/run.log）"; exit "$st"
fi

# ---------- 3) 可视化 ----------
python3 visualize_real_results.py "$OUT" || exit 1

echo
echo "============================================================"
echo "  完成。结果："
echo "    $OUT/real_report.txt    # 控制台汇总"
echo "    $OUT/real_report.json   # 原始数据"
echo "    $OUT/real_report.html   # 可视化（A/B 回答对照 + 收益图表）"
echo "  下载查看：scp -P 20002 root@<server>:/tmp/report.html .（或端口转发后浏览）"
echo "============================================================"
