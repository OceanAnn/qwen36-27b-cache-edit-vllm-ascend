# 懒删除基准测试部署指南（LAZY-BENCH-GUIDE）

> 适用：在其他 NPU 机器上部署并运行 cache-edit 插件的懒删除完整基准
> （性能 / 精度 / KV 收益三维度，四臂对比）。
> 参照实现与数据：`bench_lazy_delete.py` + `visualize_bench.py` +
> `run_lazy_bench.sh`，实测报告见 `results_lazy_bench/report.html`。

---

## 1. 测试什么

四臂滑窗逐轮删除对比（keep_recent=5，同一轨迹逐轮回放）：

| 臂 | 配置 | 客户端策略 | 验证目标 |
|---|---|---|---|
| A 原生 | 不删除 | 不修剪（上下文膨胀） | 基线上界 |
| B 立即 | 删除 defer=false | 立即修剪重发 | 现有行为 |
| C 懒-乐观 | 删除 defer=true | deferred 即修剪重发 | 量化分叉重算代价 |
| D 懒-保守 | 删除 defer=true | deferred 段保留，flush 后统一修剪 | 懒删除收益路径 |

三维度指标：
- **性能**：E2E 总时长（逐请求实测）、TTFT（`/metrics` 臂级差分）、
  增量时延（`(E2E−TTFT)/生成token数` 估算，非流式口径引擎不统计 TPOT）、
  删除请求时延、臂总耗时（chat+删除+flush）
- **精度**：保留段/已删段事实题判定 + 回答全文落盘（JSONL/HTML 可审计）；
  C/D 臂含「deferred 期间追问」用例（展示遗忘延迟）
- **KV 收益**：逐轮命中率、重算 token、手术次数与耗时、缓存占用

## 2. 前置环境

| 项 | 要求 |
|---|---|
| 硬件 | 4 × 映腾 910B（32GB），TP=4 |
| 软件 | CANN（与现容器一致）、docker、vllm 0.23 + vllm-ascend（容器内） |
| 模型 | Qwen3.6-27B 本地路径（示例 `/models/Qwen3.6-27B`） |
| 数据 | `dataset/example3.json` 风格轨迹（多轮 + 多 tool_result） |

容器需可见 4 张 NPU（`ls /dev/davinci*`），显存余量 ≥ 0.8×32GB/卡
（`--gpu-memory-utilization 0.78`）。

## 3. 部署步骤

### 3.1 同步代码

需同步到容器内插件目录（示例路径，按实际调整）：

```
cache_edit_plugin/            ← 插件（serving.py 含懒删除 + defer 字段 +
                                 /v1/cache/reset；session_state.py 含 pending 队列；
                                 surgery_planner.py 含幂等/部分缓存复用）
bench_lazy_delete.py          ← 基准主脚本（放 vllm_plugin/ 根目录）
visualize_bench.py            ← 报告生成
run_lazy_bench.sh             ← 一键运行（起 serve → 测 → 报告 → 释放卡）
replay_trajectory.py          ← 轨迹解析依赖（仓库自带）
dataset/example3.json         ← 测试数据
```

scp 示例（按实际服务器/容器名替换）：

```bash
scp -P <port> cache_edit_plugin/*.py <user>@<host>:/tmp/
ssh -p <port> <user>@<host> '
  docker cp /tmp/serving.py        <ctr>:/workspace/.../cache_edit_plugin/
  docker cp /tmp/session_state.py  <ctr>:/workspace/.../cache_edit_plugin/
  docker cp /tmp/surgery_planner.py <ctr>:/workspace/.../cache_edit_plugin/
  # bench / visualize / run 脚本放 vllm_plugin 根目录
'
```

### 3.2 一键运行

```bash
docker exec <ctr> bash -c \
  "cd /path/to/qwen36-27b-cache-edit-vllm-ascend && bash run_lazy_bench.sh"
# run_lazy_bench.sh 以脚本自身位置定位工作目录（不依赖固定 checkout 路径）
```

脚本内置流程：
1. 记录卡占用 → 2. 起 serve（`ASCEND_RT_VISIBLE_DEVICES=0,1,2,3`，
   `CACHE_EDIT_LAZY_DELETE=4096`，`CACHE_EDIT_MERGE_SPANS=1`，
   `gpu-memory-utilization 0.78`，首次加载约 5-8 分钟）→
   3. 四臂基准（每臂前 `POST /v1/cache/reset` 清缓存冷启动，臂间完全隔离）→
   4. 生成 `report.html` → 5. 停 serve 释放卡 → 6. 汇总输出

总耗时约 15-20 分钟（含模型加载）。

### 3.3 常用参数

- **换数据集**：`bash run_lazy_bench.sh dataset/other_traj.json`
  （轨迹需为 example3 同构格式：`request.messages` + `tools` + `system`）
- **换卡**：编辑 `run_lazy_bench.sh` 的 `ASCEND_RT_VISIBLE_DEVICES`
  （注意 docker 挂载可能重排 davinci 编号——以 `npu-smi info` 的 BusID
  对照确认实际用的物理卡）
- **懒阈值**：`CACHE_EDIT_LAZY_DELETE`（默认 4096 token ≈ 2.7 块；
  建议取「2-3 个平均段大小」，阈值越小越接近立即删除）。
  bench 侧重试阈值：`--lazy-tokens <n>`（缺省自动读服务端 health 回显）
- **远端服务地址**：`python3 bench_lazy_delete.py --base-url
  http://<host>:<port> ...`（或 `BENCH_BASE_URL` 环境变量），基准机与
  serve 机分离时使用
- **单跑部分臂**：`python3 bench_lazy_delete.py --arms B,D ...`

## 4. 结果解读

产出 `results_lazy_bench/`：

| 文件 | 内容 |
|---|---|
| `report.html` | 单文件可视化报告（总览卡片 / 逐轮折线 / 柱状对比 / 精度对照表 / 明细） |
| `report.json` | 全部汇总数据（臂 × 指标） |
| `requests.jsonl` | 逐请求原始记录（含每条回答全文，精度审计用） |
| `run.log` | 控制台输出 |

关键看什么（以 example3 实测为参照，2026-09-22，910B×4 TP=4）：

| 指标 | A 原生 | B 立即 | C 懒-乐观 | D 懒-保守 |
|---|---|---|---|---|
| E2E 均值 | 2.49s | **1.77s** | 2.34s | 2.11s |
| 臂总耗时 | 17.4s | 21.9s | **17.3s** | 17.6s |
| 命中率 | 77.0% | **76.0%** | 60.8% | 69.4% |
| 累计重算 | 33033 | **31573** | 51541 | 41391 |
| 删除请求均时延 | — | 958ms | **82ms** | 155ms |
| TTFT 均值 | 911ms | 915ms | 1688ms | 1174ms |

三条核心结论：
1. **立即删除（B）的删除请求很贵**（手术+尾块补算 ~1s/次），臂总耗时最差；
   懒-保守（D）省 20% 总耗时，单次删除秒级变毫秒级（deferred 82-155ms）
2. **懒-乐观（C）是错误用法**：deferred 即修剪导致重发与缓存分叉，
   重算比 B 多 63%、TTFT 最差——懒删除必须配保守客户端（等 flush 再修剪）
3. **精度四臂等价**（保留段全对；已删段同为 AMORTIZE 残影语义）；
   C/D 在 deferred 期间追问可见内容（遗忘延迟的直接体现）——
   隐私敏感场景应保持默认立即删除（`CACHE_EDIT_LAZY_DELETE=0`）

## 5. 故障排查

| 现象 | 处理 |
|---|---|
| serve 启动超时 | 查 `/tmp/vllm_serve.log`；确认卡空闲（`npu-smi info`）与显存余量 |
| `/metrics TTFT count 增量 = 0` | 该 vllm 版本不统计非流式 TTFT → 报告自动标 N/A，E2E 不受影响 |
| 精度场景 `SKIPPED 无可构造特征事实题` | 该轨迹 tool_result 无 4-8 位可提取数字字段——换轨迹或在 `extract_fact` 中扩展正则 |
| 删除 404 not tracked | 数据段未注册（删除先于本轮 chat）——正常不应出现（脚本已按「上轮已注册段」过滤），出现则检查轨迹的 msg_idx 分布 |
| 臂间缓存污染 | 确认每臂开头日志 `[reset] st=200`（`/v1/cache/reset` 失败时检查引擎 op `reset_cache` 是否存在） |
| 测试完卡未释放 | 等 30s 后复查（NPU 回收有延迟）；仍占用则 `pkill -9 -f "vllm serve"; pkill -9 -f VLLM::; pkill -9 -f spawn_main`；注意区分外部负载（进程计数列非 0 但容器内无进程） |

## 6. 跑完清理

`run_lazy_bench.sh` 第 5/6 步自动停 serve 并回显显存。手动兜底：

```bash
docker exec <ctr> bash -c '
  pkill -9 -f "vllm serve"; pkill -9 -f "VLLM::"; pkill -9 -f spawn_main
  sleep 5; npu-smi info | grep 0000:   # 每卡应回到 ~2.8GB 基线
'
```

结果目录建议随测试归档（`report.html` 直接浏览器打开）。
