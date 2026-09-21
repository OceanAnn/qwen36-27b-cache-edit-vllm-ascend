# Qwen3.6-27B Cache Edit 插件（vLLM-Ascend 版）

> 面向 Qwen3.6-27B（qwen3_5 混合架构：16 层 full attention + 48 层 GatedDeltaNet）
> 的 **KV Cache 删除**插件：对已完成请求的**前缀缓存链**做原地手术——删除打标段
> （如 tool_result）、上下文真缩短、KV 窗口真释放，后缀**零重算**（AMORTIZE 语义，
> attention 层 δ-rotation 位置校准 + GDN 状态保留）。
>
> **零 vLLM / vllm-ascend 源码修改**，纯插件（`vllm.general_plugins` entry point）。
> 已在 Ascend 910B × 4（TP=4）、vLLM 0.23.0 + vllm-ascend 上端到端验证。
>
> 唯一运行形态：**标准 `vllm serve` + 插件**（lmcache 风格）。原 standalone
> 内嵌服务（vllm_service.py）已移除，历史数据见 git 记录。

设计文档见 [docs/DESIGN.md](docs/DESIGN.md)，位置校准数学见
[docs/position-calibration-math.md](docs/position-calibration-math.md)，
agent 流测试计划见 [docs/AGENT-TEST.md](docs/AGENT-TEST.md)。

---

## 目录结构

```
qwen36-27b-cache-edit-vllm-ascend/
├── README.md                    # 本文件（使用说明）
├── docs/
│   ├── DESIGN.md                # 设计文档（语义/架构/算法/验证）
│   ├── AGENT-TEST.md            # 真实 agent 流模拟测试计划（27 用例）与结果
│   └── position-calibration-math.md   # δ-rotation 数学（完整推导与实测锚点）
├── cache_edit_plugin/           # ★ 插件本体（pip install -e 安装）
│   ├── __init__.py              #   register()：NPUWorker 补丁 + serve 模式注册
│   ├── serving.py               #   serve 模式集成层（路由/中间件/链注册表/
│   │                            #   ZMQ 命令通道/无状态 cache_labels 协议）
│   ├── surgery_planner.py       #   engine-core 侧：哈希链复算/块分配/行级手术计划/
│   │                            #   哈希注册/W 窗口/uncache
│   └── worker_ops.py            #   worker 侧（collective_rpc 触达 TP ranks）：
│                                #   paged K δ-rotation + K/V 行拷贝 + GDN 槽拷贝
├── pyproject.toml               # vllm.general_plugins entry point 注册
├── replay_trajectory.py         # 轨迹解析库（伪 JSON 修复/消息序列化，
│                                #   被 serve 测试工具引用；CLI 面向已移除的
│                                #   standalone 服务，仅作库用）
├── precision_test.py            # 轨迹组装/答案对比库（assemble/compare_answers，
│                                #   被 serve 测试工具引用；CLI 同上）
├── precision_test_serve.py      # serve 协议 A/B 精度测试（终态快照）
├── real_scenario_test.py        # ★ 真实场景批量测试（A/B/C 三臂 + HTML 可视化）
├── sliding_window_test.py       # ★ 滑动窗口删除测试（真实 agent 节奏 vs 批删）
├── visualize_real_results.py    # real_report.html 渲染器
├── test_serve_mode.py           # serve 模式冒烟（9 项：透传/打标/删除/审计/verify）
├── test_agent_flow.py           # 真实 agent 流模拟（27 用例，docs/AGENT-TEST.md）
├── test_surgery_e2e.py          # 引擎级端到端验证（离线 in-proc，eager）
├── test_surgery_e2e_graph.py    # 引擎级 e2e —— 图模式（入图）变体
├── test_surgery_e2e_graph2.py   # 图模式 EXACT 归因实验（W 窗口逐位复现）
├── dataset/                     # 真实轨迹样例（生产数据，不入库）
├── run_vllm_serve.sh            # ★ 服务启动器（标准 vllm serve CLI + 插件）
├── run_example3_serve.sh        # serve 协议删除矩阵（K=1..4）
├── run_real_scenario.sh         # 批量测试一键运行（自动起服务）
├── run_sliding_window.sh        # 滑窗测试一键运行
├── run_agent_flow_test.sh       # agent 流测试运行器
└── run_bg.sh                    # 引擎级 e2e 后台运行器（TARGET=脚本名）
```

---

## 环境要求

| 项 | 要求 |
|---|---|
| 硬件 | Ascend 910B × 4（27B 权重 54GB，TP=4；单卡 ≥25GB 可用）|
| 软件 | vLLM 0.23.0、vllm-ascend、CANN 运行时 |
| 模型 | Qwen3.6-27B（默认 `/models/Qwen3.6-27B`，`QWEN36_MODEL` 覆盖）|

## 安装与启动

```bash
# 1) 安装插件（仅注册 entry point，零依赖；-e 可编辑，git pull 即生效）
pip install -e /path/to/qwen36-27b-cache-edit-vllm-ascend --no-deps

# 2) 启动（标准 vllm serve + 插件自动生效；脚本内置全部必需环境变量）
bash run_vllm_serve.sh
#   vllm serve /models/Qwen3.6-27B --served-model-name qwen36-27b \
#     --tensor-parallel-size 4 --enable-prefix-caching ...（脚本内已含）
#   环境变量：QWEN36_MODEL / QWEN36_DEVICES（默认 4,5,6,7=后四卡）/
#             QWEN36_MAX_LEN=32768 / QWEN36_EAGER=1 回 eager /
#             CACHE_EDIT_RPC_PORT=25890（API↔EngineCore 命令通道）

# 3) 就绪检查（日志出现 router + chat middleware attached 即插件挂载成功）
curl -s http://localhost:8000/v1/cache/edit/health     # {"ok":true,...}
```

架构：API 进程给 app 挂 cache-edit 路由与 `/v1/chat/completions` 中间件；
EngineCore 子进程内起 ZMQ 命令通道（手术在**引擎空闲时**执行，忙时等待）。

---

## 使用协议（标准 OpenAI + 扩展字段，无状态）

无扩展字段的请求 **100% 走原生路径**。客户端每轮发送**全量 messages**，
另加可选字段：

```jsonc
{
  "model": "qwen36-27b",
  "messages": [
    {"role": "user", "content": "<tool_result 全文>\n数据入库。简短确认。"}
  ],
  "max_tokens": 384, "temperature": 0,
  "cache_labels": [                          // 打标（可多个）
    {"cache_reference": "toolu_001", "content": "<tool_result 全文>"}
  ],
  "cache_edits": [                           // 内联删除（先删后答）
    {"type": "delete", "cache_reference": "toolu_000"}
  ],
  "window_blocks": 0                         // W 窗口旋钮
}
```

规则：
1. `cache_labels[].content` 必须在渲染后的 prompt 里**逐字出现**（标签恰为
   消息末段时尾随空白由服务端 rstrip 兜底；建议标签后接说明文字）；
2. 删除后客户端重发的 messages 应是**去掉已删段后**的形态（与压缩链
   逐字对齐，前缀才能命中）；
3. `cache_reference` 全局单次使用：未声明→404、已删→409；批内重复/跨链
   混删→400；打标请求暂不支持 `stream=true`（v1）；
4. `window_blocks`：0=纯 AMORTIZE（毫秒级删除、零重算、保留残影）；
   ≥后缀块数=EXACT（真遗忘）。

响应在标准字段之外附加：`usage.cached_tokens / recomputed_tokens /
cache_deleted_input_tokens`、`deleted[]`（手术回执：tokens/surgery_ms/
blocks_injected）、`cache_labels_registered`。

专属端点：

| 端点 | 用途 |
|---|---|
| `POST /v1/cache_edits` `{"edits":[...], "window_blocks":0}` | 独立批量删除（原子） |
| `GET /v1/cache/inspect` | 链账本 + 引擎块级审计 |
| `POST /v1/cache/verify` `{"text":"hi","max_tokens":64}` | 自包含 A/B 命中验证（debug） |
| `GET /v1/cache/edit/health` | 健康检查 |

错误码：`400` 校验/歧义；`404` 引用未声明；`409` 已删过/手术目标不在缓存
（链不足一块或被逐出）。

### 最小流程（agent 视角）

```
1. tool_result 到达 → messages 里全文 + cache_labels 声明（正常对话，缓存积累）
2. 某段没用了 → cache_edits 删除（W=0，毫秒级）或下一轮 chat 内联删除
3. 下一轮全量重发（去掉已删段）→ 自动命中压缩链（cached_tokens 为证）
4. 需要真遗忘（删错误内容）→ window_blocks 给大值
```

---

## 测试体系

### 冒烟（9 项，~8 分钟）

```bash
python3 test_serve_mode.py     # 期望：SUMMARY: 9 PASS / 0 FAIL
```

实测（2026-09-19，图模式 32K）：原生透传 ✓；打标二轮命中 4608/5625；
内联删除 3020 tok（手术 190.9ms）后命中压缩链 ✓；409/inspect ✓；
verify A 1536 vs B 0 ✓。

### 真实 agent 流模拟（27 用例，docs/AGENT-TEST.md）

```bash
bash run_agent_flow_test.sh    # 期望：AGENT_FLOW_TEST_RESULT: PASS
```

实测：逐轮回放命中块对齐零偏差；中流删除回执+压缩链命中；保留段事实
零错误；被删段无幻觉（残影/诚实/回查三态）；EXACT 真遗忘；契约 8/8；
手术在途排队不打断生成。

### 两种删除测试方法（批量，都保留按需选用）

| | 终态批删（`run_real_scenario.sh`） | 滑动窗口（`run_sliding_window.sh`） |
|---|---|---|
| 脚本 | `real_scenario_test.py` | `sliding_window_test.py` |
| 删除时机 | 终态一次删完所有旧 tool_result | 逐轮回放中**边走边删**（存活 > K 即删最老） |
| 模拟场景 | "会话攒到最后一次性清理" | **真实 agent 节奏**：新结果到达 → 旧的腾位置 |
| 臂设计 | A 不删 / B 批删 / C 无插件基线 | A 不删 / B 滑窗 / C 批删（同场对比） |
| 指标侧重 | 删除正确性 + 插件净收益（B vs C） | 逐轮命中曲线（dip→愈合）+ 全会话总重算 |
| 报告 | `real_report.html` | `sw_report.html`（红条=删除轮） |

```bash
VLLM_PORT=8915 bash run_real_scenario.sh dataset/ results_real
VLLM_PORT=8915 bash run_sliding_window.sh dataset/ results_sw
#   KEEP_RECENT=5（策略）GEN_TOKENS=2048（生成上限，0=不限）
```

真实场景实测（生产轨迹，图模式 32K）：
- 批删：example3 删 10 段 4863 tok（133ms/段），A/B 核心数字全保留，
  无幻觉；批删段数多时命中恢复率下降（链式传导 ~0.4 块/段）。
- 滑窗：**全程重算追平不删除基线**（example3 K=5：33737 vs 33916，
  批删 45949）；删除轮 dip 62%→下一轮**愈合回 97%**；example2 K=1
  滑窗甚至低于基线（17902 vs 21124——删掉的内容后续轮不再计算）。

### 删除档位矩阵（单轨迹细测）

```bash
bash run_example3_serve.sh dataset/example3.json results_serve_matrix
#   KS="1 2 3 4" GEN_TOKENS=512；内部 precision_test_serve.py
```

### 引擎级端到端（离线 in-proc，独占 NPU，先停服务）

```bash
TARGET=test_surgery_e2e bash run_bg.sh        # 日志 /tmp/surgery_e2e.log
TARGET=test_surgery_e2e_graph bash run_bg.sh  # 图模式变体
```

---

## 实测结果汇总（910B×4 TP=4）

- **引擎级 e2e**（`test_surgery_e2e.py`）：命中 `3072/3072` 精确；手术 193ms
  （删 2256 token）；写回自检 1536 行 0 mismatch；浅层 K 前缀 bad=0 /
  后缀（旋转）bad 0.4%（bf16 地板）/ V 精确；生成分叉点 ≡ 平台重跑噪声。
- **图模式（入图）**（`test_surgery_e2e_graph*.py`）：手术机制与 eager 完全
  一致；EXACT 归因实验 **A ≡ D0 96/96 逐位**；decode **~5×**
  （96 token 17.4s→3.1s）。生产建议 `QWEN36_EAGER=0`。
- **删除性能**（同删除双策略，standalone 路径实测）：AMORTIZE 删除
  **287ms** vs EXACT 331ms（10.8K 会话删 3311 tok）；下轮命中收敛
  6144/6144；手术为纯数据搬运（无前向 FLOPs）。
- **serve 模式**（`test_serve_mode.py` / `test_agent_flow.py`）：9/9 与
  27/27 全过（见上）。

---

## 语义边界（重要）

- **AMORTIZE（W=0）**：模型仍"记得"被删内容（GDN 状态残影 + 后缀 V 携带
  被删段影响）。适合"删正确内容腾窗口"，不适合"遗忘错误内容"。
- **EXACT（W 覆盖全部后缀块）**：接缝后全部重算，真遗忘。
- 中间 k 值 = 混合（接缝邻域精确、远处残影）。
- 打标段必须与已有段不交叉；块大小 1536 token（mamba 对齐模式决定），
  手术注入以整块为单位，跨段行级映射由 planner 自动处理。
- 滑窗（边走边删）每条缝后有愈合轮，缺口不累积——**建议 agent 采用
  滑动窗口节奏而非攒批删除**（实测全程重算追平不删除基线）。
