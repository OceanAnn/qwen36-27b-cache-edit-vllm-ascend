# Qwen3.6-27B Cache Edit 插件（vLLM-Ascend 版）

> 面向 Qwen3.6-27B（qwen3_5 混合架构：16 层 full attention + 48 层 GatedDeltaNet）
> 的 **KV Cache 删除**插件：对已完成请求的**前缀缓存链**做原地手术——删除打标段
> （如 tool_result）、上下文真缩短、KV 窗口真释放，后缀**零重算**（AMORTIZE 语义，
> attention 层 δ-rotation 位置校准 + GDN 状态保留）。
>
> **零 vLLM / vllm-ascend 源码修改**，纯插件（`vllm.general_plugins` entry point）。
> 已在 Ascend 910B × 4（TP=4）、vLLM 0.23.0 + vllm-ascend 上端到端验证。

设计文档见 [docs/DESIGN.md](docs/DESIGN.md)，位置校准数学见
[docs/position-calibration-math.md](docs/position-calibration-math.md)，
**请求体严格规范（各场景 body/响应/错误码）见 [docs/API.md](docs/API.md)**。

---

## 目录结构

```
qwen36-27b-cache-edit-vllm-ascend/
├── README.md                    # 本文件（使用说明）
├── docs/
│   ├── DESIGN.md                # 设计文档（语义/架构/算法/验证）
│   ├── API.md                   # 请求体严格规范（全部场景的 body/响应/错误码）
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
├── vllm_service.py              # ★ REST 服务（FastAPI :8000，内嵌引擎，单会话）
├── replay_trajectory.py         # ★ 生产轨迹回放工具（伪 JSON 修复/打标/删除策略/指标）
├── precision_test.py            # ★ 精度测试（终态快照 + 删除/不删除双臂对照）
├── dataset/                     # 真实轨迹样例（example.json，2 条记录）
├── test_serve_mode.py           # serve 模式冒烟（9 项：透传/打标/删除/审计/verify）
├── test_surgery_e2e.py          # 引擎级端到端验证（离线 in-proc，eager）
├── test_surgery_e2e_graph.py    # 引擎级 e2e —— 图模式（入图）变体
├── test_surgery_e2e_graph2.py   # 图模式 EXACT 归因实验（W 窗口逐位复现）
├── test_vllm_service.py         # 服务级测试（API 契约/功能/并发，22 项）
├── test_perf_vllm.py            # AMORTIZE vs EXACT 性能对照（同删除双策略 A/B）
├── run_bg.sh                    # 后台运行器（TARGET=脚本名；自动清孤儿 worker）
├── run_service_bg.sh            # 服务启动器（清旧服务+孤儿 → 后台起服务）
├── run_vllm_serve.sh            # ★ vllm serve 模式启动器（标准 CLI + 插件）
└── run_perf_vllm.sh             # 压测运行器
```

---

## 环境要求

| 项 | 要求 |
|---|---|
| 硬件 | Ascend 910B × 4（27B 权重 54GB，TP=4；单卡 ≥29GB 可用）|
| 软件 | vLLM 0.23.0（源码或包）、vllm-ascend、CANN 运行时 |
| 模型 | Qwen3.6-27B（默认路径 `/models/Qwen3.6-27B`，改 `vllm_service.py` 的 `MODEL`）|
| 说明 | 引擎以 `max_model_len=16384, enable_prefix_caching=True, enforce_eager=True, max_num_seqs=4` 构造（见 `vllm_service.py:_init_engine`）|

## 安装与启动

```bash
# 1) 安装插件（注册 vllm.general_plugins entry point）
pip install -e /path/to/qwen36-27b-cache-edit-vllm-ascend --no-deps

# 2) 启动 REST 服务（自动清旧进程/孤儿 worker；日志 /tmp/vllm_service.log）
bash run_service_bg.sh
# 引擎加载约 1-8 分钟，就绪标志：engine ready (block_size=1536)
# 环境变量：QWEN36_DEVICES（默认 4,5,6,7=后四卡；0-3 被其他租户占用时切回）

# 3) 健康检查
curl -s http://localhost:8000/v1/session
```

关键环境变量（脚本已内置，手动运行需自设）：

```bash
export CACHE_EDIT_PLUGIN=1                    # 插件开关（0 = 纯 vLLM，不加载）
export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7      # TP=4 后四卡（默认）
export VLLM_WORKER_MULTIPROC_METHOD=spawn     # NPU worker 必须 spawn
export VLLM_ENABLE_V1_MULTIPROCESSING=0       # engine core 进程内（planner 直连）
# QWEN36_EAGER=1（缺省，eager）/ 0（入图：ACLGraph FULL+PIEWISE，decode ~5x；
#                首次启动多 ~55s 编译，有缓存）—— 两种模式均已全套验证
# QWEN36_MAX_LEN=32768 —— max_model_len（缺省 16384；真实轨迹回放建议 ≥32768）
```

> ⚠ 注意：`vllm_service.py` 的引擎构造在 `if __name__ == "__main__"` 守卫内
> （spawn 的 worker 子进程会 re-import 主模块，模块级构造会重复建引擎）。

---

## vllm serve 模式（lmcache 风格，推荐）

**标准 `vllm serve` 启动 + 插件自动生效**：原生 OpenAI 接口保持不变，仅通过
**请求体扩展字段**声明 cache edit 语义；无扩展字段的请求 100% 走原生路径。

```bash
bash run_vllm_serve.sh
# vllm serve /models/Qwen3.6-27B --served-model-name qwen36-27b \
#   --tensor-parallel-size 4 --enable-prefix-caching ...（脚本内已含）
# 环境变量：QWEN36_MAX_LEN=32768（默认）/ QWEN36_EAGER=1 回 eager /
#           CACHE_EDIT_RPC_PORT=25890（API↔EngineCore 命令通道）
# 就绪标志：curl -s http://localhost:8000/v1/cache/edit/health → {"ok":true,...}
```

架构：API 进程给 app 挂 cache-edit 路由与 `/v1/chat/completions` 中间件；
EngineCore 子进程内起 ZMQ 命令通道（手术在**引擎空闲时**执行，忙时等待）。

### 扩展字段（无状态协议）

客户端每轮发送**全量 messages**（标准 OpenAI），另加可选字段：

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

规则：① `cache_labels[].content` 必须在渲染后的 prompt 里**逐字出现**
（tool_result 全文放在 messages 里，标签 content 与之完全一致即可）；
② 删除后客户端重发的 messages 应是**去掉已删段后**的形态（与压缩链
逐字对齐，前缀才能命中）；③ 打标请求暂不支持 `stream=true`（v1）。

响应在标准字段之外附加：`usage.cached_tokens / recomputed_tokens /
cache_deleted_input_tokens`、`deleted[]`（手术回执）、`cache_labels_registered`。

专属端点：`POST /v1/cache_edits`（独立删除，同 standalone 协议）、
`GET /v1/cache/inspect`（链账本+引擎审计）、`POST /v1/cache/verify`
（自包含 A/B 命中验证，debug）、`GET /v1/cache/edit/health`。

冒烟测试（9 项，约 8 分钟）：

```bash
python3 test_serve_mode.py    # 期望末行：SUMMARY: 9 PASS / 0 FAIL
```

实测（2026-09-19，图模式 32K）：原生透传 ✓；打标二轮命中 4608/5625；
内联删除 3020 tok（手术 190.9ms、注入 1 块）后下轮命中压缩链 ✓；
独立删除/重复删除 409/inspect ✓；verify A 命中 1536 vs B 命中 0 ✓。

### serve 模式真实轨迹精度矩阵（example3，15 tool_result）

```bash
bash run_example3_serve.sh dataset/example3.json results_serve_matrix
#   KS="1 2 3 4" 删除档位；GEN_TOKENS=512
# 内部：precision_test_serve.py --reask --delete-count K
#   （无状态协议的 A/B 对照：复用 precision_test 的组装与对比逻辑）
```

实测（2026-09-19，serve 模式图模式 32K，删最老 K 个 tool_result）：
K=1 删 67 tok（手术 913ms）B 命中 26112/28416；K=2 删 243 tok 命中
24576/28240；K=3 删 2783 tok 命中 21504/25700；K=4 删 3081 tok 命中
19968/25402。**四档 A/B 核心数字全部一致**（终端总数/在线/离线/私接
数/已阻断数，含 menuNavigation formatPath 全文），B 无幻觉，差异仅
thinking 行文结构——与 standalone 矩阵结论一致（AMORTIZE 残影保答案）。

---

## 真实场景批量测试（轨迹文件夹 → A/B 对照 + HTML 可视化）

对一个文件夹下的全部轨迹（每文件一条生产轨迹，伪 JSON 自动修复解析）
批量执行"删除 vs 不删除"对照，产出可视化报告。当前删除策略（未定，
代用）：**保留最近 K 个 tool_result（默认 5），其余全删**。

```bash
# 一键：服务未运行会自动启动 → 批量测试 → 生成 HTML
bash run_real_scenario.sh <轨迹文件夹> <结果目录>
#   KEEP_RECENT=5 GEN_TOKENS=640 可调；默认 dataset/ results_real/

# 分步等价：
python3 real_scenario_test.py traj_folder/ --dry-run          # 先验证解析/组装
python3 real_scenario_test.py traj_folder/ --out-dir results_real
python3 visualize_real_results.py results_real

# 拉回本地看报告（服务器的 8000 端口外网不通，HTML 直接下载）
scp -P 20002 root@<server>:<容器外路径>/real_report.html .
```

每条轨迹的流程：提取终态（messages/tools/system + 伪 JSON 修复）→
臂 A（不删除）：注入 + 问原始问题（真生成）；臂 B（删除）：注入（命中
A 缓存）→ 内联删除旧 tool_result + 问同一问题 → A/B 对比
（tool_call 比工具名+参数 / 文本比相似度）。

**产出**（`results_real/`）：
- `real_report.html` —— 可视化总报告：总览卡片（删除量/手术耗时/
  命中率/判定分布）+ 每条轨迹的收益条形图（A/B 命中 vs 重算、
  删除 token）+ **A/B 回答逐条并排对照**（删除和不删除的结果分别
  是什么一目了然）；
- `real_report.txt` / `real_report.json` —— 控制台汇总 / 原始数据。

**实测（dataset/ 3 文件，keep_recent=5）**：example/example2 因
tool_result ≤5 自动跳过 B 臂（只跑 A 基线）；example3（15 个）删 10
段 4863 tok（手术 1331.8ms，平均 133ms/段），A/B 核心数字全保留
（1297167/68722/1218445/10005/formatPath），B 命中 12288/23620。
注意：删除段数多时命中恢复率下降（10 段手术的 mamba 快照门控缺口
累积）——这是 keep-5 策略在此轨迹上的真实代价，报告如实呈现。

---

## 两种删除测试方法（都保留，按需选用）

| | 终态批删（`run_real_scenario.sh`） | 滑动窗口（`run_sliding_window.sh`） |
|---|---|---|
| 脚本 | `real_scenario_test.py` | `sliding_window_test.py` |
| 删除时机 | 终态一次删完所有旧 tool_result | 逐轮回放中**边走边删**（存活 > K 即删最老） |
| 模拟的场景 | "会话攒到最后一次性清理" | **真实 agent 节奏**：新 tool_result 到达 → 旧的腾位置 |
| 臂设计 | A 不删 / B 批删 / C 无插件基线 | A 不删 / B 滑窗 / C 批删（同场对比） |
| 指标侧重 | 删除正确性 + 插件净收益（B vs C） | 逐轮命中曲线（删除轮 dip→下一轮愈合）+ 全会话总重算（滑窗摊销 vs 批删爆发） |
| 报告 | `real_report.html` | `sw_report.html`（红条=删除轮） |
| 适合回答 | "删了之后答案还对吗、值不值" | "什么时机删最优、边走边删能省多少" |

```bash
# 方法一：终态批删（A/B/C 三臂）
VLLM_PORT=8915 bash run_real_scenario.sh dataset/ results_real

# 方法二：滑动窗口（A 基线/B 滑窗/C 批删 三臂同场）
VLLM_PORT=8915 bash run_sliding_window.sh dataset/ results_sw
#   两者的 KEEP_RECENT/GEN_TOKENS 默认一致（5/2048），结果可横向对比
```

机制提示：批删的命中损失随段数累积（链式传导 ~0.4 块/段）；滑窗每条
缝后有"愈合轮"（下一轮重算尾部并注册完整新链），缺口不累积——预期
滑窗的全会话总重算显著低于批删，sw_report 的"滑窗 vs 批删 每条节省
tok"卡片即此差值。

---

## 使用：三个动作

### ① 打标注入（chat 请求里包住 tool_result）

```bash
curl -s http://localhost:8000/v1/chat -H 'Content-Type: application/json' -d '{
  "content": [
    {"type": "cache_reference", "cache_reference": "toolu_001",
     "content": "<tool_result 全文>"},
    {"type": "text", "content": "数据已入库，稍后提问。"}
  ],
  "max_tokens": 64
}'
```

- `type` 支持 `cache_reference` 与 `tool_result`（等价）；`content` 兼容纯字符串
  与 `[{"type":"text","text":...}]` 块数组。
- `cache_reference` 全局唯一（建议复用 tool_use_id），删除后即作废，不可复用。
- 打标不影响推理——内容照常参与计算。

### ② 删除（独立端点或 chat 内联）

独立端点（可一次删多段，原子）：

```bash
curl -s http://localhost:8000/v1/cache_edits -H 'Content-Type: application/json' -d '{
  "edits": [
    {"type": "delete", "cache_reference": "toolu_001"},
    {"type": "delete", "cache_reference": "toolu_002"}
  ],
  "window_blocks": 0
}'
```

chat 内联（**先删后答，一次请求**）：

```bash
curl -s http://localhost:8000/v1/chat -H 'Content-Type: application/json' -d '{
  "content": [
    {"type": "edit", "edits": [{"type": "delete", "cache_reference": "toolu_001"}]},
    {"type": "text", "content": "销售数据删掉了，现在总销售额最高的区域是？"}
  ],
  "max_tokens": 384
}'
```

**W 窗口旋钮 `window_blocks=k`**：删除时跳过接缝后 k 个块的手术注入，改为一次
mini-prefill 精确重算（重算块的 fresh KV 按链哈希自动注册）。k=0 纯 AMORTIZE
（零重算、保留残影）；k ≥ 后缀块数 = EXACT（真遗忘）。

### ③ 回执与审计

chat 响应关键字段：

```jsonc
{
  "reply": "...",
  "prompt_tokens": 4926,            // 本轮 prompt 总长
  "cached_tokens": 3072,            // 前缀命中（零重算证据）
  "recomputed_tokens": 1854,        // 本轮实际新算
  "cache_deleted_input_tokens": 3391,  // 本请求内联删除的 token 数
  "deleted": [ {"cache_reference": "toolu_001", "tokens": 3391,
                "surgery_ms": 110.0, "blocks_injected": 2, "blocks_skipped": 0} ]
}
```

其余端点：

| 端点 | 用途 |
|---|---|
| `POST /v1/session/reset` `{"system": "..."}` | 重置会话 |
| `GET /v1/session` | 会话账本（段落 span/是否已删/预览）|
| `GET /v1/cache/inspect` | 块级审计（链块号/空闲块/哈希表规模/段落块映射）|
| `POST /v1/verify` `{"text": "...", "max_tokens": 96}` | A/B 同流双算：手术链命中续算 vs 从零重算 |

错误码：`400` 参数错/未知块 type/引用重复声明；`404` 引用未声明过；
`409` 引用已删过（批内重复同理）。**原子性**：任何校验失败则整批不生效。

### 最小流程

```
1. tool_result → cache_reference 打标注入（正常对话，缓存积累）
2. 某段没用了 → /v1/cache_edits 删除（W=0，毫秒级，零重算）
3. 下一问自动命中压缩后前缀（响应 cached_tokens 为证）
4. 需要真遗忘（删错误内容）→ 同一接口 window_blocks 给大值
```

---

## 真实轨迹回放测试（replay_trajectory.py）

针对生产 Agent（Claude 风格请求/响应 JSONL 日志，每行一条完整会话状态记录）
的回放压测工具。内置**伪 JSON 修复解析器**（生产日志字符串含未转义引号/
裸反斜杠——上下文感知状态机修复），自动处理：messages 前缀增长、assistant
录制回复、**动态 tools 增量**（load_tools 场景）、cache_control 标记差异。

映射：`tool_result` 块 → `cache_reference` 打标（ref=tool_use_id）；
大文本块可选打标（`--label-text-over N`）；录制回复经 `recorded_reply`
灌入（1-token 探测测命中，不生成）；tools 增量与 system 拼入稳定前缀。

```bash
# 0) 先验证解析/转换（不调服务，便携排查）
python3 replay_trajectory.py dataset/*.json --dry-run --label-text-over 3000

# 1) 基线：只测前缀缓存（无删除）
python3 replay_trajectory.py traj/*.jsonl --probe --out report_base.json

# 2) 删除策略：段注入 N 轮后删（age）/ 超阈值删最老（size）
python3 replay_trajectory.py traj/*.jsonl --delete-policy age:3 \
    --label-text-over 3000 --probe --out report_del.json

# 对比两份 report 的 aggregate（hit% / recomputed / deleted）与 probe 答案
```

其他：`--window K`（W 旋钮）、`--max-turns N`、`--probe-tokens`、
`--base-url`。每个文件独立会话（自动 reset），多文件自动汇总。

**实测（真实生产轨迹 2 记录样例，图模式，32K 上下文）**：
基线命中 29.5%；`age:1` 删除 2040 token 后命中 52.5%、重算 -31%、
会话缩短 2040 token，探针问题两路回答语义一致（排障流程同一阶段起步）。

### 测试方法论：全量轨迹 vs 最后一条？

**用全量轨迹（每个 jsonl 的全部记录），不要只用最后一条。** 理由：

1. 每条记录的 `messages` 是**到该轮为止的完整状态**——最后一条只够做
   一次性大 prefill 的冒烟测试，**完全无法演练**逐轮缓存增长、删除时机、
   手术命中这些 cache edit 的核心行为；
2. 指标都在轮间产生：逐轮 hit%、删除后下一轮的命中恢复、重算节省；
3. 质量探针（`--probe`）在回放结束时重问原始问题（真生成），对比
   删除/不删除两路的回答——这是语义正确性的最终判据。

**注意**：服务默认 `max_model_len=16384`；真实轨迹单轮即可超 20K token，
回放前用 `QWEN36_MAX_LEN=32768`（或更大）启动服务。跨 max_model_len
配置的回复内容不可逐字对比（chunked prefill 分块形状不同 → NPU 跨形状
数值发散，已知现象；机制层指标不受影响）。

---

## 精度测试（precision_test.py）——客户端无删除策略时的标准姿势

定位：**删除哪些 tool_result 由客户端（agent）决定**；本工具验证推理侧
"给定任意删除集合，删除后回答不劣化"。无策略时用代用策略：**保留最近
K 个 tool_result，其余全删**（历史内多段中段删除，最狠情形）。

每个 jsonl 文件取**最后一条记录**（完整会话终态），组装三件套：
注入历史（旧 tool_result 打标）+ 最后 assistant 轮（录制灌入）+ 测试问题。
然后跑双臂：

```
臂 A（基线）：注入 → 问最终问题（真生成）
臂 B（删除）：重注入（命中 A 的缓存）→ [内联删除旧 tool_result] + 问（真生成）
判据：回答含 <tool_call> 则比工具名+参数（客观）；纯文本则相似度 + 人工复核
```

```bash
# 1) 启动服务（长上下文 + 图模式默认；按最大轨迹调 MAX_LEN）
bash run_precision_service.sh                    # 默认 QWEN36_MAX_LEN=32768
QWEN36_MAX_LEN=65536 bash run_precision_service.sh

# 2) 先 dry-run 验证数据组装（不调服务，看每文件待删清单）
python3 precision_test.py traj_dir/ --dry-run --keep-recent 5

# 3) 跑测试（结果存 results/：precision_report.json + precision_summary.txt + 运行日志）
bash run_precision_test.sh traj_dir/ results          # KEEP_RECENT/GEN_TOKENS/WINDOW 可调
python3 precision_test.py a.jsonl b.jsonl --keep-recent 5 --out-dir results  # 等价
```

**判读**：`tool_names_match / tool_call_cases` 为主判据（工具选对了=任务
行为未变）；`args_match` 次之（参数顺序/结构抖动属正常，语义等价需人工
抽查）；文本型看 `text_similarity_avg` + 并排复核。**轨迹需含 >
keep_recent 个 tool_result** 才会触发删除（短轨迹自动跳过并注明）。

**实测（合成 3 记录夹具，图模式 32K）**：删 66 token（手术 113~200ms，
删除后请求仍命中 91~98%）；两臂工具名一致、参数同级语义（A/B 差异与
跨轮数值发散同量级）。验证过程中修复两个真问题：服务停止串 `"<tool"`
会掐断 `<tool_call>` 首 token（已改为只保留 `"\nUser"`）；工具调用响应
无 `</tool_call>` 闭合标签（解析器已兼容）。

---

## 运行测试

```bash
# 服务级测试（需服务已启动；约 10 分钟）
python3 test_vllm_service.py        # 期望末行：VLLM_SERVICE_TEST_RESULT: PASS

# 性能对照（需服务已启动；约 8 分钟）
bash run_perf_vllm.sh               # 输出 AMORTIZE vs EXACT 对照表，末行 PERF_DONE

# 引擎级端到端（离线 in-proc，独占 NPU；先停服务）
TARGET=test_surgery_e2e bash run_bg.sh   # 日志 /tmp/surgery_e2e.log
```

### 实测结果（2026-09-18，910B×4 TP=4）

- **引擎级 e2e**（`test_surgery_e2e.py`）：命中 `3072/3072` 精确；手术 193ms
  （删 2256 token）；写回自检 1536 行 0 mismatch；浅层 K 前缀 bad=0 /
  后缀（旋转）bad 0.4%（bf16 地板）/ V 精确；生成 49/96 token 与确定性重跑
  **分叉点完全一致**（手术路径 ≡ 平台自身重跑噪声）。
- **服务级**（`test_vllm_service.py`）：**22 PASS / 0 FAIL**——API 契约 6 项、
  功能场景 8 项（删中段 3391 tok 后下轮命中 3072+、verify A/B 96/96 token
  逐位一致）、多段原子删除、W 窗口（skip=1/injected=2）、并发+竞态 3 项。
- **性能**（`test_perf_vllm.py`，会话 10.8K tok 删中段 3311 tok）：
  删除耗时 AMORTIZE **287ms** vs EXACT 331ms；下轮命中/重算两路收敛
  （6144/1430）；手术为纯数据搬运（无前向 FLOPs），两路生成回复逐字一致。
- **图模式（入图）**（`test_surgery_e2e_graph*.py` + 服务级 22/22）：
  手术机制与 eager 完全一致（布局不变、命中精确、逐位对账通过）；
  EXACT 归因实验 **A ≡ D0 96/96 逐位**；decode 性能 **~5×**
  （96 token 17.4s→3.1s，并发套件 17.5s→4.2s）。生产建议 `QWEN36_EAGER=0`。

---

## 语义边界（重要）

- **AMORTIZE（W=0）**：模型仍"记得"被删内容（GDN 状态残影 + 后缀 V 携带
  被删段影响）。适合"删正确内容腾窗口"，不适合"遗忘错误内容"。
- **EXACT（W 覆盖全部后缀块）**：接缝后全部重算，真遗忘。
- 中间 k 值 = 混合（接缝邻域精确、远处残影）。
- 打标段必须与已有段不交叉；块大小 1536 token（mamba 对齐模式决定），
  手术注入以整块为单位，跨段行级映射由 planner 自动处理。
