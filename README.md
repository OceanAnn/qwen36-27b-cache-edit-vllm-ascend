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
│   ├── LAZY-BENCH-GUIDE.md      # 懒删除基准测试部署指南（其他机器复现）
│   └── position-calibration-math.md   # δ-rotation 数学（完整推导与实测锚点）
├── cache_edit_plugin/           # ★ 插件本体（pip install -e 安装）
│   ├── __init__.py              #   register()：NPUWorker 补丁 + serve 模式注册
│   ├── serving.py               #   serve 模式集成层（路由/中间件/链注册表/
│   │                            #   ZMQ 命令通道/无状态 cache_labels 协议/
│   │                            #   懒删除 pending 队列 + flush/reset 端点）
│   ├── surgery_planner.py       #   engine-core 侧：哈希链复算/块分配/行级手术计划/
│   │                            #   哈希注册/W 窗口/幂等删除/部分缓存复用/uncache
│   ├── session_state.py         #   会话键控注册表（链单调 cid）+ WAL
│   │                            #   持久化（有界压缩）+ 懒删除队列
│   ├── compat.py                #   vLLM/vllm-ascend 内部 API 适配层
│   │                            #   （五点探测 + 模型常量第六点校验）
│   ├── textutil.py              #   纯函数（标签定位/span 平移/offset 边界）
│   │                            #   —— serving/registry 单一来源，零依赖
│   └── worker_ops.py            #   worker 侧（collective_rpc 触达 TP ranks）：
│                                #   paged K δ-rotation + K/V 行拷贝 + GDN 槽拷贝
├── tests/                       # ★ 纯函数单元测试（无 NPU/无 torch，任何
│                                #   机器可跑：python -m pytest tests/）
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
├── bench_lazy_delete.py         # ★ 懒删除基准（多轨迹四臂：性能/精度/KV）
├── visualize_bench.py           # ★ 基准报告渲染（总览+每条数据明细）
├── run_lazy_bench.sh            # ★ 基准一键运行（起 serve→测→报告→释放卡）
├── test_serve_mode.py           # serve 模式冒烟（9 项：透传/打标/删除/审计/verify）
├── test_agent_flow.py           # 真实 agent 流模拟（27 用例，docs/AGENT-TEST.md）
├── test_surgery_e2e.py          # 引擎级端到端验证（离线 in-proc，eager）
├── test_surgery_e2e_graph.py    # 引擎级 e2e —— 图模式（入图）变体
├── test_surgery_e2e_graph2.py   # 图模式 EXACT 归因实验（W 窗口逐位复现）
├── dataset/                     # 真实轨迹样例（生产数据，不入库）
├── results_lazy_bench/          # 基准输出（report.html/json + requests.jsonl）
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
   混删→400；打标请求暂不支持 `stream=true` 与 `n>1`（v1，均 400）；
4. `window_blocks`：0=纯 AMORTIZE（毫秒级删除、零重算、保留残影）；
   ≥后缀块数=EXACT（真遗忘）；
5. **删除段不能从 prompt 首 token 开始**（标签位于渲染后 prompt 最前
   → 400，v1 不支持；chat template 前缀使实际几乎不可触发）；
6. **采样参数白名单透传**：带扩展字段的请求透传
   `temperature / top_p / top_k / min_p / stop / stop_token_ids / seed /
   repetition_penalty / presence_penalty / frequency_penalty /
   max_tokens`（未携带的字段用引擎默认，与原生请求一致）；
   `CACHE_EDIT_PASSTHROUGH_SAMPLING=0` 回退旧行为（仅
   temperature/max_tokens）；
7. 数值字段非法（非数值/越界，含 `occurrence≤0`）→ 400 带字段名
   （不再以 500 暴露未捕获异常）。

响应在标准字段之外附加：`usage.cached_tokens / recomputed_tokens /
cache_deleted_input_tokens`、`deleted[]`（手术回执：tokens/surgery_ms/
blocks_injected/**verify_checked_rows/verify_mismatch/verify_coverage**
——写回自检摘要，披露实际校验范围，默认首拷贝项前 64 行，
`CACHE_EDIT_VERIFY_ROWS` 可调）、`cache_labels_registered`。

专属端点：

| 端点 | 用途 |
|---|---|
| `POST /v1/cache_edits` `{"edits":[...], "window_blocks":0}` | 独立批量删除（原子） |
| `GET /v1/cache/inspect` | 链账本（含链 `cid`）+ 引擎块级审计（**近似快照**：非互斥读，值可能瞬时滞后） |
| `POST /v1/cache/verify` `{"text":"hi","max_tokens":64}` | 自包含 A/B 命中验证（debug） |
| `GET /v1/cache/edit/health` | 健康检查（compat 六点：五点 API + model-constants） |

错误码：`400` 校验/歧义（含非法数值字段、A=0 边界、n>1）；`404` 引用未
声明；`409` 已删过/手术目标不在缓存（链不足一块或被逐出）/模型常量
不符时手术拒绝。

### 最小流程（agent 视角）

```
1. tool_result 到达 → messages 里全文 + cache_labels 声明（正常对话，缓存积累）
2. 某段没用了 → cache_edits 删除（W=0，毫秒级）或下一轮 chat 内联删除
3. 下一轮全量重发（去掉已删段）→ 自动命中压缩链（cached_tokens 为证）
4. 需要真遗忘（删错误内容）→ window_blocks 给大值
```

---

## 测试体系

### 纯函数单元测试（无 NPU，任何机器）

```bash
python -m pytest tests/        # 期望：78 passed
```

覆盖：`shift_span`（作废三态/多段/同源断言）、标签 occurrence 定位、
offset 边界定位、伪 JSON 修复状态机、删除策略、答案对比、被删段三态
判定、行级压缩映射、模型常量校验、SessionRegistry（WAL 压缩重放
等价/TTL 清扫/cid/旧格式兼容）。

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

---

## 生产加固（cache-edit-prod-hardening）

四类生产化短板已收口：**免空闲手术**（手术不再等引擎全空）、**多会话状态**
（session 键控 + WAL 持久化 + 重启恢复）、**手术批量化 + 多段合并**、
**vLLM 内部 API 适配层**。全部向后兼容：不带扩展字段的请求 100% 原生透传。

### 新增环境变量

| 变量 | 默认 | 作用 |
|---|---|---|
| `CACHE_EDIT_IDLE_WAIT` | `0` | `1` = 回退到旧"等引擎空闲再手术"路径 |
| `CACHE_EDIT_MERGE_SPANS` | `0` | `1` = 一次删除多段时单次手术（接缝收窄为 1）|
| `CACHE_EDIT_LAZY_DELETE` | `0` | `>0` = 独立端点删除懒累计阈值（token 数）：先入 pending 队列，达阈值/显式 flush/链被立即手术时才合并执行。`0` = 立即删除（默认，语义不变）|
| `CACHE_EDIT_MAX_SESSIONS` | `32` | 会话数上限（LRU 淘汰最老）|
| `CACHE_EDIT_MAX_CHAINS` | `4` | 每会话内链 LRU 容量 |
| `CACHE_EDIT_STATE_DIR` | `/tmp/cache_edit_state` | WAL 持久化目录（API 进程重启重建账本，含懒删除 pending 队列）|
| `CACHE_EDIT_REF_TTL` | `86400` | 已删 ref 记录过期秒数（24h）|
| `CACHE_EDIT_SURGERY_BATCH` | `0` | `>0` = 手术 gather/scatter 分批行数 |
| `CACHE_EDIT_PASSTHROUGH_SAMPLING` | `1` | `0` = 打标请求采样参数回退旧行为（仅 temperature/max_tokens，其余忽略）|
| `CACHE_EDIT_VERIFY_ROWS` | `64` | 手术写回自检行数上限（性能换覆盖，实际值随回执披露）|
| `CACHE_EDIT_WAL_COMPACT_LINES` | `512` | WAL 压缩行数阈值（另有 32MB 字节阈值，先到先压缩）|

### 新增协议字段 / 端点

- **`session_id`**（chat body 与 `/v1/cache_edits` 可选，缺省 `"default"`）：
  按会话隔离链注册表，多会话互不挤占；ref 查找/删除限定会话作用域。
- **`cache_labels[].occurrence`**（可选，默认 1）：`content` 多次出现时定位
  第 n 次（消歧重复 tool_result）。
- **`GET /v1/cache/refs?session_id=`**：查询会话在册/已删 ref。
- **`GET /v1/cache/inspect`**：返回按会话分组的账本 + 引擎侧命中对账
  （`engine_cached_blocks` 区分"账本在但缓存已逐出"；`pending` 为懒删除
  待执行队列）。
- **`POST /v1/cache_edits/flush`**（可选 body `{"session_id": ...}`，缺省
  全部会话）：强制执行懒删除 pending 队列（按链分组、每组一次合并手术）。
- **`/v1/cache_edits` 懒删除回执**（`CACHE_EDIT_LAZY_DELETE>0` 时）：未达
  阈值返回 `deferred` 明细（HTTP 200 + `deferred`/`deferred_total_tokens`
  字段）；ref 生命周期与立即删除一致（入队即移除标签并记账，重复删除
  409）。坐标安全：立即手术压缩同链后自动平移队列坐标。
  请求级 **`defer`** 字段可覆盖进程级开关（实验混跑用）。
- **`POST /v1/cache/reset`**：清空引擎 prefix cache（基准测试臂间隔离用，
  不影响账本/WAL）。
- **health** 响应增加 `compat` 字段（五点内部 API 探测报告）。

---

## 质量收口（cache-edit-hardening-v2）

在 prod-hardening 之后对全插件做代码审查收口，五类短板一次修复，
**全部向后兼容**（无扩展字段请求仍 100% 原生透传）：

- **引擎状态访问一致性**：`/v1/cache/reset` 改经引擎主循环派发执行
  （与手术同一互斥路径，不再在命令通道线程直写 block pool）；
  `inspect`/`probe` 保持即时直读（近似快照，语义已标注）；
  空闲 drain 回调一次性注册（不再随删除次数无限累积）；ZMQ 命令通道
  异常分级日志 + 上下文终止优雅退出。
- **协议契约硬化**：数值字段非法（`window_blocks`/`max_tokens`/
  `occurrence` 等）→ 400 带字段名（不再 500）；打标请求**采样参数
  白名单透传**（`n>1`/`stream` 显式 400）；手术回执新增写回自检摘要
  `verify_checked_rows/verify_mismatch/verify_coverage`。
- **注册表存储维护**：WAL 有界压缩（行/字节阈值触发全量快照重写 +
  原子替换，重放语义不变）；已删 ref TTL 惰性全量清扫（静默会话不再
  永久残留）；链身份改**单调 cid**（消除同 tick float== 二义），
  旧 WAL 重放自动兼容（ts 兜底匹配补 cid）。
- **离线测试基建**：`tests/` 纯函数单元测试（78 项，无 NPU/无 torch，
  任何机器 `python -m pytest tests/`）；模型常量启动校验第六点
  （θ/rotary 维/子页数 vs hf_config + worker 张量布局，不符
  **fail-closed** 拒绝手术）；`bench_lazy_delete` 参数化
  （`--base-url`/`--lazy-tokens`）；runner 脚本路径自定位。
- **标签定位去 O(n²)**：全文单次编码 + offset mapping 定位（不支持
  的 tokenizer 自动回退逐前缀路径）；`shift_span` 等纯函数单一来源
  （`textutil.py`）；死代码清理（`_rotary_factors`、失效 CLI）。

e2e 测试回执修复：`expected_hit_tokens`（已移除键）改为
`cached_full_blocks × block_size` 推导；D0/D1 阶段后重播种原链
（`uncache(C)` 会连带弹出与 ids 共享的首块哈希注册）。

---

## 懒删除基准测试（bench_lazy_delete）

在多轨迹数据集上对**性能（TTFT/TPOT/E2E）、精度（输入输出可审计）、
KV 收益**做四臂对比（A 原生 / B 立即删 / C 懒-乐观 / D 懒-保守），
报告结构：总览（聚合）+ 每条数据的性能与问答对照。

```bash
# 数据：dataset/ 下放任意多条 example3 同构轨迹（*.json）
# 一键运行（起 serve → 多轨迹四臂基准 → report.html → 释放卡）：
bash run_lazy_bench.sh dataset          # 或指定单文件

# 产出：
#   results_lazy_bench/report.html    浏览器打开（总览 + 每条数据明细）
#   results_lazy_bench/report.json    全部汇总数据
#   results_lazy_bench/requests.jsonl 逐请求原始记录（含回答全文）
```

指标口径：E2E/删除时延逐请求实测（非流式）；TTFT 取 vLLM `/metrics`
臂级差分；**TPOT = (E2E−TTFT)/(生成token数−1)**——引擎 TPOT 直方图仅
统计流式请求（插件 v1 的 `stream=true` + 扩展字段返回 400），此为定义式
计算，均值与引擎统计等价、无 P50/P90 分布。

详细部署指南（其他机器复现）：[docs/LAZY-BENCH-GUIDE.md](docs/LAZY-BENCH-GUIDE.md)。

### 实测（2026-09-21，910B×4 TP=4，后四卡 4-7，图模式）

- **免空闲手术**：2048-token 长生成在途时下发删除，**0.1s 完成**
  （surgery 30.4ms），生成 7346 字不打断——旧行为需等生成结束（~60s+）。
- **多会话**：会话隔离 11/11、WAL 重启恢复（`sessions` 重放、ref 状态重建）、
  引擎缓存已逐出后删除 409 安全降级。
- **多段合并**：一次删 2 段（ref1+ref3）5/5，幸存 ref2 可续删。
- **懒删除（`CACHE_EDIT_LAZY_DELETE=4000`）**：功能 21/21——入队回执
  `deferred`、重复删 409、阈值自动 flush（3 段一次手术）、显式 flush 端点、
  内联手术自动平移队列坐标（flush 删除 token 数精确）、压缩链命中复用、
  重启 WAL 恢复 pending + 缓存清空后 flush 安全降级。性能对照（4×1800
  token 段）：攒批 wall **0.72s** vs 逐次删除 2.50s（**3.5×**），手术
  **17.8ms** vs 387.5ms（**21.7×**）——逐次删除每次为剩余链重新注入，
  攒批只在最后注入一次；且合并手术复合旋转浮点误差源更少（精度更优）。
- **回归**：test_serve_mode 9/9（含 D1 免空闲后空闲路径）+ agent_flow
  27/27 + real_scenario/sliding_window；懒删除关闭（默认）下行为与旧版
  完全一致。

### 实测数字汇总（example3，删除档位矩阵 K=1..4）

| K | 删除 token | surgery_ms | B 臂前缀命中 | verdict |
|---|---|---|---|---|
| 1 | 67 | 1014.5 | 26112/28416 (92%) | text_sim 0.493 |
| 2 | 243 | 1735.0 | 24576/28240 (87%) | text_sim 0.27 |
| 3 | 2783 | 2047.7 | 21504/25700 (84%) | text_sim 0.355 |
| 4 | 3081 | 2279.8 | 19968/25402 (79%) | text_sim 0.536 |

核心事实（终端总数 1297167/在线 68722/离线 1218445/私接 10007）在 A/B 臂
逐字一致（AMORTIZE 残影语义，删旧 tool_result 不丢关键数据）。
