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

---
> ## ⚠️ 契约 v2（plugin-port-v2，2026-10-30）——当前生效形态
>
> 本仓库已从 v1 契约（`cache_labels`/`cache_edits` + tombstone/defer/
> 替换机器）**整体移植为契约 v2**，与侵入式实现（invasive-cache-edit
> overlay）逐字节对齐、同机同卡同测试全绿：
>
> - **请求**：唯一扩展字段 `session_id` + 在位标记
>   `cache_control: {"type": "delete"}`（tool 消息 / user text part /
>   字符串 content user 消息三挂法；值永不变、每轮全量重发）；
>   旧字段（cache_labels/cache_edits/tombstone/defer/window_blocks/
>   cache_edit_id）不再识别、不再分流（干净切换，携带 → 原生 200）。
> - **管线**：三态分类（fresh / carried-local / carried-missing→追平）
>   + 共享删除账本（memory/http/redis）+ 先答后删 + 纯删除手术
>   （delete_spans；delete_span/markers/skip_blocks/洞块机器已移除）。
> - **门禁**：`CACHE_EDIT_PLUGIN=1` + `CACHE_EDIT_API=0` → 携带扩展
>   显式 400、`/v1/cache/*` 404、普通请求 100% 原生（16 项负向验收）。
> - **worker_ops 已换侵入式多布局版**：910 多 KV 头（TP=2 双实例）+
>   310P NZ 分块 + rope 配置推导——v1 文件不具备 310P/TP=2 能力。
> - **本文以下 v1 章节**（cache_labels/cache_edits/tombstone/WAL/
>   lazy-delete/摘要墓碑）**按已退役读**；历史设计文档同。
>
> 验证与部署：`invasive-cache-edit/DEPLOY.md`（同一套测试自识别
> `health.mode`）+ 对比报告
> `invasive-cache-edit/docs/plugin-vs-invasive-report.md`
> （冒烟 45/45 / 门禁 16/16 / 回放 91×2 轮删除量 52,430 与侵入式
> 一字不差 / M1-M5 25/25）。本地测试：
> `python test_materialize_v2_parity.py`（80/80）+
> `python test_local_units_v2.py`（31/31）。
设计文档见 [docs/DESIGN.md](docs/DESIGN.md)，位置校准数学见
[docs/position-calibration-math.md](docs/position-calibration-math.md)，
agent 流测试计划见 [docs/AGENT-TEST.md](docs/AGENT-TEST.md)。

**按需选读**：
- [docs/DESIGN-SIMPLE.md](docs/DESIGN-SIMPLE.md) —— ★ 简洁设计（功能/实现
  逻辑/agent 侧输入，5 分钟了解全貌）
- [docs/DESIGN-DETAILED.md](docs/DESIGN-DETAILED.md) —— ★ 详细设计（模块
  级实现 + 完整真实 agent 场景用例：注册→删除→手术→摘要→命中全流程）
- [docs/AGENT-INTEGRATION.md](docs/AGENT-INTEGRATION.md) —— ★ agent 集成
  指南（契约清单 + 可复制参考客户端 + 排错）
- [docs/API-REFERENCE.md](docs/API-REFERENCE.md) —— 接口速查（端点/字段/
  错误码/环境变量）

---

## 目录结构

```
qwen36-27b-cache-edit-vllm-ascend/
├── README.md                    # 本文件（使用说明）
├── docs/
│   ├── DESIGN.md                # 设计文档（语义/架构/算法/验证）
│   ├── DESIGN-SIMPLE.md         # ★ 简洁设计（功能/实现逻辑/agent 侧输入）
│   ├── DESIGN-DETAILED.md       # ★ 详细设计（实现细节 + 真实场景用例）
│   ├── AGENT-INTEGRATION.md     # ★ agent 集成指南（契约 + 参考客户端）
│   ├── API-REFERENCE.md         # 接口速查（端点/字段/错误码）
│   ├── AGENT-TEST.md            # 真实 agent 流模拟测试计划（27 用例）与结果
│   ├── T3-BENCH.md              # ★ T3-Bench 三臂终态基准规范（含 agent 指令模板）
│   ├── LAZY-BENCH-GUIDE.md      # 懒删除基准测试部署指南（其他机器复现）
│   └── position-calibration-math.md   # δ-rotation 数学（完整推导与实测锚点）
├── cache_edit_plugin/           # ★ 插件本体（pip install -e 安装）
│   ├── __init__.py              #   register()：NPUWorker 补丁 + serve 模式注册
│   ├── serving.py               #   serve 模式集成层（路由/中间件/链注册表/
│   │                            #   ZMQ 命令通道/无状态 cache_labels 协议/
│   │                            #   内联 cache_edits 指令（delete/defer/
│   │                            #   flush）/编辑端点 410 桩/reset 端点）
│   ├── surgery_planner.py       #   engine-core 侧：哈希链复算/块分配/行级手术计划/
│   │                            #   哈希注册/W 窗口/幂等删除/部分缓存复用/uncache
│   ├── session_state.py         #   会话键控注册表 + WAL 持久化 + 懒删除队列
│   ├── compat.py                #   vLLM/vllm-ascend 内部 API 适配层（五点探测）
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
├── bench_lazy_delete.py         # ★ 懒删除基准（多轨迹四臂：性能/精度/KV）
├── visualize_bench.py           # ★ 基准报告渲染（总览+每条数据明细）
├── run_lazy_bench.sh            # ★ 基准一键运行（起 serve→测→报告→释放卡）
├── test_serve_mode.py           # serve 模式冒烟（10 项：透传/打标/删除/审计/verify/墓碑）
├── test_tombstone_unit.py       # 墓索单元（无 NPU：替换映射/shift 对拍/WAL）
├── concurrency_test.py          # ★ 多并发压测（C1-C7：异/同会话并发、删除竞态、
│                                #   读压力、生成交织、并发流式 SSE 校验）
├── test_agent_flow.py           # 真实 agent 流模拟（29 用例，docs/AGENT-TEST.md）
├── test_surgery_e2e.py          # 引擎级端到端验证（离线 in-proc，eager）
├── test_surgery_e2e_tomb.py     # 引擎级墓碑替换变体（净平移/洞块/链式双墓碑）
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
  "cache_edits": [                           // 内联删除（先删后答，编辑唯一入口）
    {"type": "delete", "cache_reference": "toolu_000"},
    {"type": "flush"}                        // 可选：结算本会话懒删除 pending
  ],
  "defer": false,                            // delete 指令懒删除（入队，
                                              // 回执 deferred[]；缺省跟随
                                              // CACHE_EDIT_LAZY_DELETE）
  "window_blocks": 0,                        // W 窗口旋钮
  "tombstone": true                          // 墓碑删除：段原位替换为
                                              // 服务端标记文本（防残影幻觉）
}
```

规则：
1. `cache_labels[].content` 必须在渲染后的 prompt 里**逐字出现**（标签恰为
   消息末段时尾随空白由服务端 rstrip 兜底；建议标签后接说明文字）；
2. 删除后客户端重发的 messages 应是**去掉已删段后**的形态（与压缩链
   逐字对齐，前缀才能命中）；**墓碑删除（`"tombstone": true`）时改为
   将被删 tool_result 内容替换为回执下发的 `tombstone_text` 精确文本**
   （替换链对齐；标记模板以 `\n` 结尾保证 token 边界安全，勿自行截尾）；
3. `cache_reference` 全局单次使用：未声明→404、已删→409；批内重复/跨链
   混删→400；
4. `window_blocks`：0=纯 AMORTIZE（毫秒级删除、零重算、保留残影）；
   ≥后缀块数=EXACT（真遗忘）；**墓碑与 W 窗口组合暂不支持**（W 优先，
   请求降级纯删除）；
5. `stream=true` **已支持**（SSE，`chat.completion.chunk`）：校验/内联
   删除/标签定位全部在流开始前完成（错误仍以标准 4xx JSON 返回）；流中
   仅发增量；usage 尾帧**始终**下发（`choices:[]` + 扩展字段
   `cached_tokens`/`deleted` 回执，与非流式口径一致——比 OpenAI 的
   `include_usage` 约定更宽松）；客户端提前断开也会注册链（后续删除按
   链块缺失安全降级 409）。

响应在标准字段之外附加：`usage.cached_tokens / recomputed_tokens /
cache_deleted_input_tokens`、`deleted[]`（手术回执：tokens/surgery_ms/
blocks_injected；墓碑删除时另有 `tombstone_text`/`marker_tokens`）、
`cache_labels_registered`。

专属端点（编辑操作已全部内联进 chat body——独立编辑端点移除，
路由留 410 Gone 过渡桩；运维/调试端点保留）：

| 端点 | 用途 |
|---|---|
| `POST /v1/chat/completions` + `cache_edits` | **编辑唯一入口**（delete/flush 指令块） |
| `POST /v1/cache/reset` | 清空引擎 prefix cache（基准测试臂间隔离用） |
| `GET /v1/cache/inspect` | 链账本 + 引擎块级审计 |
| `POST /v1/cache/verify` `{"text":"hi","max_tokens":64}` | 自包含 A/B 命中验证（debug） |
| `GET /v1/cache/edit/health` | 健康检查 + 生效配置发布（墓碑模板/懒删阈值） |
| ~~`POST /v1/cache_edits`~~ / ~~`/v1/cache_edits/flush`~~ | **已移除（410）**——迁移映射见 docs/API-REFERENCE.md §8 |

错误码：`400` 校验/歧义；`404` 引用未声明；`409` 已删过/手术目标不在缓存
（链不足一块或被逐出）；`410` 已移除的独立编辑端点。

### 最小流程（agent 视角 · 手动契约）

```
1. tool_result 到达 → messages 里全文 + cache_labels 声明（正常对话，缓存积累）
2. 某段没用了 → 下一轮 chat 附 cache_edits 内联删除（先删后答；
   W=0 毫秒级；懒删除传 defer:true，结算用 {"type":"flush"} 指令）
3. 下一轮全量重发（去掉已删段）→ 自动命中压缩链（cached_tokens 为证）
4. 需要真遗忘（删错误内容）→ window_blocks 给大值
```

### 托管形态（server-managed-context，推荐新集成 · 零契约）

客户端只发**原始结构化消息**（user content 为块数组：`tool_result`
块带 `tool_use_id`、assistant 含 `tool_use` 块）+ 删除指令——序列化、
打标（occurrence v2）、已删段替换全部在服务端完成，`cache_labels`
不再需要，历史**原样全量重发**（被删块由服务端按 `tool_use_id` 块级
替换：墓碑删除 → 回执文本原位替换；纯删除 → 空壳保留）。`tools`
经 body 传入由服务端烘焙进 system。

```jsonc
{
  "model": "qwen36-27b", "session_id": "sess-1",
  "messages": [
    {"role": "user", "content": [
      {"type": "tool_result", "tool_use_id": "toolu_01", "content": "<全文>"},
      {"type": "text", "text": "数据入库。"}]},
    {"role": "assistant", "content": "已确认。"}
  ],
  "tools": [],
  "cache_edits": [{"type": "delete", "cache_reference": "toolu_01"}],
  "tombstone": true
}
```

- 触发：body 含 `session_id`/`cache_labels`/`cache_edits` 任一 + 块数组
  content；纯字符串消息走手动契约路径（行为不变）；无扩展字段 100%
  原生透传；
- 托管渲染与手动契约**逐字节一致**（`test_materialize_align.py`
  对拍守护，95 项）；
- 未知块类型（vision 等）→ 400；
- **语义边界：替换记录随会话存活**——会话被 LRU 淘汰
  （`CACHE_EDIT_MAX_SESSIONS`）后该会话已删块按原文渲染（替换停止，
  不报错）；`CACHE_EDIT_REF_TTL` 不影响替换（只管 409 判定）。

参考客户端与字段细节：[docs/AGENT-INTEGRATION.md](docs/AGENT-INTEGRATION.md) §1 ·
[docs/API-REFERENCE.md](docs/API-REFERENCE.md) §2b。

---

## 测试体系

### 冒烟（22 项检查：17 手动契约 + 5 托管 T7 组，~10 分钟）

```bash
python3 test_serve_mode.py     # 期望：SUMMARY: 22 PASS / 0 FAIL
#   覆盖：原生透传/打标命中/内联删除/重复删除 409/inspect 审计/
#   410 Gone 桩/内联 defer+flush/verify/内联墓碑（marker 预计算）/
#   T7 托管组（零契约自动打标/墓碑删除全量重发不复活且命中/
#   被删数据不可见/defer+flush/refs mode 可观测）
```

实测（2026-09-22，图模式 32K）：原生透传 ✓；打标二轮命中 4608/5625；
内联删除 3020 tok（手术 212ms）后命中压缩链 ✓；409/inspect ✓；
verify A 1536 vs B 0 ✓；**墓碑删除（T6）：回执
`[tool_result toolu_c 已删除，数据不可用]\n` → 替换重发命中 1536/2465 ✓**
（token 边界对齐实锚——模板尾 `\n` 防 `"]["` BPE 合并，探针 P2 实测）。

### 本地单元（无 NPU，秒级）

```bash
python3 test_tombstone_unit.py       # 期望：UNIT: 12 PASS / 0 FAIL
python3 test_materialize_align.py <轨迹目录> [<轨迹目录2>]
#   期望：ALIGN: 95 PASS / 0 FAIL——托管物化（raw 结构化消息 + tools
#   烘焙 + 块级替换）与手动契约 build_msgs 逐字节/逐项对拍（含冻结
#   参照 _build_msgs_legacy 与原始 system+tools 形态）
```

替换映射（L=0 回归/净平移不变量 delta=src−p/游走一致性）、双份
shift_span 对拍、墓碑 pending 净平移 + WAL 重放。

### 真实 agent 流模拟（29 用例，docs/AGENT-TEST.md）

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
- **墓碑删除**（2026-09-22，图模式，`cache-edit-tombstone`）：冒烟 12/12
  （替换重发命中 1536/2465，token 边界对齐实锚）；agent flow T1/T2
  （替换重发命中 **19968/20027 = 99.7%**，保留段三数字全对，defer/flush
  墓碑路径同命中）；**10 洞块多段墓碑**（example3 删 10 段）命中
  **23040/23967 = 96.1%**、inspect 链 15/15 整块连续（多洞块命中链路
  探针 P1 通过）；删除墙钟 14.93s（含 10 次洞块 mini-prefill，~1.5s/段，
  KVCache 操作 3.6s）。
- **serve 模式**（`test_serve_mode.py` / `test_agent_flow.py`）：10/10 与
  29/29 全过（见上）。

---

## 语义边界（重要）

- **AMORTIZE（W=0）**：模型仍"记得"被删内容（GDN 状态残影 + 后缀 V 携带
  被删段影响）。适合"删正确内容腾窗口"，不适合"遗忘错误内容"。**当问题
  的答案数据在被删段里时，残影会把"数据缺失"放大成自信幻觉**（T3-Bench
  实测 21 题中 5 题）。
- **墓碑（tombstone）**：删除段原位替换为显式标记（替换语义手术：净平移
  旋转 + 洞块 mini-prefill 精确重算，mamba 深快照照旧=AMORTIZE+T 档）。
  模型明确看到"此处曾有数据、现已不可用"→ 把幻觉**转换为诚实失败/回查**
  （标记不恢复数据——成功判据是 verdict 从 hallucinate 变 honest/lookup，
  不是变 correct；需保答对请用摘要式替换，协议预留模板可配）。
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
| `CACHE_EDIT_LAZY_DELETE` | `0` | `>0` = 内联 delete 指令 `defer` 缺省开启（懒累计 token 阈值）：先入 pending 队列，达阈值/显式 flush 指令/链被立即手术时才合并执行。`0` = 立即删除（默认）|
| `CACHE_EDIT_TOMBSTONE` | `0` | `1` = 墓碑删除全局默认（请求级 `"tombstone"` 字段可覆盖）：删除段原位替换为服务端标记文本（替换语义手术），防数据缺失时 GDN 残影幻觉 |
| `CACHE_EDIT_TOMBSTONE_TEMPLATE` | `[tool_result {ref} 已删除，数据不可用]\n` | 墓碑模板（`{ref}` → cache_reference；**必须以 `\n` 结尾**保证 token 边界安全，缺失自动补）|
| `CACHE_EDIT_MAX_SESSIONS` | `32` | 会话数上限（LRU 淘汰最老）|
| `CACHE_EDIT_MAX_CHAINS` | `4` | 每会话内链 LRU 容量 |
| `CACHE_EDIT_STATE_DIR` | `/tmp/cache_edit_state` | WAL 持久化目录（API 进程重启重建账本，含懒删除 pending 队列）|
| `CACHE_EDIT_REF_TTL` | `86400` | 已删 ref 记录过期秒数（24h）|
| `CACHE_EDIT_SURGERY_BATCH` | `0` | `>0` = 手术 gather/scatter 分批行数 |

### 新增协议字段 / 端点

- **`session_id`**（chat body 可选，缺省 `"default"`）：
  按会话隔离链注册表，多会话互不挤占；ref 查找/删除限定会话作用域。
- **`cache_labels[].occurrence`**（可选，默认 1）：`content` 多次出现时定位
  第 n 次。**语义（v2）：n = 该段自身位置之前，content 在最终渲染全文
  （含嵌在其他段内的出现）中的出现次数 + 1**——既覆盖内容完全相同的
  重复段，也覆盖前缀嵌套（短段全文嵌在更早段内；若不计嵌套出现，
  同内容段 occurrence 会整体错位一格、锚进嵌套宿主 → 删除 404/错靶
  → 链与重发分叉）。bench 已内置（build_msgs 按全文出现序计算）；
  客户端自行打标时必须遵循同一语义（数据筛查可用 tools_prefix_check.py）。
- **`cache_labels[].content` 消息边界对齐契约**：chat template 会 strip 整条
  消息 content 的首尾空白——**消息首段**的注册 content 须去头部空白、
  **消息末段**须去尾部空白（与渲染文本逐字一致）。否则首段带前导 `\n`
  时定位会错借模板 `user\n` 的换行（span 提前一格→链与重发分叉；混合
  模型下被 mamba 状态门控放大为 0 命中）。末段定位失败时服务端自动
  rstrip 降级重试；墓碑场景 span 尾贴 `<|im_end|>` 时服务端同步去掉
  墓碑尾 `\n`（模板会裁掉重发侧的对应空白）。
- **`GET /v1/cache/refs?session_id=`**：查询会话在册/已删 ref。
- **`GET /v1/cache/inspect`**：返回按会话分组的账本 + 引擎侧命中对账
  （`engine_cached_blocks` 区分"账本在但缓存已逐出"；`pending` 为懒删除
  待执行队列）。
- **内联 flush 指令**（`cache_edits` 数组内 `{"type": "flush"}`）：强制执行
  本会话懒删除 pending 队列（按链分组、每组一次合并手术），在全部 delete
  指令处理完毕后执行；回执 `usage.flushed[]`（结构同 `deleted[]`）+
  `usage.flushed_total_tokens`，失败组进 `usage.edit_errors[]`（HTTP 200）。
- **懒删除回执**（defer 入队未达阈值时）：`usage.deferred[]` 明细 +
  `usage.deferred_total_tokens`（墓碑 defer 项携带 `tombstone_text`——
  结算前即可预置标记文本）；ref 生命周期与立即删除一致（入队即移除标签
  并记账，重复删除 409）。坐标安全：立即手术压缩同链后自动平移队列坐标。
  请求级 **`defer`** 字段可覆盖进程级开关（缺省按 CACHE_EDIT_LAZY_DELETE；
  W 窗口删除恒立即）。
- **`POST /v1/cache/reset`**：清空引擎 prefix cache（基准测试臂间隔离用，
  不影响账本/WAL）。
- **health** 响应增加 `compat` 字段（五点内部 API 探测报告）。

---

## T3-Bench 三臂终态基准（bench_lazy_delete）

正式名 **T3-Bench（Tri-Arm Terminal-state Benchmark）**，规范见
[docs/T3-BENCH.md](docs/T3-BENCH.md)（含 agent 指令模板）。对「agent 终态
单轮提问」场景做多臂对比（A 原生全保留 / B 插件删旧段 / B2 内联删除 /
**BN 尾部提示 / BT 原位墓碑** / C 客户端修剪重算），量化性能（TTFT/E2E）、
命中/重算（KV 收益）、精度风险（verdict）。每臂流程：reset → 注入（性能
不计）→ [B 系: 内联 priming 请求删除（messages=修剪后形态 + 全部 delete
指令一次发出，墙钟=删除耗时）] → 提问（性能只统计这轮）；问题取轨迹
自带的原始用户问题。

**反幻觉对照臂**（cache-edit-tombstone）：

| 臂 | 语义 | 判读 |
|---|---|---|
| `BN` 尾部提示 | 同 B，ask 末条 user 消息追加固定防幻觉提示（零手术改动，提示在新 token 区不影响命中） | 回答"提示词能否压制残影幻觉"这一前提假设 |
| `BT` 原位墓碑 | 删除带 `"tombstone": true`，ask 按回执 `tombstone_text` 原位替换被删 tool_result | 被删段数据的题从 hallucinate → honest/lookup 即成功（标记不恢复数据） |

```bash
# 数据：dataset/ 下放任意多条轨迹（*.json / *.jsonl，多行=逐步快照取终态）
python3 serve_ctl.py start --model /models/Qwen3.6-27B --cards 4,5,6,7
python3 bench_lazy_delete.py --port 8915 --dataset dataset \
  --out-dir results_t3 --keep-recent 5 --arms B,BN,BT
python3 visualize_bench.py results_t3
python3 serve_ctl.py stop

# 产出：results_t3/report.html（指标卡片+逐条多臂对照）· report.json ·
#       requests.jsonl（逐请求原始记录）
```

指标口径：TTFT 逐请求 `/metrics` 差分；命中 B/C 取插件 usage、A 取
`/metrics` 前缀命中计数器差分（原生 usage 不报，块粒度 1536 tok）；
删除总耗时=客户端墙钟（含尾块补算），手术时间=引擎纯 KV 手术（毫秒级/段）；
TPOT 不采集（插件 v1 不支持 stream+扩展字段）。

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
