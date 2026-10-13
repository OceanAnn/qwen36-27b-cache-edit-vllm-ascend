# T3-Bench：Tri-Arm Terminal-state Benchmark（三臂终态基准）

> **一句话**：对「agent 终态单轮提问」场景，用三个对照臂量化 cache-edit
> 插件的 KV 收益与精度风险的基准方法。
> **执行器**：`bench_lazy_delete.py`（测试）+ `visualize_bench.py`（报告）
> + `serve_ctl.py`（服务管理），仓库根目录。
> **改名史**：内部曾叫 lazy-bench / 三臂单轮场景，正式名 T3-Bench。

---

## 0. Agent 指令模板（指挥其他 agent 直接用）

> 用 T3-Bench（规范见 docs/T3-BENCH.md）对数据集 `<dataset 路径或目录>`
> 跑三臂基准（**按臂顺序**：测完 A → 重启 serve → B → 重启 → C；
> 每问先注入再提问；回答不设上限自然结束）：
> `bash run_t3_seq.sh <dataset> <out_dir> [concurrency]`（内部：
> serve_ctl 起/停 + bench --append 合并 + visualize）。
> 或分步：`python3 serve_ctl.py start` →
> `python3 bench_lazy_delete.py --port 8915 --arms A --dataset <...>
> --out-dir <目录>` → `python3 serve_ctl.py stop`，B/C 臂同法加
> `--append` → `python3 visualize_bench.py <目录>`。
> 报告 = `<目录>/report.html`。

需要覆盖默认时追加：`--model <路径>` `--cards <卡号>` `--concurrency N`。
跑完必须释放卡（`serve_ctl.py stop`），并核对 `npu-smi` 回到基线。

## 1. 场景与定位

**测什么**：agent 轨迹已累积大量 tool_result 历史（终态快照），用户带着
完整上下文提问一次。量化三种上下文管理策略的 **首字时延（TTFT）、
端到端时延（E2E）、缓存命中/重算、精度风险**。

**不测什么**：多轮逐轮回放（见 `sliding_window_test.py` / AGENT-TEST.md）、
并发竞态（见 test_agent_flow）、流式 TPOT（插件 v1 不支持 stream+扩展字段）。

## 2. 臂定义

| 臂 | 语义 | 提问上下文 | 缓存状态 | 协议路径 |
|---|---|---|---|---|
| **A 原生** | 不删、全量保留（上界参照） | 全量历史 | prep 注入的全量链 | 原生透传（无 sid/labels） |
| **B cache-edit** | 插件删除（内联 priming 请求，问前删完） | 修剪后历史 | prep 链经手术成压缩链 | 插件路径（sid+labels+cache_edits） |
| **B2 内联删除** | 一个请求先删后答（手术计入 TTFT） | 修剪后历史 | 同 B，但压缩链在本请求内生成 | 插件路径（sid+labels+cache_edits） |
| **BN 尾部提示** | 同 B + ask 末条 user 消息**末尾追加**固定防幻觉提示（零手术改动；提示在新 token 区不影响命中） | 修剪后历史 + 尾部提示 | 同 B | 插件路径（sid+labels） |
| **BT 原位墓碑** | 删除带 `"tombstone": true`，ask 按回执 `tombstone_text` **原位替换**被删 tool_result（替换语义手术） | 替换后历史（含标记） | prep 链经替换手术成替换链 | 插件路径（sid+labels+tombstone） |
| **C 修剪重算** | 客户端自行裁剪、不走插件 | 与 B 相同的修剪序列 | prep 的全量链（分叉） | 插件路径（sid+labels，无删除） |

- **A vs B**：插件删除是否伤害/改善体验（TTFT、内存、decode 成本）。
- **B vs C**：插件核心价值——同样的短上下文，B 命中压缩链 vs C 大面积重算。
- **B vs B2**：删除成本与调度位置——B 用内联 priming 请求问前删完
  （messages=修剪后形态 + 全部 delete 指令一次发出，del_wall 单独计时；
  独立编辑端点已移除，priming 墙钟含压缩链 prefill，替代原逐段端点
  删除+补算）；B2 一次合并手术计入 TTFT（回执取整次 surgery_ms）。
  example3 实测（端点时代基线）：B 删除 10.96s（手术 4.3s）摊在问外，
  B2 手术仅 653ms 计入问内——**合并手术一遍成型 + 内联免补算**
  （压缩链尾块由本请求 prefill 顺带补上，故 B2 命中略低、重算略多）。
- **B vs BN vs BT（反幻觉对照，cache-edit-tombstone）**：量化"删除留痕"
  对残影幻觉的压制——
  - **BN** 回答前提假设"提示词能否压制残影幻觉"（零成本软提示）；
  - **BT** 位置明确的最强信号（替换语义手术，标记块精确重算）；
  - **判读口径（重要）**：被删段数据的题在 BN/BT 下从 hallucinate 转为
    honest/lookup 即为成功——**标记不恢复数据**（需保答对用摘要式替换，
    模板 env 可配为后续扩展）；BT 命中应与 B 同级（替换链对齐，
    实测 example2 三臂均 ~93%、example3 BT 96.1%）；BT 删除墙钟含
    洞块 mini-prefill（~1.5s/段，example3 删 10 段 14.93s）。

## 3. 执行流程（不变量）

**按臂顺序执行**（不一次性测三臂）：测完 A 的全部轨迹 → **重启 serve**
→ B → 重启 → C（`run_t3_seq.sh` 自动编排；分步用 `--append` 合并报告）。

每臂内、每条轨迹（每个"问题"）：

```
[serve 冷启动（臂间）]
  → reset（/v1/cache/reset）
  → 注入轮 prep：全量历史入缓存（max_tokens=1，全部段带 labels）
    【提前注入，保证提问可命中；性能不计入统计】
  → [仅 B] 内联 priming 删除：修剪后形态 messages + 全部 delete 指令
    一次发出（chat body cache_edits，max_tokens=1）
    【单独计时：del_wall（priming 墙钟，含压缩链 prefill）/ surgery_ms】
  → 提问轮 ask：修剪历史（A 全量），流式、**不设 max_tokens**
    （回答自然结束到 EOS）【TTFT/E2E/增量速度 只统计这一轮】
```

- 保留策略：`keep-recent K`（默认 5）——保留最近 K 条 tool_result。
- 回答展示去掉 `<think>…</think>`，只保留正文；报告第四列展示
  **轨迹原始 response**（真实发生过的 assistant 回答，ground truth）。

## 4. 问题来源与判定

1. **优先：轨迹自带的原始用户问题**（首条 user 消息的 text，
   `get_question`）——提问时作为新 user 消息重新追加。判定 = `open-qa`
   （无标准答案，三臂回答全文对照供人工审阅）。
2. 回退：保留段可提取特征数字（`extract_fact`）→ 构造 fact 题，判定 =
   correct / honest / residual / hallucinate / lookup / abnormal。
3. 再回退：固定总结题（`GEN_FALLBACK_Q`），open-qa。

## 5. 计量口径（解读数字前必读）

| 指标 | 来源 | 说明 |
|---|---|---|
| TTFT | 流式（默认）：首个 SSE 增量帧时刻，逐请求精确；非流式回退：`/metrics` 差分 | 并发时逐请求仍精确 |
| E2E | 客户端墙钟 | 含排队；并发另报 max |
| 命中/重算 | B/C：插件响应 usage（`cached_tokens`，流式在尾帧，逐请求精确含并发）；A：原生 usage 不报 → 单发用 `/metrics` 计数器差分；**并发下不可计量**（多请求交织，窗口差分被各路 prep 公共前缀命中污染，逐请求无法归因） | 命中数按整块（block=1536 tok）粒度 |
| **增量token性能 (ms/token)** | 相邻 SSE 增量帧间隔均值（逐帧实测），另报 p90/max | **token 增量性能**——每帧≈1 token，即实测 TPOT |
| **增量字符性能 (ms/字符)** | (E2E−TTFT)/生成字符 ×1000 | **字符增量性能**——解码窗口摊到每字符 |
| 生成 token | usage `completion_tokens` | 计数（token 权威值） |
| SSE 增量帧数 | content 增量帧计数 | 计数（≈token 数，验证每帧≈1 token） |
| 生成字符 | 增量帧内容累计长度 | 计数（UTF-8 字符，非 token） |
| 删除总耗时 del_wall | B 臂内联 priming 删除请求的客户端墙钟 | 含 KVCache 操作+压缩链 prefill+RPC；B2 内联无此项（wall=None，成本在 TTFT 内） |
| KVCache 操作时间 surgery_ms | 引擎侧纯 KVCache 操作（读源块→行级重排→写压缩链块+mamba 状态注入；回执字段） | B 逐段累加；**B2 合并手术回执每段都带整次值 → 取 max**；删除总耗时中真正编辑缓存的部分，不含补算/网络 |
| 删除 token | 回执 `tokens` 累加 | 实际从缓存移除的量 |

- 提问默认**流式**（插件已支持 `stream=true` + 扩展字段：SSE 增量流 +
  尾帧 usage 含 `cached_tokens`/`deleted` 回执）；`--no-stream` 回退非流式
  （并发不可用——/metrics 差分会被并发污染）。
- **`--concurrency N`**：**N 条不同轨迹**（各自独立会话 `lzc_<臂>_<i>`）
  并行执行同臂流程——每路各自 prep/[B: 删除]，全部完成后屏障对齐，
  **同时发起提问**（跨会话并发，模拟多用户）。需数据集轨迹数 ≥ N
  （不足自动取全部）。B 臂 N 路删除在引擎侧排队串行执行（安全）；
  并行下删除墙钟会被拉长（4 路 ≈ 4×串行）属预期。
- 探针：启动时自动验证 TTFT 与命中计数器可用性（`cache_hit_probe` 需
  超 1 个 block 的长 prompt），不可用的指标在报告标注。

## 6. 环境与命令

**要求**：vllm-ascend + 插件已安装（`pip install -e . --no-deps`）；
NPU ≥4 卡；serve 端口与 bench 端口一致；脚本已内置代理免疫。

```bash
# 一体化（起服 8915 → 测试 → 报告 → 释放卡）
python3 serve_ctl.py start --model /models/Qwen3.6-27B --cards 4,5,6,7
python3 bench_lazy_delete.py --port 8915 --dataset dataset --out-dir results_t3 --keep-recent 5
python3 visualize_bench.py results_t3
python3 serve_ctl.py stop
```

参数：`--dataset`（目录=遍历 *.json/*.jsonl，单文件=单轨迹；jsonl 多行=
逐步快照，取终态 records[-1]）· `--keep-recent`（默认 5）·
`--concurrency`（默认 1，N 条不同轨迹并发）· `--no-stream`（回退非流式）·
`--append`（与已有报告合并，按臂分次运行用）· `--arms A,B,C`
（臂子集，分次运行的天然入口）· `--port`。**回答不设 max_tokens**
（自然结束，`--gen-tokens` 参数保留但仅作用于旧语义，不再截断提问）。

## 7. 输出物

- `<out-dir>/report.json`：meta（keep_recent/gen_tokens/探针状态）+
  trajectories（每条：arms{A,B,C}={ask{st,wall,ttft,prompt,cached,
  cached_src,recomputed,answer}, question, q_src, fact, verdict,
  prep_wall, delete{n,wall,surgery_ms,tokens}}）+ overall（逐臂均值、
  hit_rate、correct_rate）。
- `<out-dir>/requests.jsonl`：逐请求原始记录（prep/delete/ask 全事件）。
- `<out-dir>/report.html`：ex3_k5 风格——顶部指标卡片 → 指标总表 →
  问题清单 → 逐条白卡（性能表 + 原始问题蓝框 + 三臂回答三列对照）。

## 8. 结果解读（典型参照，example3 / keep 5 / 15 段删 10 / 关思考 / 流式）

| 臂 | TTFT（客户端感知） | 命中 | 重算 | 结论 |
|---|---|---|---|---|
| A | ~0.46s | ~97.0% | ~862 | 全保留上界：prompt 最长（28.5K），尾部重算略多 |
| B | ~0.52s | ~97.4% | ~607 | 删除 4863 tok 后仍近全命中；删除成本 ~10s（离线，其中 KVCache 操作 ~4.3s） |
| C | ~3.2s | ~45.5% | ~12895 | 同样的短上下文，无插件时大面积重算 |

判读要点：B 的收益看 **B vs C 的重算差**（每条节省 tok）与 **TTFT 差**；
B 的成本看 **删除总耗时**（可移到空闲时刻/懒删除摊薄；其中真正的
KVCache 操作只占 ~40%，其余是尾块补算与 RPC）；风险看 **verdict**
（hallucinate/residual 必须为 0，honest 可接受）。

## 9. 已知边界

1. **空消息壳对齐**：消息内全部 tool_result 被删时，客户端修剪须保留
   空壳（content=""）与压缩链逐 token 对齐（bench 已内置）；跳过空消息
   会使 B 臂命中崩到 C 水平。
2. **重复内容与前缀嵌套**：occurrence 按**渲染全文实际出现序**计算
   （该段自身位置之前的全文出现数 + 1，嵌在其他段内的出现也计入）——
   同时覆盖内容完全相同的重复段与前缀嵌套（短段全文嵌在更早段内，
   生产数据中截断/回显类场景会产生；旧"同内容标签计数"在这类数据上
   会让 occurrence 整体错位一格 → 删除 404/错靶 → 链与重发分叉 →
   B 臂 0 命中）。bench 已内置；客户端自行打标必须同语义；数据筛查
   用 tools_prefix_check.py。
3. **消息边界空白对齐**：chat template 会 strip 整条消息 content 的首尾
   空白。消息首段的注册 content 须去头部空白（否则前导 `\n` 会错借模板
   `user\n` 的换行，span 提前一格→手术吃掉模板换行→链与重发分叉；混合
   模型下 mamba 状态门控会把中部分叉放大为 0 命中）；消息末段的墓碑由
   服务端自动去尾 `\n` 对齐（模板会裁掉重发侧空白）。bench 已内置
   （build_msgs 首段 lstrip / 末段 rstrip 后注册）。
4. 命中数块粒度（1536）；A 臂并发时命中不计量（见 §5）；TPOT 为定义式
   （帧间含网络抖动）。
5. 多轨迹单发模式共用 `lzc_<arm>` 会话名：臂间/轨迹间靠 reset + 重新
   注册隔离；并发模式每路独立 sid（`lzc_<arm>_<i>`）。注册表按 sid
   保留链（LRU 上限 4），并发同 sid 打标/注册已验证安全
   （concurrency_test C2）；异常时可用 `/v1/cache/inspect` 排查。
