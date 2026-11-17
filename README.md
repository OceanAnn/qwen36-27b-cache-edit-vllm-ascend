# Cache Edit 侵入式改造（vLLM 0.25 / vllm-ascend 0.25.1rc / 910B3）

> 以 `api-optimize/`（cache_edit_plugin 非侵入插件）为**唯一功能基准**，
> 将其转正为 vllm / vllm-ascend 源码内原生实现（路线 B：完全侵入，上游化形态）。
>
> 实验机：`121.37.53.41:10007`（root，密钥认证，openEuler 24.03 aarch64，
> 8× 910B3 64GB，**共享机器**——卡 0-5 空闲可用，卡 6-7 他人在用，TP=4 用卡 0-3）
> 生产目标：910B4（同 0.25 镜像）——代码必须 B3/B4 双兼容。

## 环境

| 项 | 值 |
|---|---|
| 镜像 | `quay.nju.edu.cn/ascend/vllm-ascend:nightly-releases-v0.25.1rc-openeuler`（= quay.io 同名 tag；0.25 系列无稳定版，只有 nightly——quay/GitHub 双确认） |
| 容器 | `cache-edit-dev`（host net，davinci0-7 全透传，卡选择靠 `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3`） |
| 模型 | `/mnt/weights/Qwen3.6-27B`（宿主）→ 容器内 `/models/Qwen3.6-27B`（52GB BF16 15 分片，qwen3_5，**无需下载**） |
| 服务端口 | `8915`（避开共享机上他租户） |
| 远端工作目录 | `/root/cache-edit-invasive/`（api-optimize 同步 + vllm/vllm-ascend editable 源码树 + 日志） |

## 目录

```
invasive-cache-edit/
├── README.md                # 本文件（方案 + 进度账本）
├── DEPLOY.md                # ★ 快速部署指南（sync → apply_overlay → serve → 冒烟 → 多实例）
├── overlay/                 # ★ 侵入式改动（按原路径只放改过的文件，15 个）
│   ├── vllm/                #   vllm core 改动（13 文件 = 6 改 + 7 新）
│   └── vllm-ascend/         #   vllm-ascend 改动（2 文件 = 1 改 + 1 新）
├── overlay-026/             # vllm 0.26 rebase 版（310P）
├── overlay-030/             # ★ vllm 0.30 rebase 版（910B，档案 findings/port-030.md；
│                            #   与 0.25 差异：api_server 挂载点迁 launchers/routers.py、
│                            #   protocol.py 退役（上游原生 session_id）、其余重打同款）
├── overlay-pristine/        # 上游原版基线（7 个被改文件的原版，补丁 diff 用）
├── diffs/                   # ★ 干净补丁（vllm-cache-edit.patch / vllm-ascend-cache-edit.patch）
├── deploy/                  # 远端部署脚本（apply_overlay.sh / run_vllm_serve.sh /
│                            #   run_dual_instance.sh 双实例 / ledger_server.py 账本 /
│                            #   test_openai_contract.py 契约冒烟（含 S2b 删除量对账）/
│                            #   test_multi_instance.py 多实例用例 / replay_openai.py
│                            #   三臂回放（含删除量对账）/ test_local_units.py +
│                            #   test_render_parity_local.py 本地套件（qwen3_xml
│                            #   方言逐字节对拍，对 qwen36_chat_template.jinja 快照）
├── docs/
│   ├── cache-delete-api.md  # ★ 接口契约（在位标记 + 多实例行为表）
│   ├── replay-test-report.md  # 真实轨迹回放报告（精度 + 性能）
│   └── 讲解/                # ★ 代码讲解（第10讲·多实例 + 逐行08-12 + 第08讲
│                            #   + 逐行13-20 全量逐行注释版系列：15 文件逐行）
├── tools/                   # 轨迹转换器（convert_dataset_openai.py 等）
├── dataset_openai/          # OpenAI 格式回放数据集
├── sync-invasive.ps1        # 本地 ↔ 10007 rsync（与全局自适应目录其余部分独立）
└── findings/                # 0.23→0.25 漂移探测报告等
```

**学习路径**：
0. `docs/讲解/逐行13-总览：15文件地图与本系列读法.md` → **全量逐行
   注释版系列（逐行13-20，8 篇）**：15 个改动文件从头到尾逐行、注释
   直接跟在代码行尾——当"带讲解的源码"读或 code review 底稿用
   （14 API 边界 → 15 包骨架 → 16 物化 → 17 流程 → 18 运维端点 →
   19 引擎+手术规划器 → 20 NPU 张量手术）；
1. 先读 `docs/讲解/第10讲-在位删除标记与多实例正确性.md`
（现行契约与架构）→ `逐行12-执行序逐行：一次删除请求的完整代码之旅.md`
（**主线深潜：严格按请求到达后的执行顺序逐行，每个中间变量讲透，
未讲到的自定义函数提前声明**）→
`逐行11-全链路：从HTTP到NPU张量.md`（粗粒度总图：15 文件插入点
定位，当索引用）→ `逐行10-multi-instance契约层逐行全解.md`
（API 侧包全量逐行）→ `逐行09-侵入式修改全解.md`（上游插入点
逐 hunk 补充）→ 对照 `diffs/*.patch` 过真实 diff →
按 DEPLOY.md 部署。

## 转正映射表（api-optimize → 侵入式落点）

| 非侵入机制（api-optimize） | 侵入式落点 | 状态 |
|---|---|---|
| `vllm.general_plugins` entry point | 删除；总开关改为 `CACHE_EDIT_API` env（`--enable-cache-edit` CLI 见上游化 TODO） | ✅ |
| `serving.py:patch_build_app` 猴补 | `vllm/entrypoints/openai/api_server.py` 直接挂路由 | ✅ |
| chat 中间件 body 重读 | `chat_completion/protocol.py` 扩展字段（契约 v2：仅 `session_id`）+ `api_router.py` 分流 | ✅ |
| ZMQ 侧信道 + `get_supported_tasks` 钩子 + `post_step` drain | `EngineCoreRequestType.UTILITY` 引擎原生消息 | ✅ |
| `compat.py` 五点探测 | 删除（树内 import；hasher 加 `hash_chain()` 公有方法） | ✅（垫片先行，公有方法见 TODO） |
| `surgery_planner.py` | `vllm/v1/core/kv_cache_editor.py` | ✅ |
| `worker_ops.py` NPUWorker 类补丁 | `vllm_ascend/worker/cache_edit_ops.py` + 原生方法 | ✅ |
| `session_state.py` / `materialize.py` | `vllm/entrypoints/openai/cache_edit/`（materialize 为契约 v2 纯 OpenAI 单路径重写） | ✅ |
| `CACHE_EDIT_*` 环境变量 | env 直读（`CacheEditConfig` 上游化候选） | ✅（env 形态） |

## 910B3 → 910B4 可复用性红线

1. 张量布局**运行时推导**（`_fa_layout` 模式），`THETA/ROTARY_DIM` 从 model_config 读取；
2. **零显存假设**（free blocks / num_blocks 全运行时获取）；
3. 硬件耦合代码**只许存在**于 `vllm_ascend/worker/cache_edit_ops.py` 一个文件。

## 阶段与进度

- [x] **Phase 0a** 远端盘点：8×910B3 64GB；卡 6-7 占用（VLLMWorker_TP），0-5 空闲；磁盘 1.6T 可用；docker 18.09；驱动 26.0.rc1；SSH 免密已配
- [x] **Phase 0b-1** 镜像：nju 镜像有 `nightly-releases-v0.25.1rc-openeuler`，已拉取（容器 `cache-edit-dev` 内 vllm=v0.25.1 tag / vllm-ascend=0.25.1rc2.dev2，**两棵树均 editable 源码安装**——改 .py 重启即生效）
- [x] **Phase 0b-2** 模型：`/mnt/weights/Qwen3.6-27B` 已存在且完整（52G BF16 15 分片，qwen3_5），无需下载
- [x] **Phase 0b-3** 容器 `cache-edit-dev` 创建 ✓（davinci 全透传 + `/mnt/weights→/models` + `/root/cache-edit-invasive→/workspace`）
- [x] **Phase 0.5** 非侵入插件上 0.25 探测：
  - compat 五点全 ok；ZMQ 通道/路由挂载/原生透传全通
  - **KV 布局与 0.23/B4 结构一致**（FA `[18900,128,1,256]`=1575块×12子页；GDN conv/ssm 同构）——手术数学可原样移植，B3/B4 布局层兼容直接验证
  - **发现并修复唯一功能漂移**：0.25 `KVCacheBlock.block_hash` 变只读 property，写入须走 `set_block_hash(key, num_tokens)`（num_tokens=(j+1)×bs 累计语义）；已给 api-optimize 打双版本兼容补丁
  - **修复后插件版 22/22 冒烟全过**（对拍基线绿灯）✓ 报告：findings/compat-0.25.md
- [x] **Phase 1** vllm-ascend 侧：`vllm_ascend/worker/cache_edit_ops.py`（rope 常量配置推导 + 布局全动态 + B3/B4 红线）+ NPUWorker 五个原生方法
- [x] **Phase 2** vllm 引擎侧：`vllm/v1/core/kv_cache_editor.py`（SurgeryPlanner 移植 + op 分发）+ `EngineCore.cache_edit()`（UTILITY 通道，主循环线程天然互斥/免空闲）+ `engine_client.cache_edit(_async)()`（ABC/Inproc/SyncMP/AsyncMP 四处）
- [x] **Phase 3** vllm API 侧：protocol 六字段 + api_router 分流（wire format 与插件逐字节一致）+ `cache_edit/` 包（state/materialize 逐行移植；flow = serving.py 聊天路径移植，ZMQ→UTILITY）+ api_server 挂 ops 路由
- [x] **Phase 4** 侵入式栈全链路验证 ✓（2026-10-25，910B3 ×4 TP=4）：
  - **22 项冒烟 22/22 全过，与插件版（同样 22/22）同机同镜像对拍成功**——
    两条实现路径（ZMQ+猴补丁 vs UTILITY+树内原生）功能等价
  - 修复三处 bring-up 问题：cache_edit 包目录未建、npu-smi 解析、
    `v1/kv_cache_interface` 模块路径（0.23 在 v1/core/ 下，0.25 移至 v1/）
  - health 端点全链路确认：UTILITY 通道 → KVCacheEditor → 4 worker 原生
    方法；rope 配置从 model_config 正确推导（theta=1e7, rotary_dim=64）
- [x] **Phase 4b** 深化验证 ✓：**并发压测 C1-C7 28 PASS / 0 FAIL**
  （113.8s）——C5 长生成在途删除（免空闲手术，UTILITY 步间执行）、
  C6 16 线程读压 + 并发手术零死锁零错误、C7 并发流式 SSE 帧序合法
- [x] **Phase 5a** .diff 导出 ✓：`diffs/vllm-cache-edit.patch`（12 文件
  2435 行 patch 口径；2304 行源码插入；2026-10-27 重导出，含 OpenAI
  契约 + internal-only 门禁增量）+ `diffs/vllm-ascend-cache-edit.patch`
  （2 文件 515 行 patch 口径；498 行源码插入）
- [x] **Phase 4c** OpenAI 契约 + 真实轨迹回放 ✓（2026-10-27）：
  cache_edit_id/cache_edits/text_id/嵌套回执/先答后删；契约冒烟 27/27；
  dataset_openai 8 轨迹 91 轮 A/B 两臂零协议错误——精度：删除机制零损坏
  （大重算轮匹配率与缓存轮一致；B 臂下降集中于被删内容相关轮次，
  575c 删 16.8K 反而上升）；性能：累计删 52,430 token、prompt 处理
  -13.3%、命中保持 90-93%、TTFT 1.360→1.170s（报告
  docs/replay-test-report.md）；max_model_len 32768→131072（生产最大
  输入 80,254）
- [x] **Phase 4d** internal-only 门禁 ✓（2026-10-27）：`CACHE_EDIT_API`
  总开关（`cache_edit/__init__.py::API_ENABLED`，默认**关**）——未开启
  部署：携带扩展字段请求 **400 显式拒绝**（不静默忽略，错误信息附指引）、
  `/v1/cache/*` 端点不挂载（404）、普通请求 100% 原生路径；
  `run_vllm_serve.sh` 内部部署默认置 1（可 `-e CACHE_EDIT_API=0` 覆盖）；
  负向验收 `deploy/test_gate_off.py`；契约文档 §0「开放范围与总开关」
- [x] **Phase 11** 商用仓代码规范整改 ✓（2026-11-03，本地全绿 +
  10007 远端验证）：
  - 规约（R1 单函数 ≤50 行 / R2 圈复杂度 ≤20 / R3 禁 assert /
      R5 分配块异常路径回收）静态门禁 `tools/lint_commercial.py`
      （AST 行数/复杂度/assert 全量扫描，overlay/ 与 overlay-026/ 侵入
      代码零违例基线入库）；
  - **flow.py**（154 行 handle_chat CC=41 / 132 行 _stream_chat_response
      / 109 行 gen CC=21 / 73 行 _recompact 全部拆分）：阶段化
      _classify_freshness/_classify_and_catchup/_effective_prompt/
      _generate_plain/_parse_tool_calls/_settle_after_gen/_record_chain/
      _usage_body/_marks_body + 非流式 _plain_chat_response；流式
      gen 提升为模块级 _stream_generator + 帧机构 _sse_frame/
      _choice_frame/_parsed_delta_frames/_final_finish/_usage_frame +
      归一化迭代器 _iter_stream_outputs（闭包陷阱语义保留：tp 循环
      局部变量穿行）；_recompact → _compact_walk/_match_merged/
      _remap_retok。SSE 帧字节序不变（json 键序保持）；
  - **materialize.py**（162 行 CC=37）：嵌套 _emit_tool/_emit_user
      提升为模块级（显式传参）+ _system_head/_user_part_segs/
      _emit_user_message/_assign_occurrences；渲染逐字节不变
      （render parity 13/13 + 语料 t1 31071/12952 chars 逐字节一致）；
  - **kv_cache_editor.py**（R5）：规划器改为向调用方持有的累加器
      （copies/reg/new_blocks/mamba_specs）追加，get_new_blocks 分配
      全程置于 try/finally——原实现 FA 规划器在 try 外、mamba 规划器
      部分分配在返回前异常会泄漏；另抽 _surgery_ctx 前置；
  - **api_router.py**：侵入式分流块抽为 _cache_edit_response（上游
      方法回归原生形态 ~35 行，侵入面收敛为 helper + 6 行挂点）；
  - **overlay-026 同步**：共享新文件 8 个（cache_edit×6 +
    kv_cache_editor + api_router）LF 归一双树一致（顺带带回 026 树
    缺失的 flow 闭包陷阱修复与 state.clear()）；patch 重导出
    （vllm 13 文件 -106/+2428；ascend 2 文件 +682）；
  - **本地等价性验收**：单测 38/38 + 渲染对拍 13/13 + 新增
    `deploy/test_flow_mock_local.py`（mock 引擎全链路 33/33：fresh/
    carried/catchup 追平/流式帧序/tool parser 双路径/账本降级/
    _recompact 新旧逐位对拍 6 例含 BPE 合并路径）；
  - **规约二轮 ✓（2026-11-04，用户门禁复查）**：报告中的
    materialize(86/CC33)/_recompact(54)/handle_chat(126/CC34)/
    stream(CC23/100行) 为**整改前快照数字**（当前 44 行/CC7、17 行、
    50 行/CC12、14 行）；**实修真问题 6 处**——_dm_tool_calls_wire
    except:pass（拆 _dm_dump，失败显式降级+留痕）、
    _plain_chat_response/_stream_generator/_stream_chat_response
    14-15 形参（_ChatCtx dataclass → 1 参）、kv_cache_editor
    _plan_fa_injection(11)/_receipt(12)（_Plan 累加器 + _ReceiptStats
    NamedTuple——异常释放语义不变）、cache_edit_ops._compare_block(11)
    （_CmpCfg NamedTuple）；**门禁升级 R4 形参≤10 + R6 except-pass
    禁用**（tools/lint_commercial.py 五规则全量扫描，当前零违例：
    最大行长 50、最大 CC 13、最大形参 9）；async_llm.py 行尾归一
    （tar 事故残留 CRLF，内容逐位一致）；patch 重导出 -106/+2483；
    本地 38+13+33 全绿后**双机复验全绿**（10007 TP=2 与 20002 B4
    TP=4：冒烟 47/47 + edit_blocks 5/5 + 并发 24/24 各 76/76）。
  - **远端 10007 验证 ✓（2026-11-04，910B3 TP=2 卡 1-2——卡 0 被外部
    atk 进程占 37GB、卡 4-7 他人占用，标准 TP=4 不可用）**：
    qwen3_xml + 131072；**冷启动契约冒烟 47/47**（含 S3 首轮命中）+
    edit_blocks 块级判定 5/5 + 并发 C1-C8 24/24；
  - **过程发现并修正 S3 断言的冷启动盲区**（非重构回归——旧码
    d3de065 冷启动对拍复现逐位一致）：S3 `cached>0`（49e1b24 锁定）
    此前只在暖引擎通过（命中来自上一轮 S3 自身 prefill 的同内容
    残留块）；冷引擎下 EXTRA *145 的数据形态使 C' 块 0 源行 ≈6880
    超出 avail×1536=6144（S2 链仅 4 完整块），注入深度合法受限 →
    cached=0。修正：EXTRA *145→*155（保留段，不动删除段几何），
    S2 链 ≥5 完整块后冷启动首轮命中恢复；诊断工具入库
    `deploy/diag_compact_vs_strip.py`（C' vs S3 ids 逐 token 对拍，
    实测红线成立）+ `deploy/test_s3_stress.py`（8/8）+ DEPLOY.md
    数据几何告警；
  - **远端 20002 B4 交叉验证 ✓（2026-11-04，910B4×8 32GB TP=4 卡
    0-3，qwen3_xml + 131072）**：环境从零搭建（镜像 pull →
    `deploy/03b_setup_b4_env.sh` 容器 + /vllm-workspace 中继复刻
    （10007 tar 349MB 经本地两跳，editable 三件套同源，git 提交与
    10007 逐位一致，零重编译）→ overlay 应用）后：**冷启动契约冒烟
    47/47（含 S3 首轮命中）+ edit_blocks 5/5 + 并发 C1-C8 24/24**
    ——B3/B4 双兼容红线（布局运行时推导）实测兑现；门禁负向 16/16
    已在 10007 覆盖（API 进程层逻辑，与硬件无关）。20002 服务保持
    运行（卡 0-3，同共享机纪律：只在 cache-edit-dev 容器内清理）；
- [x] **Phase 12** 0.30 rebase（overlay-030）+ 910B3 10007 复验 ✓
      （2026-11-13，v0.30.0-openeuler 镜像，TP=2 卡 2-3，qwen3_xml + 131072）：
  - **漂移探测**：0.25→0.30 被改 7 文件上游漂移 195~643 行；patch 试应用
    ——新文件 9 个直接复用，protocol/async_llm/core(h1)/core_client(h1-3)/
    worker 自动应用，失败 4 点全为插入点迁移（api_server 结构性重构为
    launchers 转发层、api_router 全文件、core h2、core_client h4）；
  - **overlay-030**（14 文件 = 5 改 + 7 新 + ascend 2）：挂载块迁
    `launchers/api_server/routers.py`；**protocol.py 退役**（0.30 上游原生
    `session_id`，语义与契约 v2 一致；cache_control 消息扩展 extra=allow
    实测同 0.25）；api_router/core/core_client 锚点重打同款 hunks；
    构建脚本入库 `tools/build_overlay030.py`；档案 `findings/port-030.md`；
  - **KV 布局 0.30 变化**（block 1536→**896**）：FA K [6027,128,**2**,256]
    （TP=2 双 KV 头）、GDN ssm [861,**24**,128,128]——`_fa_layout`
    运行时推导（pages/block=7）+ Phase 7 多头适配自动工作，
    cache_edit_ops 零改动；哈希闭包字段集与 shim 一致（session_id 仅进
    KV events 元数据，不进块哈希——跨会话共享语义不变）；
  - **容器配方两坑**：0.30 镜像必须 `--privileged`（仅 --device 不够，
    torch.npu HAL 初始化崩，原版同样崩）+ `--shm-size`（默认 64MB
    EngineCore 起不来）；日志 bind 迁 `/usr/slog`（CANN 9.2.1）；
  - **76/76 全绿**（Phase 11 双机复验同口径）：冒烟 **47/47**（首轮
    46/1 唯一 FAIL = 测试 S0b 硬编码 1536——测试文件动态对账 health
    block_size 修复后全绿，服务端零修改）+ edit_blocks **5/5** +
    并发 C1-C8 **24/24**；本地 lint 零违例 + 38/13/33 全绿；
  - **910B4 交叉验证 + model runner v2 适配 ✓（2026-11-16，20002
    B4 ×8 32GB TP=4 卡 0-3，131072 + qwen3_xml）**：
    - B4 官方 v0.30.0 镜像（与 -openeuler 源码树相同）：**76/76
      全绿**（47/47 + 5/5 + 24/24）——FA K [5166,128,1,256]（TP=4
      → H=1），`_fa_layout` 现有分支直接命中，ops 零改动；
    - **v2 runner（VLLM_USE_V2_MODEL_RUNNER=1）适配**：用户 B4 环境
      报 `unsupported K layout (128,1,256)`——v2（继承上游
      GPUModelRunner）kv_caches 扁平化（128 项单张量，层号索引失效，
      `[li][0]` 取到首页 3-D）。适配：editor spec 随行 layer_names +
      worker 垫片（forward_context 按名映射重建 v1 语义，运行时自证
      v1/v2，v1 零行为变化）；手术核心代码零改动；**v2 下 76/76
      全绿**（复现→适配→恢复全程 20002 实证，见 findings/port-030.md
      §9）；patch 导出 030 口径入库（diffs/vllm-cache-edit-030.patch
      12 文件 +2398 / ascend +793；export_patches.py 支持 025|030
      双套件，025 patch 重导出含垫片增量）；
    - v1 零回归实证：10007（B3 TP=2）同文件重启冒烟 47/47；
      kv_cache_editor.py + cache_edit_ops.py **三树同步**
      （overlay/ overlay-026/ overlay-030/ 一致）；
    - 镜像变体取证：a2 CI（0.30.0rc2.dev304）布局同官方；
      v0.30.0rc2-openeuler **镜像自身损坏**（vllm 树引用
      register_ascend_fla_customop，rc2 的 vllm-ascend 无此符号，
      原版起不来）；nightly-main=vllm 0.33.0（非 030 系）；
- [x] **修复：cache-edit 非托管直通渲染丢 tools（tool-call 为空）** ✓
      （2026-11-16，用户报告；10007 卡 6-7 复现/修复/复验，
      0.25 栈 TP=2 qwen3_xml，档案 `findings/tool-call-empty.md`）：
  - **现象**：带 `session_id` + `tools` + `tool_choice=auto` 的请求，
    首轮 `finish_reason=stop`、`tool_calls` 空；去掉 session_id 走
    原生则正常发调用。复现脚本 `deploy/repro_tool_call_empty.py`
    三组对照：T1 分流 25 tok（工具定义缺失）/ T2 原生 295 tok ✓ /
    T3 托管 managed 分支 ✓ → 缺陷只命中 `is_managed=False` 的
    raw 分支；
  - **根因**：`flow._effective_prompt` 非托管分支
    `apply_chat_template(messages, ..., **ctk)` 未注入
    `request.tools`——qwen3.6 模板只在收到 `tools` kwarg 时渲染
    `# Tools` 前言（L45-52），原生由 online_renderer 的
    tool_dicts 合并注入、托管由 materialize 烘焙，唯独 raw 漏注
    → 模型看不到工具定义（丢失 270+ tok 前言）→ 永不发调用；
    连带 raw→managed 跨轮链前缀分叉（system 块即分叉）；
  - **修复**（三 overlay 树同步）：`_tools_template_kwargs`（原生
    with_defaults 语义：客户端 `chat_template_kwargs["tools"]`
    优先，否则注入 `_tools_to_dicts(request.tools)`）+ raw 分支
    合并进模板 kwargs；两分支渲染逐字节一致（模板 L82 `|trim`
    消化 materialize 纯字符串路径的 `"\n"`）；
  - **验收**：本地 flow mock 33→**38**（tools-kwarg 组 5 项）+
    units 38/38 + parity 13/13 + lint 零违例；patch 重导出
    （vllm 13 文件 -106/+2505）；远端复验 ✓（10007 卡 6-7，
    QWEN36_MAX_LEN=131072 冷启动：T1 反转 tool_calls + 295 tok ==
    原生；契约冒烟 **47/47** + edit_blocks **5/5**）；
    `test_openai_contract.py` 加 `TEST_HOST` 端口覆盖（共享机
    8915 被 0.30 实例占用时的避让）。
- [ ] **Phase 5b** 上游 PR 拆分（~~B4 交叉验证~~ ✓ 2026-11-04 见
      Phase 11：20002 冷启动 47/47 + 5/5 + 24/24）
- [x] **Phase 6** 310P 交叉验证 ✓（2026-10-27，机器 `20003`）：
  - 环境：8×310P3 44GB，容器 `cache-edit-310p`，官方 `v0.26.0rc1-310p`
    镜像，`/models/Qwen3.6-27B-W8A8`（W8A8），TP=4 卡 0-3
  - **overlay-026/**：vllm 0.26.0 rebase（api_router/core_client 上游零
    漂移直接复用；5 个改文件重打同款 hunks；新文件共用；cache_edit_ops
    两版逐字节一致）——B3/B4/310P 三兼容
  - 启动配方差异：`--dtype float16`（无 BF16）+ `--quantization ascend`
    （W8A8）+ `--language-model-only` + `--enforce-eager`（默认图捕获炸）
  - KV 布局适配：block_size **896**、FA `[blocks*14,16,64,16]` **NZ 分块**
    （token 轴 dim 2）、GDN 状态 FP16；`_fa_layout` 加 NZ 分支 +
    preflight 行上界修正
  - 修 torch_npu 2.10 未注册流算子坑：NZ 非相邻高级索引异步炸
    ReshapeCacheOperation → 展平单轴 `index_select`/`index_copy_`
    （三段二分定位：纯原生/会话无删/删除+后继轮）
  - **契约冒烟 27/27 + 门禁负向 14/14**；档案 `findings/port-310p.md`
  - **Phase 11 代码 310P 复验 ✓（2026-11-13，同机同容器）**：
    最新代码 `c96d2e7` 冷启动全绿——**契约冒烟 47/47（含 S3 冷启动
    首轮命中）+ edit_blocks 5/5 + 并发 C1-C8 24/24 + 门禁负向 `--stream`
    16/16 = 92/92**；修复 S0b 断言硬编码 block_size==1536 → health
    动态对账（310P=896 亦过，910 语义不变）；310P 重启显存陷阱（worker
    延迟死透致新服务 free-memory 检查失败）与规避经验入档案 §六
- [x] **Phase 7** multi-instance-cache-edit ✓（2026-10-29）：
  在位标记契约（`cache_control: "delete"` 三挂法，退役字段显式 400，
  404/409 随独立删除 API 一起消失）+ 共享删除账本（append-only，
  memory/http/redis 三后端，TTL 滑动）+ 追平手术（三态分类：
  fresh / carried-local / carried-missing→catchup；守卫剥生成提示后缀）：
  - **本地单测 29/29**（无 vllm 依赖，任意机器）；
  - **契约冒烟 42/42**（三态回执 / 先答后删 / 摊销恢复命中 / 400s /
    流式 / 幂等不复活 / 摘要=消息 / 批量多段）；
  - **门禁负向 14/14 + 流式 15/15**（退役字段单独携带也显式 400——
    分流判据含退役字段是本轮负向验收抓出的真 bug）；
  - **真实轨迹回放 A/B 双臂 91 轮零协议错误**（TP=4 ×131072）：
    B 臂累计删 52,430 token（与旧契约一字不差）、prompt 处理 -13.2%、
    命中 92.4%、TTFT 1.223→0.766s、精度同形态（tool names 51/84 vs
    A 臂 53/83；删除相关性下降集中于被删内容相关轮次）
  - **双实例多实例用例 M1-M5 25/25**（TP=2×2 + http 账本）：四轮推演
    （主场删除→漂移执行→回主场追平命中→稳定）/ 冷实例删除无 404/409 /
    零复活 / 历史改写守卫退全量 / 账本停机降级自愈；
  - **C 臂轮转回放**（同 sid 逐轮漂移双实例）：正确性零妥协，命中较
    粘性臂下降为多实例固有经济学（每删除事件两实例各付一次重算）；
  - 引擎侧增量仅一处 bring-up 修复：`cache_edit_ops._fa_layout` 多 KV
    头分支（TP=2 → K `[pages,rows,2,dim]`，行拷贝按 H×dim 整行 +
    RoPE 各头同角）——0.25/0.26 两版同步。
  - 讲解新增第 10 讲（契约演进 + 账本 + 追平 + 验证体系）
- [x] **Phase 8** 契约 v2 清理（openspec change `purge-legacy-contract`）
  ✓（2026-10-30，本地全绿；远端验证见 9.x 任务）：
  - **字段收敛**：顶层仅 `session_id`；在位标记改为对象
    `{"type": "delete"}`（type 必须为 delete，额外键忽略；契约 v1
    裸常量显式 400）。旧字段（`cache_labels`/`cache_edits`/
    `cache_edit_id`/`window_blocks`/`tombstone`/`defer` + `text_id`
    寻址）与 `/v1/cache_edits` 410 端点桩**干净退役**——携带不再分流、
    不再报错（实测 pydantic `extra='allow'`：验证通过、语义忽略）；
  - **materialize v2 单路径重写**（纯 OpenAI 输入，内部 Claude 块
    形态移除）——新旧对拍 `deploy/test_materialize_parity.py`
    **40/40 渲染字节逐项一致**（前缀对齐红线），并抓出 pos 键坐标系
    bug（system 剥离后 enumerate 偏移）；
  - **引擎侧机器全清**：marker 墓碑 / 洞块 mini-prefill / skip_blocks
    W 窗口 / delete_span 单段 op（`cache_edit_ops.py`/`worker.py`
    **零改动**；NZ 疑似索引 bug 另立 change）；
  - **删除量正确性验收**（新要求）：冒烟 S2b + 回放逐轮以容器内
    tokenizer 独立编码 fresh 段对账 `cache_deleted_input_tokens`
    （±2/段容差）；回放报表新增 del-accounting 汇总；
  - 测试 v2 化：本地单测 **53/53**（含对拍固化）；冒烟 S4 改"旧字段
    → 200 不分流"、S5 对象形态负例 + 额外键容忍；门禁负向 2b 组
    （旧字段 → 200 原生）；
  - 双树同步 overlay-026/ + patch 重导出（`tools/export_patches.py`：
    vllm 13 文件 -106/+1932 patch 口径；ascend 2 文件与改前同内容）
- [ ] **Phase 8b** 契约 v2 远端验证（10007 卡 0-3）✓（2026-10-30）：
  - **契约冒烟 45/45**（含 S2b 删除 token 数对账：回执 == 被删段
    tokenizer 独立编码，总量+逐段）；
  - **门禁负向 16/16**（旧字段 → 200 原生不分流；`/v1/cache_edits`
    恒 404；session_id/标记 → 400）；
  - **A/B 双臂回放 91 轮 ×3（A / B-age3 / B-age4）零协议错误**：
    - **跨契约回归对拍**：B 臂累计删 **52,430 与 v1 一字不差**；
      A/B 臂 prompt 处理总量 3,483,394 / 3,025,276 与 v1 **逐位一致**
      （降幅 -458,118 = -13.2% 同值）；A 臂 names 53/83 与 v1 逐位一致；
    - **删除量对账（新验收）**：三臂 273 轮全部 receipt==expected，
      max_abs_diff=0（±2/段容差未触发）；
    - 精度同形态（B 臂 56/86 vs A 臂 53/83，删除语义本身）；
      报告增补 docs/replay-test-report.md §2026-10-30；
  - 首轮 A 臂 3 个错误定位为 max_model_len=32768 超限（非 v2 bug），
    131072 重启后全绿——DEPLOY.md 已补提示；
  - 后续 change `plugin-port-v2`：按侵入式代码生成非侵入插件版，
    同机同卡同测试对拍精度/性能（用户 2026-10-30 要求）
- [x] **Phase 8c** 双实例 M1-M5 复跑 ✓（2026-10-30）：TP=2×2 +
  http 共享账本，**25/25 全过**（四轮推演追平命中 / 冷实例删除无
  404 / 零复活 / 历史改写守卫退全量 / 账本停机降级自愈）——
  v2 契约下多实例正确性与 v1 等价
- [x] **Phase 9** plugin-port-v2：非侵入插件版（api-optimize）契约 v2
  移植 + 同机对拍 ✓（2026-10-30，用户要求）：
  - **移植**：materialize/state/ledger/serving/手术规划逐字对齐侵入式；
    ZMQ+猴补壳保留；openspec change `plugin-port-v2`（capability
    `plugin-port`）
  - **同套测试全绿**（deploy/ 自识别 health.mode）：冒烟 **45/45**
    （含 S2b 删除量对账）、门禁负向 **16/16**、回放 91×2 轮
    **0 协议错误**、双实例 M1-M5 **25/25**
  - **不变量逐位一致**：B 臂删 **52,430 一字不差**、A/B prompt
    3,483,394/3,025,276 逐位一致、降幅 -13.2% 同值、对账 91/91
    精确相等
  - **精度**：A 臂 names 54/83 vs 侵入式 53/83（±1 轮 run-to-run
    分叉）；B 臂敏感轮分叉（删除语义边界，非机制损坏）
  - **性能**：A 臂（公平冷启动对比）hit 90.7% 相同、TTFT +6ms
    （中间件稳态开销）；报告
    `docs/plugin-vs-invasive-report.md`
  - 过程修复：插件 `worker_ops.py` 移植侵入式多布局版（v1 硬编码
    单 KV 头 → TP=2 双实例崩；同时获得 310P NZ 兼容）
- [x] **Phase 10** qwen3_xml 方言迁移（渲染侧逐字节对齐原生模板 +
  输出侧 tool parser 接入托管路径）✓（2026-10-31，10007 卡 0-3
  910B3 TP=4 实测；20002 前四卡被同事占用且宿主级 pkill 三杀 serve
  后转场）：
  - **materialize.py 渲染机器整体切换**（5 处，双树同步）：
    `_serialize_assistant` → XML 工具调用形态（chat_template.jinja
    L105-130 逐字节移植：首块 content 非空白前置 `\n\n`、块间 `\n`、
    `<parameter=k>\nvalue\n</parameter>`、参数值字符串原样/非字符串
    tojson）+ `_fmt_arg` 新增；`_tools_text` → 原生 preamble 复刻
    （`# Tools\n\n<tools>` + 逐工具 tojson + 输出教程 IMPORTANT 段），
    `normalize_tools` 退役；system 组装顺序翻转（preamble 在前、
    文本在后 `\n\n` 分隔）；tool 消息 → 独立 `role:"tool"`（模板负责
    wrapper 包装与连续合并），pending 并入机器退役；段文本 = 内容
    strip（模板对 tool content 亦 trim），剥离保壳（content=""）≡
    手术删 span 留空 wrapper 壳
  - **flow.py 输出侧 parser 接入**（qwen3_xml 等方言，与原生同款
    机器/门控）：`_tool_parser_ctx`（parser_cls 构造 + tools/
    tool_choice 门控）/`_tool_calls_wire`/`_dm_tool_calls_wire`；非流式
    `parse(text, request, enable_auto_tools=, model_output_token_ids=)`
    → message.tool_calls + finish_reason="tool_calls"；流式增量
    `parse_delta(delta_text=, delta_token_ids=, request=,
    prompt_token_ids=, finished=)` → delta.tool_calls 下发、工具文本
    抑制；**过程修复**：嵌套生成器闭包陷阱（降级赋值使 `tparser`
    变 gen() 局部变量 → 全部流式请求 UnboundLocalError 中途夭折，
    S7/C5/C7 8 项连坐）——进 gen() 先做 `tp = tparser` 局部快照
  - **验收体系升级**：旧"对旧实现对拍"（test_materialize_parity.py /
    legacy_materialize_v1.py / materialize_corpus.py 三件套退役删除）
    → 新"对原生模板对拍"：`deploy/test_render_parity_local.py`（本地
    jinja 复刻 transformers 环境，13 项：完整链/压缩保壳/剥离≡手术/
    无 system+tools/双 tool_call+连续 tool/双 tool 剥离其一/user 消息
    与块级保壳/真实语料 t1，**逐字节一致**）+ `deploy/
    qwen36_chat_template.jinja` 权威快照入库（base64 传输防显示层吞
    标签）+ diag_render_diff.py 升级保壳口径（[3] 保壳必须逐字节
    一致 + [3b] 整删参考分叉）
  - **10007 实测全绿**（QWEN36_TOOL_PARSER=qwen3_xml）：diag_\
    tool_parser 托管线 **tool_calls=YES finish=tool_calls → PASS**
    （历史对照：旧 hermes 方言下托管线 finish=stop + 原始 JSON 文本，
    qwen3_xml 认不出）；冒烟 **46/46**（含 S2b 删除量对账 4439）；
    verify_plain_hit 场景 1 保壳口径**渲染逐字节一致 12952 chars**
    （旧 hermes 方言 0 块可命中——跨管线命中性兑现）+ 场景 2 hash_map
    铁证命中；并发 **24/24**；test_edit_blocks v2 化（cache_edit_id→
    session_id、裸常量→对象标记）后 **5/5**；CPU diag 双场景
    压缩链≡原生保壳 PASS（语料 7032/2592）
  - **数字校准**（XML 渲染整体 +12~22 tok）：t0 7026（旧 7014）/t1
    7032（旧 7020）→压缩 2592（旧 2580）/t2/t3 7046→压缩 2606（旧
    2584）；edit_bodies README + test_concurrency（C2/C3/C4）+
    test_edit_blocks 同步
  - **已知差异（记录不修）**：user/assistant content parts 数组段间
    拼接 `"\n"` vs 原生模板无分隔拼接（遗留内部口径，非 tool 相关）；
    对话以 tool 消息结尾时尾随 assistant 消息 thinking 格式跨轮翻转
    （模板 multi_step_tool 逻辑，预存在；追平守卫安全降级全量 prefill）

### 对拍结果（2026-10-25，镜像 nightly-releases-v0.25.1rc-openeuler / vLLM 0.25.1 / vllm-ascend 0.25.1rc2.dev2 / 910B3）

| 验证项 | 插件版（非侵入 + set_block_hash 修复） | **侵入式版（本 overlay）** |
|---|---|---|
| compat/挂载 | 五点全 ok + ZMQ 通道 + 路由 | UTILITY 通道 + 原生路由 |
| KV 布局探针 | `[18900,128,1,256]` FA / `[1575,...]` GDN | 相同（且 rope 配置推导） |
| 22 项冒烟 | **22 PASS / 0 FAIL** | **22 PASS / 0 FAIL** |
| 并发压测 C1-C7 | —（基线） | **28 PASS / 0 FAIL** |

### 侵入式文件清单（overlay/）

```
overlay/vllm/vllm/
├── v1/core/kv_cache_editor.py            ★ 新（手术规划器 + op 分发；v2 纯删除）
├── v1/engine/core.py                     ✏ EngineCore.cache_edit + 惰性 editor
├── v1/engine/core_client.py              ✏ cache_edit(_async) ×4 处
└── entrypoints/openai/
    ├── api_server.py                     ✏ 挂 cache_edit ops 路由
    ├── chat_completion/protocol.py       ✏ session_id（契约 v2 唯一扩展字段）
    ├── chat_completion/api_router.py     ✏ cache-edit 分流
    └── cache_edit/                       ★ 新包
        ├── state.py                      （session_state.py 逐行移植）
        ├── materialize.py                （v2 重写：纯 OpenAI 单路径）
        ├── flow.py                       （serving.py 聊天路径移植）
        └── api.py                        （ops 端点：reset/inspect/refs/verify/health）

overlay/vllm-ascend/vllm_ascend/worker/
├── cache_edit_ops.py                     ★ 新（worker_ops.py 移植 + 配置推导）
└── worker.py                             ✏ NPUWorker 五个原生方法
```

### 遗留 TODO（上游化清单）

- [x] ~~总开关（过渡实现：`CACHE_EDIT_API` env，默认关）~~ → `cache_edit/__init__.py::API_ENABLED`；上行项保留
- [ ] `CacheEditConfig`（vllm/config/）+ `--enable-cache-edit` CLI + env 兼容覆盖（env 总开关已落地：`CACHE_EDIT_API`）
- [ ] `RequestBlockHasher.hash_chain(token_ids)` 公有方法替代 SimpleNamespace 垫片（PR-1 候选）
- [ ] `BlockPool.register_cached_block(key, blk, num_tokens)` 封装三步注册
- [ ] DP（多引擎）下 cache_edit 按 session 路由
- [ ] 关闭态回归（行为级已验：`deploy/test_gate_off.py`——400/404/原生路径；剩余：关闭态性能零开销基准）

## 日常工作流

```powershell
# 本地改 overlay/ 下的文件 → 推到远端 → 容器内重启 serve
.\sync-invasive.ps1 push
ssh root@121.37.53.41 -p 10007
# 容器内：docker exec -it cache-edit-dev bash
#   bash /workspace/deploy/run_vllm_serve.sh   # 重启服务生效
```

## 共享机器注意事项

- 卡 6-7 有他人 VLLMWorker_TP 常驻；**任何全局 pkill/npu-smi 复位操作禁止在宿主机执行**，
  清理只允许在 `cache-edit-dev` 容器内（容器命名空间隔离，pkill 只见自己）；
- 服务端口 8915；每次起服务前复查卡 0-3 HBM 占用（`npu-smi info` 前 4 卡 ~3.4GB 基线为干净）。
