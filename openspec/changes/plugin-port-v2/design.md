# plugin-port-v2 设计

## Context

侵入式 v2（本仓库 `overlay/`，已归档 change purge-legacy-contract）与
非侵入插件（`D:\Desktop\全局自适应\api-optimize`，`cache_edit_plugin/`）
是同一功能的两条实现路径。插件是**功能基准的历史起点**（0.23 时代），
但其契约停留在更老的 v1 形态（`cache_labels`/`cache_edits` +
tombstone/defer/替换机器），落后侵入式两个契约代际。10007（910B3
卡 0-3，容器 `cache-edit-dev`，vllm/vllm-ascend 双 editable 源码树）
同时具备两形态的部署条件：侵入式 = overlay 覆盖源码树 +
`CACHE_EDIT_PLUGIN=0`；插件 = `CACHE_EDIT_PLUGIN=1`（general_plugins
入口加载，源码树还原为上游）。

插件现有形态（探索结论）：`register()` 门禁 + compat 五点探测；
`patch_build_app` 挂路由 + HTTP 中间件截 raw body；
`patch_engine_core`（get_supported_tasks 钩子）拿 EngineCore 实例 →
ZMQ ROUTER 监听线程 + `post_step` drain（手术闭包在引擎主循环步间
串行执行）；`worker_ops.py` 猴补 NPUWorker 方法。

## Goals / Non-Goals

**Goals**
1. 插件交付**契约 v2 全语义**：唯一扩展 `session_id` + 对象标记
   `{"type": "delete"}` + 三态分类 + 共享账本 + 追平 + 先答后删 +
   纯删除手术 + 回执（含删除量正确性）。
2. 与侵入式**行为等价可证**：同套测试同判据全绿；渲染字节一致；
   同数据同 policy 删除量逐位一致（52,430）。
3. 10007 同机同卡对拍精度/性能并出报告。

**Non-Goals**
- 不动 `worker_ops.py` / `compat.py` / `__init__.py` 注册逻辑 /
  ZMQ 通道与 drain 机器（v1 已在 0.25 端到端验证）。
- 不修 NZ 索引疑似 bug（cache_edit_ops/worker_ops 零改动，另案）。
- 不做插件的上游化重构（entry point 名、包名不变）。
- 不保留任何 v1 插件契约兼容层（干净切换，与侵入式 v2 同口径）。

## Decisions

**D1 移植策略 = 逻辑整块搬运、壳保留（"port the core, keep the shell"）**
`materialize.py`（368 行）/`state.py`（73 行）/`ledger.py`（211 行）/
flow 主逻辑从侵入式 overlay **逐字复制**（三者均为纯 Python，无 vllm
依赖；materialize 仅 import json），只改包内相对导入。手术规划
`surgery_planner.py` 按侵入式 `kv_cache_editor.py` 的纯删除版重写
（删 `delete_span`/markers/skip_blocks/洞块）。
理由：侵入式 v2 全绿 + 对拍基准在手；逐字搬运是行为等价的最强保证，
渲染字节/删除量/段坐标三类不变量直接继承。备选"按插件习惯重写"被拒
——徒增 bug 面且无法引用既有对拍数据。

**D2 引擎通道保留 ZMQ + drain（不移植 UTILITY）**
侵入式的 `EngineCoreRequestType.UTILITY` 通道是树内原生才有的；
插件继续用 ZMQ ROUTER/DEALER + `get_supported_tasks` 钩子 +
`post_step`/idle drain。两者语义等价：手术都在引擎主循环的"步间"
串行执行、与调度器互斥。flow 中 `await eng.cache_edit_async(cmd)`
的调用点统一替换为插件 `_rpc_async(cmd)`（asyncio.to_thread 包装，
已有）。手术回包字段（compact_ids/spans/surgery_ms）不变。

**D3 API 侧接入 = 中间件 raw body（不改 protocol.py）**
插件无树内字段声明能力，分流判据在 HTTP 中间件里对 raw JSON 做：
`session_id in body or has_marks(body["messages"])`（与侵入式
`is_cache_edit_request` 同口径——非法标记值也进托管路径）。托管路径
内自行物化（v2 materialize）→ tokenizer encode → 复用插件现有的
生成调用（`eng.generate` 流式）→ 生成后 fresh 手术 → 回执组装
（v2 flow 同款 usage 嵌套回执 + cache_marks 三态）。非流式包装为
单响应。**先答后删时序不变**。

**D4 门禁 = CACHE_EDIT_API（插件内二级开关，对齐侵入式语义）**
- `CACHE_EDIT_PLUGIN=0`：插件完全不加载——纯原生（无人在场，
  旧字段/标记自然透传，无法 400）。
- `CACHE_EDIT_PLUGIN=1` + `CACHE_EDIT_API=0`：中间件在位但拒绝——
  携带 `session_id`/标记的请求显式 **400**（错误信息与侵入式同文），
  `/v1/cache/*` 不挂载（404）。门禁负向 16 项测试在此态跑。
- `CACHE_EDIT_PLUGIN=1` + `CACHE_EDIT_API=1`：完整契约。
这复刻侵入式 `API_ENABLED` 的行为面（其 16 项判据全部适用）。

**D5 WAL 退役（不迁移）**
插件 v1 的 JSONL WAL 持久化的是 labels/pending/subst 等 v1 概念，
v2 无对应语义（会话态 = 内存注册表 + 共享账本 + 客户端全量重发，
重启即冷、正确性无损——侵入式同款论证）。直接删除，不做数据迁移
（插件 v1 从未上生产）。

**D6 测试资产 = 侵入式套件适配副本**
`deploy/test_openai_contract.py`（45 项，含 S2b 删除量对账）/
`test_gate_off.py`（16 项）/`test_multi_instance.py`（M1-M5）/
`replay_openai.py`（A/B + del-accounting）复制到 api-optimize，
仅改三处：materialize 导入路径（插件包）、BASE 端口沿用 8915、
容器内路径前缀。插件 v1 旧测试（tombstone/labels 系）标记退役
（保留文件、头部注明 v1 契约已移除）。
对拍口径：与侵入式 v2 实测**逐项**对比（删 52,430 / prompt 处理
3,025,276 / A 臂 names 53/83 / 命中 / TTFT）。

**D7 多实例 = 双 serve 进程 + http 账本**
两实例各带插件（`CACHE_EDIT_PLUGIN=1`）+
`CACHE_EDIT_LEDGER_BACKEND=http`（ledger_server.py，从侵入式复制，
零改动——纯 aiohttp mini 服务）。M1-M5 四轮推演/零复活/守卫/
降级自愈判据与侵入式同款。

## Risks / Trade-offs

- [ZMQ 手术时序窗口略宽于 UTILITY（drain 步间 vs 主循环内联）]
  → v1 插件已在 0.25 同环境端到端验证（22/22 冒烟 + C1-C7 并发压测
  零死锁零错误）；对拍时重点看手术相关轮的 re/ttft 是否同形态。
- [中间件 raw-body 路径与 pydantic 校验顺序不同（非法请求先过
  pydantic 还是先过中间件）] → 插件中间件在 FastAPI 校验**之前**
  读 body（BaseHTTPMiddleware 语义），非法 cache_control 值的 400
  由托管路径给出（与侵入式同为"验证前先分流"）；冒烟 S5 判据不变。
- [插件版生成调用细节与侵入式 flow 的 ids 组装差异（chat template
  render 路径）] → 托管路径**不走** serving_chat 的模板装配，而是
  v2 materialize 的 out 消息 → tokenizer.apply_chat_template
  （与侵入式同口径：同一 tokenizer、同一 template、逐字节一致）；
  对拍以 A 臂 prompt_tokens（3,483,394）为硬校验。
- [性能对拍的运行序污染] → 与侵入式同样背靠背跑三臂，报告同时给
  不变量（删除量/prompt 总量，运行序无关）与热数字（命率/TTFT，
  注明预热条件）。

## Migration Plan

无存量客户端 → 直接切换。部署：api-optimize 同步至 10007
（rsync 已有通道）→ 容器内 editable 安装不变（site-packages 指
`/workspace/api-optimize`）→ `CACHE_EDIT_PLUGIN=1 vllm serve ...`
重启即生效。回滚：`CACHE_EDIT_PLUGIN=0` 重启（插件完全离场，
源码树无任何残留——侵入式 overlay 需 apply_overlay.sh --revert）。

## Open Questions

（无待决项。NZ 手术索引 bug 维持"另案处理"结论；插件
`cache_edit_ops.py` 等价物 `worker_ops.py` 本 change 零改动。）
