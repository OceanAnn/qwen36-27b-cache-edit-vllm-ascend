# 0.30 移植档案：vllm-ascend v0.30.0（910B3 / 10007）

> 目标：把 overlay/（0.25.1 基线）rebase 到 **vllm 0.30.0 + vllm-ascend 0.30.0**
> （镜像 `quay.io/ascend/vllm-ascend:v0.30.0-openeuler`），并按 Phase 11
> 口径在 10007（910B3 ×8 64GB）复验。
> 结论：**76/76 全绿**（冒烟 47/47 + edit_blocks 5/5 + 并发 24/24）。

## 1. 环境

| 项 | 值 |
|---|---|
| 机器 | 10007（共享；验证时卡 0-1 被 mnma-serve 占用，**卡 2-3 空闲 → TP=2**） |
| 镜像 | `quay.io/ascend/vllm-ascend:v0.30.0-openeuler`（24.3GB，CANN 9.2.1 / Python 3.12.16 / torch_npu，vllm=vllm-ascend=0.30.0，**两棵树 /vllm-workspace editable**：vllm@ced6857 / vllm-ascend@c09d3e20b=v0.30.0） |
| 容器 | `cache-edit-030`（host 网络；配方见 §5——**必须 --privileged + --shm-size**） |
| 模型 | `/models/Qwen3.6-27B`（同 0.25，BF16） |
| 服务 | TP=2 卡 2-3，`qwen3_xml` + 131072，端口 8915 |

## 2. 漂移探测（0.25 → 0.30）

被改 7 文件的上游漂移行数（diff -u 口径）：api_server 643 / api_router 195 /
protocol 255 / async_llm 282 / core 555 / core_client 570 / ascend worker 557。
patch 试应用（`git apply --check`）：**新文件 9 个全过**；protocol/async_llm/
core(hunk1)/core_client(hunk1-3)/worker 自动应用成功（含偏移）；失败 4 点
= api_server（结构性迁移）、api_router（全文件）、core hunk2、core_client hunk4。

符号级探测（27 项 PASS）：`FullAttentionSpec`/`MambaSpec`/
`make_block_hash_with_group_id`/`BlockPool.{get_cached_block,free_blocks,
get_new_blocks,cached_block_hash_to_block,free_block_queue,reset_prefix_cache}`/
`KVCacheBlock.{block_id,set_block_hash,reset_hash}`/`EngineCore.{scheduler,
request_block_hasher,model_executor}`/`EngineCoreRequestType.UTILITY`/
`_invoke_utility_method`/`NPUWorker.model_runner`/`OpenAIServingChat.{engine_client,
model_config,parser_cls,enable_auto_tools,renderer.tokenizer}` 全部在位；
哈希闭包（request_block_hasher）读的字段集与 0.25 shim 完全一致（session_id
仅进 KV events 元数据，**不参与块哈希**——跨会话共享语义不变）。

## 3. overlay-030 与 overlay/（0.25）的差异

| 文件 | 0.25 overlay | overlay-030 |
|---|---|---|
| `entrypoints/openai/api_server.py` | ✏ 挂载块（build_app 内） | **弃用桩，不再改动**；挂载块迁至 ✏ `entrypoints/launchers/api_server/routers.py`（`register_vllm_serve_api_routers(app)` 之后）——0.30 上游把 api_server 重构为 launchers 转发层，两条启动路径（`vllm serve` / `python -m ...api_server`）都汇到 routers.py |
| `chat_completion/protocol.py` | ✏ +session_id 字段 | **退役（上游已原生提供）**：0.30 的 ChatCompletionRequest 自带 `session_id`（语义与契约 v2 一致）；消息级 `cache_control` 走 extra=allow（实测：合法/退役字段均按 0.25 行为通过/忽略） |
| `chat_completion/api_router.py` | ✏ 分流 | ✏ 重打同款（helper `_cache_edit_response` + 6 行挂点；锚点 `generator = await handler.create_chat_completion` 在 0.30 唯一在位；0.30 仅 ErrorResponse import 路径迁移 + SSE keep-alive 包装，均不影响） |
| `v1/engine/core.py` | ✏ | ✏ hunk1 自动 + hunk2（`cache_edit`/`_get_cache_editor`）锚点重打（collective_rpc 之后） |
| `v1/engine/core_client.py` | ✏ | ✏ hunk1-3 自动 + hunk4（AsyncMPClient.cache_edit_async）锚点重打（0.30 在该位置插入 handle_fault/get_status，方法挂到类尾部 `class DPAsyncMPClient` 前） |
| `v1/engine/async_llm.py` | ✏ | ✏ git apply 自动（offset 148） |
| `vllm_ascend/worker/worker.py` | ✏ | ✏ git apply 自动（offset 322） |
| 新文件 9 个（cache_edit×6 / kv_cache_editor / cache_edit_ops） | — | **与 0.25 逐字节共用**（引擎/worker/API 符号探测全过） |

构建脚本：`tools/build_overlay030.py`（幂等：重置两棵树 → git apply 自动部分
→ 锚点插入手动部分 → 固化 overlay-030/；在容器内对 /vllm-workspace 执行）。

## 4. KV 布局实测（Qwen3.6-27B，TP=2，与 0.25 Phase 11 同配置）

| 项 | 0.25.1（block 1536） | **0.30.0（block 896）** |
|---|---|---|
| block_size | 1536 | **896** |
| FA K/V | [pages,128,1,256]（H=1） | **[6027,128,2,256]**（TP=2 → H=2，页/块=7） |
| GDN conv | [1575,3,2560] | [861,3,5120] |
| GDN ssm | [1575,12,128,128] fp32 | **[861,24,128,128] fp32** |
| rope | theta=1e7, rotary_dim=64（推导） | 相同（推导正确） |

`_fa_layout` 运行时推导（page_rows=128 / pages_per_block=896/128=7）与多 KV
头行拷贝（Phase 7 适配）自动工作，**cache_edit_ops.py 零改动**；GDN ssm 内部
形状变化不影响整槽拷贝语义（槽轴 dim0 不变）。冒烟数据 7.3K 链 ≈ 8.2 块 ≥ 5
块阈值（S3 冷启动约束），数据集无需调整；S0b 断言需动态对账 health
block_size（本地并行修改已就位，1536 硬编码在 896 下 FAIL——唯一发现）。

## 5. 容器配方（两个大坑）

```bash
docker run -d --name cache-edit-030 \
  --privileged \            # 必须：仅 --device /dev/davinci* 不够——
                            # torch.npu HAL 初始化（ascend_hal device count）
                            # 需要 privileged 全量 /dev + capabilities，
                            # 否则 "Can't get ascend_hal device count" /
                            # triton get_arch NULL → vllm_ascend.worker.worker
                            # import 期 C++ 崩溃（原版同样崩，与 overlay 无关）
  --network host \
  --shm-size 16g \          # 必须：默认 64MB → EngineCore 起不来
                            # "Insufficient space in /dev/shm: 160 MiB required"
  -e ASCEND_RT_VISIBLE_DEVICES=2,3 \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/Ascend/add-ons:/usr/local/Ascend/add-ons \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /var/log/npu:/usr/slog \
  -v /mnt/weights:/models:ro \
  -v /root/cache-edit-030:/workspace \
  quay.io/ascend/vllm-ascend:v0.30.0-openeuler sleep infinity
```

注：0.25 时代（cache-edit-dev）的 `/var/log/npu:/var/log/npu` bind 在 0.30
镜像（CANN 9.2.1）下驱动日志预期 `/usr/slog`（DrvMngGetConsoleLogLevel 告警，
不致命）；本机其他 0.30 容器（mnma-serve/wyd_va/ljw-test）全部 privileged。

## 6. 验证结果（2026-11-13，TP=2 卡 2-3）

- 启动：~7 分钟就绪；health 端点 UTILITY 全链路通（engine_core=up、双 rank
  probe、rope 推导正确）
- **契约冒烟 47/47**（含 S2b 删除量对账、S3 首轮命中、S7 流式嵌套回执；
  首轮 46/1 唯一 FAIL = 测试文件 S0b 的 1536 硬编码，动态对账版修复后全绿）
- **edit_blocks 5/5**（B1-B5 物理块级：4→1 块下降 / 不复活 / 紧凑块注册）
- **并发 C1-C8 24/24**（C5 长流式在途删除、C6 16 路运维压测、C7 混合并发流式、
  C8 reset 撞忙修复语义）
- 本地：lint 零违例 + local_units 38/38 + render_parity 13/13 + flow_mock
  33/33（新文件与 0.25 逐字节一致，无回归）
- 与 Phase 11 双机复验口径（76/76）**完全一致**

## 7. 遗留

- [ ] patch 导出（diffs/）0.30 口径未做（overlay-030 vs 0.30 原版；
  0.30 原版快照已存 findings/030-port/orig030/）
- [ ] 门禁负向（test_gate_off）未在 0.30 重跑（API 进程层逻辑与硬件无关，
  Phase 11 已在 10007 覆盖 16/16；如需可 `CACHE_EDIT_API=0` 重启验证）
- [ ] 服务保持运行（卡 2-3，端口 8915）；同步：远端工作目录
  /root/cache-edit-030/（注意 rsync 被登录 banner 污染不可用，用
  tar-over-stdin 或 `cat >` 通道，见 sync 脚本备注）

## 8. 910B4 交叉验证（2026-11-16，20002，TP=4 卡 0-3，131072）

> 触发：用户环境（910B4 4 卡，0.30）报 `unsupported K layout (128,1,256)`。
> 20002 复现取证 + B4 回归。

### 8.1 B4 回归：76/76 全绿（Phase 11 口径达成）

镜像 `quay.io/ascend/vllm-ascend:v0.30.0`（官方非 openeuler 版；源码树
与 10007 用的 v0.30.0-openeuler **完全相同**：vllm ced6857 /
vllm-ascend c09d3e20b= v0.30.0，editable）+ 容器 `cache-edit-030-b4`
（privileged + shm-size 16g + 卡 0-3，工作目录 /home/cache-edit-030-b4）：

- **冒烟 47/47 + edit_blocks 5/5 + 并发 C1-C8 24/24 全过**
- KV 布局：block 896，FA K **[5166,128,1,256]**（TP=4 → H=1 的标准 4-D
  910 家族形态），GDN conv [738,3,2560] / ssm [738,12,128,128]——
  `_fa_layout` 现有分支直接命中，cache_edit_ops 零改动
- **结论：标准 0.30 构建（官方 v0.30.0 / -openeuler / a2 CI
  0.30.0rc2.dev304）在 910B4 + TP=4 上 overlay-030 完整工作**

### 8.2 用户报错 `unsupported K layout (128,1,256)` 取证

20002 上实测了 4 个镜像变体，**无一复现 3-D 布局**：

| 镜像 | vllm-ascend 版本 | FA K 布局 | 结果 |
|---|---|---|---|
| v0.30.0（官方） | 0.30.0 (c09d3e20b) | [5166,128,1,256] 4-D | 76/76 全绿 |
| a2 CI nightly（cann9.2.0） | 0.30.0rc2.dev304 | [5166,128,1,256] 4-D | 布局正常 |
| v0.30.0rc2-openeuler | 0.30.0rc2 (8fde6d4e3) | — | **镜像自身损坏**（vllm 树引用 `register_ascend_fla_customop`，rc2 的 vllm-ascend 无此符号，原版起不来，与 overlay 无关） |
| nightly-main-openeuler (20261109) | 0.19.1rc2.dev3432（= vllm **0.33.0**） | 未测 | 非 030 系，排除 |

**解读**：(128,1,256) = 单页 K 的 [rows=128, kv_heads=1, dim=256]——
即 `kv_caches[FA层][0]` 取到的是**一页**而非整层 K。说明用户构建的
kv_caches 组织是**分页/嵌套结构**（list of per-page tensors），与标准
0.30 的"整层大张量"不同。线索：vllm-ascend main 分支近期出现
"A2 KV pool configuration" 相关提交（#21264），0.31+ 或内部构建很可能
引入了分页式 KV pool。**待用户提供镜像名/版本/完整报错栈后定位，
届时在 `_fa_layout` 加 3-D 分支（该函数即为此设计的运行时布局
自适应点）。**

### 8.3 20002 环境速查

| 项 | 值 |
|---|---|
| 机器 | `root@121.37.53.41` SSH 端口 **20002**（910B4 ×8 **32GB**） |
| 大盘 | `/home` 5.2T（根盘 69G 已满——工作目录必须放 /home） |
| 模型 | `/home/models/Qwen3.6-27B`（52GB BF16） |
| docker | root dir `/home/docker-data` |
| 容器 | `cache-edit-030-b4`（卡 0-3，端口 8915，**保持运行**）；同款配方：`--privileged --shm-size 16g` |
| 同步 | rsync 不可用（banner），tar-over-stdin；Phase 11 遗留目录 /home/cache-edit-invasive（0.25，勿混用） |

## 9. model runner v2 适配（VLLM_USE_V2_MODEL_RUNNER=1）

> 触发：用户 B4 自有环境开 v2 后报
> `unsupported K layout (128,1,256)`。20002 复现实证 + 适配 + 回归。

### 9.1 根因（20002 实证链）

v2 runner（`vllm_ascend/worker/v2/model_runner.py`，**直接继承 vllm 上游
GPUModelRunner**）的 `kv_caches` 组织与 v1 完全不同：

| | v1（model_runner_v1） | **v2（GPUModelRunner 系）** |
|---|---|---|
| 结构 | `kv_caches[层号] = [K, V] / [conv, ssm]` 对 | **allocate_kv_cache 的 values() 扁平 list**（128 项 = 16 FA 层×2 + 48 GDN 层×2，项=单张量） |
| 取张量 | `kv_caches[3][0]` = 层 3 的 K | `kv_caches[3][0]` = 扁平项 3 的**首页** → **(128,1,256) 3-D** → 报错 |
| probe names | `'3[0]','3[1]'` | `'0','1','2',...`（扁平索引） |

**权威映射**：`runner.compilation_config.static_forward_context[layer_name]
.kv_cache` = 该层 bind_kv_cache 绑定的 `[K, V]`/`[conv, ssm]`（worker 内
data_ptr 实证与扁平项逐一吻合）。FA 段扁平顺序为
`[层3K,层3V,层7K,层7V,...]`、K/V 物理逐页交错（page stride=2 页）——
但 view 的 stride 已编码，**经 view 手术无需关心物理交错**。

### 9.2 适配设计（改动 2 文件、三树同步）

- **kv_cache_editor.py（引擎侧）**：ctor 保存层名
  （`fa_layer_names`/`mamba_layer_names`），surgery spec 随行
  `layer_names`（full_attn + mamba groups 各加一字段）；
- **cache_edit_ops.py（worker 侧）**：新增垫片三件套
  （`_WorkerShim`→`_MRShim`→`_LayerKV`）——**运行时自证检测**：
  v1 首项是 [K,V] 对（无 shape）、v2 首项直接是张量；v2 时按
  forward_context 层名映射重建 v1 语义视图，**手术核心代码零改动**
  （`mr.kv_caches[li][0]` 经垫片自动取到正确的 K）；v1（或 spec 无
  names）时透传原生，**v1 零行为变化**。surgery/snapshot/compare/
  sample 四入口各垫一行；probe 输出 `kv_layout_mode: v1-layered|
  v2-flat` 便于诊断。

### 9.3 验证（20002 B4 TP=4 卡 0-3，131072 + qwen3_xml）

- 复现：v2 + 旧 ops → S2 手术报用户同款错误、S3 命中连坐（S2b
  receipt=0）；
- 适配后：`kv_layout_mode: v2-flat` 正确检测，**76/76 全绿**（冒烟
  47/47 + edit_blocks 5/5 + 并发 C1-C8 24/24——S2 手术/S3 首轮
  命中/S6/S2b 删除量对账全部恢复）；
- v1 零回归：20002 切 v1 模式（同容器同卡）冒烟 **47/47**
  （`kv_layout_mode: v1-layered`）——含页级两步法路径等价性；
- **310P 交叉回归 ✓（2026-11-17，20003 W8A8 + float16 + eager）**：
  新文件（垫片 + 页级两步法 + snapshot/compare/sample 页级化）
  在 0.26/NZ 分支下 **冒烟 47/47 + edit_blocks 5/5**（kv_layout_mode
  =v1-layered 透传正确，`_gather_rows_nz` 零改动）；
- 0.25（910B）：代码层确认兼容（v1 层对结构 → 垫片透传；连续张量
  → 页级两步法逐位等价）；实测待 10007 卡释放（当前被两组外部
  vllm 服务占满）；
- **用户环境反馈闭环（三层坑递进，同一根因：v2 交错视图上
  netrsn_turbo 内部构建对非连续视图的批量索引算子族不可靠）**：
  ① 行级高级索引 K[p,r] 直接炸 vector core（aivec，同步报错）→
  页级两步法（c651e52）；② `torch.unique(return_inverse=True)` →
  aclnnUnique2 Runtime Error（"inner error reported as above"）→
  CPU 去重（e3be557）；③ `pages.tolist()` 报 ACL stream synchronize
  failed 507035——tolist 是纯同步点，证明**更早排队的 kernel 已
  异步炸**（真凶即 ①② 的宿主：交错视图上的 K/V index_select /
  缓冲上的行级高级索引，此前被 unique/tolist 的同步点背锅）→
  **全保守算子版重写**：页级 gather/scatter 降级为逐页标量索引 +
  `copy_`（标量页 = 连续子视图，memcpy 族），行级读写降级为自建
  连续缓冲上的展平单轴 index_select/index_copy_（310P 已验证族），
  行计划全程 CPU 列表（零 D2H 同步 → 507035 无暴露面），去重
  纯 Python（_cpu_unique_inverse 吸收进 _page_rows_write 删除）；
  _verify_writeback 改纯标量视图链，_block_pages/`_dims` 改逐页
  copy_ / 标量链——910 路径上原视图（含交错视图）不再有任何
  批量索引 kernel。
- 基准可跑性对照：e3be557 版（页级两步法 + CPU 去重）在 20002
  （CANN 9.2.1）双模式回归 **v2 47/47 + v1 47/47**——坐实三层坑
  全部为用户构建特有缺陷，非逻辑错误。

### 9.4 v2 残余风险审查记录（问题驱动全量复查，终态）

| 访问点 | 判定 | 依据 |
|---|---|---|
| FA gather/scatter/写回 | 已全保守化 | 逐页标量索引 + copy_；行级仅自建连续缓冲上单轴 index_select/index_copy_ |
| _verify_writeback（910） | 已全保守化 | 纯标量视图链 K[p][r] 作差（零批量索引 kernel） |
| mamba 槽拷贝（conv/ssm copy_） | 安全 | 标量索引后为连续小张量（stride 分析）+ v2 76/76 mamba 注入实证 |
| _fa_layout/_preflight_* | 安全 | 纯 shape 读取（零 kernel） |
| _rotate_rows/_inv_freq | 安全 | 纯连续张量数学（cos/sin/cat 与服务热路径同族） |
| K/V 通道身份 | 正确 | S3 命中 + S9c 语义断言（弄反则生成乱码）实证 |
| snapshot/compare/sample | 已全保守化 | _block_pages 逐页 copy_；_dims 标量页索引链 |
| FA 组伪影（宿主构建分组把 GDN 层挂进 FA 组） | 已过滤 | _fa_layers_filter：GDN 形态组员剔除+留痕（其 GDN 语义由 mamba 槽拷贝覆盖）；完全不可解析仍拒绝 |
| nz 路径（310P） | 维持原样 | _gather_rows_nz 单轴 index 系 310P 已验证，刻意不动 |
| CPU 对拍（索引几何） | 全绿 | v1 连续 + v2 交错视图 × 分批钳位 × 同页多行 × 跨页目标，与高级索引基准逐位相等（14/14） |

20002 双模式冒烟（v2 76 项口径）与 310P 回归以本版重跑；910B
0.25 实测仍待 10007 卡释放。

## 10. mamba state block missing (g1)：32 并发删除中断（2026-11-23）

> 触发：用户内部构建 32 并发报
> `RuntimeError: mamba state block missing (g1)`
> （traceback：core.py cache_edit → kv_cache_editor.py handle →
> delete_spans → _do_surgery → _plan_mamba_injection raise；打包路径
> 显示 version_0250 但代码为 030 版）。

### 10.1 根因链（上游 0.30 源码取证，20002 v2 容器）

1. **raise 条件** = FA 注入非空（源链 FA 块存活）且 h_orig 全链
   无任何 mamba 组快照——即"FA 活 + mamba 全死"的**逐出发散态**。
2. 该态为**上游官方承认的混合模型块压力行为**：
   `kv_cache_manager.py get_computed_blocks_for_connector` docstring
   原文 "the full-attention tail may be evicted while a deeper Mamba
   state survives, **or vice versa**"。
3. **官方释放语义放大不对称**：`pop_blocks_for_free` 按逆序释放
   （docstring："freeing them in reverse order (so that **tail blocks
   are evicted first**)"）→ 同一请求的 mamba 组块先于 FA 组块入
   free 队列 → 同等老化下**同会话 mamba 快照先死**。
4. **mamba 快照注册天然稀疏**：prefix caching 下 hybrid 走
   `mamba_cache_mode="align"`，`prefix_cache_retention_interval`
   默认 **0**（只保 replay 边界/共享前缀交点，非逐块注册）；且
   32 路并发分摊 chunked prefill 预算 → 多段非对齐 prefill 使
   `is_mamba_prefill_checkpoint_valid` 恒 False（query_start %
   hash_block_size != 0）→ **重算全程零新快照注册**。
5. 官方构建波次压测（32 宽 × 8 波 × 7K 链，738 块池全程滚动逐出，
   `test_repro_mamba.py --delete-delay 2`，448 请求 0 错误）**不自然
   触发**——delete 轮自身 prefill 的 replay-boundary tail 注册
   （reachable_boundaries 含 prompt 尾）提供了强自愈。用户内部构建
   真实触发与其 mamba 注册行为差异一致（前科：分页 KV 布局、FA 组
   GDN 伪影——见 §8.2/§9）。

### 10.2 确定性复现（新增注入通道）

工具（亦为用户现场诊断通道）：
- editor `uncache` op 新增 `gids` 参数（None=全部组，向后兼容；
  "fa"/"mamba"=定向弹键）
- api.py 新增 `POST /v1/cache/uncache`（按 session_id 取注册链，
  定向弹出组键，张量保留）与 `POST /v1/cache/surgery`（直调
  delete_spans，跳过 chat/prefill 自愈窗口；不更新注册表/账本）

两阶段（20002 v2 容器，官方 v0.30.0 镜像 + 910B4 TP=4 +
v2 model runner + Qwen3.6-27B，block 896 / 池 738 块）：
- **阶段 1（HEAD+gids，无修复）**：register → uncache gids=mamba
  （弹光该链 12 个 mamba 快照键，FA 键保留）→ surgery 直调 →
  **HTTP 500 "mamba state block missing (g1)" 与用户报错一字不差**
- **阶段 2（修复版）**：同注入 → **HTTP 200 + 回执
  mamba_groups_degraded=3 留痕 + 手术照做完成**
  （blocks_injected=1、删 3600 tokens）+ 后续 chat 200 无
  edit_errors

注：Qwen3.6-27B 在 TP=4 v2 runner 下 **mamba 组数 = 3**（g0/g1/g2）；
用户报错的 (g1) 为其中之一。

### 10.3 修复（editor + flow，worker 零改动）

- `_plan_mamba_injection`：源快照全失 + `plan.copies` 非空时由
  raise 改为 `plan.mamba_degraded` 留痕 + 跳过注入。语义：此态
  **中断手术会使该会话删除永久失败**（源快照不会回来，重试必然
  同态）；跳过注入只令下一请求回退一次全量 prefill（hybrid 命中
  被 mamba 门控收回，**正确性无损**），其后引擎在 C' 链上重存
  快照自愈——与上游调度哲学对齐（发散态正常调度）。
- 回执新增 `mamba_groups_degraded`（幂等 already_cached 分支恒 0）；
  flow `deleted[]` 透传 `mamba_degraded` + catchup 日志留痕。

### 10.4 验证矩阵

| 项 | 结果 |
|---|---|
| 阶段 1 注入复现（原版） | raised：500 "mamba state block missing (g1)" ✓ |
| 阶段 2 同注入（修复版） | degraded：200 + degraded=3 + 手术完成 + 自愈 ✓ |
| 官方构建回归 | 冒烟 47/47 + edit_blocks 5/5 + 并发 C1-C8 24/24 = **76/76** ✓ |
| 三树同步 | editor `2bfaa883` / api `42a80ee3` / flow `030bd3fd` |
| patch 重导出 | vllm 13 files（-106/+2626）/ vllm-ascend 2 files（+1195） |

新增测试资产：`deploy/test_repro_mamba.py`（32 并发波次压测，
--delete-delay 跨波老化）、`deploy/test_mamba_degrade.py`
（确定性注入两阶段验证，--expect raised|degraded）。

## 11. bad span ValueError：多副本陈旧视图追平越界（2026-11-24）

> 触发：用户多副本生产环境高并发报
> `ValueError: bad span (5926, 5939): expected 0 < start < end <= 5887`
> （traceback：core.py cache_edit → kv_cache_editor handle →
> delete_spans → _surgery_ctx → _validate_spans）。

### 11.1 根因

与 §10 的 mamba 问题不同类：这是 **API 侧（flow）追平手术的载荷
坐标系分裂**，引擎侧 `_validate_spans` 的拒绝是正确行为。

- `_catchup` 的设计假设（docstring"坐标同源"）：本地注册链
  append-only 为当前请求渲染的前缀 → span 在"当前渲染"里定位、
  套用到"本地链"坐标同源。前缀守卫只认证 `[0, hist_len)`
  （hist_len = 链长 − 生成脚手架长）。
- **多副本/多 API 进程下假设破产**：负载均衡把同会话请求打散，
  本实例本地链落后于共享态（他实例已服务的新轮内容不在本地链）；
  客户端全量携带的标记（账本有、本地无 → catchup 候选）定位在
  渲染坐标的链外区域 → span 越出链尾被引擎拒绝。
- **连带隐性洞**：标记若恰好落在 `[hist_len, len(chain))`（守卫区
  外、链长之内），span 会在链内**静默删错内容**（该位置在本地链
  是旧脚手架/别的 token）——不报错但错删。越界 ValueError 反而
  是把这个洞照出来的探照灯。
- 单实例不可能触发（已核对）：注册表 get/record 全程拷贝无别名；
  单实例"标记进账本"必然同时进本地记录（record 先于 ledger
  append）→ catchup 候选恒空。触发面 = 跨进程/跨实例视图滞后，
  高并发使负载均衡打散同会话请求成为常态。
- **影响评估**：正确性无损——引擎拒绝后 flow 走 catchup failed →
  full prefill 降级，请求照常 200、删除语义在 prompt 层仍生效
  （strip）；代价 = 该请求丢失追平 KV 收益 + 引擎日志噪音。

### 11.2 修复（仅 flow.py，引擎/worker 零改动）

`_catchup` 定位出的 spans 按 **`sp[1] <= hist_len`** 过滤：只信
守卫认证区内的 span；链外标记跳过 + 留痕日志（"beyond guard
region ... stale local view"），全空则退全量（守卫不过同语义）；
注册表瞬时记录只含已应用标记（local ∪ in_chain），阶段 7 record
以 strip_all 全量追平本地视图。同时堵住越界拒绝与静默错删两洞。

### 11.3 确定性复现（单实例 + 账本注入，无需双实例）

`deploy/test_catchup_stale.py`：serve 以 http 账本启动 →
T0 注册基链（max_tokens=64 拉长答案制造越界余量）→ **手工向账本
append 标记键 "6"**（= 精确模拟"他实例已删除过该消息"，状态与
真实多副本逐位一致）→ T2 携完整历史 + scratch（idx 6）标记 +
新问句 → 陈旧视图 catchup 触发。

### 11.4 验证矩阵（20002 v2 容器，官方 v0.30.0 + 910B4 TP=4）

| 项 | 结果 |
|---|---|
| 阶段 1（原版 flow） | 引擎 `bad span` ×3 + `catchup failed` ×1；请求仍 200 ✓ 复现 |
| 阶段 2（修复 flow c566d09a） | `bad span` = 0；`beyond guard region ['6'] ... skipped` 留痕 ×1；T2 200 prompt=7080 与原版一致 ✓ |
| 回归 | 冒烟 47/47 + edit_blocks 5/5 + 并发 C1-C8 24/24 = **76/76** ✓ |
| 三树同步 | flow.py `c566d09a` 三树一致 + 双口径 patch 重导出 |

### 11.5 环境运维插曲（记录备查）

- 双实例 TP=2×2 并发加载 27B 失败：共享盘 I/O 撑不住，A 卡引擎
  就绪超时（VLLM_ENGINE_READY_TIMEOUT_S 默认 600s）、B 初始化
  失败——复现改走单实例 + 账本注入（状态等价，更稳）。
- 多轮 SIGKILL 崩溃后**驱动显存回收极慢**（npu-smi 已回基线但
  torch mem_get_info 仍报近满），连续 5 次启动撞残留失败；
  `docker restart` 容器 + 等待驱动回收 + **前台执行启动脚本**
  （-d 模式曾静默不执行）后恢复。教训：启动失败先探
  `torch.npu.mem_get_info` 与 npu-smi 双口径，再决定等待/重启。

### 11.6 单实例触发面复核（2026-11-26，代码取证 + 实证进行中）

用户生产为**单实例**却报 bad span，与 §11 "多副本陈旧视图"表述
表面矛盾。两轮口头解释均有误，此处以代码取证为准：

**误判 1**："单实例不可能触发（record 先于 ledger append → 候选
恒空）"——只对串行请求成立，未考虑并发与持久账本。
**误判 2**："memory 账本靠 asyncio.Lock 争用让出 → 单进程也能
竞态"——**错**。取证：`_MemoryLedger.read/append` 临界区无
await（ledger.py L53-67），`SessionRegistry.get/record` 全同步
（state.py 无 async）；单线程事件循环里无让出的临界区使锁**永不
争用**（acquire 无争用时同步返回）。故单 API 进程 + memory 时
"读注册表 → 读账本"是**原子同步段**，并发竞态结构性不可能。

**claim 路径自查**（手术失败 → compact=None → fresh 标记不进
local 但账本写透，flow.py L570/L644）：确实造成"账本有、本地无"，
但失败轮注册的是**全量 ids（含标记内容）**，下轮重携标记时 span
落在链内 → 追平自愈（设计语义），**不构成 bad span 源**。

**bad span 的必要条件**：span 在 T_local 定位、却作用于 chain
（_catchup 独有）⇒ 分类时"账本有、本地无" ⇒ 账本状态必须能独立
于本进程注册表存在 ⇒ **http/redis 后端**（与引擎实例数无关！）
或多 API 进程 + 共享后端。单实例两条真实路径：

- **路径 R（并发竞态）**：http/redis read 有真 IO 让出。R2 读
  注册表快照后让出（GET 在途），同会话 R1 恰在间隙内完成收尾
  （手术→record→append）→ R2 见"账本有、本地快照无"→ 追平
  候选定位在旧链之外。单引擎 + 单 API 进程即可，32 并发放大
  命中概率——与"高并发才出现"吻合。
- **路径 S（重启残留，确定性）**：API 进程重启/发布/崩溃恢复
  清空注册表，http/redis 账本保留旧标记；同 sid 重新注册基链后
  客户端携旧标记 → 追平候选越界。**无需并发**。memory 账本随进
  程消亡，此路径不适用。

**生产推论**：用户单实例报错 ⇒ 其账本后端几乎必然非纯 memory
（查 `CACHE_EDIT_LEDGER_BACKEND`；内部平台可能为会话管理常设
redis，"多实例开关"未必控制账本后端），或 API 多 worker +
共享后端。修复的几何判据（sp[1] <= hist_len）不关心滞后成因，
两条路径同样覆盖。

**实证编排**（20002，修复版 flow）：
0. **本地 asyncio 最小仿真**（sim_memory_atomicity.py，已完成）：
   同构"读注册表→读账本 vs 写注册表→写账本"并发对，2000 次试验：
   memory 形态（锁+同步临界区）越界态 **0/2000**；http 形态
   （read 带 IO 让出）**2000/2000**。原子性取证成立。
1. memory 账本 + 错峰并发 40 路 ×3 轮 = **阴性对照**（预期零
   跳过日志，验证原子性取证）——test_single_instance_race.py。
   **已完成（20002 修复版，12:49 起 pid 15095）**：3 轮 ×40 路
   全 200、零 edit_errors、`beyond guard region`=0、`bad span`=0
   ——与仿真一致，单进程+memory 结构性免疫实证成立。
2. http 账本（单引擎，账本服务仅状态存储非第二实例）+ 同脚本
   = 路径 R 实证（预期 beyond guard region 冒头）。
   **已完成（20002 修复版，serve pid 24500，http 账本）**：5 轮
   ×40 路（0.4s/0.15s 错峰）全 200、零 edit_errors、**bad_span=0、
   beyond_guard_region=1**——单引擎+单 API 进程+http 账本在并发下
   **自然产生**追平越界态（200 请求命中 1 次，与"高并发偶发"吻合）：
   `catchup session=sir-1795671069: 1 mark(s) beyond guard region
   ['5'] — stale local view (served elsewhere?), skipped (chain
   re-syncs at settle)`。原版 flow 在此态即 bad span；修复版跳过
   留痕、请求正常。**用户单实例报错机制实证成立。**
3. test_single_instance_restart.py --phase a → 重启 serve →
   --phase c = 路径 S 确定性实证（账本标记由真实成功删除自然
   写入，无手工注入）。**部分完成**：phase a 成功（T1 fresh 删除
   200、marks fresh=['5']、标记自然入账），强制重启进行到一半时
   应用户要求停测释放卡，phase c 未跑。机制已由路径 R + §11.3
   账本注入复现（状态等价）双重覆盖，待机器空闲补跑收尾。

**运维教训（本轮新增）**：
- `npu-smi info` 忙卡行格式为 `28697/ 32768`（数字与斜杠间**无
  空格**），空闲卡为 `2917 / 32768`（有空格）——用
  `grep -oE "[0-9]+ / 32768"` 探显存**只会匹配到空闲卡**，曾据此
  误判"卡 0-3 全空闲"。探显存以 `torch.npu.mem_get_info` 为准，
  npu-smi 须看全格式。
- `docker exec bash -c '... pkill -f /tmp/relaunch.sh ...'`：
  pkill -f 的模式串出现在**自身命令行**里 → 把自己的 shell 杀了，
  后续验证步骤全没执行。容器内按模式杀进程用 `pkill -f "[r]elaunch"`
  字符类规避自匹配，且杀后必须独立验证。
- 一次性守护脚本（等显存恢复→起 serve）nohup 放容器内可抗 SSH
  断连，但"杀守护"与"守护已自然完成使命"难以区分——杀前先
  `cat` 守护日志确认状态。
