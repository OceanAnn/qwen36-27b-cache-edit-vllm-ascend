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
