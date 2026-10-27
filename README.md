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
├── DEPLOY.md                # ★ 快速部署指南（sync → apply_overlay → serve → 冒烟）
├── overlay/                 # ★ 侵入式改动（按原路径只放改过的文件，14 个）
│   ├── vllm/                #   vllm core 改动（12 文件 = 6 改 + 6 新）
│   └── vllm-ascend/         #   vllm-ascend 改动（2 文件 = 1 改 + 1 新）
├── overlay-pristine/        # 上游原版基线（7 个被改文件的原版，补丁 diff 用）
├── diffs/                   # ★ 干净补丁（vllm-cache-edit.patch / vllm-ascend-cache-edit.patch）
├── deploy/                  # 远端部署脚本（apply_overlay.sh / run_vllm_serve.sh /
│                            #   test_openai_contract.py 27 项冒烟 / 回放分析等）
├── docs/
│   ├── cache-delete-api.md  # ★ 接口契约（OpenAI 最小改动 + 先答后删）
│   └── 讲解/                # ★ 代码讲解（第08讲 + 逐行08 契约层 + 逐行09 全解）
├── tools/                   # 轨迹转换器（convert_dataset_openai.py 等）
├── dataset_openai/          # OpenAI 格式回放数据集
├── sync-invasive.ps1        # 本地 ↔ 10007 rsync（与全局自适应目录其余部分独立）
└── findings/                # 0.23→0.25 漂移探测报告等
```

**学习路径**：先读 `docs/讲解/逐行09-侵入式修改全解.md`（14 个文件改了哪里、
插入代码逐行讲解）→ 对照 `diffs/*.patch` 过真实 diff → 动手按 DEPLOY.md 部署。

## 转正映射表（api-optimize → 侵入式落点）

| 非侵入机制（api-optimize） | 侵入式落点 | 状态 |
|---|---|---|
| `vllm.general_plugins` entry point | 删除；`--enable-cache-edit` CLI 开关 | ⬜ |
| `serving.py:patch_build_app` 猴补 | `vllm/entrypoints/openai/api_server.py` 直接挂路由 | ⬜ |
| chat 中间件 body 重读 | `vllm/protocol.py` 扩展字段 + `serving_chat.py` 原生分支 | ⬜ |
| ZMQ 侧信道 + `get_supported_tasks` 钩子 + `post_step` drain | `EngineCoreRequestType.CACHE_EDIT` 引擎原生消息 | ⬜ |
| `compat.py` 五点探测 | 删除（树内 import；hasher 加 `hash_chain()` 公有方法） | ⬜ |
| `surgery_planner.py` | `vllm/v1/core/kv_cache_editor.py` | ⬜ |
| `worker_ops.py` NPUWorker 类补丁 | `vllm_ascend/worker/cache_edit_ops.py` + 原生方法 | ⬜ |
| `session_state.py` / `materialize.py` | `vllm/entrypoints/openai/cache_edit/` | ⬜ |
| `CACHE_EDIT_*` 环境变量 | `CacheEditConfig`（env 保留为兼容覆盖） | ⬜ |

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
  2159 行）+ `diffs/vllm-ascend-cache-edit.patch`（2 文件 515 行）
- [ ] **Phase 5b** 上游 PR 拆分 + B4 交叉验证（旧机器 20002 拉 0.25 镜像冒烟）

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
├── v1/core/kv_cache_editor.py            ★ 新（手术规划器 + op 分发）
├── v1/engine/core.py                     ✏ EngineCore.cache_edit + 惰性 editor
├── v1/engine/core_client.py              ✏ cache_edit(_async) ×4 处
└── entrypoints/openai/
    ├── api_server.py                     ✏ 挂 cache_edit ops 路由
    ├── chat_completion/protocol.py       ✏ 六个扩展字段
    ├── chat_completion/api_router.py     ✏ cache-edit 分流
    └── cache_edit/                       ★ 新包
        ├── state.py                      （session_state.py 逐行移植）
        ├── materialize.py                （materialize.py 逐行移植）
        ├── flow.py                       （serving.py 聊天路径移植）
        └── api.py                        （ops 端点：reset/inspect/refs/verify/health + 410 桩）

overlay/vllm-ascend/vllm_ascend/worker/
├── cache_edit_ops.py                     ★ 新（worker_ops.py 移植 + 配置推导）
└── worker.py                             ✏ NPUWorker 五个原生方法
```

### 遗留 TODO（上游化清单）

- [ ] `CacheEditConfig`（vllm/config/）+ `--enable-cache-edit` CLI + env 兼容覆盖
- [ ] `RequestBlockHasher.hash_chain(token_ids)` 公有方法替代 SimpleNamespace 垫片（PR-1 候选）
- [ ] `BlockPool.register_cached_block(key, blk, num_tokens)` 封装三步注册
- [ ] DP（多引擎）下 cache_edit 按 session 路由
- [ ] 关闭态回归（`--enable-cache-edit` off → 100% 原生路径零开销验证）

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
