# 快速部署：在位删除标记契约（multi-instance-cache-edit）

> 目标：把"cache_control 在位标记 + 共享删除账本 + 追平手术"的
> vLLM/vLLM-Ascend 修改部署到远程 910B3 实验机，并以 42 项契约冒烟 +
> 多实例用例验证。全程约 15 分钟（大头是服务启动）。

## 0. 前置条件（已具备则跳过）

| 项 | 值 |
|---|---|
| 实验机 | `root@121.37.53.41`，SSH 端口 **10007**（免密） |
| 容器 | `cache-edit-dev`（镜像 `quay.nju.edu.cn/ascend/vllm-ascend:nightly-releases-v0.25.1rc-openeuler`） |
| NPU | 卡 0-3（TP=4；**卡 6-7 他人占用，勿动**） |
| 模型 | 容器内 `/models/Qwen3.6-27B`（已挂载） |
| 服务端口 | 8915（host 网络模式，`0.0.0.0` 监听） |

⚠ 共享机器：只在 `cache-edit-dev` 容器内操作，禁止宿主机全局 pkill
（脚本内部已按此约束编写）。

## 1. 获取代码并同步到远端

```bash
# 本地克隆（分支 openai-native-contract）
git clone -b openai-native-contract \
  https://github.com/OceanAnn/qwen36-27b-cache-edit-vllm-ascend.git invasive-cache-edit

# 同步到实验机（Windows 上执行；容器内路径挂载为 /workspace/invasive-cache-edit）
powershell -ExecutionPolicy Bypass -File sync-invasive.ps1 -Direction push -NoDelete
# 看到 "== sync push done ==" 即成功（rsync 对 CJK 文件名的噪音告警可忽略）
```

## 2. 应用 overlay 到容器源码树

```bash
ssh -p 10007 root@121.37.53.41 \
  docker exec cache-edit-dev bash /workspace/invasive-cache-edit/deploy/apply_overlay.sh
```

把 `overlay/` 下 15 个文件（vllm 13 + vllm-ascend 2）复制进
`/vllm-workspace` 的 editable 源码树并做语法检查，输出 `APPLIED` 即成功。
回滚：同命令加 `--revert`（git checkout 恢复）。

落点清单（本仓库路径 ↔ 容器内路径前缀换算：`overlay/vllm/` ↔
`/vllm-workspace/vllm/`，`overlay/vllm-ascend/` ↔ `/vllm-workspace/vllm-ascend/`）：

```
vllm 仓库（13 个；容器内前缀 /vllm-workspace/vllm/）
  vllm/entrypoints/openai/api_server.py                     改
  vllm/entrypoints/openai/chat_completion/api_router.py     改
  vllm/entrypoints/openai/chat_completion/protocol.py       改（退役字段哨兵）
  vllm/v1/engine/async_llm.py                              改
  vllm/v1/engine/core.py                                    改
  vllm/v1/engine/core_client.py                             改
  vllm/entrypoints/openai/cache_edit/__init__.py            新
  vllm/entrypoints/openai/cache_edit/api.py                 新
  vllm/entrypoints/openai/cache_edit/flow.py                新
  vllm/entrypoints/openai/cache_edit/materialize.py         新
  vllm/entrypoints/openai/cache_edit/state.py               新（纯内存注册表）
  vllm/entrypoints/openai/cache_edit/ledger.py              新（共享删除账本）
  vllm/v1/core/kv_cache_editor.py                           新

vllm-ascend 仓库（2 个；容器内前缀 /vllm-workspace/vllm-ascend/）
  vllm_ascend/worker/worker.py                              改
  vllm_ascend/worker/cache_edit_ops.py                      新
```

## 3. 重启服务（kill 旧 → 等 HBM → 起新；WAL 已退役）

```bash
ssh -p 10007 root@121.37.53.41 \
  docker exec cache-edit-dev bash /workspace/invasive-cache-edit/deploy/run_vllm_serve.sh
```

脚本依次：kill 本容器旧 serve → 等卡 0-3 HBM 释放（跨卡噪音告警可忽略）
→ `vllm serve`（TP=4，prefix caching 开，`CACHE_EDIT_PLUGIN=0` 侵入式
模式）。删除状态由共享账本承载（单实例默认 `memory` 后端），
**WAL/清 WAL 步骤已退役**——重启即冷、正确性无损。

> **回放/长会话必须带 `QWEN36_MAX_LEN=131072`**（默认 32768 会在
> 长轨迹处超限中断流——`stream ended without usage frame`）：
> ```bash
> ssh -p 10007 root@121.37.53.41 \
>   docker exec -e QWEN36_MAX_LEN=131072 cache-edit-dev \
>   bash /workspace/invasive-cache-edit/deploy/run_vllm_serve.sh
> ```

**共享删除账本环境变量**（多实例部署必须配置共享后端）：

| 变量 | 值 | 说明 |
|---|---|---|
| `CACHE_EDIT_LEDGER_BACKEND` | `memory`(默认)/`http`/`redis` | 单实例 memory 即最优；多实例须 http/redis |
| `CACHE_EDIT_LEDGER_URL` | `http://<host>:8930` | http 后端的 mini 账本服务地址 |
| `CACHE_EDIT_LEDGER_REDIS_URL` | `redis://...` | redis 后端（lazy import，不可用自动降级 memory+告警） |
| `CACHE_EDIT_LEDGER_TTL` | 秒（默认 604800） | 会话 TTL，滑动续期（活跃会话永不过期） |

**internal-only 总开关**：`CACHE_EDIT_API`（脚本内部部署默认 `1`；外部
暴露的部署必须置 `0`/不设——cache-edit 接口仅内部调试/通信，未开启时
扩展字段请求 400、`/v1/cache/*` 404、普通请求 100% 原生）。负向验收：

```bash
ssh -p 10007 root@121.37.53.41 docker exec -e CACHE_EDIT_API=0 cache-edit-dev \
  bash /workspace/invasive-cache-edit/deploy/run_vllm_serve.sh
# 等就绪后：
ssh -p 10007 root@121.37.53.41 docker exec cache-edit-dev \
  python /workspace/invasive-cache-edit/deploy/test_gate_off.py --stream
```

## 4. 等就绪（~10 分钟：权重加载 + 图编译）

```bash
ssh -p 10007 root@121.37.53.41 docker exec cache-edit-dev \
  grep -c "Application startup complete" /tmp/vllm_serve.log   # 输出 1 即就绪
```

## 5. 冒烟验证（45 项，全过即部署成功）

```bash
ssh -p 10007 root@121.37.53.41 docker exec cache-edit-dev \
  python /workspace/invasive-cache-edit/deploy/test_openai_contract.py
# 期望最后一行：RESULT: 45 PASS / 0 FAIL
```

覆盖：原生路径 / 在位标记三挂法（对象形态）/ 三态分类回执 / 先答后删 /
嵌套回执 / **S2b 删除 token 数对账（tokenizer 独立编码，总量+逐段）** /
旧字段 200 不分流 / 非法形态 400（含契约 v1 裸常量）/ 额外键容忍 /
流式 / 幂等不复活 / 摘要=普通消息 / 批量多段手术。数据规模内置
（≥3 块，满足块=1536 的混合架构要求，**勿随意缩小测试数据**——
不足 2 块会得到假故障；**EXTRA 保留段另受 S3 冷启动首轮命中约束**：
S2 链须 ≥5 完整块（C' 块 0 源行 ≈6880 须落在 avail×1536 内），
缩小前先读 `deploy/diag_compact_vs_strip.py` 与 README Phase 11——
2026-11-03 实测：*145 时冷启动 S3 cached=0（暖机假绿），*155 修复）。

本地无依赖单测（任意机器可跑）：`python deploy/test_local_units.py`
（38 项，含 qwen3_xml 方言结构钉死）+
`python deploy/test_render_parity_local.py`（13 项渲染逐字节对拍，
对着 `deploy/qwen36_chat_template.jinja` 权威快照；需 jinja2）+
`python deploy/test_flow_mock_local.py`（38 项 flow 全链路 mock 回归：
fresh/carried/catchup/流式/tool parser/账本降级/_recompact 新旧对拍/
tools 模板注入（非托管直通渲染丢 tools 的缺陷回归）；
无需 vllm）。

商用仓代码规范门禁（R1 单函数 ≤50 行 / R2 圈复杂度 ≤20 / R3 禁
assert，AST 全量扫描）："python tools/lint_commercial.py"——期望
`OK: no violations`。

## 5b. 多实例验证（双实例 + 共享账本）

```bash
# 起双实例环境（卡 0-1/2-3，TP=2×2，端口 8915/8916 + 账本 8930）
ssh -p 10007 root@121.37.53.41 \
  docker exec cache-edit-dev bash /workspace/invasive-cache-edit/deploy/run_dual_instance.sh
# 等两实例就绪（各自 /tmp/vllm_a.log /tmp/vllm_b.log）后：
ssh -p 10007 root@121.37.53.41 docker exec cache-edit-dev \
  python /workspace/invasive-cache-edit/deploy/test_multi_instance.py
```

覆盖（M1-M5）：四轮推演复刻（主场删除→漂移执行→回主场追平→稳定
命中）/ 删除轮漂冷实例（无 404/409）/ 删除后漂冷实例零复活 / 历史
改写追平守卫退全量 / 账本停机降级自愈。多实例轮转回放（C 臂）：
`replay_openai.py --base-urls http://localhost:8915,http://localhost:8916`。

## 6. 客户端接入（契约速查）

```
POST http://121.37.53.41:8915/v1/chat/completions     model: qwen36-27b
```

```jsonc
// 每个请求带会话 ID；要删的 tool 消息/text part 打 cache_control 标记
// （对象 {"type": "delete"}，设一次，此后每轮全量重发都携带——
//  漏带 = 已删内容复活；裸常量 "delete" 为契约 v1 形态，已 400）
{"model": "qwen36-27b", "session_id": "sess-42", "messages": [
   {"role": "tool", "tool_call_id": "call_001", "content": "...",
    "cache_control": {"type": "delete"}}],
 "max_tokens": 512}
// 回执：usage.prompt_tokens_details.cache_deleted_input_tokens（仅计 fresh；
// 冒烟 S2b / 回放逐轮以 tokenizer 独立编码对账删除量）
```

完整契约：`docs/cache-delete-api.md`；逐行代码讲解：`docs/讲解/`。

## 常见问题

| 症状 | 原因/处理 |
|---|---|
| 手术报 `original chain fully evicted` | 测试数据 < 2 块（1536 tok/块）——加大数据 |
| 删除轮之后一轮 TTFT 偏高一次 | 摊销重算（设计行为，见 docs/cache-delete-api.md §2） |
| 已删内容复活 | 客户端漏带标记（全量重发纪律）——查 warning 日志 `position ... unmarked` |
| 带标记请求 400 | 非法值/挂法，或 CACHE_EDIT_API=0（门禁关闭）；退役字段附迁移指引 |
| 多实例下重复删除回执 | 各实例账本隔离（未配共享后端）——设 `CACHE_EDIT_LEDGER_BACKEND=http/redis` |
| 端口不通 | 安全组未放行 8915——`ssh -p 10007 -L 8915:localhost:8915 root@121.37.53.41` 走隧道 |

---

# 附：310P 验证机部署（vllm 0.26 树 / overlay-026）

> 310P3 为推理卡（8×44GB LPDDR4X）。与 910B3 机的差异：**不支持 BF16**
>（`aclnnInplaceNormal EZ1001` 报错，须 `--dtype float16`）、无 0.25.1 镜像
> → 用官方 `v0.26.0rc1-310p`，overlay 需 **overlay-026**（0.26 rebase 版）。

## 310P 环境速查

| 项 | 值 |
|---|---|
| 机器 | `root@121.37.53.41`，SSH 端口 **20003**（凭据见 `server.txt`；已装公钥免密） |
| 容器 | `cache-edit-310p`（镜像 `quay.io/ascend/vllm-ascend:v0.26.0rc1-310p`，host 网络，**无 docker0 网桥——一次性容器须 `--network host`**） |
| NPU | 8× 310P3（卡 0-3 归我们 TP=4；两个 `qwen36-r8-*` 容器是他人任务，勿动） |
| 模型 | `/models/Qwen3.6-27B-W8A8`（同 qwen3_5 混合架构；W8A8 权重 INT8、KV 不量化） |
| 树 | `/vllm-workspace/{vllm,vllm-ascend}` = vllm **0.26.0** / vllm-ascend **0.26.0rc1**（editable） |

## 310P 工作流

```bash
# 1) 同步（端口/根目录参数化）
powershell -ExecutionPolicy Bypass -File sync-invasive.ps1 -Direction push -NoDelete `
  -RemotePort 20003 -RemoteRoot /root/cache-edit-310p

# 2) 应用 0.26 rebase 版 overlay
ssh -p 20003 root@121.37.53.41 docker exec \
  -e OVERLAY_DIR=/workspace/invasive-cache-edit/overlay-026 cache-edit-310p \
  bash /workspace/invasive-cache-edit/deploy/apply_overlay.sh

# 3) 启动（⚠ 必须带 QWEN36_DTYPE=float16；W8A8 模型 + 131072）
ssh -p 20003 root@121.37.53.41 docker exec \
  -e QWEN36_MODEL=/models/Qwen3.6-27B-W8A8 -e QWEN36_MAX_LEN=131072 \
  -e QWEN36_DTYPE=float16 cache-edit-310p \
  bash /workspace/invasive-cache-edit/deploy/run_vllm_serve.sh

# 4) 冒烟/负向验收与 910B3 完全同命令（8915 端口同款）
```

## overlay/ 与 overlay-026/ 的关系

| | `overlay/`（910B3/B4） | `overlay-026/`（310P） |
|---|---|---|
| 基线 | vllm 0.25.1 / vllm-ascend 0.25.1rc2.dev2 | vllm 0.26.0 / vllm-ascend 0.26.0rc1 |
| 改动文件 | 15 个（6 改 + 9 新） | 同一批文件；`api_router.py`/`core_client.py` 上游零漂移直接复用，其余 4 个改文件按 0.26 基重打同款 hunks |
| 新文件 | `kv_cache_editor.py`、`cache_edit/`×6（含 ledger.py）、`cache_edit_ops.py` 两版共用（上游 API `FullAttentionSpec`/`MambaSpec`/`make_block_hash_with_group_id` 均在 0.26 在位） |

> 后续 910B4 交叉验证若也换 0.26 镜像，`overlay-026/` 即唯一基线；
> B3 机器升 0.26 后 `overlay/` 退役。

## 310P 常见问题

| 症状 | 原因/处理 |
|---|---|
| Worker 起不来，日志 `Self dtype DT_BF16 not support` | 310P3 无 BF16——启动必须带 `QWEN36_DTYPE=float16` |
| `Bias dtype should be INT32, actual dtype is DT_FLOAT16` | W8A8 必须显式 `QWEN36_QUANT=ascend` |
| `rtStreamEndCapture ... invalidated the stream capture` | 310P 默认 cudagraph 捕获失败——功能验证用 `QWEN36_EAGER=1`（性能调优再上显式 compilation-config） |
| `docker run` 报 `could not find bridge docker0` | 该机无 docker0——加 `--network host` |
| ssh 命令报 `Permission denied` | 用 `server.txt` 里 20003 的密码；或先装公钥（已装则免密） |

## 310P 验证结果（2026-10-27）

**契约冒烟 27/27 + 门禁负向 14/14 全过**（W8A8 + float16 + ascend 量化 +
language-model-only + eager，TP=4 卡 0-3）。310P 适配与布局档案：
`findings/port-310p.md`。

---

# 附：0.30 验证机部署（vllm 0.30 树 / overlay-030）

> 910B 用 0.30 系列镜像（`quay.io/ascend/vllm-ascend:v0.30.0-openeuler`）。
> overlay 需 **overlay-030**（0.30 rebase 版，档案 `findings/port-030.md`）。
> 与 0.25 的差异：挂载点迁 `launchers/api_server/routers.py`、protocol.py
> 退役（上游原生 session_id）、block_size 1536→896（FA K 双 KV 头）。

## 0.30 容器配方（两个大坑）

```bash
docker run -d --name cache-edit-030 \
  --privileged \        # 必须！仅 --device /dev/davinci* 不够——torch.npu HAL
                        # 初始化会崩（"Can't get ascend_hal device count"，
                        # 原版 vllm_ascend.worker.worker import 即崩）
  --network host \
  --shm-size 16g \      # 必须！默认 64MB → EngineCore 起不来（需 160MiB）
  -e ASCEND_RT_VISIBLE_DEVICES=2,3 \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/Ascend/add-ons:/usr/local/Ascend/add-ons \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /var/log/npu:/usr/slog \    # 0.30 镜像（CANN 9.2.1）日志路径变了
  -v /mnt/weights:/models:ro \
  -v /root/cache-edit-030:/workspace \
  quay.io/ascend/vllm-ascend:v0.30.0-openeuler sleep infinity
```

## 0.30 工作流

```bash
# 1) 应用 0.30 rebase 版 overlay（OVERLAY_DIR 指到 overlay-030）
ssh -p 10007 root@121.37.53.41 docker exec \
  -e OVERLAY_DIR=/workspace/invasive-cache-edit/overlay-030 cache-edit-030 \
  bash /workspace/invasive-cache-edit/deploy/apply_overlay.sh

# 2) 启动（TP=2 卡 2-3；0.25 容器停用后此为 10007 主验证环境）
ssh -p 10007 root@121.37.53.41 docker exec \
  -e QWEN36_TP=2 -e QWEN36_DEVICES=2,3 \
  -e QWEN36_MAX_LEN=131072 -e QWEN36_TOOL_PARSER=qwen3_xml \
  cache-edit-030 \
  bash /workspace/invasive-cache-edit/deploy/run_vllm_serve.sh

# 3) 冒烟/块级/并发与 0.25 完全同命令（47/47 + 5/5 + 24/24）
```

> ⚠ 代码同步：10007 登录 banner 会污染 rsync 协议（.bashrc 无条件 echo），
> `sync-invasive.ps1` 对 0.30 目录不可用；用 `tar czf - … | ssh "tar xzf -"`
> 或 `ssh "cat > 远端文件" < 本地文件`（stdin 二进制安全）。

## overlay/ 与 overlay-026/ 与 overlay-030/ 的关系

| | `overlay/`（0.25） | `overlay-026/`（310P） | `overlay-030/`（0.30 镜像） |
|---|---|---|---|
| 基线 | vllm 0.25.1 / va 0.25.1rc2.dev2 | vllm 0.26.0 / va 0.26.0rc1 | vllm **0.30.0** / va **0.30.0** |
| 改文件 | 15 个（6 改 + 9 新） | 同批（2 个零漂移直接复用 + 4 个重打） | **14 个**：api_server.py 改动迁 `launchers/api_server/routers.py`；**protocol.py 退役**（上游原生 session_id）；其余重打同款 |
| 新文件 | `kv_cache_editor.py`、`cache_edit/`×6、`cache_edit_ops.py` | 两版共用 | 与 0.25 逐字节共用（符号级探测 27 项全过） |

## 0.30 验证结果（2026-11-13，910B3 TP=2 卡 2-3）

**冒烟 47/47 + edit_blocks 5/5 + 并发 24/24 全过**（qwen3_xml + 131072），
与 Phase 11 双机复验（76/76）完全一致。block_size 896、FA K 双 KV 头
（[6027,128,2,256]）由 `_fa_layout` 运行时推导自动适配，`cache_edit_ops.py`
零改动。移植档案：`findings/port-030.md`。

## model runner v2（VLLM_USE_V2_MODEL_RUNNER=1）

0.30 起 v2 runner（继承上游 GPUModelRunner）会把 `kv_caches` 扁平化
（每层每通道一项），层号索引失效。**overlay 的 cache_edit_ops 已内置
v2 垫片**（spec 随行 layer_names + forward_context 按名映射），v1/v2
运行时自动检测、无需配置；health 端点 `kv_layout_mode` 字段可确认
（`v1-layered` / `v2-flat`）。适配详情：`findings/port-030.md` §9。
