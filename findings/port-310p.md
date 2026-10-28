# 310P 移植与验证档案（vllm 0.26.0rc1-310p / 8×Ascend 310P3）

> 2026-10-27 · 机器 `121.37.53.41:20003`（容器 `cache-edit-310p`，TP=4 卡 0-3）
> 模型 `/models/Qwen3.6-27B-W8A8`（同 qwen3_5 混合 Mamba 架构；W8A8 权重
> INT8 / KV 不量化）。结论：**契约冒烟 27/27 + 门禁负向 14/14 全过**。

## 一、启动配方（与 910B3 的差异全在 flags，代码零分叉）

```bash
--dtype float16 --quantization ascend --language-model-only --enforce-eager
# + 既有：--enable-prefix-caching --tensor-parallel-size 4 --max-model-len 131072
# env: VLLM_ASCEND_GROUPED_PA_310=1（同事 dspark 任务 kit/serve.sh 固定配方；
#      实测对本问题无影响，按其配方保留）
```

| 差异 | 910B3（0.25.1） | 310P3（0.26.0rc1） | 原因 |
|---|---|---|---|
| dtype | bfloat16（模型 config） | **必须显式 float16** | 310P3 无 BF16——视觉塔 embedding 初始化即报 `aclnnInplaceNormal EZ1001: DT_BF16 not support` |
| quantization | 不传（BF16 权重） | **必须显式 ascend** | W8A8（modelslim ascendv1_saver）不传则量化层 bias 被整体 FP16 化 → `aclnnQuantMatmul: Bias dtype should be INT32` |
| 视觉塔 | 随模型起 | **--language-model-only** | 跳过 BF16 崩溃点 + 纯文本服务省显存 |
| 图模式 | 默认入图 | **--enforce-eager** | 310P 默认 cudagraph 捕获炸 `rtStreamEndCapture: stream capture sequence invalidated`（同事配方用显式 `FULL_DECODE_ONLY` + 自定 capture sizes；功能验证走 eager 最稳） |

## 二、KV 布局差异（cache_edit_ops 运行时推导目标）

| 项 | 910B3 | 310P3 |
|---|---|---|
| block_size | 1536 | **896** |
| FA K/V | `[blocks*12, 128, 1, 256]` BF16（token 轴在 dim 1） | **`[blocks*14, 16, 64, 16]` FP16（NZ 分块：token 轴在 dim 2，256 维拆 16×16 环在 token 轴两侧）** |
| GDN conv/ssm | `[1575, 3, 2560]` / `[1575, 12, 128, 128]` **FP32** | `[950, 3, 2560]` / `[950, 12, 128, 128]` **FP16**（形态同构、dtype 不同） |
| 总块数 | 1575 | 950 |

NZ 语义推导：页矩阵 `[tokens=64, dim=256]` 的 NZ 形态 `[dim/16, tokens, 16]`，
逐 token 向量 = `K[p, :, t, :].reshape(-1)`，行主序展开 `(d//16)*16 + d%16 = d`
（自然 dim 序）——RoPE 旋转口径与 910 一致。

## 三、两处 310P 适配（cache_edit_ops.py，B3/B4/310P 三兼容）

1. **`_fa_layout` NZ 分支**：4-D 且 `shape[2] != 1` → token 轴 = shape[2]、
   `page_rows=64 / pages_per_block=bs//64`；`_preflight` 行上界用 token 轴
   （`shape[2]`）。
2. **展平单轴手术算子**：NZ 非相邻高级索引（`K[p, :, t, :]`）在 torch_npu
   2.10（310P）上触发**未注册流算子**——`aclrtAllocatorGetByStream: stream
   is not registered with any allocator`（EH0012），且**异步**炸在后续请求的
   `ReshapeCacheOperation`（删除后继轮 prefill 引擎死亡，HTTP 500）。
   改为 `(p, a, t) → 平铺行 (p*16+a)*64+t` 上的 `index_select`/`index_copy_`
   （注册算子族，与 910 路径同族）后修复。
   - 定位方法：三段二分（纯原生递增前缀 / 会话注册无删除 / 删除+后继轮）+
     对照（手术在布局检查处早退时同型请求 200 正常）→ 收敛到手术张量算子。

## 四、验证结果（310P，eager + W8A8）

| 套件 | 结果 |
|---|---|
| 契约冒烟（S1-S7：OpenAI 注册/先答后删/嵌套回执/404/409/消息级 text_id/流式/幂等） | **27/27 PASS** |
| 门禁负向（CACHE_EDIT_API=0：端点 404×7、扩展字段 400×5、普通请求原生 200×1、models 200×1） | **14/14 PASS** |
| 健康探针 | block_size=896、4 rank 布局/rope 推导全对 |
| 删除后继轮 | prompt 压缩、前缀命中恢复、引擎存活（bisect P3） |

## 五、overlay-026 说明

`overlay-026/` = overlay/（0.25.1 基线）的 vllm 0.26.0 rebase：
- `api_router.py`、`core_client.py`：上游 0.25.1→0.26.0 **零漂移**，直接复用
- `protocol.py`/`api_server.py`/`core.py`/`async_llm.py`/`worker.py`：同款
  hunks 重打到 0.26 基（插入点：protocol 字段块@284、api_server 挂载@223、
  core `async_scheduling`@227+`collective_rpc`@952、async_llm
  `collective_rpc_async`@976、worker `parse_text_output`@1144）
- 新文件（kv_cache_editor / cache_edit 包 / cache_edit_ops）：两版共用
  （依赖 API `FullAttentionSpec`/`MambaSpec`/`make_block_hash_with_group_id`
  均在 0.26 在位）；**cache_edit_ops.py 两版逐字节一致**（B3/B4/310P 三兼容）
- `apply_overlay.sh` 以 `OVERLAY_DIR` 选择基线（默认 overlay/）
