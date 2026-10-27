# 快速部署：OpenAI 原生契约（cache-edit-openai-native）

> 目标：把带"先答后删 + OpenAI 原生契约"的 vLLM/vLLM-Ascend 修改部署到
> 远程 910B3 实验机并以 27 项冒烟验证。全程约 15 分钟（大头是服务启动）。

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

把 `overlay/` 下 14 个文件（vllm 12 + vllm-ascend 2）复制进
`/vllm-workspace` 的 editable 源码树并做语法检查，输出 `APPLIED` 即成功。
回滚：同命令加 `--revert`（git checkout 恢复）。

落点清单（本仓库路径 ↔ 容器内路径前缀换算：`overlay/vllm/` ↔
`/vllm-workspace/vllm/`，`overlay/vllm-ascend/` ↔ `/vllm-workspace/vllm-ascend/`）：

```
vllm 仓库（12 个；容器内前缀 /vllm-workspace/vllm/）
  vllm/entrypoints/openai/api_server.py                     改 +9 行
  vllm/entrypoints/openai/chat_completion/api_router.py     改 +28 行
  vllm/entrypoints/openai/chat_completion/protocol.py       改 +14 行
  vllm/v1/engine/async_llm.py                               改 +8 行
  vllm/v1/engine/core.py                                    改 +30 行
  vllm/v1/engine/core_client.py                             改 +36 行
  vllm/entrypoints/openai/cache_edit/__init__.py            新（25 行）
  vllm/entrypoints/openai/cache_edit/api.py                 新（191 行）
  vllm/entrypoints/openai/cache_edit/flow.py                新（789 行）
  vllm/entrypoints/openai/cache_edit/materialize.py         新（385 行）
  vllm/entrypoints/openai/cache_edit/state.py               新（339 行）
  vllm/v1/core/kv_cache_editor.py                           新（425 行）

vllm-ascend 仓库（2 个；容器内前缀 /vllm-workspace/vllm-ascend/）
  vllm_ascend/worker/worker.py                              改 +26 行
  vllm_ascend/worker/cache_edit_ops.py                      新（472 行）
```

## 3. 重启服务（kill 旧 → 等 HBM → 清 WAL → 起新）

```bash
ssh -p 10007 root@121.37.53.41 \
  docker exec cache-edit-dev bash /workspace/invasive-cache-edit/deploy/run_vllm_serve.sh
```

脚本依次：kill 本容器旧 serve → 等卡 0-3 HBM 释放（跨卡噪音告警可忽略）
→ 清 WAL（`CACHE_EDIT_FRESH=1`，冒烟确定性；要跨重启保留会话则置 0）→
`vllm serve`（TP=4，prefix caching 开，`CACHE_EDIT_PLUGIN=0` 侵入式模式）。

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

## 5. 冒烟验证（27 项，全过即部署成功）

```bash
ssh -p 10007 root@121.37.53.41 docker exec cache-edit-dev \
  python /workspace/invasive-cache-edit/deploy/test_openai_contract.py
# 期望最后一行：RESULT: 27 PASS / 0 FAIL
```

覆盖：OpenAI 形态自动注册 / 先答后删 / 嵌套回执 / 404/409 /
消息级 text_id / 流式 / 幂等。数据规模内置（≥3 块，满足块=1536 的
混合架构要求，**勿随意缩小测试数据**——不足 2 块会得到假故障）。

## 6. 客户端接入（契约速查）

```
POST http://121.37.53.41:8915/v1/chat/completions     model: qwen36-27b
```

```jsonc
// 每个请求带会话 ID；tool 消息零改动；可删 text 打 text_id
{"model": "qwen36-27b", "cache_edit_id": "sess-42", "messages": [...],
 "cache_edits": [{"type": "delete", "cache_reference": "call_001"}],   // 删除轮
 "max_tokens": 512}
// 回执：usage.prompt_tokens_details.cache_deleted_input_tokens
```

完整契约：`docs/cache-delete-api.md`；逐行代码讲解：`docs/讲解/`。

## 常见问题

| 症状 | 原因/处理 |
|---|---|
| 手术报 `original chain fully evicted` | 测试数据 < 2 块（1536 tok/块）——加大数据 |
| 删除轮之后一轮 TTFT 偏高一次 | 摊销重算（设计行为，见 docs/cache-delete-api.md §2） |
| 404/409 | ref 未注册 / 重复删除——检查 `cache_edit_id` 是否贯穿同一会话 |
| 服务重启后删除历史失效 | WAL 被清（默认 FRESH=1）——重启=新会话语义 |
| 端口不通 | 安全组未放行 8915——`ssh -p 10007 -L 8915:localhost:8915 root@121.37.53.41` 走隧道 |
