# Tasks: inline-only-cache-edits

## 1. 插件核心：内联协议贯通（cache_edit_plugin/serving.py）

- [x] 1.1 `_chat_with_cache_edit()` 解析 body 顶层 `defer`：缺省 =
       `CACHE_EDIT_LAZY_DELETE > 0 and window_blocks == 0`，显式布尔覆盖，
       `window_blocks != 0` 时强制 False
- [x] 1.2 `cache_edits` 指令分流：拆出 delete 列表与 flush 指令（多个 flush
       仅首个生效或报 400，取其一并注释理由）；未知 `type` → 400；flush 指令
       不要求 `cache_reference`
- [x] 1.3 内联 defer 路径贯通 `_apply_edits(..., defer=...)`：非流式
       `usage.deferred[]` + `usage.deferred_total_tokens`；流式 usage 尾帧
       同字段（`_stream_chat_response` 传参扩展）
- [x] 1.4 内联 flush 指令：delete 全部处理（立即/入队）后调
       `_flush_pending(sid)`，回执 `usage.flushed[]` +
       `usage.flushed_total_tokens` + `usage.edit_errors[]`（flush 失败组
       HTTP 保持 200）
- [x] 1.5 410 Gone 桩：`/v1/cache_edits` 与 `/v1/cache_edits/flush` 路由
       处理器替换为固定 410 响应（`error.type="cache_edit_removed"` + 迁移
       指引文案），删除原处理逻辑
- [x] 1.6 health 增量字段：`tombstone_template` / `tombstone_summary_template`
       （生效值）/ `lazy_delete_threshold`
- [x] 1.7 本地验证：`python -m py_compile cache_edit_plugin/*.py` 通过；
       `test_tombstone_unit.py` 保持 11 PASS / 0 FAIL

## 2. 测试迁移（serve 协议用例）

- [x] 2.1 `test_serve_mode.py`：T4/T5 独立删除用例改内联 delete（断言迁至
       `usage.deleted[]`，inspect 审计断言保留）；D1 免空闲路径用例同步；
       冒烟项数与口径不放宽
- [x] 2.2 `test_agent_flow.py`：全部 `/v1/cache_edits` 调用点（约 12 处，
       含 T 系列删除、not-tracked/already-deleted/dup 错误码、d6stream 流式、
       defer/flush 用例）改内联形态：错误码用例以内联请求断言同码；
       defer/flush 用例改 body `defer` 字段 + `{"type":"flush"}` 指令
- [x] 2.3 `concurrency_test.py`：删除竞态/同会话并发删除用例改为并发
       chat+cache_edits 请求（claim_refs 原子性断言口径不变：后来者 409）
- [x] 2.4 （NPU 机）冒烟 `test_serve_mode.py` 全过（期望计数与迁移前一致）
       ——实测 17 PASS / 0 FAIL（含 410 桩×2、defer+flush、内联墓碑预计算对账）
- [x] 2.5 （NPU 机）`run_agent_flow_test.sh` 29 用例全过
       ——实测 29 PASS / 0 FAIL（128s；D6 迁移 bug 修复后复跑通过）

## 3. 基准与工具迁移

- [x] 3.1 `bench_lazy_delete.py`：`delete_req()` 改内联 priming 请求
       （messages 删除后形态 + cache_labels + cache_edits + max_tokens=1，
       墙钟即删除耗时）；B/BN/BT/BS 臂迁移；B2 臂保持现状（本就内联）
- [x] 3.2 `sliding_window_test.py`：BS 臂 standalone tombstone 删除改内联
       ——启动时从 health 取生效模板本地预计算 marker（D4），逐轮删除随
       当轮请求内联；ask 时残余删除 + 最终 journal 批改内联 flush/deletes
       ——全量验证（error_dataset 5 文件 × A/B/BS/C，1001s，5/5 ok 零错误）：
       avg 全程重算 A 67979 / B 80161 / **BS 76558** / C 84690（BS≈A+8.6k，
       远低于 B/C；与 tombstone-verify 时代 6 文件历史值同形态）；ask 命中
       A .976 / B .986 / **BS .975** / C .539；删除轮 dip→愈合
       B .89→.91、BS .903→.921——滑窗语义在内联迁移下完整保持
  * 追加（agent 节奏影子模式，agent_rhythm_shadow_test.py）：逐轮回放 +
       逐轮滑窗删除 + **逐批摘要随轮注入**（非 ask 尾部集中）+ **每一轮完整
       生成并与该轮原轨迹 response 对比**（工具调用轮比名+参、文本终答轮比
       相似度、形态分歧单独标注，逐轮明细进可视化折叠面板），下一步历史
       始终用原轨迹内容（影子模式）。error_dataset 5 文件 × 4 臂（116 min，
       348 请求，5/5 ok，轮内零错误）：逐轮命中 A .909 / B .876 / BS .886 /
       C .801；总重算 A 66924 / B 79599 / **BS 75679** / C 128443（BS 比朴素
       修剪省 52.8k）；dip→愈合 B .89→.91、BS .90→.92。逐轮对比（82 可比
       轮）：工具名一致率 A .573 / B .600 / **BS .541** / C .587，名参一致率
       A .400 / B .413 / **BS .378** / C .440，文本相似度 A .276 / BS .238，
       形态分歧 A 9 / BS 13——注意 A 基线（不删除全量历史）本身也只有 ~57%
       工具名一致 / ~28% 文本相似（temp=0 重生成不逐字复现录制轨迹，影子
       模式的对比是行为保真度而非复现率）；BS 相对 A 的降幅小（名一致
       −3.2pp、名参 −2.2pp），分歧集中在被删数据轮（f694：BS 6 vs A 1），
       方向为诚实回查/摘要直答
- [x] 3.3 `tools_diag*.py` 等历史诊断脚本审计：调用已移除端点的迁移或标注
       弃用（tools_diag92_engine.py 确认处置）
- [x] 3.4 （NPU 机）小数据集 bench 回归：B 臂命中 ≥96%、BS 臂 ≥93% 量级
       不回退；B/B2 臂删除耗时与迁移前同数量级
       ——实测（example2+example3，A/B/BS 三臂）：example3 B 97.4%、
       BS 95.4%（首次 45.1% 因预存 bug：合并手术回执引用未定义变量 m，
       内联 priming 多段+墓碑组合首次触发即 500——已修复并复测通过）；
       TTFT 三臂同量级（0.48-0.55s）；B del_wall 1.65s（surgery 693ms）、
       BS 2.79s（surgery 332ms+洞块补算）

## 4. 文档同步

- [x] 4.1 `docs/API-REFERENCE.md`：端点表移除两行（标注 410）；chat 扩展
       字段加 `defer` 与 flush 指令；删除回执节改为 `usage.*` 口径；curl
       示例改内联；新增迁移映射表（D7）
- [x] 4.2 `docs/AGENT-INTEGRATION.md`：集成三步之②改内联；参考客户端
       `delete_segments` 改内联 chat 调用（回执从 `usage.deleted[]` 取）；
       错误处理表与契约清单复核不变项
- [x] 4.3 `README.md`：使用协议节（最小流程②）、专属端点表、
       `CACHE_EDIT_LAZY_DELETE` 说明（作用对象改内联 defer 缺省）、
       懒删除回执描述（`usage.deferred[]`）
- [x] 4.4 `docs/DESIGN-SIMPLE.md` §6.2 删除示例、`docs/T3-BENCH.md` 中
       独立端点引用改内联形态

## 5. 收尾验证

- [x] 5.1 全仓 grep 验证：`/v1/cache_edits` 仅剩 serving.py 410 桩路由
       定义与 docs 迁移映射，测试/基准/工具零调用残留
- [x] 5.2 变更总结：行为差异清单（defer 缺省值变化、回执字段位置变化）
       交付给用户确认
