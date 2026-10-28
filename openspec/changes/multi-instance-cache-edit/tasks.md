# 任务清单：multi-instance-cache-edit

## 1. 契约与解析层（inplace-delete-marks）

- [x] 1.1 `chat_completion/protocol.py`：退役顶层扩展字段 `cache_edits`/`window_blocks`/`tombstone`/`defer`（保留 `cache_edit_id`/`session_id`），补注释说明在位标记契约
- [x] 1.2 `materialize.py`：新增 `cache_control` 标记解析——三种挂法（消息级 tool 消息 / 块级 text part / 消息级字符串简写）归一化为统一块级删除位
- [x] 1.3 `materialize.py`：剥离判据从 subst 表（按 tool_use_id）改为块上标记；空壳保留语义回归（整消息全删保留空消息占位）
- [x] 1.4 `materialize.py`：text_id→tool_result 合成、occurrence 消歧、自动标签批量注册退役；span 改由装配偏移直接产出（区分 fresh 与追平候选两类）
- [x] 1.5 `api_router.py` + `flow.py`：分流判据改为「消息携带 cache_control 或 cache_edit_id 存在」；纯 OpenAI 请求 100% 原生路径回归
- [x] 1.6 `flow.py`：managed 路径退役字段（cache_edits/window_blocks/tombstone/defer/text_id）与非法 cache_control 值 → 400 显式拒绝 + 迁移指引；门禁关闭态 400 行为回归

## 2. 共享账本与本地记录（shared-deletion-ledger）

- [x] 2.1 新建 `cache_edit/ledger.py`：账本抽象接口（append/read/touch）+ 内存后端（单实例部署与测试用）
- [x] 2.2 Redis 后端：键 `cache_edit:<sid>`、executed 位置集合、TTL 滑动续期；远端容器内安装并验证 redis 客户端依赖
- [x] 2.3 `state.py` 改造：本地记录 = 链反映的删除状态（自执行 + 同步学来）；「链 == 本地记录」不变式辅助方法；会话链跨请求内存保留（追平原料，仅最新链必要）
- [x] 2.4 `state.py` 退役清理：WAL（`_append`/`_replay`/`_persist`/`CACHE_EDIT_STATE_DIR`）、subst 表（`record_substitution`/`deleted_substitutions`）、pending 队列及全部调用点
- [x] 2.5 `flow.py` 写路径：仅 fresh 执行、术后、响应前追加写透；普通轮与追平轮零写（追平执行旧删除不写）
- [x] 2.6 `flow.py` 读路径：carried-local 本地自证零读（集合只增、本地条目必为全局真）；候选（本地记录没有的标记）查账本一次分类
- [x] 2.7 降级阶梯：账本不可达 → 退本地内存账、missing 当 fresh（渲染一轮 + 幂等重删自愈）；漏带标记 warning 日志（本地记录有、请求无标记 → 告警不拒请求）

## 3. 主管线重构（flow.py handle_chat / 流式路径）

- [x] 3.1 重构 handle_chat 管线：标记解析 → 三态分类 → 追平分支 → 有效 prompt 组装 → 生成（先答后删：fresh 本轮渲染、TTFT 零损）→ fresh 术后手术 → 回执
- [x] 3.2 一次物化复用：本地态物化产出（追平坐标 + 重渲染比对样本 + fresh span），共享态物化产出有效 prompt；token 拼接边界由模板特殊 token 隔断的验证
- [x] 3.3 回执语义：`cache_deleted_input_tokens` 仅计 fresh；`deleted[]` 身份（tool 块用 tool_call_id、文本块用 fresh 文档序）；`cache_labels_registered` 等扩展回执字段清理
- [x] 3.4 流式路径 `_stream_chat_response` 同步改造（分类/追平/术后时机与 usage 尾帧回执一致；客户端断开的 finally 兜底语义复核）
- [x] 3.5 summary/tombstone 处理从主路径摘除：`_tombstone_markers`/`_marker_for_context`/`_record_subst` 调用链移除（legacy 隔离或删除）

## 4. 追平机制（cache-catchup-surgery）

- [x] 4.1 追平触发与编排：missing 非空且本地有该会话旧链 → prefill 前执行；无旧链或 missing 空 → 跳过
- [x] 4.2 坐标同源守卫：追平 span 用**同步前本地态**物化定位；sync（local := shared）严格在追平之后执行（含失败退全量路径）
- [x] 4.3 重渲染比对守卫：本地态物化 + tokenize 后与旧链逐 token 比对；不一致（历史被改写）→ 放弃追平退全量，防坐标错位损链
- [x] 4.4 追平手术执行：复用 UTILITY 通道 `delete_spans`（合并/右到左）剔除 missing span，更新本地链与记录（引擎侧零改动验证）
- [x] 4.5 失败退全量：旧链被逐出（fully evicted）/比对不过/账本不可达 → 按共享态物化全量 prefill；追平活动记日志（位置 + 压缩统计）

## 5. 运维端点与部署脚本

- [x] 5.1 `cache_edit/api.py`：health 停发墓碑模板（标记 legacy）、`/v1/cache/refs`/`inspect` 标注实例局部视图；410 过渡桩维持
- [x] 5.2 `deploy/run_vllm_serve.sh`：WAL 清理步骤（`CACHE_EDIT_FRESH`）废弃；新增账本后端环境变量（后端类型/地址）
- [x] 5.3 账本 TTL/GC 策略配置化：滑动续期 + 天级默认 TTL + 可调；死会话清理路径

## 6. 单元与契约测试

- [x] 6.1 materialize 单测重写：三种挂法归一化、标记剥离 + 空壳保留、非法值 400、退役字段 400、无标记请求零行为
- [x] 6.2 ledger 单测：只增/幂等追加、写透时序（响应前）、按需读（普通轮零读）、TTL 滑动、降级与自愈、漏带告警
- [x] 6.3 `deploy/test_openai_contract.py` 全面重写：原生路径 / 标记自动分类 / 先答后删（本轮含被删内容 + 前缀高命中）/ 下一轮生效（压缩 + 回执 0）/ 404-409 消失验证 / 流式 / 门禁负向
- [x] 6.4 对拍守护：删除轮 + 下一轮前缀命中断言（消息壳对齐回归，防剥离字节漂移）

## 7. 多实例验证

- [x] 7.1 双进程测试环境：deploy 脚本起两个 serve（TP=2 ×2，卡 0-1/2-3，端口 8915/8916）+ 共享账本
- [x] 7.2 多实例冒烟（复刻用户四轮推演）：主场删除 → 漂移执行 → 回主场追平（prefill 命中压缩前缀、仅算新增后缀，断言 cached_tokens）→ 稳定命中
- [x] 7.3 多实例负向：删除轮漂冷实例（无 404/409、正常执行并写透）/ 删除后漂冷实例零复活 / 账本停机降级自愈 / 活跃会话 TTL 不过期
- [x] 7.4 回放对拍：`tools/convert_dataset_openai.py` 客户端改携带标记；双实例轮换路由臂 vs 粘性臂（正确性与命中率对拍）

## 8. 文档与交付

- [x] 8.1 `docs/cache-delete-api.md` 契约重写：新 wire format（cache_control 三挂法）、全量重发与客户端纪律（加粗：漏带标记=已删内容复活）、多实例行为表、"为什么不能客户端剪"、404/409 消失说明、账本部署要求
- [x] 8.2 `DEPLOY.md`/`README.md`：账本部署步骤、WAL 废弃说明、阶段进度账本更新
- [x] 8.3 overlay-026 同步：新文件（ledger.py 等）两版共用，改文件（flow/materialize/state/protocol/api_router）按 0.26 基复核 hunks
- [x] 8.4 `diffs/` 重导出；远端 910B3 部署验证（契约冒烟 + 多实例用例全过）；可选 310P 复验
