# plugin-port Delta

## ADDED Requirements

### Requirement: 插件注册与离场
非侵入插件 SHALL 经 `vllm.general_plugins` 入口（`cache_edit_plugin:register`）注册，仅在 `CACHE_EDIT_PLUGIN=1` 时激活；激活路径 MUST 为运行时猴补（build_app 包装、EngineCore 钩子、NPUWorker 类方法注入），MUST NOT 要求修改 vllm / vllm-ascend 源码树；`CACHE_EDIT_PLUGIN=0`（或缺省）时插件 MUST 完全离场——全部请求走上游原生路径，无任何行为残留。

#### Scenario: 插件激活
- **WHEN** serve 进程以 `CACHE_EDIT_PLUGIN=1` 启动且 compat 探测通过
- **THEN** 路由挂载、聊天中间件、引擎侧 ZMQ 监听与 worker 手术方法全部就位

#### Scenario: 插件离场零残留
- **WHEN** serve 进程不带 `CACHE_EDIT_PLUGIN` 启动
- **THEN** 插件代码不介入任何请求处理，行为与上游 vLLM 完全一致（源码树无文件改动即可部署）

### Requirement: 命令通道与手术时序
API 进程与引擎的 cache-edit 命令 SHALL 经 ZMQ 侧信道（DEALER→ROUTER）传输，手术闭包 MUST 在引擎主循环步间（post_step drain / idle 回调）串行执行、与调度器互斥；手术协议 MUST 为纯删除 `delete_spans`（多段 `(A,B)`），MUST NOT 存在 `delete_span` 单段 op、`markers`、`skip_blocks`、洞块补洞；手术规划（压缩映射、行级拷贝、mamba 残影注入、哈希注册）MUST 与侵入式 `kv_cache_editor.py` 的纯删除实现逐项等价。

#### Scenario: 手术步间串行
- **WHEN** 生成在途时 fresh 删除手术提交
- **THEN** 手术在引擎步间执行，不与调度器并发触碰 KV，生成流不中断

#### Scenario: delete_span op 拒绝
- **WHEN** ZMQ 通道发送 `{"op": "delete_span", ...}`
- **THEN** 引擎侧返回 unknown op 错误

### Requirement: 契约 v2 行为等价
插件 SHALL 满足既有能力 `openai-native-body`、`inplace-delete-marks`、`cache-catchup-surgery`、`shared-deletion-ledger` 的全部 requirement；对同一请求，插件的物化渲染字节、三态分类、追平行为、回执字段（含 `cache_deleted_input_tokens` 的删除量正确性）MUST 与侵入式实现一致。

#### Scenario: 渲染字节等价
- **WHEN** 同一 OpenAI 形态请求分别经插件与侵入式的 materialize 物化
- **THEN** 输出消息序列的渲染文本逐字节相等

#### Scenario: 删除量等价
- **WHEN** 同数据集、同删除 policy 的回放分别在插件与侵入式 serve 上执行
- **THEN** 每轮回执删除 token 数相等，累计删除量逐位一致

#### Scenario: 三态与追平等价
- **WHEN** 多实例部署下会话在实例间漂移并携带 carried 标记
- **THEN** 插件的三态分类与追平行为满足 `cache-catchup-surgery` 的全部场景判据（M1-M5）

### Requirement: 插件门禁
插件激活但 `CACHE_EDIT_API` 非 1 时：携带 `session_id` 或 `cache_control` 标记的请求 MUST 显式 400（错误信息附开启指引，流式/非流式一致）；`/v1/cache/*` 运维端点 MUST 不挂载（404）；普通请求 MUST 走 100% 原生路径；旧扩展字段（`cache_labels`/`cache_edits`/`tombstone`/`defer`/`window_blocks`/`cache_edit_id`）MUST 不再被识别或分流（干净切换，与侵入式 v2 同口径）。

#### Scenario: 门禁关闭显式拒绝
- **WHEN** `CACHE_EDIT_PLUGIN=1` 且 `CACHE_EDIT_API=0`，请求携带 `session_id`
- **THEN** 返回 400，错误信息附开启指引

#### Scenario: 门禁关闭原生路径
- **WHEN** 同部署下请求不含任何扩展
- **THEN** 200 原生 usage，响应无 cache-edit 回执字段

### Requirement: 同套测试与远端对拍
插件 SHALL 通过与侵入式相同的测试套件（契约冒烟含删除量对账、门禁负向、多实例 M1-M5、A/B 回放含逐轮删除量对账），判据 MUST 与侵入式版完全一致；验证 SHALL 在 10007（910B 卡 0-3，TP=4）同环境执行，并产出插件 vs 侵入式的精度与性能对比报告。

#### Scenario: 冒烟同判据
- **WHEN** 插件 serve 上运行契约冒烟（45 项，含 S2b 删除 token 数对账）
- **THEN** 全部通过（判据与侵入式版相同）

#### Scenario: 回放对账同判据
- **WHEN** 插件 serve 上以 policy age:3 运行 91 轮回放
- **THEN** 删除量对账逐轮通过且累计删除量与侵入式实测（52,430）一致

#### Scenario: 对比报告
- **WHEN** 双形态验证完成
- **THEN** 产出精度（tool names / args / text sim）与性能（命中 / TTFT / prompt 处理量）的并排对比，差异需给出解释
