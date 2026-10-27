# vLLM v0.25.1 / vllm-ascend 0.25.1rc2 源码情报（2026-10-25 17:32:55）

## 1. EngineCoreRequestType 成员
vllm/v1/engine/__init__.py:251:class EngineCoreRequestType(enum.Enum):
vllm/v1/engine/__init__.py-252-    """
vllm/v1/engine/__init__.py-253-    Request types defined as hex byte strings, so it can be sent over sockets
vllm/v1/engine/__init__.py-254-    without separate encoding step.
vllm/v1/engine/__init__.py-255-    """
vllm/v1/engine/__init__.py-256-
vllm/v1/engine/__init__.py-257-    ADD = b"\x00"
vllm/v1/engine/__init__.py-258-    ABORT = b"\x01"
vllm/v1/engine/__init__.py-259-    START_DP_WAVE = b"\x02"
vllm/v1/engine/__init__.py-260-    UTILITY = b"\x03"
vllm/v1/engine/__init__.py-261-    # Sentinel used within EngineCoreProc.
vllm/v1/engine/__init__.py-262-    EXECUTOR_FAILED = b"\x04"
vllm/v1/engine/__init__.py-263-    # Sentinel to wake up input_queue.get() during shutdown.
vllm/v1/engine/__init__.py-264-    WAKEUP = b"\x05"
vllm/v1/engine/__init__.py-265-
vllm/v1/engine/__init__.py-266-
vllm/v1/engine/__init__.py-267-class ReconfigureDistributedRequest(msgspec.Struct):
vllm/v1/engine/__init__.py-268-    new_data_parallel_size: int
vllm/v1/engine/__init__.py-269-    new_data_parallel_rank: int
vllm/v1/engine/__init__.py-270-    new_data_parallel_rank_local: int
vllm/v1/engine/__init__.py-271-    new_data_parallel_master_ip: str

## 2. RequestBlockHasher 调用形状

## 3. BlockPool 关键方法
199:    def get_cached_block(
226:    def cache_full_blocks(
542:    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
597:    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
614:    def free_blocks(self, ordered_blocks: Iterable[KVCacheBlock]) -> None:
656:    def reset_prefix_cache(self) -> bool:

## 4. KVCacheBlock 哈希字段
57:def make_block_hash_with_group_id(
58:    block_hash: BlockHash, group_id: int
66:    return BlockHashWithGroupId(block_hash + group_id.to_bytes(4, "big", signed=False))
69:def get_block_hash(key: BlockHashWithGroupId) -> BlockHash:
79:def maybe_convert_block_hash(hash_bytes: BlockHash) -> ExternalBlockHash:
127:    _block_hash: BlockHashWithGroupId | None = None
128:    # Number of prefix tokens covered by _block_hash. For full blocks this is
130:    _block_hash_num_tokens: int | None = None
141:    def block_hash(self) -> BlockHashWithGroupId | None:
142:        return self._block_hash
145:    def block_hash_num_tokens(self) -> int | None:
146:        return self._block_hash_num_tokens
148:    def set_block_hash(
150:        block_hash: BlockHashWithGroupId,
153:        assert self.block_hash is None and self._block_hash_num_tokens is None, (

## 5. EngineCore 关键方法（0.25 结构）
99:    def __init__(
228:        self._idle_state_callbacks: list[Callable] = []
350:    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
510:    def post_step(self, model_executed: bool) -> None:
903:    def __init__(
915:        self.input_queue = queue.Queue[tuple[EngineCoreRequestType, Any]]()
917:        executor_fail_callback = lambda: self.input_queue.put_nowait(
958:            self.process_input_queue_block = True
1154:    def run_engine_core(*args, dp_rank: int = 0, local_dp_rank: int = 0, **kwargs):
1205:                # Wakes up idle engine via input_queue when shutdown is requested
1207:                # while it is holding the non-reentrant input_queue.mutex
1208:                engine_core.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, None))
1259:    def run_busy_loop(self):
1263:            self._process_input_queue()
1269:    def _process_input_queue(self):
1275:            self._notify_idle_state_callbacks()
1276:            if self.input_queue.empty():
1277:                # Drain aborts queue; all aborts are also processed via input_queue.
1283:            block = self.process_input_queue_block
1285:                req = self.input_queue.get(block=block)
1296:        while not self.input_queue.empty():
1297:            req = self.input_queue.get_nowait()
1319:    def _notify_idle_state_callbacks(self) -> None:
1320:        while self._idle_state_callbacks:
1321:            callback = self._idle_state_callbacks.pop()
1587:                    self.input_queue.put_nowait((request_type, request))
1704:        self._idle_state_callbacks.append(partial(engine_idle_callback, future=future))
1749:    def __init__(
1925:    def run_busy_loop(self):
1931:            self._process_input_queue()
1940:                    self.process_input_queue_block = True
2047:        self.process_input_queue_block = False
2117:        self.process_input_queue_block = False
2125:    def __init__(
2236:    def run(self):
2255:    def __init__(
2278:    def __init__(

## 6. 插件入口组（general_plugins 在 0.25 的名字）

## 7. build_app / 路由结构
vllm/entrypoints/openai/api_server.py:157:def build_app(
279:        app.middleware("http")(log_response)
287:            app.middleware("http")(imported)

## 8. ChatCompletionRequest（protocol）
grep: vllm/protocol.py: No such file or directory
grep: vllm/protocol.py: No such file or directory

## 9. serving_chat 扩展点
grep: vllm/entrypoints/openai/serving_chat.py: No such file or directory

## 10. config.py 扩展点
grep: vllm/config.py: No such file or directory
414:class EngineArgs:

## 11. vllm-ascend NPUWorker
75:from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
89:class NPUWorker(WorkerBase):
146:        self.sleep_wakeup_manager = SleepWakeupManager(vllm_config, self, lambda: getattr(self, "model_runner", None))
160:        self.use_v2_model_runner = self.vllm_config.use_v2_model_runner
217:            model = self.model_runner.model
249:        model = self.model_runner.model
314:            model = self.model_runner.model
327:        model = self.model_runner.model
366:            model = self.model_runner.model
383:        if model_runner := getattr(self, "model_runner", None):
384:            shutdown_fn = getattr(model_runner, "shutdown", None)
496:    def init_device(self):
505:        if self.use_v2_model_runner:
507:            from vllm_ascend.worker.v2.model_runner import NPUModelRunner as NPUModelRunnerV2
509:            self.model_runner = NPUModelRunnerV2(self.vllm_config, self.device)
511:            self.model_runner = NPUModelRunner(self.vllm_config, self.device)
532:            self.model_runner.profile_run()
550:            weights_memory=int(self.model_runner.model_memory_usage),
552:            self.model_runner.profile_run()
625:        output = self.model_runner.execute_model(scheduler_output, intermediate_tensors)

## 12. vllm-ascend kv_caches 布局（attn_utils / 子页展开）
vllm_ascend/worker/model_runner_v1.py:501:            kernel_block_sizes=[[self.cache_config.block_size]],
vllm_ascend/worker/model_runner_v1.py:3598:            block_size = (self.kernel_block_sizes[0] if isinstance(
vllm_ascend/worker/model_runner_v1.py:3599:                self.kernel_block_sizes, list) else self.kernel_block_sizes)
vllm_ascend/worker/model_runner_v1.py:4188:                    if hasattr(attn_backend, "get_supported_kernel_block_sizes") and self.use_hybrid_blocks:
vllm_ascend/worker/model_runner_v1.py:4189:                        block_size = attn_backend.get_supported_kernel_block_sizes()[0]
vllm_ascend/worker/model_runner_v1.py:4331:        # Generate kernel_block_sizes that matches each block_size
vllm_ascend/worker/model_runner_v1.py:4335:        self.kernel_block_sizes = []
vllm_ascend/worker/model_runner_v1.py:4354:                self.kernel_block_sizes.append([selected_kernel_size])
vllm_ascend/worker/model_runner_v1.py:4358:                # NOTE: set kernel_block_sizes to 0 to disable slotmapping computation
vllm_ascend/worker/model_runner_v1.py:4360:                # to kernel_block_sizes[0]
__init__.py
block_table.py
dcp_utils.py
encoder_acl_graph.py
model_runner_v1.py
npu_input_batch.py
utils.py
v2
worker.py

## 13. collective_rpc 派发（MultiprocExecutor）
vllm/v1/executor/abstract.py:153:    def collective_rpc(
vllm/v1/executor/abstract.py:188:    def collective_rpc(
vllm/v1/executor/abstract.py:199:    def collective_rpc(
vllm/v1/executor/multiproc_executor.py:340:    def collective_rpc(  # type: ignore[override]
vllm/v1/executor/ray_executor.py:470:    def collective_rpc(  # type: ignore[override]

## 14. RESET_PREFIX_CACHE / COLLECTIVE_RPC 的引擎侧处理（CACHE_EDIT 消息的样板）
