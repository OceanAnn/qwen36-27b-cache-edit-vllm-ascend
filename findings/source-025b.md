# 0.25 源码情报 II（2026-10-25 17:39:03）

## 1. 插件组机制（0.25 是否还有 general_plugins）
vllm/v1/worker/worker_base.py
vllm/v1/engine/core.py
vllm/engine/arg_utils.py
vllm/device_allocator/sleep_mode_backend.py
vllm/kernels/oink_ops.py
vllm/plugins/__init__.py:14:DEFAULT_PLUGINS_GROUP = "vllm.general_plugins"
vllm/plugins/__init__.py:69:def load_general_plugins():
__init__.py
__pycache__
io_processors
lora_resolvers

## 2. UTILITY 请求定义与处理
260:    UTILITY = b"\x03"

## 3. EngineCoreProc 侧 UTILITY 分发
1386:        elif request_type == EngineCoreRequestType.UTILITY:

## 4. 客户端侧 UTILITY 发送（collective_rpc/reset 样板）
152:    def reset_prefix_cache(
195:    def collective_rpc(
229:    async def reset_prefix_cache_async(
266:    async def collective_rpc_async(
314:    def reset_prefix_cache(
356:    def collective_rpc(
879:        self._send_input(EngineCoreRequestType.UTILITY, (0, call_id, method, args))
901:    def reset_prefix_cache(
935:    def collective_rpc(
1111:            EngineCoreRequestType.UTILITY.value,
1149:    async def reset_prefix_cache_async(
1188:    async def collective_rpc_async(

## 5. RequestBlockHasher 的位置
vllm/v1/core/kv_cache_utils.py

## 6. hasher 的 __call__ 形状（垫片字段核对）
vllm/v1/core/block_pool.py
vllm/v1/core/sched/output.py
vllm/v1/core/sched/scheduler.py
vllm/v1/core/sched/__pycache__/scheduler.cpython-312.pyc
vllm/v1/core/sched/__pycache__/output.cpython-312.pyc

## 7. OpenAI API 层新布局
__init__.py
__pycache__
api_server.py
chat_completion
cli_args.py
completion
dp_supervisor.py
engine
models
parser
responses
run_batch.py
__init__.py
__pycache__
anthropic
chat_utils.py
cli
generate
grpc_server.py
launcher.py
llm.py
mcp
offline_utils.py
openai
pooling
scale_out
serve

## 8. ChatCompletionRequest 位置与结构尾部（加字段处）
vllm/entrypoints/openai/chat_completion/protocol.py

## 9. serving_chat 位置
vllm/entrypoints/openai/chat_completion/batch_serving.py
vllm/entrypoints/openai/chat_completion/serving.py

## 10. config 位置与 CacheEdit 扩展点
__init__.py
__pycache__
attention.py
cache.py
compilation.py
device.py
diffusion.py
ec_transfer.py
kernel.py
kv_events.py
kv_transfer.py
load.py
lora.py
mamba.py
model.py
model_arch.py
multimodal.py
observability.py
offload.py
parallel.py
config.py 已移走
vllm/engine/arg_utils.py

## 11. KVCacheBlock.reset_hash 是否还在
148:    def set_block_hash(
159:    def reset_hash(self):

## 12. EngineCore（in-proc）构造与 UTILITY/杂项处理
    def __init__(
        self,
        vllm_config: VllmConfig,
        executor_class: type[Executor],
        log_stats: bool,
        executor_fail_callback: Callable | None = None,
        include_finished_set: bool = False,
    ):
        # plugins need to be loaded at the engine/scheduler level too
        from vllm.plugins import load_general_plugins

        load_general_plugins()

        self.vllm_config = vllm_config
        if not vllm_config.parallel_config.data_parallel_rank_local:
            logger.info(
                "Initializing a V1 LLM engine (v%s) with config: %s",
                VLLM_VERSION,
                vllm_config,
            )

        self.log_stats = log_stats

        # Setup Model.
        self.model_executor = executor_class(vllm_config)
        if executor_fail_callback is not None:
            self.model_executor.register_failure_callback(executor_fail_callback)

        self.available_gpu_memory_for_kv_cache = -1

        if envs.VLLM_ELASTIC_EP_SCALE_UP_LAUNCH:
            self._eep_scale_up_before_kv_init()

        # Setup KV Caches and update CacheConfig after profiling.
        kv_cache_config = self._initialize_kv_caches(vllm_config)
        self.structured_output_manager = StructuredOutputManager(vllm_config)

        # Setup scheduler.
        Scheduler = vllm_config.scheduler_config.get_scheduler_cls()

        if len(kv_cache_config.kv_cache_groups) == 0:  # noqa: SIM102
            # Encoder models without KV cache don't support

## 13. core_client UTILITY 发送完整样板
276:class InprocClient(EngineCoreClient):
