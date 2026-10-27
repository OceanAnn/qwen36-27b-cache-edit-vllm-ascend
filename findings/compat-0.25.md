# compat 探测（2026-10-25 17:45:37，镜像 nightly-releases-v0.25.1rc-openeuler）

## /v1/cache/edit/health
```json
{"ok":true,"engine_core":"up","block_size":1536,"workers":[{"rank":0,"kv_caches_type":"list","kv_caches":[{"shape":[1575,3,2560],"dtype":"torch.bfloat16","count":48,"names":["0[0]","1[0]","2[0]","4[0]"]},{"shape":[1575,12,128,128],"dtype":"torch.float32","count":48,"names":["0[1]","1[1]","2[1]","4[1]"]},{"shape":[18900,128,1,256],"dtype":"torch.bfloat16","count":32,"names":["3[0]","3[1]","7[0]","7[1]"]}]},{"rank":1,"kv_caches_type":"list","kv_caches":[{"shape":[1575,3,2560],"dtype":"torch.bfloat16","count":48,"names":["0[0]","1[0]","2[0]","4[0]"]},{"shape":[1575,12,128,128],"dtype":"torch.float32","count":48,"names":["0[1]","1[1]","2[1]","4[1]"]},{"shape":[18900,128,1,256],"dtype":"torch.bfloat16","count":32,"names":["3[0]","3[1]","7[0]","7[1]"]}]},{"rank":2,"kv_caches_type":"list","kv_caches":[{"shape":[1575,3,2560],"dtype":"torch.bfloat16","count":48,"names":["0[0]","1[0]","2[0]","4[0]"]},{"shape":[1575,12,128,128],"dtype":"torch.float32","count":48,"names":["0[1]","1[1]","2[1]","4[1]"]},{"shape":[18900,128,1,256],"dtype":"torch.bfloat16","count":32,"names":["3[0]","3[1]","7[0]","7[1]"]}]},{"rank":3,"kv_caches_type":"list","kv_caches":[{"shape":[1575,3,2560],"dtype":"torch.bfloat16","count":48,"names":["0[0]","1[0]","2[0]","4[0]"]},{"shape":[1575,12,128,128],"dtype":"torch.float32","count":48,"names":["0[1]","1[1]","2[1]","4[1]"]},{"shape":[18900,128,1,256],"dtype":"torch.bfloat16","count":32,"names":["3[0]","3[1]","7[0]","7[1]"]}]}],"rpc_port":25890,"sessions":0,"tombstone_template":"[tool_result {ref} 已删除，数据不可用]\n","tombstone_summary_template":"[tool_result {ref} 已删除 | 摘要: {summary}] 以上为该查询结果删除时保留的要点；其余明细字段已不可用。如回答需要摘要之外的数据，请重新调用上方对应的 tool_call 获取最新结果，不要凭印象推断。\n","lazy_delete_threshold":0,"compat":{"vllm_version":"0.25.1","ascend_version":"unknown","points":{"hasher_shim":{"status":"ok"},"block_pool":{"status":"ok"},"block_hash":{"status":"ok"},"engine_core":{"status":"ok"},"npu_worker":{"status":"ok"}},"ok":true}}
```

## 启动日志中的 compat probe（每进程）
```
[cache-edit-plugin] compat probe (pid=2143):
vllm=0.25.1 vllm-ascend=unknown
  [ok] hasher_shim
  [ok] block_pool
  [ok] block_hash
  [ok] engine_core
  [ok] npu_worker
[cache-edit-plugin] NPUWorker patched (pid=2143)
INFO 10-25 17:37:10 [__init__.py:112] Registered model loader `<class 'vllm_ascend.model_loader.netloader.netloader.ModelNetLoaderElastic'>` with load format `netloader`
INFO 10-25 17:37:10 [__init__.py:112] Registered model loader `<class 'vllm_ascend.model_loader.rfork.rfork_loader.RForkModelLoader'>` with load format `rfork`
(APIServer pid=2143) INFO 10-25 17:37:10 [api_utils.py:339] 
(APIServer pid=2143) INFO 10-25 17:37:10 [api_utils.py:339]        █     █     █▄   ▄█
(APIServer pid=2143) INFO 10-25 17:37:10 [api_utils.py:339]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.25.1
--
(EngineCore pid=2190) [cache-edit-plugin] compat probe (pid=2190):
(EngineCore pid=2190) vllm=0.25.1 vllm-ascend=unknown
(EngineCore pid=2190)   [ok] hasher_shim
(EngineCore pid=2190)   [ok] block_pool
(EngineCore pid=2190)   [ok] block_hash
(EngineCore pid=2190)   [ok] engine_core
(EngineCore pid=2190)   [ok] npu_worker
(EngineCore pid=2190) [cache-edit-plugin] NPUWorker patched (pid=2190)
(EngineCore pid=2190) INFO 10-25 17:37:57 [__init__.py:112] Registered model loader `<class 'vllm_ascend.model_loader.netloader.netloader.ModelNetLoaderElastic'>` with load format `netloader`
(EngineCore pid=2190) INFO 10-25 17:37:57 [__init__.py:112] Registered model loader `<class 'vllm_ascend.model_loader.rfork.rfork_loader.RForkModelLoader'>` with load format `rfork`
(EngineCore pid=2190) INFO 10-25 17:37:57 [core.py:114] Initializing a V1 LLM engine (v0.25.1) with config: model='/models/Qwen3.6-27B', speculative_config=None, tokenizer='/models/Qwen3.6-27B', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=True, dtype=torch.bfloat16, max_seq_len=32768, download_dir=None, load_format=auto, tensor_parallel_size=4, pipeline_parallel_size=1, data_parallel_size=1, decode_context_parallel_size=1, dcp_comm_backend=ag_rs, disable_custom_all_reduce=True, quantization=None, quantization_config=None, enforce_eager=False, enable_return_routed_experts=False, kv_cache_dtype=auto, device_config=npu, structured_outputs_config=StructuredOutputsConfig(backend='auto', disable_any_whitespace=False, disable_additional_properties=False, reasoning_parser='', reasoning_parser_plugin='', enable_in_reasoning=False), observability_config=ObservabilityConfig(show_hidden_metrics_for_version=None, otlp_traces_endpoint=None, collect_detailed_traces=None, kv_cache_metrics=False, kv_cache_metrics_sample=0.01, cudagraph_metrics=False, enable_layerwise_nvtx_tracing=False, enable_mfu_metrics=False, enable_mm_processor_stats=False, enable_logging_iteration_details=False, jit_monitor_mode='warn', jit_monitor_verbose=False), seed=0, served_model_name=qwen36-27b, enable_prefix_caching=True, enable_chunked_prefill=True, pooler_config=None, compilation_config={'mode': <CompilationMode.VLLM_COMPILE: 3>, 'debug_dump_path': None, 'cache_dir': '', 'compile_cache_save_format': 'binary', 'backend': 'vllm_ascend.compilation.compiler_interface.AscendCompiler', 'custom_ops': ['all'], 'ir_enable_torch_wrap': False, 'splitting_ops': ['vllm::unified_attention_with_output', 'vllm::unified_mla_attention_with_output', 'vllm::mamba_mixer2', 'vllm::mamba_mixer', 'vllm::short_conv', 'vllm::linear_attention', 'vllm::plamo2_mamba_mixer', 'vllm::qwen_gdn_attention_core', 'vllm::gdn_attention_core_xpu', 'vllm::olmo_hybrid_gdn_full_forward', 'vllm::kda_attention', 'vllm::sparse_attn_indexer', 'vllm::rocm_aiter_sparse_attn_indexer', 'vllm::deepseek_v4_attention', 'vllm::hpc_rope_norm_forward', 'vllm::unified_kv_cache_update', 'vllm::unified_mla_kv_cache_update', 'vllm::mla_forward', 'vllm::dsa_forward'], 'compile_mm_encoder': False, 'cudagraph_mm_encoder': False, 'encoder_cudagraph_token_budgets': [], 'encoder_cudagraph_max_vision_items_per_batch': 0, 'encoder_cudagraph_max_frames_per_batch': None, 'compile_sizes': [], 'compile_ranges_endpoints': [2048], 'inductor_compile_config': {'enable_auto_functionalized_v2': False, 'size_asserts': False, 'alignment_asserts': False, 'scalar_asserts': False, 'combo_kernels': True, 'benchmark_combo_kernel': True}, 'inductor_passes': {}, 'cudagraph_mode': <CUDAGraphMode.FULL_AND_PIECEWISE: (2, 1)>, 'cudagraph_num_of_warmups': 1, 'cudagraph_capture_sizes': [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160, 168, 176, 184, 192, 200, 208, 216, 224, 232, 240, 248, 256], 'cudagraph_copy_inputs': False, 'cudagraph_specialize_lora': True, 'use_inductor_graph_partition': False, 'pass_config': {'fuse_norm_quant': True, 'fuse_act_quant': True, 'fuse_attn_quant': False, 'enable_sp': False, 'fuse_gemm_comms': False, 'fuse_allreduce_rms': False, 'fuse_rope_kvcache_cat_mla': False, 'fuse_act_padding': False}, 'max_cudagraph_capture_size': 256, 'dynamic_shapes_config': {'type': <DynamicShapesType.BACKED: 'backed'>, 'evaluate_guards': False, 'assume_32_bit_indexing': False}, 'local_cache_dir': None, 'fast_moe_cold_start': True, 'static_all_moe_layers': []}, kernel_config=KernelConfig(ir_op_priority=IrOpPriorityConfig(rms_norm=['native'], fused_add_rms_norm=['native']), enable_flashinfer_autotune=True, enable_cutedsl_warmup=True, moe_backend='auto', linear_backend='auto')
(EngineCore pid=2190) INFO 10-25 17:37:57 [multiproc_executor.py:140] DP group leader: node_rank=0, node_rank_within_dp=0, master_addr=127.0.0.1, mq_connect_ip=172.28.1.220 (local), world_size=4, local_world_size=4
INFO 10-25 17:38:06 [__init__.py:44] Available plugins for group vllm.platform_plugins:
--
[cache-edit-plugin] compat probe (pid=2237):
vllm=0.25.1 vllm-ascend=unknown
  [ok] hasher_shim
  [ok] block_pool
  [ok] block_hash
  [ok] engine_core
  [ok] npu_worker
[cache-edit-plugin] compat probe (pid=2236):
vllm=0.25.1 vllm-ascend=unknown
  [ok] hasher_shim
  [ok] block_pool
  [ok] block_hash
  [ok] engine_core
  [ok] npu_worker
[cache-edit-plugin] compat probe (pid=2234):
vllm=0.25.1 vllm-ascend=unknown
  [ok] hasher_shim
  [ok] block_pool
  [ok] block_hash
  [ok] engine_core
  [ok] npu_worker
[cache-edit-plugin] compat probe (pid=2235):
vllm=0.25.1 vllm-ascend=unknown
  [ok] hasher_shim
  [ok] block_pool
  [ok] block_hash
  [ok] engine_core
  [ok] npu_worker
[cache-edit-plugin] NPUWorker patched (pid=2237)
INFO 10-25 17:38:19 [__init__.py:112] Registered model loader `<class 'vllm_ascend.model_loader.netloader.netloader.ModelNetLoaderElastic'>` with load format `netloader`
INFO 10-25 17:38:19 [__init__.py:112] Registered model loader `<class 'vllm_ascend.model_loader.rfork.rfork_loader.RForkModelLoader'>` with load format `rfork`
[cache-edit-plugin] NPUWorker patched (pid=2234)
INFO 10-25 17:38:20 [__init__.py:112] Registered model loader `<class 'vllm_ascend.model_loader.netloader.netloader.ModelNetLoaderElastic'>` with load format `netloader`
INFO 10-25 17:38:20 [__init__.py:112] Registered model loader `<class 'vllm_ascend.model_loader.rfork.rfork_loader.RForkModelLoader'>` with load format `rfork`
```

## serving/core 挂载状态
```
[cache-edit-plugin] compat probe (pid=2143):
[cache-edit-plugin] NPUWorker patched (pid=2143)
(EngineCore pid=2190) [cache-edit-plugin] compat probe (pid=2190):
(EngineCore pid=2190) [cache-edit-plugin] NPUWorker patched (pid=2190)
[cache-edit-plugin] compat probe (pid=2237):
[cache-edit-plugin] compat probe (pid=2236):
[cache-edit-plugin] compat probe (pid=2234):
[cache-edit-plugin] compat probe (pid=2235):
[cache-edit-plugin] NPUWorker patched (pid=2237)
[cache-edit-plugin] NPUWorker patched (pid=2234)
[cache-edit-plugin] NPUWorker patched (pid=2236)
[cache-edit-plugin] NPUWorker patched (pid=2235)
(EngineCore pid=2190) [cache-edit-core] command channel on tcp://127.0.0.1:25890 (pid=2190)
(APIServer pid=2143) [cache-edit-serve] router + chat middleware attached via vllm.entrypoints.openai.api_server (rpc tcp://127.0.0.1:25890)
```
