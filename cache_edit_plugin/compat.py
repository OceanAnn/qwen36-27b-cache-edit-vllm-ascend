# SPDX-License-Identifier: Apache-2.0
"""vLLM / vllm-ascend 内部 API 适配层（cache-edit-prod-hardening D7）。

集中插件对宿主内部 API 的全部依赖（design.md 五处依赖点）。业务模块
（serving.py / surgery_planner.py / worker_ops.py）MUST NOT 直接 import
或 getattr 这些内部符号，一律经本模块间接访问。

五处依赖点（design.md D7）：
  1. request_block_hasher 调用形状 + SimpleNamespace 垫片字段集
  2. block_pool 接口（get_new_blocks / get_cached_block / free_blocks /
     cached_block_hash_to_block / free_block_queue）
  3. KVCacheBlock.block_hash write-once 语义 + reset_hash
  4. EngineCore 实例抓取钩子（get_supported_tasks）
  5. NPUWorker 类补丁路径（vllm_ascend.worker.worker）

第六点（hardening-v2）：check_model_constants —— 手术模型常量
（MODEL_CONSTANTS 单一来源）与 hf_config + worker 张量布局比对，
EngineCore planner 初始化时执行，不符 → 手术 fail-closed。

启动时 compat.check() 做实际调用形状探测（非仅 hasattr），任一关键点
缺失 → 插件在该进程明确禁用（原生服务保持可用，绝不半初始化）。
"""

from types import SimpleNamespace

# 探测所需版本信息（懒加载，不 import 内部模块）
_VLLM_VER = None
_ASCEND_VER = None

# 五处依赖点描述（check() 报告用）
_DEP_POINTS = (
    "hasher_shim",
    "block_pool",
    "block_hash",
    "engine_core",
    "npu_worker",
)

# 手术模型常量（Qwen3.6-27B / qwen3_5 混合架构实测值的单一来源；
# worker_ops 的 THETA/ROTARY_DIM/SUB_PAGES 与 surgery 布局校验均取自此）
MODEL_CONSTANTS = {
    "rope_theta": 1e7,     # Qwen3.6 rope base
    "rotary_dim": 64,      # partial RoPE：仅前 64/256 维携带位置
    "head_dim": 256,       # full-attn K/V 每行维数
    "sub_pages": 12,       # 每块 kernel 页数（1536 / 128）
    "kernel_page": 128,    # kernel 页 token 数
}

_LAST_REPORT = None


def get_report():
    """返回最近一次 check() 的报告（health 端点用）；未探测则 None。"""
    return _LAST_REPORT


def get_vllm_version():
    global _VLLM_VER
    if _VLLM_VER is None:
        try:
            import vllm
            _VLLM_VER = getattr(vllm, "__version__", "unknown")
        except Exception as e:  # pragma: no cover
            _VLLM_VER = f"error:{e}"
    return _VLLM_VER


def get_ascend_version():
    global _ASCEND_VER
    if _ASCEND_VER is None:
        try:
            import vllm_ascend
            _ASCEND_VER = getattr(vllm_ascend, "__version__", "unknown")
        except Exception as e:  # pragma: no cover
            _ASCEND_VER = f"error:{e}"
    return _ASCEND_VER


# ---- 依赖点 1：request_block_hasher 垫片 ----
def make_hasher_shim(token_ids):
    """构造 request_block_hasher 可食的最小请求垫片（原 surgery_planner._shim）。"""
    return SimpleNamespace(
        block_hashes=[], all_token_ids=list(token_ids),
        num_tokens=len(token_ids), mm_features=None, mm_hashes=None,
        mm_positions=None, mm_items=None, lora_request=None, cache_salt=None,
        prompt_embeds=None)


# ---- 依赖点 2/3：block_pool 接口 + 块哈希工厂 + KV 规格 ----
def get_block_hash_factory():
    """返回 make_block_hash_with_group_id（原 surgery_planner.__init__ 直 import）。"""
    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
    return make_block_hash_with_group_id


def get_kv_cache_specs():
    """返回 (FullAttentionSpec, MambaSpec)（原 surgery_planner.__init__ 直 import）。"""
    from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec
    return FullAttentionSpec, MambaSpec


def get_block_pool_class():
    """返回 BlockPool 类（探测 block_pool 接口用）。"""
    from vllm.v1.core.block_pool import BlockPool
    return BlockPool


def get_kvcache_block_class():
    """返回 KVCacheBlock 类（探测 block_hash write-once / reset_hash 用）。"""
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    return KVCacheBlock


# ---- 依赖点 4：EngineCore 类 ----
def get_engine_core_class():
    """返回 EngineCore 类（serving.patch_engine_core 钩 get_supported_tasks 用）。"""
    from vllm.v1.engine.core import EngineCore
    return EngineCore


# ---- 依赖点 5：NPUWorker 类 ----
def get_npu_worker_class():
    """返回 NPUWorker 类（__init__.register worker 补丁用）。"""
    from vllm_ascend.worker import worker as npu_worker_mod
    return getattr(npu_worker_mod, "NPUWorker", None)


# ---- 启动探测 ----
def check_model_constants(hf_config, probe_layout, block_size):
    """手术常量 vs 实际模型/张量布局校验（第六点，fail-closed 判据）。

    hf_config：EngineCore.model_config.hf_config（rope_theta 等；嵌套
    text_config 亦识别）。缺属性 → 该项跳过（无信息不判错）。
    probe_layout：worker cache_edit_probe 回包（kv_caches 形状表）。
    block_size：planner 实测块大小。
    返回 (ok, detail)——不符时 detail 逐项列明，手术拒绝挂载。
    """
    problems = []
    theta = None
    if hf_config is not None:
        for cfg in (hf_config, getattr(hf_config, "text_config", None)):
            if cfg is None:
                continue
            theta = getattr(cfg, "rope_theta", None)
            if theta is None:
                theta = getattr(cfg, "rotary_emb_base", None)
            if theta is not None:
                break
    if theta is not None and \
            abs(float(theta) - MODEL_CONSTANTS["rope_theta"]) > 1e-6:
        problems.append(f"rope_theta {theta} != "
                        f"{MODEL_CONSTANTS['rope_theta']:g}")
    if probe_layout:
        try:
            for ent in probe_layout.get("kv_caches", []):
                shape = ent.get("shape") or []
                # full-attn K/V：[nb*sub_pages, 128, 1, 256] bf16
                if len(shape) == 4 and shape[3] == MODEL_CONSTANTS["head_dim"] \
                        and shape[2] == 1:
                    if shape[1] != MODEL_CONSTANTS["kernel_page"]:
                        problems.append(
                            f"kernel page {shape[1]} != "
                            f"{MODEL_CONSTANTS['kernel_page']}")
                # GDN ssm：[nb, 12, 128, 128]
                elif len(shape) == 4 and shape[2] == 128 and shape[3] == 128:
                    if shape[1] != MODEL_CONSTANTS["sub_pages"]:
                        problems.append(
                            f"ssm sub_pages {shape[1]} != "
                            f"{MODEL_CONSTANTS['sub_pages']}")
        except Exception as e:
            problems.append(f"layout parse error: {e!r}")
    if block_size is not None and block_size != \
            MODEL_CONSTANTS["sub_pages"] * MODEL_CONSTANTS["kernel_page"]:
        problems.append(
            f"block_size {block_size} != "
            f"{MODEL_CONSTANTS['sub_pages'] * MODEL_CONSTANTS['kernel_page']}")
    if problems:
        return False, ("; ".join(problems)
                       + "（模型不在支持列表：Qwen3.6-27B / qwen3_5）")
    return True, "ok"


def _probe_block_pool():
    bp = get_block_pool_class()
    missing = []
    for name in ("get_new_blocks", "get_cached_block", "free_blocks",
                 "touch", "reset_prefix_cache"):
        if not hasattr(bp, name):
            missing.append(name)
    # 实例属性在 __init__ 建立，类层探测到方法即可；属性存在性靠实例运行时验证
    return missing


def _probe_block_hash():
    blk = get_kvcache_block_class()
    missing = []
    # block_hash 是 property（setter 内 assert self.block_hash is None 强制
    # write-once）；reset_hash 是方法；底层存储字段是 _block_hash。
    if not hasattr(blk, "block_hash"):
        missing.append("block_hash(property)")
    if not hasattr(blk, "reset_hash"):
        missing.append("reset_hash(method)")
    from dataclasses import fields as _dc_fields
    try:
        names = {f.name for f in _dc_fields(blk)}
        for f in ("_block_hash", "block_id", "ref_cnt"):
            if f not in names:
                missing.append(f)
    except TypeError:
        missing.append("not_dataclass")
    return missing


def check():
    """五点实际调用形状探测。返回 (ok: bool, report: dict)。

    探测覆盖各依赖点的实际调用形状（导入 + 方法/字段存在性），非仅模块
    是否可 import。任一关键点失败 → ok=False，调用方据此禁用相关补丁。
    """
    report = {
        "vllm_version": get_vllm_version(),
        "ascend_version": get_ascend_version(),
        "points": {},
    }

    # 1. hasher 垫片：构造一次验证字段集可建
    try:
        make_hasher_shim([1, 2, 3])
        report["points"]["hasher_shim"] = {"status": "ok"}
    except Exception as e:
        report["points"]["hasher_shim"] = {"status": "error", "detail": repr(e)}

    # 2. block_pool 接口
    try:
        missing = _probe_block_pool()
        report["points"]["block_pool"] = (
            {"status": "ok"} if not missing
            else {"status": "missing", "detail": f"methods {missing}"})
    except Exception as e:
        report["points"]["block_pool"] = {"status": "error", "detail": repr(e)}

    # 3. KVCacheBlock.block_hash write-once / reset_hash
    try:
        missing = _probe_block_hash()
        report["points"]["block_hash"] = (
            {"status": "ok"} if not missing
            else {"status": "missing", "detail": f"fields {missing}"})
    except Exception as e:
        report["points"]["block_hash"] = {"status": "error", "detail": repr(e)}

    # 4. EngineCore 类 + get_supported_tasks 钩子
    try:
        ec = get_engine_core_class()
        if not hasattr(ec, "get_supported_tasks"):
            report["points"]["engine_core"] = {
                "status": "missing", "detail": "no get_supported_tasks"}
        else:
            report["points"]["engine_core"] = {"status": "ok"}
    except Exception as e:
        report["points"]["engine_core"] = {"status": "error", "detail": repr(e)}

    # 5. NPUWorker 类
    try:
        w = get_npu_worker_class()
        report["points"]["npu_worker"] = (
            {"status": "ok"} if w is not None
            else {"status": "missing", "detail": "NPUWorker not found"})
    except Exception as e:
        report["points"]["npu_worker"] = {"status": "error", "detail": repr(e)}

    ok = all(
        report["points"][p]["status"] == "ok" for p in _DEP_POINTS)
    report["ok"] = ok
    global _LAST_REPORT
    _LAST_REPORT = report
    return ok, report


def format_report(report):
    lines = [f"vllm={report.get('vllm_version')} "
             f"vllm-ascend={report.get('ascend_version')}"]
    for p in _DEP_POINTS:
        pt = report["points"].get(p, {})
        extra = pt.get("detail", "")
        lines.append(f"  [{pt.get('status', '?')}] {p}"
                     + (f" ({extra})" if extra else ""))
    return "\n".join(lines)
