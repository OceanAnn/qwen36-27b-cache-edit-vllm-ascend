# SPDX-License-Identifier: Apache-2.0
"""check_model_constants：手术常量 vs 模型 config/张量布局校验
（第六点 fail-closed 判据，纯函数）。"""
from types import SimpleNamespace

from cache_edit_plugin.compat import MODEL_CONSTANTS, check_model_constants


def _hf(theta=1e7):
    return SimpleNamespace(rope_theta=theta)


def _layout(sub_pages=12, kernel_page=128, head_dim=256):
    return {"kv_caches": [
        {"shape": [444 * sub_pages, kernel_page, 1, head_dim],
         "dtype": "torch.bfloat16", "count": 16, "names": ["3", "7"]},
        {"shape": [444, 3, 2560], "dtype": "torch.bfloat16",
         "count": 48, "names": ["0"]},
        {"shape": [444, sub_pages, 128, 128], "dtype": "torch.float32",
         "count": 48, "names": ["1"]},
    ]}


def test_supported_model_passes():
    ok, detail = check_model_constants(_hf(), _layout(), 1536)
    assert ok, detail
    assert detail == "ok"


def test_rope_theta_mismatch_fails():
    ok, detail = check_model_constants(_hf(theta=5e6), _layout(), 1536)
    assert not ok
    assert "rope_theta" in detail


def test_block_size_mismatch_fails():
    # 例：Qwen3-32B 全注意力块大小 16 → 拒绝
    ok, detail = check_model_constants(_hf(), _layout(), 16)
    assert not ok
    assert "block_size" in detail


def test_sub_pages_mismatch_fails():
    ok, detail = check_model_constants(_hf(), _layout(sub_pages=8), 1536)
    assert not ok
    assert "sub_pages" in detail


def test_missing_hf_config_skips_theta():
    ok, detail = check_model_constants(None, _layout(), 1536)
    assert ok, detail


def test_nested_text_config_theta():
    hf = SimpleNamespace(text_config=SimpleNamespace(rope_theta=1e7))
    ok, _ = check_model_constants(hf, _layout(), 1536)
    assert ok
    hf_bad = SimpleNamespace(text_config=SimpleNamespace(rope_theta=1e6))
    ok, detail = check_model_constants(hf_bad, _layout(), 1536)
    assert not ok


def test_model_constants_single_source():
    # 常量自洽：sub_pages × kernel_page == 1536（Qwen3.6 mamba 对齐块）
    assert MODEL_CONSTANTS["sub_pages"] * MODEL_CONSTANTS["kernel_page"] == 1536
    assert MODEL_CONSTANTS["rotary_dim"] < MODEL_CONSTANTS["head_dim"]
