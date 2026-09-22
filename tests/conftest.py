# SPDX-License-Identifier: Apache-2.0
"""单测公共：把项目根（插件包 + 测试工具脚本）加入 sys.path。

全部单测只依赖 stdlib —— 任何机器（无 NPU/torch/vllm）可跑：
    python -m pytest tests/
"""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# 隔离模块级副作用：session_state/serving 在 import 时按该环境变量建
# WAL 目录，缺省 /tmp/... 会污染开发机
os.environ.setdefault("CACHE_EDIT_STATE_DIR",
                      tempfile.mkdtemp(prefix="cache_edit_test_state_"))
