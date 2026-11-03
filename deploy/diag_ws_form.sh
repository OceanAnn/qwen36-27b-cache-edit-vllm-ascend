#!/bin/bash
# vllm-workspace editable 安装形态探查（中继打包清单用）。
set -u
echo "== import 落点 =="
python - <<'EOF'
import vllm, vllm_ascend
print("vllm        ->", vllm.__file__)
print("vllm_ascend ->", vllm_ascend.__file__)
import sysconfig
sp = sysconfig.get_paths()["purelib"]
print("site-packages:", sp)
import os
print("editable/pth/egg-link 相关文件:")
for n in sorted(os.listdir(sp)):
    ln = n.lower()
    if ("editable" in ln or n.endswith(".pth") or n.endswith(".egg-link")
            or ln.startswith("vllm")):
        print("  ", n)
EOF
echo "== dist-info Location =="
pip show vllm vllm-ascend 2>/dev/null | grep -E "^(Name|Version|Location|Editable)"
