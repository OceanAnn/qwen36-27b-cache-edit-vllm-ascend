#!/bin/bash
# B4 机（20002）单实例验证环境搭建：容器 + vllm-workspace 中继复刻。
# 宿主机执行：bash /home/cache-edit-invasive/invasive-cache-edit/deploy/03b_setup_b4_env.sh
# 前置：镜像已 pull（quay.nju.edu.cn/...:nightly-releases-v0.25.1rc-openeuler）；
#       /home/cache-edit-invasive/{vws-relay.tar.gz,sitepkg-editable.tar.gz} 已就位。
set -e

IMAGE="quay.nju.edu.cn/ascend/vllm-ascend:nightly-releases-v0.25.1rc-openeuler"
NAME="cache-edit-dev"
WS=/home/cache-edit-invasive

if ! docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
    DEV_ARGS=""
    for d in /dev/davinci0 /dev/davinci1 /dev/davinci2 /dev/davinci3 \
             /dev/davinci4 /dev/davinci5 /dev/davinci6 /dev/davinci7 \
             /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do
        DEV_ARGS="$DEV_ARGS --device=$d"
    done
    docker run -itd \
      --name "$NAME" \
      --shm-size 100g \
      --privileged \
      --net=host \
      --cap-add=SYS_RESOURCE \
      --cap-add=IPC_LOCK \
      $DEV_ARGS \
      -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
      -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
      -v /usr/local/dcmi:/usr/local/dcmi \
      -v /etc/localtime:/etc/localtime \
      -v /etc/ascend_install.info:/etc/ascend_install.info \
      -v /etc/hccn.conf:/etc/hccn.conf \
      -v /var/log/npu:/var/log/npu \
      -v /home/models:/models:ro \
      -v "$WS":/workspace \
      "$IMAGE" \
      /bin/bash
    echo "=== container started ==="
else
    echo "container $NAME already exists"
fi

# ---- vllm-workspace 复刻（10007 中继包：源码树 + editable 三件套）----
docker exec "$NAME" bash -c '
set -e
if [ ! -d /vllm-workspace/vllm ]; then
    tar xzf /workspace/vws-relay.tar.gz -C /
fi
SP=/usr/local/python3.12.13/lib/python3.12/site-packages
# 镜像内置的常规安装会让 site-packages/vllm 优先于 .pth 路径——先移除
for d in vllm vllm_ascend; do
    [ -d "$SP/$d" ] && rm -rf "$SP/$d" && echo "removed baked-in $SP/$d"
done
ls -d "$SP"/vllm*.dist-info 2>/dev/null | while read -r di; do
    case "$di" in
        *vllm-0.25.1+empty*|*vllm_ascend-0.25.1rc2.dev2*) ;;
        *) rm -rf "$di" && echo "removed baked-in $di" ;;
    esac
done
tar xzf /workspace/sitepkg-editable.tar.gz -C "$SP"
echo "=== import 落点验证 ==="
python -c "import vllm, vllm_ascend; print(\"vllm ->\", vllm.__file__); print(\"vllm_ascend ->\", vllm_ascend.__file__)"
cd /vllm-workspace/vllm && git log --oneline -1
cd /vllm-workspace/vllm-ascend && git log --oneline -1
'
