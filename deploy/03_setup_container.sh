#!/bin/bash
# 容器创建（宿主机执行）：cache-edit-dev @ 910B3, 镜像 0.25.1rc-openeuler
# 用法: bash 03_setup_container.sh
set -e

IMAGE="quay.nju.edu.cn/ascend/vllm-ascend:nightly-releases-v0.25.1rc-openeuler"
NAME="cache-edit-dev"

if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
    echo "container $NAME already exists (state: $(docker inspect -f '{{.State.Status}}' $NAME))"
    exit 0
fi

DEV_ARGS=""
for d in /dev/davinci0 /dev/davinci1 /dev/davinci2 /dev/davinci3 \
         /dev/davinci4 /dev/davinci5 /dev/davinci6 /dev/davinci7 \
         /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do
    DEV_ARGS="$DEV_ARGS --device=$d"
done

docker run -itd \
  --name "$NAME" \
  --shm-size 200g \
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
  -v /mnt/weights:/models:ro \
  -v /root/cache-edit-invasive:/workspace \
  "$IMAGE" \
  /bin/bash

echo "=== container started ==="
docker ps --filter name="$NAME"
echo "=== verify NPU inside ==="
docker exec "$NAME" npu-smi info 2>&1 | head -8
echo "=== versions inside ==="
docker exec "$NAME" bash -lc 'pip list 2>/dev/null | grep -Ei "^(vllm|vllm-ascend|torch|torch-npu|torch_npu) " ; python -c "import vllm_ascend, vllm; print(\"vllm-ascend\", vllm_ascend.__version__); print(\"vllm\", vllm.__version__)" 2>&1'
