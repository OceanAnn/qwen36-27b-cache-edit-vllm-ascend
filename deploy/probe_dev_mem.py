import torch
import torch_npu


def snap(tag):
    for d in range(4):
        free, total = torch.npu.mem_get_info(d)
        print(f"[{tag}] dev {d}: free={free/2**30:.2f}GiB total={total/2**30:.2f}GiB", flush=True)


snap("before")
torch.npu.set_device(0)
x = torch.zeros(1024, 1024, device="npu:0")
snap("after_init_dev0")
# 模拟更大的分配（~2GB）再看跨 device 影响
y = torch.zeros(512, 1024, 1024, dtype=torch.float16, device="npu:0")
snap("after_alloc_1g_dev0")
print("done", flush=True)
