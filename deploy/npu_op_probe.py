"""NPU 算子健康探针：独立进程实证手术链各算子在本机构建上的行为。

背景：官方 v0.30.0 镜像 + CANN 9.2.1 + torch 2.10.0 + torch_npu
2.10.0.post7 的三台验证机上手术全绿，而 netrsn_turbo 内部构建
（同版本号）连环报 vector core / aclnnUnique2 / 507035——版本
号一致不等于构建一致，缺陷 kernel 只存在于特定构建/视图组合。
本脚本不依赖服务，独立进程逐算子取证，把"哪个算子炸"变成实证。

用法（任意可访问 NPU 的机器/容器，无需起 vllm 服务）：
    python3 npu_op_probe.py

解读：
  A 组 = 当前手术链（9e5706d）实际使用的算子——服务能正常推理
  出 token 则本组理应全 OK；
  B 组 = 历史三层坑的肇事算子（对照取证）——FAIL 的那行即实证
  该构建的缺陷算子；若 B 组也全 OK，嫌疑转向服务运行态
  （stream/调度上下文），而非算子本身。
  若从某行起连续报 507035（stream sync failed）：第一个 FAIL
  才是真凶（异步 kernel 崩，后续同步点连坐），后续行无效。
  中途崩溃同样有效：已打印的结果全部贴回即可。
"""
import torch
import torch_npu  # noqa: F401  (npu 设备注册)

PAGES, ROWS, H, DIM = 64, 128, 1, 256
DEV = "npu:0"


def _check(name, fn):
    torch.npu.synchronize()
    try:
        fn()
        torch.npu.synchronize()
        print(f"  {name}: OK", flush=True)
    except Exception as e:  # noqa: BLE001 —— 探针目的就是吞掉一切异常
        first = str(e).splitlines()[0][:180] if str(e) else ""
        print(f"  {name}: FAIL <- {type(e).__name__}: {first}", flush=True)


def main():
    print(f"torch {torch.__version__} @ {torch.__file__}", flush=True)
    print(f"torch_npu {torch_npu.__version__} @ {torch_npu.__file__}",
          flush=True)

    # v2 KV 池交错视图（与 910B4 实测布局同构：页 stride=2 物理页）
    pool = torch.randn(2 * PAGES, ROWS, H, DIM, dtype=torch.bfloat16,
                       device=DEV)
    K = pool[0::2]
    print(f"pool {tuple(pool.shape)} stride {tuple(pool.stride())}; "
          f"K stride {tuple(K.stride())} "
          f"contiguous={K.is_contiguous()}", flush=True)
    idx = torch.arange(0, PAGES * ROWS, 97, device=DEV)  # 84 元素 int64

    print("== A 组：9e5706d 手术链在用算子（预期全 OK）==", flush=True)
    _check("A1 标量页索引 + clone（逐页 gather 原型）",
           lambda: K[3].clone())
    _check("A2 标量页索引 + copy_ 写回（逐页 scatter 原型）",
           lambda: K[5].copy_(K[3]))
    fbuf = torch.randn(PAGES * ROWS, H * DIM, dtype=torch.bfloat16,
                       device=DEV)
    _check("A3 连续缓冲展平单轴 index_select",
           lambda: fbuf.index_select(0, idx))
    _check("A4 连续缓冲展平单轴 index_copy_",
           lambda: fbuf.index_copy_(0, idx[:8],
                                    fbuf.index_select(0, idx[:8])))
    _check("A5 H2D 小张量（torch.tensor(..., device)）",
           lambda: torch.tensor([1, 2, 3], device=DEV))
    _check("A6 bf16→fp32 .to()（旋转入口）",
           lambda: fbuf[:16].to(torch.float32))
    _check("A7 cos/sin/cat（旋转数学）",
           lambda: torch.cat([torch.cos(idx[:8].float()),
                              torch.sin(idx[:8].float())]))

    print("== B 组：历史三层坑肇事算子（对照取证）==", flush=True)
    _check("B1 行级高级索引 on 交错视图（坑①肇事形态）",
           lambda: K[idx[:16] % PAGES, idx[:16] % ROWS])
    _check("B2 index_select on 交错视图（坑③疑似真凶）",
           lambda: K.index_select(0, idx % PAGES))
    _check("B3 torch.unique return_inverse on NPU（坑② aclnnUnique2）",
           lambda: torch.unique(idx, return_inverse=True))
    _check("B4 index_copy_ on 交错视图（旧写回路径）",
           lambda: K.index_copy_(0, idx[:8] % PAGES,
                                 K.index_select(0, idx[:8] % PAGES)))
    print("PROBE DONE —— 请把以上全部输出贴回"
          "（若中途崩溃/连续 507035，第一个 FAIL 即真凶）", flush=True)


if __name__ == "__main__":
    main()
