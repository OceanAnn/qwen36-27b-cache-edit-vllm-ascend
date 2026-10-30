# 逐行 20：NPU 侧 —— `worker.py` hunk + `cache_edit_ops.py`（逐行注释版，560 行全）

> 本篇是整个项目**唯一与硬件耦合**的部分（README 红线第 3 条：硬件耦合代码
> 只许存在于此文件）。逐行 19 的 `_do_surgery` 产出一份 JSON 计划（spec），
> `collective_rpc` 广播到每个 TP rank → `NPUWorker.cache_edit_surgery` →
> 本文件对**本 rank 分片上的 KV 张量**执行行级拷贝与 RoPE 旋转。
>
> 三个必须先记住的事实（全部运行时推导，B3/B4/310P 三兼容的根基）：
> 1. **910 家族**：K = `[页数, 128, H, 256]`（H = 每 rank KV 头数，
>    TP=4→1、TP=2→2）；token 轴在 dim 1；行向量 = 头维拼接；
> 2. **310P NZ**：K = `[页数, 16, 64, 16]`；token 轴在 dim 2；256 维拆成
>    16×16 环（d//16 在前、d%16 在后）；
> 3. 每块 1536 token（910 混合）/ 896 token（310P），块内页数 = 块大小/页行数
>    （910：128 行×12 页；310P：64 行×14 页）。

---

## §1 `vllm_ascend/worker/worker.py`（+26 行）—— 五个 RPC 目标方法

**位置**：`NPUWorker` 类内、`check_health` 之后。这五个方法名就是
`collective_rpc` 的 method 参数——引擎侧写 `"cache_edit_surgery"`，
worker 基类的 RPC 机制按名字反射调用它们。

```python
L1024     # ------------------------------------------------------------------
L1025     # Cache edit surgery（cache-edit-invasive；经 EngineCore 侧
L1026     # vllm/v1/core/kv_cache_editor.py 的 collective_rpc 触达各 TP rank）。
L1027     # 实现见 cache_edit_ops.py——硬件耦合面收敛在该模块（布局运行时推导，
L1028     # 910B3/B4 通吃）。JSON 字符串协议与引擎侧 kv_cache_editor 对齐。
          # ← 块注释声明三件事：谁调用我（引擎 editor）、实现在哪
          #   （cache_edit_ops）、协议形态（JSON 字符串，与引擎侧对齐）
L1029     # ------------------------------------------------------------------
L1030     def cache_edit_probe(self) -> str:
              # ← 探针方法（无参）：本 rank 的 KV 张量形状/dtype/rope 配置报告。
              #   返回 JSON 字符串（RPC 机制要求可序列化——str 最稳）
L1031         from vllm_ascend.worker import cache_edit_ops
L1032         return cache_edit_ops.cache_edit_probe(self)
              # ← 纯转发到 ops 模块（self = worker 实例——ops 函数的
              #   第一个参数恒是 worker：拿 model_runner → kv_caches）
 
L1034     def cache_edit_surgery(self, spec_json: str) -> str:
              # ← 手术方法：spec_json = 引擎侧 json.dumps(spec) 的产物。
              #   返回 JSON 回执（status/verify/...）
L1035         from vllm_ascend.worker import cache_edit_ops
L1036         return cache_edit_ops.cache_edit_surgery(self, spec_json)
 
L1038     def cache_edit_snapshot(self, spec_json: str) -> str:
              # ← 快照（克隆指定块的 K/V 备份）——验证辅助
L1039         from vllm_ascend.worker import cache_edit_ops
L1040         return cache_edit_ops.cache_edit_snapshot(self, spec_json)
 
L1042     def cache_edit_compare(self, spec_json: str) -> str:
              # ← 对账（当前块 vs 快照，接缝前后分组差异统计）
L1043         from vllm_ascend.worker import cache_edit_ops
L1044         return cache_edit_ops.cache_edit_compare(self, spec_json)
 
L1046     def cache_edit_sample(self, spec_json: str) -> str:
              # ← 抽样 dump（指定块的指定行的若干维——差异结构诊断）
L1047         from vllm_ascend.worker import cache_edit_ops
L1048         return cache_edit_ops.cache_edit_sample(self, spec_json)
```

**为什么是五个薄壳 + 函数式 ops**：方法体只有"import + 转发"两行——
worker.py 的 hunk 就能保持最小（上游 diff 干净）；全部实现在独立的
`cache_edit_ops.py` 里（可单测、可整体替换）。**函数内 import** 避免
NPUWorker 模块加载依赖 ops（未启用 cache-edit 的部署零感知）。

---

## §2 `cache_edit_ops.py` 文件头与常量（L1-46）

```python
L1    # SPDX-License-Identifier: Apache-2.0
L2    """Ascend worker-side cache edit surgery (runs in each TP-rank worker).
 
L4    由 engine-core 侧的 ``vllm/v1/core/kv_cache_editor.py`` 经
L5    ``executor.collective_rpc`` 触达各 TP rank；协议与张量语义继承自
L6    cache-edit 插件（api-optimize，vLLM 0.23 验证基线）并做了 0.25/混合
L7    硬件适配。
      # ← 来源声明：协议 = 插件时代的行级协议；适配 = 0.25 API + 混合架构
 
L9    张量布局（vllm-ascend 0.25 / Qwen3.6-27B TP=4，910B3 实测）：
L10     kv_caches: list[64]，按 decoder layer 序号索引
      # ← kv_caches 的容器形态：list、下标 = 层号（64 层）
L11       - full attention 层（3,7,...,63）：[K, V]，各 [num_blocks*12, 128, 1, 256]
L12         bf16；块 b 的 token t → flat_page = b*12 + (t%1536)//128,
L13         row = (t%1536)%128，取 [flat_page, row, 0, :]
L14         （页布局运行时从张量推导，见 _fa_layout——B3/B4 及不同构建通吃）
      # ← 910 实测布局：K/V = [块数×12 页, 128 行, 1 头, 256 维]。
      #   块 → 页的换算（b*12 + 子页号）→ 行（页内 128 行）——
      #   这是张量语义的"地图"，实际代码不硬编码（运行时推导）
L15       - GDN linear 层（其余 48 层）：[conv, ssm]
L16         conv: [num_blocks, 3, 2560] bf16；ssm: [num_blocks, 12, 128, 128] fp32
L17         槽位号 = mamba 组的 block_id
      # ← GDN 层的两个状态张量：卷积状态 [槽数, 3, 2560] + ssm 状态
      #   [槽数, 12, 128, 128]；"槽" = mamba 组分配的 block_id（同一
      #   个块号体系，但语义是状态槽不是 KV 页）
 
L19    手术（AMORTIZE）：
L20      - full attn：K/V 行拷贝到新块；K 的 rotary 维对后缀行施加 R(-Δ)
L21        （NeoX 半分配对）。行级协议用绝对源 token 号定位源页，天然支持
L22        接缝块跨两个源块。
L23      - GDN：状态槽整槽拷贝（保留对被删段的记忆 = 残影语义）
      # ← 手术语义两句话：FA 行拷 + 旋转；GDN 整槽拷。"接缝块跨两个
      #   源块"：绝对 token 号定位让源行不必同页/同块——行级协议的
      #   表达力来源
 
L25    910B3 → 910B4 可复用性红线（本模块是唯一的硬件耦合面）：
L26      1. 布局全部运行时推导（_fa_layout），无硬编码页形状；
L27      2. rope 常量从 model config 推导（缺失时回退已知值并打日志）；
L28      3. 不做任何显存容量假设（块数/槽数全部来自实际张量形状）。
      # ← 三条红线逐条对应代码：_fa_layout（§4）/ _rope_cfg（本节）/
      #   到处都用 .shape 而非常量（§5 §6）
L29    """
 
L31   import json
      # ← spec 解析与回执序列化
L32   import logging
      # ← logger（本文件用 logging 而非 print——worker 进程日志走 vLLM 体系）
L33   import os
      # ← 读 CACHE_EDIT_SURGERY_BATCH 环境变量
 
L35   import torch
      # ← 全部张量操作（torch_npu 的 CPU 侧调度入口）
 
L37   logger = logging.getLogger(__name__)
      # ← 模块级 logger
 
L39   # 回退常量（Qwen3.6-27B qwen3_5 实测值；正常路径从 model config 推导）
L40   _DEFAULT_THETA = 1e7          # Qwen3.6 rope base
      # ← RoPE theta（基频基数）：1e7 = Qwen3.6 实测配置值
L41   _DEFAULT_ROTARY_DIM = 64      # partial RoPE：仅前 64/256 维携带位置
      # ← partial RoPE：256 维里只有前 64 维是旋转维（Qwen3.6 特性）——
      #   旋转只动 [0,64)，[64,256) 直通
L42   # 手术 gather/scatter 分批（行数）；0 = 不分批。控制 NPU 临存峰值。
L43   _SURGERY_BATCH = int(os.environ.get("CACHE_EDIT_SURGERY_BATCH", "0"))
      # ← 分批旋钮：一次 gather/scatter 的最大行数（显存紧张时调小）；
      #   0 = 不分批（一次做完——910B3 实测无压力）
L45   # 布局缓存：{id(model_runner): (theta, rotary_dim)}——每 worker 一次。
L46   _ROPE_CFG_CACHE = {}
      # ← 模块级缓存：model_runner 身份 id → rope 配置（避免每手术重推导）
```

## §3 `_rope_cfg`（L49-78）—— rope 常量的运行时推导

```python
L49   def _rope_cfg(worker):
      # ← 取 (theta, rotary_dim)。worker = NPUWorker 实例。返回二元组。
      #   两个值是**模型**常数（与硬件无关）——但上游化要求不硬编码
L50       """(theta, rotary_dim)——从 model config 推导，缺失回退已知值。
 
L52       两个值是模型常数（与硬件无关），但上游化要求不硬编码。
L53       推导失败只打一次 warning（不阻断——回退值对 Qwen3.6-27B 恒正确）。
L54       """
L55       mr = worker.model_runner
          # ← model_runner：worker 里真正持有模型配置与 kv_caches 的对象
L56       key = id(mr)
          # ← 缓存键 = 对象身份（每 worker 一个 model_runner）
L57       if key in _ROPE_CFG_CACHE:
L58           return _ROPE_CFG_CACHE[key]
          # ← 命中缓存直接返回（零成本快路径）
L59       theta, rotary_dim = _DEFAULT_THETA, _DEFAULT_ROTARY_DIM
          # ← 先落回退值
L60       try:
L61           mc = mr.vllm_config.model_config
          # ← vllm_config → model_config
L62           hf = getattr(mc, "hf_config", None)
          # ← HF 配置对象（含 rope_theta 等模型超参）
L63           text_cfg = getattr(hf, "text_config", hf)
          # ← 多模态模型的文本塔配置（Qwen3.6 是 VL 架构——rope 参数在
          #   text_config；非嵌套配置时回退 hf 本身）
L64           t = getattr(text_cfg, "rope_theta", None)
L65           if t:
L66               theta = float(t)
          # ← 推导 theta（存在且非零才覆盖）
L67           rd = getattr(text_cfg, "rotary_dim", None)
L68           if rd:
L69               rotary_dim = int(rd)
          # ← 推导 rotary_dim（partial RoPE 维数）
L70       except Exception as e:  # pragma: no cover - 配置形态跨版本差异
L71           logger.warning("cache_edit: rope config derivation failed (%r), "
L72                          "falling back to theta=%s rotary_dim=%s",
L73                          e, theta, rotary_dim)
          # ← 推导失败：warning 一次 + 回退值继续跑（回退值对本模型恒正确；
          #   其他模型则可能错——上游化的已知边界，日志留痕）
L74       if (theta, rotary_dim) != (_DEFAULT_THETA, _DEFAULT_ROTARY_DIM):
L75           logger.info("cache_edit: rope cfg derived theta=%s rotary_dim=%s",
L76                       theta, rotary_dim)
          # ← 推导出非默认值时 info 一条（健康探针里也回显——Phase 4
          #   验证过 theta=1e7, rotary_dim=64 正确推导）
L77       _ROPE_CFG_CACHE[key] = (theta, rotary_dim)
L78       return theta, rotary_dim
```

## §4 探针与布局推导（L81-173）

```python
L81   def _iter_kv(mr):
      # ← kv_caches 展平迭代器。mr = model_runner。返回 [(名字, 张量)] 列表。
      #   存在意义：vllm-ascend 各版本 kv_caches 形态不一（list/dict ×
      #   单张量/[K,V] 对）——探针要"通吃"
L82       """展平 kv_caches 供形状采集：支持 list/dict × 单张量/[K,V] 对两代形态。"""
L83       kvc = getattr(mr, "kv_caches", None)
          # ← 防御式获取（可能未初始化）
L84       if kvc is None:
L85           return []
          # ← 无缓存：空列表（探针报空）
L86       items = list(kvc.items()) if isinstance(kvc, dict) \
L87           else list(enumerate(kvc))
          # ← dict 形态（键=层名）→ (键, 值)；list 形态 → (下标, 值)
L88       out = []
L89       for name, t in items:
L90           if hasattr(t, "shape"):
L91               out.append((str(name), t))
          # ← 单张量：直接收
L92           else:
L93               try:  # [K, V] 对（vllm-ascend 布局）→ 展开为 name[0]/name[1]
L94                   for j, sub in enumerate(t):
L95                       if hasattr(sub, "shape"):
L96                               out.append((f"{name}[{j}]", sub))
          # ← [K,V] 对：拆成两个命名条目（"3[0]"=第 3 层的 K）
L97               except TypeError:
L98                   pass
          # ← 既非张量又不可迭代：跳过（未知形态不炸探针）
L99       return out
 
L102  def cache_edit_probe(worker):
      # ← 探针主体（worker.cache_edit_probe 的实现体）。返回 JSON 字符串。
L103      """各 rank 的 kv_caches 张量形状/dtype 报告（部署诊断/health 端点用）。"""
L104      mr = worker.model_runner
L105      out = {"rank": worker.rank if hasattr(worker, "rank") else -1,
          # ← 本 rank 的序号（hasattr 防御：某些测试桩没有 rank）
L106             "kv_caches_type": type(getattr(mr, "kv_caches", None)).__name__}
          # ← 容器形态名（"list"——一眼看出走哪条 _iter_kv 分支）
L107      theta, rotary_dim = _rope_cfg(worker)
L108      out["rope"] = {"theta": theta, "rotary_dim": rotary_dim}
          # ← rope 配置回显（健康探针核对推导正确性的字段）
L109      shapes = {}
          # ← {(形状, dtype): [名字...]} 聚合容器
L110      for name, t in _iter_kv(mr):
L111          if hasattr(t, "shape"):
L112              shapes.setdefault((tuple(t.shape), str(t.dtype)), []).append(str(name))
          # ← 同形态聚合（FA 层 16 个 K 形态相同 → 一条 + 名字列表）
L113      out["kv_caches"] = [
L114          {"shape": list(s), "dtype": d, "count": len(n), "names": n[:4]}
          #         for (s, d), n in shapes.items()]
      # ← 形态报告：形状/dtype/张量数/名字样例（[:4] 省流量）
L116      return json.dumps(out)
      # ← 序列化返回（RPC 通道只传字符串）
 
L119  _INV_FREQ_CACHE = {}
      # ← inv_freq 张量缓存（键 = device+half+theta）
 
L122  def _inv_freq(worker, device):
      # ← RoPE 逆频率表。返回 float32 张量 [half]（half = rotary_dim/2）。
      #   逐行旋转的角度基频：θ_i = pos × inv_freq[i]
L123      """inv_freq [half] 张量（每进程缓存一次，逐行旋转复用）。"""
L124      theta, rotary_dim = _rope_cfg(worker)
L125      half = rotary_dim // 2
          # ← NeoX 半分配对数：64 旋转维 → 32 对 → inv_freq 32 个
L126      key = f"{device}:{half}:{theta}"
          # ← 缓存键（device 字符串 + 形状参数）
L127      if key not in _INV_FREQ_CACHE:
L128          inv = [1.0 / (theta ** (2.0 * i / rotary_dim)) for i in range(half)]
          # ← inv_freq_i = θ^(−2i/d)：标准 RoPE 频率表（i = 0..31）。
          #   高频在前（i=0 → 1.0）、低频在后——与训练时编码一致
L129          _INV_FREQ_CACHE[key] = torch.tensor(inv, dtype=torch.float32,
L130                                              device=device)
          # ← 缓存 float32 张量（旋转在 float32 里做——bf16 直接算会放大误差）
L131      return _INV_FREQ_CACHE[key]
 
L134  def _fa_layout(worker, fa, bs):
      # ← **布局推导器**（全文件最关键的适配函数）。fa = spec 的 full_attn
      #   段（用 layer_indices）；bs = block_size。返回
      #   (page_rows, pages_per_block, nz)——本 rank 的页几何
L135      """从实际张量推导 full-attn 页布局（跨构建/跨硬件自适应）。
 
L137      vllm-ascend 的 K/V 张量布局由构建/内核配置决定：
L138        - 910B3/B4 pip 构建（0.23/0.25 实测）：K = [num_blocks*12, 128, 1, 256]
L139          （12 个 128-token kernel 子页/块）→ page_rows=128, pages_per_block=12
L140        - 910 多 KV 头（TP=2 实测）：K = [pages, 128, H, 256]，H=每 rank
L141          KV 头数（TP=4→1、TP=2→2）——行向量 = 头维拼接（H×dim 整行
L142          拷贝；RoPE 角度仅依赖 token 位置，各头同角，旋转按 [m*H, dim]
L143          展平逐行做）
L144        - 无子页展开的构建：K = [num_blocks, bs, 1, 256] → pages_per_block=1
L145        - 310P3（v0.26.0rc1-310p 实测，W8A8/TP4）：K = [num_blocks*14, 16, 64, 16]
L146          ——页矩阵 [tokens=64, dim=256] 的 NZ 分块形态：token 轴在 dim 2，
L147          256 维拆 16×16 环在 token 轴两侧（d//16 在前、d%16 在后），逐
L148          token 向量 = K[p, :, t, :].reshape(-1)（(d//16)*16 + d%16 = d，
L149          自然 dim 序）→ page_rows=64, pages_per_block=bs//64
L150      返回 (page_rows, pages_per_block, nz)；flat_page = 物理块 × pages_per_block
L151      + off // page_rows，row = off % page_rows。布局不支持时明确报错。
      # ← 四种已知布局的档案 + 输出语义。NZ 的"16×16 环"读法：
      #   256 维拆成 16 组×16 维；K[p, a, t, :] 是第 a 组的 16 维——
      #   把 a=0..15 顺次拼接 ((a*16)+s) 恰好 = 自然 dim 序
      #   （(d//16)*16 + d%16 = d）——所以逐 token 向量 = K[p,:,t,:].reshape(-1)
L152      """
L153      mr = worker.model_runner
L154      li0 = fa["layer_indices"][0]
          # ← 第一个 FA 层号（取参考张量）
L155      K0 = mr.kv_caches[li0][0]
          # ← K0 = 该层的 K 张量（[0] 取 K、[1] 取 V）
L156      shape = tuple(int(x) for x in K0.shape)
          # ← 形状转 int 元组（torch.Size → tuple）
L157      nz = False
L158      if len(shape) == 4 and shape[3] == 16 and bs % shape[2] == 0:
          # ← NZ 判据：末维恰 16（16 维环的签名）且块大小能被 dim2 整除。
          #   注意与 910 的区分：910 末维是 256（>16），永不会误入
L159          nz = True                                 # 310P NZ: [pages, dim/16, rows, 16]
L160          page_rows = shape[2]
          # ← NZ：token 轴在 dim 2 → 每页 64 行（token）
L161      elif len(shape) == 4 and shape[2] >= 1 and shape[3] > 16:
          # ← 910 家族判据：4-D 且末维 > 16（256 维）→ [页, 行, 头, 维]
L162          page_rows = shape[1]          # 910 家族: [pages, rows, kv_heads, dim]
          # ← 910：token 轴在 dim 1 → 每页 128 行
L163      else:
L164          raise RuntimeError(
L165              f"unsupported K layout {shape} (expected 4-D "
L166              "[pages, rows, kv_heads, dim] (910, heads>=1) or NZ "
L167              "[pages, dim/16, rows, 16] (310P) "
L168              "- probe: /v1/cache/edit/health workers)")
          # ← 未知布局：明确报错 + 指路探针（新硬件适配的第一入口——
          #   报错信息自带自查命令）
L169      if page_rows <= 0 or bs % page_rows != 0:
L170          raise RuntimeError(
L171              f"layout mismatch: block_size {bs} not divisible by page_rows "
L172              f"{page_rows} (K {shape}) - probe: /v1/cache/edit/health workers")
          # ← 几何一致性：块大小必须能整除页行数（页是块的等分）
L173      return page_rows, max(1, bs // page_rows), nz
          # ← 返回三元组：页行数 / 每块页数（max(1,·) 兜住无子页构建）/ nz 旗标
```

## §5 `_preflight`（L176-242）—— CPU 侧索引预检

```python
L176  def _preflight(worker, spec, src_blocks, bs, page_rows, pages_per_block,
                 nz=False):
      # ← 手术前预检。spec = 引擎侧计划；src_blocks = 链块→物理块映射；
      #   bs/页几何 = 布局参数。返回 diag dict（诊断信息）；发现越界
      #   raise RuntimeError
L178      """CPU 侧索引/布局预检（防 vector core 崩溃）。
 
L180      任何索引送上 NPU 之前先在此校验边界——不匹配时抛 RuntimeError 并
L181      dump 形状与越界值（可诊断），而不是 vector core 异常炸掉整个 serve。
L182      返回 diag dict（探针/日志用）；violation 抛 RuntimeError。
      # ← 设计动机：Ascend 上越界索引 = vector core 崩溃 = **整个 serve
      #   进程死亡**（不是单请求失败）。CPU 侧先算清楚 = 把崩溃变成异常
L183      """
L185      mr = worker.model_runner
L186      fa = spec.get("full_attn")
L187      mb = spec.get("mamba")
          # ← 两段计划（可能只有其一）
L188      errs, diag = [], {"page_rows": page_rows,
L189                        "pages_per_block": pages_per_block,
L190                        "block_size": bs, "n_src_blocks": len(src_blocks)}
          # ← errs = 违规清单；diag = 无条件收集的诊断快照（报错时全量带出）
L191      if fa and fa.get("copies"):
L192          li0 = fa["layer_indices"][0]
L193          K0, V0 = mr.kv_caches[li0][0], mr.kv_caches[li0][1]
          # ← 参考张量（K/V 都要看）
L194          diag["fa_layer0"] = {"layer": li0, "shape": list(K0.shape),
L195                               "dtype": str(K0.dtype),
L196                               "v_shape": list(V0.shape)}
          # ← 层 0 形态快照
L197          if pages_per_block > 1 and K0.shape[0] % pages_per_block != 0:
L198              errs.append(
L199                  f"layout mismatch suspected: K dim0={K0.shape[0]} not "
L200                  f"divisible by pages_per_block={pages_per_block}")
          # ← 布局自洽性：K 的页总数必须是每块页数的整数倍
          #   （页数 = 块数 × pages_per_block——不整除说明布局推导错了）
L201          mx_s = mx_d = mx_sr = mx_dr = -1
          # ← 四个极值追踪：最大源页/最大目标页/最大源行/最大目标行
L202          bad = []
          # ← 链块号越界清单
L203          for c in fa["copies"]:
L204              db = c["dst_block"] * pages_per_block
          # ← 目标块 → 目标起始页
L205              if db + pages_per_block > K0.shape[0]:
L206                  bad.append(("dst_block", c["dst_block"]))
          # ← 目标块页范围越出总页数 → 记违规（块号来自引擎分配，
          #   正常不会错——这是"防引擎/worker 块池失同步"的防线）
L207              for sp, dr in zip(c["src_abs"], c["dst_rows"]):
L208                  cb, off = divmod(int(sp), bs)
          # ← 源绝对 token 号 → 链块号 + 块内偏移
L209                  if cb >= len(src_blocks):
L210                      bad.append(("src_chain_blk", cb))
L211                      continue
          # ← 链块号超出映射表（引擎侧 avail 截断后仍引用了深层块？）
          #   —— 记违规并跳过该行（继续收集别的违规）
L212                  spg = src_blocks[cb] * pages_per_block + off // page_rows
          # ← 源物理页 = 物理块 × 每块页数 + 子页号
L213                  mx_s, mx_d = max(mx_s, spg), max(mx_d, db + dr // page_rows)
L214                  mx_sr, mx_dr = max(mx_sr, off % page_rows), \
L215                      max(mx_dr, dr % page_rows)
          # ← 四个极值各更新一次
L216          diag["fa_max_src_page"], diag["fa_max_dst_page"] = mx_s, mx_d
          # ← 极值进 diag（报错时能直接看出"谁越界、越到哪"）
L217          if mx_s >= K0.shape[0] or mx_d >= K0.shape[0]:
L218              errs.append(f"full-attn page OOB: max_src={mx_s} max_dst={mx_d}"
L219                          f" >= K dim0={K0.shape[0]}")
          # ← 页越界（≥ 总页数）——致命项
L220          row_bound = K0.shape[2] if nz else K0.shape[1]   # token 轴
          # ← 行上界 = token 轴的长度（NZ 在 dim 2、910 在 dim 1——
          #   两代布局的 token 轴位置不同，行上界跟着换）
L221          if max(mx_sr, mx_dr) >= row_bound:
L222              errs.append(f"full-attn row OOB: max_row={max(mx_sr, mx_dr)}"
L223                          f" >= row bound={row_bound} (K {list(K0.shape)})")
          # ← 行越界（≥ 每页行数）
L224          if bad:
L225              errs.append(f"block mapping invalid: {bad[:8]}")
          # ← 映射违规清单（[:8] 截断防刷屏）
L226      if mb and mb.get("groups"):
L227          g0 = mb["groups"][0]
L228          li0 = g0["layer_indices"][0]
L229          conv0, ssm0 = mr.kv_caches[li0][0], mr.kv_caches[li0][1]
          # ← mamba 参考张量（conv/ssm 状态）
L230          diag["mamba_layer0"] = {"layer": li0, "conv_shape": list(conv0.shape),
L231                                  "ssm_shape": list(ssm0.shape)}
L232          for g in mb["groups"]:
L233              if max(g["src_slot"], g["dst_slot"]) >= conv0.shape[0]:
L234                  errs.append(f"mamba slot OOB: src={g['src_slot']} "
L235                              f"dst={g['dst_slot']} >= slots="
L236                              f"{conv0.shape[0]}")
L237                  break
          # ← 槽越界检查（conv 的 dim 0 = 总槽数；ssm 同构，查一个即可）——
          #   违规即 break（同组同源，报一次够）
L238      if errs:
L239          raise RuntimeError(
L240              "cache_edit_surgery PREFLIGHT FAILED (host-side layout/bounds "
L241              f"check): {errs} | diag={json.dumps(diag)}")
          # ← **违规 = 拒绝手术**：错误信息 = 违规清单 + 全量 diag JSON
          #   （部署到新硬件时的第一手现场）
L242      return diag
      # ← 无违规：返回 diag（调用方目前不用返回值——留给未来指标上报）
```

## §6 `cache_edit_surgery`（L245-419）—— 张量手术主体

### §6.1 spec 解析与布局（L245-288）

```python
L245  def cache_edit_surgery(worker, spec_json: str):
      # ← 手术主体（worker.cache_edit_surgery 的实现体）。spec_json = 引擎
      #   侧 JSON 计划。返回 JSON 回执字符串
L246      """执行手术（本 rank 分片）。spec 由 engine-core 侧 editor 构造：
 
L248      {
L249        "delta": int,           # 总删除量（多段合并时为 ΣΔ，仅回执用）
L250        "full_attn": {
L251          "layer_indices": [3,7,...,63],
L252          "copies": [
L253            {"dst_block": int,
L254             "src_abs":   [int,...],   # 每行的绝对源 token 号（原流坐标）
L255             "dst_rows":  [int,...],   # 目标块内行号 0..1535
L256             "deltas":    [int,...]}   # 每行旋转量（0=前缀行，恒等）
L257          ]
L258        },
L259        "mamba": {
L260          "groups": [
L261            {"layer_indices": [0,4,...], "src_slot": int, "dst_slot": int}
L262          ]
L263        }
L264      }
      # ← spec 即协议文档本体（与逐行19 §4.6 阶段 5 的构造一一对应）
L265      """
L266      spec = json.loads(spec_json)
L267      mr = worker.model_runner
L268      theta, rotary_dim = _rope_cfg(worker)
          # ← 本模型的旋转参数
L269      delta = spec["delta"]
          # ← 总删除量（回执透传）
L270      bs = spec.get("block_size", 1536)
          # ← 块大小（引擎传实际值；1536 是历史缺省）
L271      src_blocks = spec["src_blocks"]  # 链块号 → 物理块号（分配顺序决定）
          # ← 链块→物理块映射表（"分配顺序决定"重申：不能假设链块 k ==
          #   物理块 k——必须查表）
L272 
L273      fa = spec.get("full_attn")
          # ← FA 段（纯 mamba 手术时缺省）
 
L275      # 布局自适应 + 索引/布局预检：任何 gather/scatter 上 NPU 之前完成
L276      #（CPU 侧纯形状校验，零 kernel）
L277      if fa and fa.get("copies"):
L278          page_rows, pages_per_block, nz = _fa_layout(worker, fa, bs)
          # ← 有 FA 拷贝 → 推导本 rank 布局
L279      else:
L280          page_rows, pages_per_block, nz = 128, max(1, bs // 128), False
          # ← 纯 mamba 手术：无 FA 参考张量可推——用 910 缺省几何
          #   （mamba 槽拷贝不依赖页几何，这些值只占位）
L281      _preflight(worker, spec, src_blocks, bs, page_rows, pages_per_block, nz)
          # ← 预检（§5——violation 在此抛，NPU 未被碰过）
L283      def _phys_page(src_abs_val):
          # ← 闭包：绝对源 token 号 → (物理页, 页内行)。
          #   捕获 src_blocks/bs/页几何——spec 的坐标系（原流绝对
          #   token 号）到本 rank 张量坐标的**唯一换算器**
L284          """绝对源 token 号 → (物理页, 行)。链块号经 src_blocks 映射。"""
L285          chain_blk, off = divmod(int(src_abs_val), bs)
          # ← 绝对号 → 链块号 + 块内偏移
L286          phys = src_blocks[chain_blk]
          # ← 查表：链块号 → 物理块号
L287          return (phys * pages_per_block + off // page_rows,
          #         off % page_rows)
          # ← 物理块 → 起始页 + 子页偏移；块内偏移 → 页内行。
          #   例（910）：token 5000 → 块 3 偏移 408 → 物理块 87 →
          #   页 87*12+408//128=87*12+3，行 408%128=24
```

### §6.2 FA 批量计划（L290-315）

```python
L290      if fa:
L291          for li in fa["layer_indices"]:
          # ← 逐 FA 层（层间独立——KV 每层一份）
L292              K, V = mr.kv_caches[li][0], mr.kv_caches[li][1]
          # ← 本层的 K/V 张量
L293              # 批量化：合并本层全部 copies 的行计划，一次 gather→rotate→scatter
L294              #（新块彼此互不相交、源块只读，批量无读写冲突）
          # ← 批量化的正确性论证：目标块互不相交（不同物理块）+ 源块
          #   只读 → 合并后无读写冲突。一次大 gather/scatter 比逐块
          #   小拷贝快（kernel 启动开销摊薄）
L295              s_pages, s_rows, d_pages, d_rows, deltas = [], [], [], [], []
          # ← 五列批量计划（本层全部块的全部行）
L296              for c in fa["copies"]:
L297                  db = c["dst_block"] * pages_per_block
          # ← 本拷贝计划的目标起始页
L298                  for sp, dr, dlt in zip(c["src_abs"], c["dst_rows"],
L299                                         c["deltas"]):
          # ← 逐行（源绝对号 / 目标行号 / 旋转量）
L300                      spg, srw = _phys_page(sp)
          # ← 源坐标换算（闭包）
L301                      s_pages.append(spg)
L302                      s_rows.append(srw)
L303                      d_pages.append(db + dr // page_rows)
          # ← 目标页 = 目标起始页 + 行号 // 页行数
L304                      d_rows.append(dr % page_rows)
          # ← 目标页内行
L305                      deltas.append(dlt)
L306              if not s_pages:
L307                  continue
          # ← 本层无行计划（不该发生——防御）：跳过
L308              s_page = torch.tensor(s_pages, device=K.device)
L309              s_row = torch.tensor(s_rows, device=K.device)
L310              d_page = torch.tensor(d_pages, device=K.device)
L311              d_row = torch.tensor(d_rows, device=K.device)
L312              dlt_t = torch.tensor(deltas, device=K.device)  # [n] int
          # ← 五列上 NPU（int 张量；本 rank device）
L313 
L314              n = len(s_pages)
L315              chunk = _SURGERY_BATCH if _SURGERY_BATCH > 0 else n
          # ← 分批大小（0 = 一次全量）
L316              for i in range(0, n, chunk):
L317                  sl = slice(i, i + chunk)
          # ← 本批的行切片（下述两条路径共用）
```

### §6.3 NZ 路径（L318-340）—— ⚠ 含疑似 bug，逐行精讲

```python
L318                  if nz:
L319                      # 310P NZ：K = [pages, dim/16, tokens, 16]。非相邻高级
L320                      # 索引（K[p, :, t, :]）在 torch_npu 2.10（310P）上会触
L321                      # 发未注册流算子——aclrtAllocatorGetByStream 报
L322                      # "stream is not registered with any allocator"（EH0012，
L323                      # 异步炸在后续 prefill 的 ReshapeCacheOperation）。
L324                      # 改为展平单轴 index_select/index_copy_（注册算子族，
L325                      # 与 910 路径同族）：(p, a, t) → 平铺行
L326                      # (p*a16 + a)*pr + t；token 的 dim 向量 = a16 行 × 16
L327                      # 元素，行主序展开即自然 dim 序（(d//16)*16+d%16=d）。
          # ← 历史背景（注释前半）：原实现用 K[p, :, t, :] 高级索引——
          #   torch_npu 2.10（310P）没有注册这个算子的流 → 异步崩溃
          #   （炸在**后续请求**，极难定位——findings/port-310p.md 的
          #   "三段二分"就是抓它的过程）。修复 = 换成注册算子族
          #   （index_select / index_copy_——一维索引，所有版本都有）
          # ← 注释后半给出**正确的**平铺行公式：行(p, a, t) =
          #   (p*a16 + a)*pr + t。⚠ **注意：下面 L332-335 的代码
          #   实现的是另一个公式，见本节末的 ⚠ 标注**
L328                      a16, pr, s3 = K.shape[1], K.shape[2], K.shape[3]
          # ← a16 = 每页 dim 组数（16）；pr = 每页 token 数（64）；
          #   s3 = 每组维数（16）
L329                      K2 = K.view(-1, s3)
L330                      V2 = V.view(-1, s3)
          # ← 展平成 [页数*a16*pr, 16] 的行矩阵——单轴索引的目标。
          #   行(p, a, t) 的**正确**平铺下标 = p*(a16*pr) + a*pr + t
          #   = (p*a16 + a)*pr + t（C 序展平的算术事实，可用
          #   numpy 一行验证：K.reshape(-1,s3)[(p*A+a)*R+t] ==
          #   K[p,a,t,:]）
L331                      ar = torch.arange(a16, device=K.device)
          # ← a = 0..15 的组号张量
L332                      sf = ((s_page[sl].unsqueeze(1) + ar.unsqueeze(0)) * pr
L333                            + s_row[sl].unsqueeze(1)).reshape(-1)
          # ← **源行平铺下标**。代码实现的公式：
          #     sf(m, a) = (s_page[m] + a) * pr + s_row[m]
          # ⚠⚠⚠ **疑似 bug（本系列逐行核对发现）**：
          #   该公式 ≠ 注释/§6.7 verify 路径/findings/port-310p.md 三处
          #   一致记载的正确公式 sf = (s_page*a16 + a)*pr + s_row。
          #   差在 s_page 缺乘 a16。数值验证（P=8, A=16, R=64, S=16，
          #   K.reshape(-1,16)）：
          #     · (p*a16+a)*pr+t 取到的行 == K[p,a,t,:] ✓（真值）
          #     · (p+a)*pr+t 取到的是**别的页**的行（(p+a)//16 页、
          #       组 (p+a)%16）✗
          #   即：按现公式，"取 token 的 256 维向量"实际取到的是从
          #   连续 16 个页里各抽一行的对角线拼盘——写入侧 df 同款
          #   错位（读写同错，自检互相对得上，但**真实读取方（下一
          #   请求的 attention）按正确坐标读，读到的是手术没写过的
          #   位置 = 旧数据/垃圾**）。且 (d_page+a)*pr+t 的散布会
          #   越过目标块自己的页范围（14 页 < 16 组），污染相邻物理块。
          #   为何 310P 验证（27/27 + 14/14）没抓住：那批用例全部是
          #   wire 级断言（回执/命中数/引擎存活），先答后删的正确性
          #   又天然保护了"删除轮"的内容质量；A/B 精度回放只在 910B3
          #   （非 NZ 路径）上跑过。verify 字段会数出 mismatch，但
          #   handle() 把 verify 从回执里 pop 掉了——无人看见。
          #   **修复**（一行，等作者确认）：
          #     sf = ((s_page[sl].unsqueeze(1) * a16 + ar.unsqueeze(0)) * pr
          #           + s_row[sl].unsqueeze(1)).reshape(-1)   # df 同款
L334                      df = ((d_page[sl].unsqueeze(1) + ar.unsqueeze(0)) * pr
L335                            + d_row[sl].unsqueeze(1)).reshape(-1)
          # ← 目标行平铺下标（与 sf 同款公式——同样的 ⚠ 适用）
L336                      V2.index_copy_(0, df, V2.index_select(0, sf))
          # ← V 的行级拷贝：dst[df] ← src[sf]（index_select 读 +
          #   index_copy_ 原地写——单轴索引，注册算子族）
L337                      k2d = K2.index_select(0, sf).reshape(
L338                          -1, a16 * s3).to(torch.float32)      # [m, dim]
          # ← K 的源行取回并整形成 [m, 256]（每行 = a16 组 × 16 维拼接
          #   = 一个 token 的完整 K 向量），转 float32 备旋转
L339                      m2 = k2d.shape[0]
          # ← m2 = 本批 token 行数
L340                      d2 = dlt_t[sl].float()
          # ← d2 = 本批旋转量 [m]（NZ 无独立头维——头已折进 256 维）
```

### §6.4 910 家族路径（L341-352）

```python
L341                  else:
L342                      # 910 家族（含多 KV 头：TP=4 → H=1、TP=2 → H=2）：
L343                      # 行向量 = 头维拼接，[p, r] 切片取整行（H=1 时与旧
L344                      # [p, r, 0] 索引等价）；旋转角仅依赖 token 位置 →
L345                      # 各头同角，按 [m*H, dim] 展平逐行旋转
          # ← 910 路径的关键事实：① K[p, r] 切片天然取**整行**（含全部
          #   H 个头——头维拼接）；② RoPE 角度只依赖 token 位置，
          #   同一 token 的所有头同角——按 [m*H, dim] 展平逐行转即可
L346                      H = int(K.shape[2])
          # ← 本 rank KV 头数（TP=4→1、TP=2→2）
L347                      V[d_page[sl], d_row[sl]] = V[s_page[sl], s_row[sl]]
          # ← V 整行拷贝：dst[d_page,d_row] ← src[s_page,s_row]。
          #   高级索引成对赋值 = m 行 gather+scatter 一次完成；
          #   V 无位置编码，无需旋转
L348                      k3 = K[s_page[sl], s_row[sl]]             # [m, H, dim]
          # ← K 源行取回：[m, H, 256]（含全部头）
L349                      m2 = k3.shape[0]
L350                      k2d = k3.reshape(m2 * H, -1).to(torch.float32)  # [m*H, dim]
          # ← 展平头维 → [m*H, 256]（每行一个头的 K 向量）转 float32
L351                      d2 = (dlt_t[sl].unsqueeze(1).expand(m2, H)
L352                            .reshape(-1).float())               # [m*H]
          # ← 旋转量按头复制：每个 token 行的 Δ 扩展 H 份 → [m*H]
          #   （各头同角的实现：d2[i*H+j] = deltas[i]）
```

### §6.5 RoPE 旋转（L353-370）

```python
L353                  d = dlt_t[sl]
          # ← 本批原始旋转量（int 张量 [m]）
L354                  if bool((d != 0).any()):
          # ← **旋转跳过优化**：整批全 0（全前缀行——纯前缀兜底场景）
          #   → 跳过全部三角函数与复数运算（cos(0)=1/sin(0)=0 的
          #   恒等旋转不做白工）
L355                      # 逐行旋转：delta=0 的前缀行角度为 0 → cos=1/sin=0，
L356                      # 自然恒等，无需 mask；多段合并的行各自带累计 Δ
          # ← 不需要 mask 的原因：0 行混在批里也自洽（恒等）——
          #   批量算比挑行算快
L357                      half = rotary_dim // 2
          # ← 半分配对数（64 → 32）：x[i] 与 x[i+half] 配对旋转
L358                      inv = _inv_freq(worker, K.device)  # [half]
L359                      ang = (-d2[:, None]) * inv[None, :]  # [m2, half]
          # ← 角度矩阵：ang(m, i) = −Δ[m] × inv_freq[i]。
          #   **负号 = 手术的核心方向**：token 原位置 pos_old =
          #   pos_new + Δ，其 K 按 pos_old 编码；要修到 pos_new =
          #   pos_old − Δ → 旋转 R(−Δ)。inv_freq 按行广播——
          #   多行各转各的角（多段合并各行带各自累计 Δ）
L360                      c = torch.cos(ang)
L361                      s = torch.sin(ang)
          # ← 角度的 cos/sin [m2, half]
L362                      x1, x2 = k2d[:, :half], k2d[:, half:rotary_dim]
          # ← 配对两半：x1 = 旋转维前 32 维、x2 = 后 32 维
          #   （NeoX 半分配对——与训练时的 RoPE 形态一致）
L363                      x1n = x1 * c - x2 * s
L364                      x2n = x1 * s + x2 * c
          # ← 2D 旋转公式逐对执行：x1' = x1·cosθ − x2·sinθ；
          #   x2' = x1·sinθ + x2·cosθ（θ = −Δ·inv_freq_i）
L365                      k2d = torch.cat([x1n, x2n, k2d[:, rotary_dim:]], dim=-1)
          # ← 重组 [m2, 256]：旋转后的前 64 维 + **直通的 64..255 维**
          #   （partial RoPE：后 192 维不带位置，一字不动）
L366                  if nz:
L367                      K2.index_copy_(0, df, k2d.to(K.dtype).reshape(-1, s3))
          # ← NZ 写回：[m,256] 拆回 [m*16, 16] 行 → 按df 写回平铺矩阵
          #   （⚠ df 的公式问题同 §6.3）
L368                  else:
L369                      K[d_page[sl], d_row[sl]] = \
L370                          k2d.to(K.dtype).reshape(m2, H, -1)
          # ← 910 写回：[m*H, 256] → [m, H, 256] → 高级索引写回
          #   目标行（每 token 的 H 个头整行落位）
```

### §6.6 mamba 整槽拷贝（L372-381）

```python
L372      mb = spec.get("mamba")
L373      if mb:
L374          for g in mb["groups"]:
          # ← 逐 mamba 组（每组一条 conv+ssm 计划）
L375              src, dst = g["src_slot"], g["dst_slot"]
          # ← 源槽 / 目标槽（物理块号）
L376              for li in g["layer_indices"]:
          # ← 组内逐层（每层独立的状态张量）
L377                  conv, ssm = mr.kv_caches[li][0], mr.kv_caches[li][1]
L378                  conv[dst].copy_(conv[src])
L379                  ssm[dst].copy_(ssm[src])
          # ← **整槽拷贝**：conv[dst] ← conv[src]、ssm[dst] ← ssm[src]。
          #   copy_ = 原地克隆（形态/dtype 全一致）——"残影"就发生
          #   在这两行：拷来的状态是看过完整原文的快照
L380 
L381      torch.npu.synchronize()
      # ← **强制同步**：上面的 index_copy_/copy_ 全是异步 NPU 调用——
      #   必须等它们落地才能做写回自检（否则读到旧值）。也保证
      #   collective_rpc 返回时手术真正完成（引擎侧随即注册哈希）
```

### §6.7 写回自检（L383-419）

```python
L383      # ---- 写回自检（第一层，前缀行应逐位等于源行） ----
L384      verify = {"checked": 0, "mismatch": 0}
          # ← 自检计数器：checked = 已核对行数；mismatch = 差异行数
L385      if fa and fa["copies"]:
L386          li0 = fa["layer_indices"][0]
          # ← 只查第一层（layer 间同构——一层对即张量操作对）
L387          K = mr.kv_caches[li0][0]
L388          c = fa["copies"][0]
          # ← 只查第一份拷贝计划（接缝块——最有代表性的块）
L389          for sp, dr in zip(c["src_abs"], c["dst_rows"]):
          # ← 逐行核对（全部行计数，前 64 行实算）
L390              s_pg, s_rw = _phys_page(sp)
          # ← 源坐标
L391              d_pg = c["dst_block"] * pages_per_block + dr // page_rows
L392              d_rw = dr % page_rows
          # ← 目标坐标
L393              verify["checked"] += 1
L394              if verify["checked"] <= 64:
          # ← 实算上限 64 行（自检成本封顶——全查 bs=1536 行太贵）
L395                  if nz:
L396                      # 展平单轴读（同上：避开非相邻高级索引的未注册流算子）
L397                      a16, pr, s3 = K.shape[1], K.shape[2], K.shape[3]
L398                      K2 = K.view(-1, s3)
L399                      offs = torch.arange(a16, device=K.device) * pr
          # ← offs = a*pr（组 a 在平铺矩阵里的行偏移）
L400                      fs = (torch.tensor([s_pg * a16 * pr + s_rw],
L401                             device=K.device).unsqueeze(1)
          #                    + offs).reshape(-1)
          # ← **verify 路径的 NZ 公式**：行 = s_pg*a16*pr + s_rw + a*pr
          #   = (s_pg*a16 + a)*pr + s_rw —— 与注释一致、为"取真值"
          #   的正确公式。⚠ 与 §6.3 手术写入用的公式不一致——手术
          #   若按 §6.3 的公式写，真值位置是旧数据，前缀行会在
          #   这里被数进 mismatch（但该字段被引擎侧 handle() pop 掉，
          #   不进回执——见逐行19 §4.9）
L403                      fd = (torch.tensor([d_pg * a16 * pr + d_rw],
L404                             device=K.device).unsqueeze(1)
          #                    + offs).reshape(-1)
L406                      diff = float((K2.index_select(0, fd)
L407                                    - K2.index_select(0, fs)).abs().max())
          # ← 目标行真值 − 源行真值的最大绝对差
L408                  else:
L409                      diff = float((K[d_pg, d_rw] - K[s_pg, s_rw])
L410                                   .abs().max())
          # ← 910 路径：直接高级索引读两行求差（这形态在 910 上安全）
L411                  if diff > 0.01:
L412                      verify["mismatch"] += 1
          # ← 差异超阈 → mismatch++。语义辨析（按代码现状）：
          #   前缀行（Δ=0，恒等拷贝）应逐位相等 → diff=0；
          #   后缀行（被旋转过）与源行**必然**不同 → 会计入 mismatch。
          #   所以本计数是"差异行数"而非"故障行数"，需结合该块有无
          #   旋转行解读；且整个 verify 字段在引擎侧 handle() 里被
          #   pop——当前契约下不外达（历史遗留的诊断口）
L413          if verify["checked"] == 0:
L414              verify["note"] = "seam block has no prefix rows"
          # ← 注：源码注释说"前缀行"——按现实现 checked 对首块全部
          #   行计数（恒 ≥1），此分支实际不可达；若未来改成"只查
          #   Δ=0 行"则此 note 有意义（历史形态的痕迹）
L415 
L416      return json.dumps({"status": "ok", "delta": delta,
L417                         "fa_copies": len(fa["copies"]) if fa else 0,
L418                         "mamba_groups": len(mb["groups"]) if mb else 0,
L419                         "verify": verify})
      # ← 回执：状态 / 总删除量（透传）/ FA 计划数 / mamba 组数 / 自检。
      #   引擎侧逐 rank 检查 status=="ok"（任一失败整体 raise）
```

---

## §7 验证辅助三件套（L422-560）—— snapshot / compare / sample

> 这是给**外部验证脚本**用的诊断工具（`collective_rpc` 直调，不在聊天
> 契约路径上）：手术前快照 → 手术后对账 → 差异太大时抽样 dump。

```python
L422  # ---------------- 验证辅助：K/V 快照与对账（按逻辑块号键控） ----------------
L423  _SNAP = {}
      # ← 模块级快照仓：{层号: {逻辑块号: (K 克隆, V 克隆)}}——worker 进程内常驻
 
L426  def cache_edit_snapshot(worker, spec_json: str):
      # ← 快照：克隆指定逻辑块的 K 与 V。spec = {"blocks": {逻辑块号: 物理块id},
      #   "layer_indices": [...], "block_size": int}。返回 JSON 回执
L427      """克隆指定逻辑块的 K 与 V（attention 层）做后续对账。
 
L429      spec: {"blocks": {"<逻辑块号>": 物理块id, ...}, "layer_indices": [...],
L430             "block_size": int}——layer_indices 须为 full-attn 层
L431            （布局推导需要其 4-D K 张量）。
L432      """
L433      spec = json.loads(spec_json)
L434      mr = worker.model_runner
L435      bs = spec.get("block_size", 1536)
L436      ppb = _pages_per_block(worker, spec["layer_indices"][0], bs)
          # ← 每块页数（布局推导——快照要按物理页范围切）
L437      for li in spec["layer_indices"]:
L438          KV = mr.kv_caches[li]
L439          _SNAP[li] = {
L440              int(j): tuple(
L441                  KV[t][int(b) * ppb:(int(b) + 1) * ppb].clone()
L442                  for t in (0, 1))
L443              for j, b in spec["blocks"].items()}
          # ← 逐逻辑块：物理块 b 的页范围 [b*ppb, (b+1)*ppb) 切片，
          #   K（t=0）与 V（t=1）各自 clone（真拷贝——后续手术改原
          #   张量不影响快照）。键 = 逻辑块号（对账时按链坐标说话）
L444      torch.npu.synchronize()
      # ← 等 clone 落地
L445      return json.dumps({"status": "ok", "layers": len(_SNAP),
L446                         "blocks": sum(len(v) for v in _SNAP.values())})
 
L449  def _pages_per_block(worker, fa_layer: int, bs: int) -> int:
      # ← 小工具：给一个 FA 层号，返回每块页数（snapshot/compare/sample 共用）
L450      """每块的 kernel 子页数（布局自适应；fa_layer 须为 full-attn 层号）。"""
L451      _, ppb, _ = _fa_layout(worker, {"layer_indices": [fa_layer]}, bs)
      # ← 复用 _fa_layout（构造最小 fa dict 满足其签名）
L452      return ppb
 
L455  def cache_edit_compare(worker, spec_json: str):
      # ← 对账：当前块 vs 快照，按接缝行分组统计差异。spec = {"blocks":
      #   {...}, "seams": {逻辑块号: 接缝行号}, "layer_indices": [...],
      #   "tol": 差异阈值}。返回 JSON：逐层 {k_prefix_bad, k_suffix_bad, ...}
L456      """对比当前逻辑块的 K/V（[0]/[1] 两通道）与快照。
 
L458      spec: {"blocks": {"<逻辑块号>": 物理块id},
L459             "seams": {"<逻辑块号>": 接缝行号},
L460             "layer_indices": [...], "tol": 0.5}
L461      返回逐层 {k_prefix_bad, k_suffix_bad, v_prefix_bad, v_suffix_bad, ...}
L462      """
L463      spec = json.loads(spec_json)
L464      mr = worker.model_runner
L465      seams = {int(k): v for k, v in spec.get("seams", {}).items()}
          # ← 逻辑块号 → 接缝行号（接缝前 = 前缀行：应逐位不变；
          #   接缝后 = 旋转行：允许差异——两组分开统计）
L466      tol = spec.get("tol", 0.5)
          # ← 差异阈值（"坏元素"判定）
L467      bs = spec.get("block_size", 1536)
L468      ppb = _pages_per_block(worker, spec["layer_indices"][0], bs)
L469      page_rows = bs // ppb
          # ← 页几何（行 → (页, 页内行) 的换算）
L470      K0 = mr.kv_caches[spec["layer_indices"][0]][0]
L471      nz = K0.dim() == 4 and K0.shape[2] != 1
          # ← ⚠ NZ 判定用的是**启发式**（dim2 ≠ 1），不是 _fa_layout
          #   的正式判据：910 TP=4（dim2=1）与 310P（dim2=64）区分
          #   正确，但 910 TP=2（dim2=H=2）会被误判成 NZ——
          #   compare/sample 只在已验证过的机型（910 TP=4 / 310P）
          #   上用过，属 debug 工具的已知边界；正式手术路径
          #   （_fa_layout）不受影响
L472      out, n_cmp = {}, 0
L473      for li in spec["layer_indices"]:
L474          KV = mr.kv_caches[li]
L475          snap = _SNAP.get(li)
L476          if snap is None:
L477              continue
          # ← 该层没快照：跳过
L478          acc = {}
          # ← 累加器：键 k/v × pre/suf → [max差, 坏元素数, 元素总数]
L479          for j, b in spec["blocks"].items():
L480              j, b = int(j), int(b)
L481              if j not in snap:
L482                  continue
          # ← 只对账有快照的逻辑块
L483              n_cmp += 1
L484              seam = seams.get(j, 0)
          # ← 本块接缝行（默认 0 = 全部算后缀）
L485              for t in (0, 1):
          # ← K 通道（t=0）/ V 通道（t=1）
L486                  cur = KV[t][b * ppb:(b + 1) * ppb].to(torch.float32)
L487                  ref = snap[j][t].to(torch.float32)
          # ← 当前 / 快照（float32 化——bf16 比较放大误差）
L488                  if nz:
L489                      # NZ [ppb, dim/16, rows, 16] → [ppb, rows, dim]
L490                      #（permute 后 reshape 行主序 = 自然 dim 序，与手术口径一致）
L491                      s1, s3 = cur.shape[1], cur.shape[3]
L492                      cur = cur.permute(0, 2, 1, 3).reshape(ppb, -1, s1 * s3)
L493                      ref = ref.permute(0, 2, 1, 3).reshape(ppb, -1, s1 * s3)
          # ← NZ 视角转换：[页, 组, token, 16] → [页, token, 256]
          #   （permute 把 token 轴提上来）——对账按 token 行看差异
L494                      dim_elems = s1 * s3
L495                  else:
L496                      dim_elems = KV[t].shape[-1]
          # ← 910：一行 = 尾维一整条（256）
L497                  d = (cur - ref).abs()
          # ← 差异矩阵
L498                  for r in range(bs):
          # ← 逐 token 行统计（bs 行/块）
L499                      page, row = r // page_rows, r % page_rows
L500                      dr = d[page, row]        # 910: [1,dim]；NZ: [dim]
          # ← 本行的差异向量（页内行坐标换算后取）
L501                      key = ("k" if t == 0 else "v") + \
          #             ("pre" if r < seam else "suf")
          # ← 分组键：通道 × 接缝侧（k_pre 应全零；k_suf 允许非零）
L503                      a = acc.setdefault(key, [0.0, 0, 0])
L504                      a[0] = max(a[0], float(dr.max()))
          # ← 最大差
L505                      a[1] += int((dr > tol).sum())
          # ← 坏元素数（超阈元素计数）
L506                      a[2] += dim_elems
          # ← 元素总数（坏元素率分母）
L507          out[li] = {k: {"max": round(v[0], 4),
L508                         "bad_frac": round(v[1] / v[2], 6) if v[2] else None}
L509                    for k, v in acc.items()}
          # ← 逐层输出：四组（k/v × pre/suf）的 max 差与坏元素率。
          #   判读法：k_pre/v_pre 的 max 应 ≈0（前缀行逐位不变）；
          #   k_suf 非零 = 旋转生效；v_suf 应 ≈0（V 不旋转）——
          #   这组指标就是"手术数学对不对"的直接证据
L510      first = next(iter(_SNAP), None)
L511      return json.dumps({"compared": n_cmp, "tol": tol, "per_layer": out,
L512                         "debug": {"snap_layers": len(_SNAP),
L513                                   "snap_blocks_l0": len(_SNAP[first])
L514                                   if first is not None else 0,
L515                                   "req_blocks": spec["blocks"],
L516                                   "seams": spec.get("seams")}})
      # ← 回执带 debug 段（快照仓形态原样回显——对账脚本的排障口）
 
L519  def cache_edit_sample(worker, spec_json: str):
      # ← 抽样 dump：指定 (块, 行) 的若干维当前值 vs 快照值。spec =
      #   {"blocks": {...}, "rows": [...块内行号...], "layer": int}。
      #   返回 JSON：{f"blk{j}_r{r}": {curK, snapK, curV, snapV}}
L520      """抽样 dump：当前块与快照对应行的若干维（诊断差异结构）。
 
L522      spec: {"blocks": {"<逻辑块号>": 物理块id}, "rows": [...块内行号...],
L523             "layer": int}
L524      """
L525      spec = json.loads(spec_json)
L526      mr = worker.model_runner
L527      li = spec["layer"]
L528      KV = mr.kv_caches[li]
L529      snap = _SNAP.get(li, {})
L530      bs = spec.get("block_size", 1536)
L531      ppb = _pages_per_block(worker, li, bs)
L532      page_rows = bs // ppb
L533      nz = KV[0].dim() == 4 and KV[0].shape[2] != 1
          # ← 同 compare 的启发式 NZ 判定（同款已知边界）
L535      def _dims(t, page, row):
      # ← 读取器（布局无关口径）。t = K 或 V 张量；(page, row) = 页与
      #   页内行。返回该 token 的 dim 向量（一维张量）
L536          """布局无关：读取该 (页, token) 的向量（910 与 NZ 同口径）。"""
L537          if nz:
L538              return t[page, :, row, :].reshape(-1)
          # ← NZ：[页, 组, 行, 16] → 拼成 256 向量
          #   ⚠ 注意：这里的高级索引 t[p, :, t, :] 正是 §6.3 注释说
          #   在 310P 上会触发未注册流算子的形态——sample 是 debug
            #   工具，慢/炸可接受，未做展平化改写
L539          return t[page, row, 0]
          # ← 910：[页, 行, 头, 维] 取 [头 0]（H=1 时整行；H>1 的机型
          #   本工具未覆盖——debug 边界）
L541      out = {"layer": li, "rows": {}}
L542      for j, b in spec["blocks"].items():
L543          j, b = int(j), int(b)
L544          ref = snap.get(j)
          # ← 本块的快照（可能没有）
L545          for r in spec["rows"]:
          # ← 逐抽样行
L546              page, row = r // page_rows, r % page_rows
          # ← 行 → (页, 页内行)
L547              cur0 = [round(float(_dims(KV[0], b * ppb + page, row)[i]), 3)
          #                     for i in (0, 31, 32, 63, 200)]
          # ← 当前 K 的 5 个采样维：0/31 = 旋转对的前后两半各一，
          #   32/63 = 前后两半的末维（旋转敏感位），200 = 直通维
          #   （应不变）——这个采样点选择本身就为旋转诊断设计
L549              ent = {"curK": cur0}
L550              if ref is not None:
L551                  rv = [round(float(_dims(ref[0], page, row)[i]), 3)
L552                        for i in (0, 31, 32, 63, 200)]
L553                  ent["snapK"] = rv
          # ← 快照 K 同点位（curK vs snapK 逐点对比 → 旋转差异结构）
L554                  cur1 = [round(float(_dims(KV[1], b * ppb + page, row)[i]), 3)
          #                         for i in (0, 200)]
L556                  ent["curV"] = cur1
L557                  ent["snapV"] = [round(float(_dims(ref[1], page, row)[i]), 3)
          #                                 for i in (0, 200)]
          # ← V 通道两点位（V 不旋转——前后应一致）
L559              out["rows"][f"blk{j}_r{r}"] = ent
L560      return json.dumps(out)
          # ← 回执按 f"blk{j}_r{r}" 键控——对账脚本的最终下钻层
```

---

## §8 RoPE 旋转数学小结（把 §6.5 的公式串成一个闭环）

1. 训练时：token 在位置 `m`，K 的旋转维按 `θ_i = m · inv_freq_i` 编码
   （`inv_freq_i = θ^(−2i/64)`，i = 0..31）。
2. 手术删除 Δ 个 token 后，该 token 的新位置是 `m − Δ`。
3. 缓存里的 K 还是按 `m` 编码的——**不重算 forward，就要把编码改成 `m − Δ`**。
4. RoPE 是 2D 旋转：位置差 `−Δ` = 每对 (x_i, x_{i+32}) 旋转角度 `−Δ·inv_freq_i`。
   代码 `ang = (−d2)·inv` + 标准旋转公式即此；前缀行 Δ=0 → 恒等；多段
   删除的复合旋转因交换群可加成单一净 Δ（逐行19 §4.2 的数学根基）。
5. 旋转只动前 64 维（partial RoPE），后 192 维 `k2d[:, rotary_dim:]` 直通；
   V 从不携带位置编码——只拷不转。

## §9 本篇逐行核对中发现的两个工程注记

| # | 位置 | 发现 | 影响 | 建议 |
|---|---|---|---|---|
| 1 | **L332-335（NZ 手术 sf/df 公式）** | 代码实现 `(page + a)*pr + row`；同函数注释（L326）、verify 路径（L400-405）、`findings/port-310p.md`（§三）三处一致记载应为 `(page*a16 + a)*pr + t`。数值验证证明后者才是 `view(-1, s3)` 展平语义下的真值公式 | **310P（NZ 路径）手术读写的平铺行错位**：读写同错使手术自洽不报错，但按正确坐标读取的后续请求读到未写过的位置；散布还会越过目标块的 14 页污染相邻块。310P 已跑的 27/27+14/14 全是 wire 级断言，A/B 精度回放未在 310P 上跑过——该错未被测试覆盖 | 一行修复：`sf`/`df` 的 `s_page[sl]` / `d_page[sl]` 乘上 `a16`（见 §6.3 标注），随后在 310P 上补一轮带内容断言的删除后继轮验证 |
| 2 | L471 / L533（compare/sample 的 nz 启发式） | `nz = dim()==4 and shape[2] != 1`：910 TP=2（H=2）会被误判为 NZ | 仅影响 debug 工具（snapshot/compare/sample），正式手术路径（`_fa_layout`）不受影响 | 若要在 TP=2 机型上用对账工具，改调 `_fa_layout` 取 nz |
