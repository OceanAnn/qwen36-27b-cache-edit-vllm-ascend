# 逐行精讲 05：`worker_ops.py`（417 行）

> 配套概念版：第 5 讲。本文件在 **4 个 Worker 进程**各跑一份（TP=4 每卡一个），是真正改 NPU 显存的地方。
> 五个函数全部是挂在 NPUWorker 类上的方法（第 1 册 A2 讲过挂载机制），`self` = vLLM 创建的 worker 实例。

## 0. 本文件全景

```
被调用关系（全部经 collective_rpc 从 EngineCore 广播过来）：
  EngineCore.surgery_planner._do_surgery (267 行)
      └→ collective_rpc("cache_edit_surgery") ──→ ★cache_edit_surgery(self, spec_json)
  EngineCore.handle 的 probe op (1253 行)
      └→ collective_rpc("cache_edit_probe")   ──→ cache_edit_probe(self)
  引擎级 e2e 测试直接调用：
      cache_edit_snapshot / cache_edit_compare / cache_edit_sample

  内部辅助（不被 RPC 调用，只被上面五个方法用）：
      _iter_kv ← probe
      _rotary_factors（旧路径）/ _inv_freq ← surgery 的旋转
      _fa_layout ← surgery 开头
      _preflight ← surgery 开头
```

**张量布局**（docstring 4-11 行，先背下来）：

```
mr.kv_caches = 64 个条目的列表（按 decoder 层号索引）
  全注意力层（3,7,...,63 共 16 层）：条目 = [K, V]
      K/V 各 [num_blocks*12, 128, 1, 256] bf16
      块 b 的 token t → flat_page = b*12+(t%1536)//128, row=(t%1536)%128
  GDN 层（其余 48 层）：条目 = [conv, ssm]
      conv [num_blocks, 3, 2560] bf16；ssm [num_blocks, 12, 128, 128] fp32
      槽位号 = mamba 组的 block_id
```

## 1. 模块级常量（25-29 行）

```python
25  THETA = 1e7          # Qwen3.6 rope base
26  ROTARY_DIM = 64      # partial RoPE：仅前 64/256 维携带位置
27  SUB_PAGES = 12       # 1536-token 块 = 12 × 128-token kernel 页
29  _SURGERY_BATCH = int(os.environ.get("CACHE_EDIT_SURGERY_BATCH", "0"))
```
| 常量 | 含义 | 谁用 |
|---|---|---|
| `THETA` | 旋转频率基数 θ（Qwen3.6 架构常量） | 旋转角度计算 |
| `ROTARY_DIM` | K 向量里带位置编码的维数（前 64 维） | 旋转 |
| `SUB_PAGES` | 每块的内核子页数（默认布局） | 无 full-attn 时的占位默认值 |
| `_SURGERY_BATCH` | 手术分批行数（0=不分批，控 NPU 临存峰值） | 主循环 chunk |

## 2. `_iter_kv(mr)`（32-50 行）——展平辅助

> **输入**：`mr`——model_runner　**输出**：`[(名字, 张量), ...]` 扁平列表
> **用途**：把嵌套的 kv_caches 摊平给 probe 分组统计
> **调用方**：cache_edit_probe（58 行）

```python
34      kvc = getattr(mr, "kv_caches", None)
35      if kvc is None:
36          return []
37      items = list(kvc.items()) if isinstance(kvc, dict) \
38          else list(enumerate(kvc))
39      out = []
40      for name, t in items:
41          if hasattr(t, "shape"):
42              out.append((str(name), t))
43          else:
44              try:
45                  for j, sub in enumerate(t):
46                      if hasattr(sub, "shape"):
47                          out.append((f"{name}[{j}]", sub))
48              except TypeError:
49                  pass
50      return out
```
| 变量 | 含义 |
|---|---|
| `kvc` | kv_caches 结构（dict 或 list——vllm-ascend 新旧版本形态不同） |
| `items` | `(键, 值)` 对列表：dict 用 items()（键=层名），list 用 enumerate（键=层号） |
| `name` / `t` | 单个条目的键 / 值（可能是张量，也可能是 [K,V] 对） |
| `j` / `sub` | 对内下标 / 子张量 |

- 41 `hasattr(t, "shape")`：**是张量吗**（张量才有 shape；list 没有）
- 43-47：不是张量 → 是 `[K,V]`/`[conv,ssm]` 对 → 拆成 `名字[0]`、`名字[1]` 两项
- 44/48：`try/except TypeError`——值既非张量又不可迭代（如 None）就跳过

## 3. `cache_edit_probe(self)`（53-64 行）

> **输入**：无　**输出**：JSON 字符串　**用途**：dump 本 rank 全部 KV 张量的 (shape, dtype) 统计
> **调用方**：EngineCore 的 probe op 经 collective_rpc 调（health 端点透出）

```python
54      mr = self.model_runner
55      out = {"rank": self.rank if hasattr(self, "rank") else -1,
56             "kv_caches_type": type(getattr(mr, "kv_caches", None)).__name__}
57      shapes = {}
58      for name, t in _iter_kv(mr):
59          if hasattr(t, "shape"):
60              shapes.setdefault((tuple(t.shape), str(t.dtype)), []).append(str(name))
61      out["kv_caches"] = [
62          {"shape": list(s), "dtype": d, "count": len(n), "names": n[:4]}
63          for (s, d), n in shapes.items()]
64      return json.dumps(out)
```
| 变量 | 含义 |
|---|---|
| `mr` | self.model_runner（借来的钥匙，第 1 册讲过） |
| `out` | 输出 dict（rank / 容器类型 / 张量统计） |
| `shapes` | **{(形状, dtype): [名字们]}** 分组字典 |
| `s` / `d` / `n` | 列表推导里解包：shape / dtype / 名字列表 |

- 55 `if hasattr(self, "rank") else -1`：防御——实例没有 rank 属性就填 -1
- 60 `setdefault(键, []).append(...)`：键不存在先建空列表再 append——**一行实现分组收集**
- 62 `n[:4]`：名字只带前 4 个样本（32 个同形状张量不用全列）
- **用途回顾**：部署新环境先跑它核对布局（手术索引数学按实测布局推）

## 4. 旋转的两个辅助（67-91 行）

### `_rotary_factors(delta, dtype, device)`（67-77 行）——旧路径

> **输入**：`delta` 位移量；`dtype`/`device` 目标张量属性　**输出**：`(cos, sin)` 各 [32]
> **调用方**：**当前主路径已不用它**（主循环改用 _inv_freq 批量算角度）——保留作参照/早期实现

```python
69      import math
70      half = ROTARY_DIM // 2
71      pos = -float(delta)
72      inv = [1.0 / (THETA ** (2.0 * i / ROTARY_DIM)) for i in range(half)]
73      cos = torch.tensor([math.cos(pos * f) for f in inv], dtype=dtype, device=device)
75      sin = torch.tensor([math.sin(pos * f) for f in inv], ...)
```
| 变量 | 含义 |
|---|---|
| `half` | 32（64 维两两配对成 32 对） |
| `pos` | 旋转角基准 = **−Δ**（往回转） |
| `inv` | 32 个频率倒数（i 越大频率越低——低维转得快） |
| `cos` / `sin` | 预算好的旋转系数 |

### `_inv_freq(device)`（80-91 行）——主路径用的频率表

> **输入**：device　**输出**：inv_freq 张量 [32]　**用途**：主循环逐行角度矩阵的频率列
> **调用方**：cache_edit_surgery 268 行

```python
80  _INV_FREQ_CACHE = {}     # 模块级缓存字典
83  def _inv_freq(device):
84      half = ROTARY_DIM // 2
85      key = f"{device}:{half}"
86      if key not in _INV_FREQ_CACHE:
87          inv = [1.0 / (THETA ** (2.0 * i / ROTARY_DIM)) for i in range(half)]
88          _INV_FREQ_CACHE[key] = torch.tensor(inv, dtype=torch.float32, device=device)
89      return _INV_FREQ_CACHE[key]
```
| 变量 | 含义 |
|---|---|
| `_INV_FREQ_CACHE` | **每进程算一次**的频率表缓存（键=设备+半维数） |
| `key` | 缓存键 |

和 _rotary_factors 的区别：那份连 cos/sin 都算好（单个角度）；这份只给频率表——**主循环里角度是 [m,32] 矩阵**（每行自己的 Δ），cos/sin 现算。

## 5. `_fa_layout(mr, fa, bs)`（94-119 行）——布局探测

> **输入**：`mr`；`fa`——spec 的 full_attn 段（只用 `fa["layer_indices"][0]`）；`bs`——块大小
> **输出**：`(page_rows, pages_per_block)`——翻译参数
> **用途**：从真实张量反推"逻辑坐标→张量下标"的换算规则
> **调用方**：cache_edit_surgery 221 行

（详细逐行讲解见你之前的问答，这里给档案卡级别的回顾 + 关键变量）

| 变量 | 含义 |
|---|---|
| `li0` | **li**yer **i**ndex 第 **0** 个——取样层号（后缀 0 = 取样惯例） |
| `K0` | 取样层的 K 张量（尺子） |
| `shape` | K0 形状，如 (12000, 128, 1, 256) |
| `page_rows` | shape[1]——**每页行数**（128 或 bs） |
| `pages_per_block` | `max(1, bs // page_rows)`——**每块页数**（12 或 1） |

判定链：形状必须 4 维且第 2 维 == 1 → `page_rows = shape[1]` → `bs % page_rows == 0` → 返回。两种合法布局：

```
12 子页: K=[num_blocks*12, 128, 1, 256] → (128, 12)
整块:    K=[num_blocks, 1536, 1, 256]   → (1536, 1)
换算公式: flat_page = 块号×pages_per_block + 块内偏移//page_rows
          row       = 块内偏移%page_rows
```

## 6. `_preflight(mr, spec, src_blocks, bs, page_rows, pages_per_block)`（122-185 行）——CPU 侧安检

> **输入**：`mr`；`spec`——完整施工图；`src_blocks`——链位置→物理块映射；后三个布局参数
> **输出**：`diag`——诊断 dict（通过时返回；**violation 抛 RuntimeError**）
> **用途**：所有索引上 NPU 前在 CPU 上验边界（越界上 NPU 崩的是向量核，不是 Python）
> **调用方**：cache_edit_surgery 224 行

```python
130      fa = spec.get("full_attn")
131      mb = spec.get("mamba")
132      errs, diag = [], {"page_rows": page_rows, ...}
135      if fa and fa.get("copies"):
136          li0 = fa["layer_indices"][0]
137          K0, V0 = mr.kv_caches[li0][0], mr.kv_caches[li0][1]
138          diag["fa_layer0"] = {"layer": li0, "shape": list(K0.shape), ...}
141          if pages_per_block > 1 and K0.shape[0] % pages_per_block != 0:
142              errs.append("layout mismatch suspected: ...")
145          mx_s = mx_d = mx_sr = mx_dr = -1
146          bad = []
147          for c in fa["copies"]:
148              db = c["dst_block"] * pages_per_block
149              if db + pages_per_block > K0.shape[0]:
150                  bad.append(("dst_block", c["dst_block"]))
151              for sp, dr in zip(c["src_abs"], c["dst_rows"]):
152                  cb, off = divmod(int(sp), bs)
153                  if cb >= len(src_blocks):
154                      bad.append(("src_chain_blk", cb)); continue
155                  spg = src_blocks[cb] * pages_per_block + off // page_rows
156                  mx_s, mx_d = max(mx_s, spg), max(mx_d, db + dr // page_rows)
157                  mx_sr, mx_dr = max(mx_sr, off % page_rows), max(mx_dr, dr % page_rows)
```
| 变量 | 含义 |
|---|---|
| `fa` / `mb` | spec 的两段 |
| `errs` | 错误清单（攒齐了一起抛） |
| `diag` | 诊断信息（形状/布局/最值——错误时一起输出） |
| `li0` / `K0` / `V0` | 取样层的层号 / K / V（用形状当边界基准） |
| `mx_s` / `mx_d` | 全部计划里**最大源页 / 最大目标页** |
| `mx_sr` / `mx_dr` | 最大源行 / 最大目标行 |
| `bad` | 无效块映射清单 |
| `c` | 一份拷贝计划（一个新块） |
| `db` | 该计划目标块的**基准页号** |
| `sp` / `dr` | 一行的源位置 / 目标行 |
| `cb` / `off` | `divmod(sp, bs)` 的商余：链上块号 / 块内偏移 |
| `spg` | 源页号 |

检查逻辑逐条：
- 141-142：**疑似布局错**——K 第 0 维不是 pages_per_block 整数倍
- 149-150：目标块的页范围越出总页数（K0.shape[0]）
- 152-154：源位置拆出的链块号越出 src_blocks 长度
- 155-157：算出本行的源页/目标页/行号，**只记录最大值**（159-166 行统一比边界——比逐行检查快）

```python
169      if mb and mb.get("groups"):
170          g0 = mb["groups"][0]
171          li0 = g0["layer_indices"][0]
172          conv0, ssm0 = mr.kv_caches[li0][0], mr.kv_caches[li0][1]
175          for g in mb["groups"]:
176              if max(g["src_slot"], g["dst_slot"]) >= conv0.shape[0]:
177                  errs.append(f"mamba slot OOB: ...")
```
| 变量 | 含义 |
|---|---|
| `g0` / `g` | 取样组 / 当前组 |
| `conv0` / `ssm0` | 取样 GDN 层的状态张量（shape[0]=总槽数） |

mamba 侧只查一件事：**槽号越界**（src/dst 槽 ≥ 总槽数）。

```python
181      if errs:
182          raise RuntimeError("cache_edit_surgery PREFLIGHT FAILED ... | diag=" + json.dumps(diag))
185      return diag
```
有错 → 抛，**带上完整 diag**（可诊断的失败，不是玄学崩溃）。

## 7. `cache_edit_surgery(self, spec_json)`（188-311 行）——主手术 ★

> **输入**：`spec_json`——JSON 字符串（第 4 册 6.7 节的 spec）
> **输出**：JSON 字符串 `{status, delta, fa_copies, mamba_groups, verify}`
> **用途**：本 rank 执行施工图的张量操作
> **调用方**：collective_rpc 广播（每 rank 各执行自己卡上的分片）

### 7.1 解析与准备（209-231 行）

```python
209      spec = json.loads(spec_json)
210      mr = self.model_runner
211      delta = spec["delta"]
212      bs = spec.get("block_size", 1536)
213      src_blocks = spec["src_blocks"]
215      fa = spec.get("full_attn")
220      if fa and fa.get("copies"):
221          page_rows, pages_per_block = _fa_layout(mr, fa, bs)
222      else:
223          page_rows, pages_per_block = 128, SUB_PAGES
224      _preflight(mr, spec, src_blocks, bs, page_rows, pages_per_block)
```
| 变量 | 含义 |
|---|---|
| `spec` | 解析后的施工图 dict |
| `delta` | 总删除量（**只回传不参与计算**） |
| `bs` / `src_blocks` / `fa` / `mb` | 块大小 / 块号映射表 / 两段施工图 |
| `page_rows` / `pages_per_block` | 221 实测；223 无 full-attn 拷贝时用默认占位（此时 FA 路径整体跳过） |

### 7.2 坐标翻译函数（226-231 行）

```python
226      def _phys_page(src_abs_val):
228          chain_blk, off = divmod(int(src_abs_val), bs)
229          phys = src_blocks[chain_blk]
230          return (phys * pages_per_block + off // page_rows,
231                  off % page_rows)
```
| 变量 | 含义 |
|---|---|
| `src_abs_val` | 源 token 的**绝对位置**（原流坐标） |
| `chain_blk` / `off` | 商：链上第几块；余数：块内偏移 |
| `phys` | 查映射表得**物理块号** |
| 返回值 | `(物理页号, 页内行号)` |

两级翻译：绝对位置 → (链块, 偏移) → (物理页, 行)。

### 7.3 full-attn 主循环（233-276 行）——批量 gather→rotate→scatter

```python
233      if fa:
234          for li in fa["layer_indices"]:
235              K, V = mr.kv_caches[li][0], mr.kv_caches[li][1]
238              s_pages, s_rows, d_pages, d_rows, deltas = [], [], [], [], []
239              for c in fa["copies"]:
240                  db = c["dst_block"] * pages_per_block
241                  for sp, dr, dlt in zip(c["src_abs"], c["dst_rows"], c["deltas"]):
242                      spg, srw = _phys_page(sp)
243                      s_pages.append(spg); s_rows.append(srw)
245                      d_pages.append(db + dr // page_rows)
246                      d_rows.append(dr % page_rows)
247                      deltas.append(dlt)
249              if not s_pages:
250                  continue
251              s_page = torch.tensor(s_pages, device=K.device)
252              s_row = torch.tensor(s_rows, device=K.device)
253              d_page = torch.tensor(d_pages, device=K.device)
254              d_row = torch.tensor(d_rows, device=K.device)
255              dlt_t = torch.tensor(deltas, device=K.device)
```
| 变量 | 含义 |
|---|---|
| `li` | 当前层号（16 层逐个跑——**每层张量独立，同样操作跑 16 遍**） |
| `K` / `V` | 本层的两个张量 |
| `c` / `db` | 一份拷贝计划 / 其目标块基准页 |
| `sp` / `dr` / `dlt` | 一行三元组（源位置/目标行/旋转量） |
| `spg` / `srw` | 源页 / 源行 |
| `s_pages`...`deltas` | **五个平行数组**（下标对齐：第 i 项描述第 i 行） |
| `s_page` / `s_row` / `d_page` / `d_row` / `dlt_t` | ↑ 的 torch 张量版（复数 list → 单数 tensor，`_t` 后缀=tensor；`device=K.device` 直接建在 NPU 上） |

239-247 是**索引大合并**：所有 copies 的行计划摊进同一组数组——一次批量操作代替逐块循环。

```python
257              n = len(s_pages)
258              chunk = _SURGERY_BATCH if _SURGERY_BATCH > 0 else n
259              for i in range(0, n, chunk):
260                  sl = slice(i, i + chunk)
261                  V[d_page[sl], d_row[sl], 0] = V[s_page[sl], s_row[sl], 0]
262                  k = K[s_page[sl], d_row[sl], 0]...  # 实际: K[s_page[sl], s_row[sl], 0]
262                  k = K[s_page[sl], s_row[sl], 0].to(torch.float32)   # [m, 256]
263                  d = dlt_t[sl]
264                  if bool((d != 0).any()):
265                      half = ROTARY_DIM // 2
266                      inv = _inv_freq(K.device)                       # [32]
267                      ang = (-d.float()[:, None]) * inv[None, :]      # [m, 32]
268                      c = torch.cos(ang)
269                      s = torch.sin(ang)
270                      x1, x2 = k[:, :half], k[:, half:ROTARY_DIM]
271                      x1n = x1 * c - x2 * s
272                      x2n = x1 * s + x2 * c
273                      k = torch.cat([x1n, x2n, k[:, ROTARY_DIM:]], dim=-1)
274                  K[d_page[sl], d_row[sl], 0] = k.to(K.dtype)
```
| 变量 | 含义 |
|---|---|
| `n` | 总行数 |
| `chunk` | 本批行数（不分批时 = n，循环只跑一趟） |
| `sl` | 本批的切片对象 |
| `k` | **gather 出来的 K 行** [m, 256]（fp32）——高级索引 `K[页数组, 行数组, 0]` 一次取 m 行 |
| `d` | 本批的 Δ 向量 |
| `half` / `inv` | 32 / 频率表 |
| `ang` | **角度矩阵** [m, 32]：每行自己的 −Δ × 每对的频率。**Δ=0 的行角度为 0 → cos=1/sin=0 → 恒等**，前后缀行混批无需 mask |
| `c` / `s` | cos / sin 矩阵（261 行的 c 是 copy 计划——同名不同作用域，源码里两处不相邻） |
| `x1` / `x2` | K 的前 32 维 / 33-64 维（NeoX 对：x1 配 x2） |
| `x1n` / `x2n` | 旋转后的两半——二维旋转公式 `x1'=x1·cos−x2·sin; x2'=x1·sin+x2·cos` |
| `torch.cat([...], dim=-1)` | 旋转后的 64 维 + **原样的后 192 维**拼回完整 256 |

- 261：**V 纯拷贝**（值向量不带位置）——一行完成整批
- 262：gather 后 `.to(torch.float32)`——bf16 精度不够做三角数学
- 274：`.to(K.dtype)` 降回 bf16 写入目标行
- **安全性依据**（源码 236-237 注释）：新块彼此不相交（目标行各写各的）+ 源块只读 → 批量无读写冲突

### 7.4 mamba 整槽拷贝（278-287 行）

```python
278      mb = spec.get("mamba")
279      if mb:
280          for g in mb["groups"]:
281              src, dst = g["src_slot"], g["dst_slot"]
282              for li in g["layer_indices"]:
283                  conv, ssm = mr.kv_caches[li][0], mr.kv_caches[li][1]
284                  conv[dst].copy_(conv[src])
285                  ssm[dst].copy_(ssm[src])
287      torch.npu.synchronize()
```
| 变量 | 含义 |
|---|---|
| `g` / `src` / `dst` | 一个组规格 / 源槽 / 目标槽 |
| `conv` / `ssm` | 本层 GDN 的两个状态张量 |
| `copy_()` | torch 的**原地拷贝**（尾部下划线 = in-place） |

287 `torch.npu.synchronize()`：等 NPU 真正写完才继续（NPU 操作默认异步提交）。

### 7.5 写回自检（289-311 行）

```python
290      verify = {"checked": 0, "mismatch": 0}
291      if fa and fa["copies"]:
292          li0 = fa["layer_indices"][0]
293          K = mr.kv_caches[li0][0]
294          c = fa["copies"][0]
295          for sp, dr in zip(c["src_abs"], c["dst_rows"]):
296              s_pg, s_rw = _phys_page(sp)
297              d_pg = c["dst_block"] * pages_per_block + dr // page_rows
298              d_rw = dr % page_rows
299              verify["checked"] += 1
300              if verify["checked"] <= 64:
301                  diff = float((K[d_pg, d_rw, 0] - K[s_pg, s_rw, 0]).abs().max())
302                  if diff > 0.01:
303                      verify["mismatch"] += 1
308      return json.dumps({"status": "ok", "delta": delta,
309                         "fa_copies": len(fa["copies"]) if fa else 0,
310                         "mamba_groups": len(mb["groups"]) if mb else 0,
311                         "verify": verify})
```
| 变量 | 含义 |
|---|---|
| `verify` | {检查行数, 不一致行数} |
| `c` | **第一份**拷贝计划（接缝块） |
| `diff` | 目标行与源行的最大绝对差 |

设计意图：接缝块的**前缀行**（Δ=0）写回后应与源行逐位相等——写通路的 sanity check；后缀行被旋转过必然不同（预期），checked/mismatch 计数交给引擎级测试判读；**serving 路径丢弃 verify**（`_delete_span_impl` 的 `r.pop("verify", None)`）。

## 8. 验证三件套（315-417 行）——e2e 测试专用

### `cache_edit_snapshot(self, spec_json)`（318-333 行）

> **输入**：`{"blocks": {"逻辑块号": 物理块id}, "layer_indices": [...]}`　**输出**：JSON 状态
> **用途**：手术前把指定块 K/V 克隆到**进程内存** `_SNAP`（留底）　**调用方**：test_surgery_e2e 系列

```python
315  _SNAP = {}          # 模块级：{层号: {逻辑块号: (K克隆, V克隆)}}
325      for li in spec["layer_indices"]:
326          KV = mr.kv_caches[li]
327          _SNAP[li] = {
328              int(j): tuple(KV[t][int(b) * SUB_PAGES:(int(b) + 1) * SUB_PAGES]
329                             .clone() for t in (0, 1))
330              for j, b in spec["blocks"].items()}
331      torch.npu.synchronize()
```
| 变量 | 含义 |
|---|---|
| `KV` | 本层的 [K, V] 对 |
| `j` / `b` | 逻辑块号（人看的）/ 物理块号（张量用的） |
| `t` | 通道：0=K，1=V |
| `.clone()` | **真拷贝**（不 clone 只是视图，手术会改穿） |

328：切片 `[b*12 : (b+1)*12]`——取这个物理块的 12 个子页。

### `cache_edit_compare(self, spec_json)`（336-384 行）

> **输入**：`{"blocks", "seams": {逻辑块号: 接缝行号}, "layer_indices", "tol"}`　**输出**：逐层统计
> **用途**：手术后对账——**接缝感知**（前缀行应零差异，后缀行被旋转应有差异）
> **调用方**：e2e 测试

```python
346      seams = {int(k): v for k, v in spec.get("seams", {}).items()}
347      tol = spec.get("tol", 0.5)
348      out, n_cmp = {}, 0
349      for li in spec["layer_indices"]:
351          snap = _SNAP.get(li)
355          for j, b in spec["blocks"].items():
360              seam = seams.get(j, 0)
361              for t in (0, 1):
362                  cur = KV[t][b * SUB_PAGES:(b + 1) * SUB_PAGES].to(torch.float32)
363                  ref = snap[j][t].to(torch.float32)
364                  d = (cur - ref).abs()
365                  for r in range(1536):
366                      page, row = r // 128, r % 128
367                      dr = d[page, row, 0]
368                      key = ("k" if t == 0 else "v") + ("pre" if r < seam else "suf")
369                      a = acc.setdefault(key, [0.0, 0, 0])
370                      a[0] = max(a[0], float(dr.max()))
371                      a[1] += int((dr > tol).sum())
372                      a[2] += 256
```
| 变量 | 含义 |
|---|---|
| `seams` / `tol` | 接缝行号表 / 容差 |
| `out` / `n_cmp` | 逐层结果 / 比较计数 |
| `snap` | 该层的底片 |
| `seam` | 本块的接缝行——**行号 < seam 是前缀行（未旋转）** |
| `cur` / `ref` | 当前值 / 底片值（都升 fp32） |
| `d` | 差异张量 |
| `r` / `page` / `row` | 块内行号 0..1535 / 所在页 / 页内行 |
| `key` | 统计键四种：`kpre/ksuf/vpre/vsuf` |
| `acc` / `a` | 累加器 {键: [最大差, 超差数, 总数]} / 单键条目 |
| `dr` | 一行 256 维的差异向量 |

370-372：三个统计量——最大差、超容差行数、总行数（`+256` = 每行 256 维都算一行当量）。**这是手术正确性的核心验证**：kpre/vpre 必须 0 差异，ksuf/vsuf 记录旋转引入的（预期）差异。

### `cache_edit_sample(self, spec_json)`（387-417 行）

> **输入**：`{"blocks", "rows": [块内行号], "layer"}`　**输出**：指定行的若干维数值
> **用途**：差异结构诊断（当年排查"旋转维对不对/非旋转维是否被误伤"全靠它）　**调用方**：e2e 调试

```python
399      for j, b in spec["blocks"].items():
400          ref = snap.get(j)
401          for r in spec["rows"]:
402              page, row = r // 128, r % 128
403              cur0 = [round(float(KV[0][b * SUB_PAGES + page, row, 0][i]), 3)
404                      for i in (0, 31, 32, 63, 200)]
405              ent = {"curK": cur0}
406              if ref is not None:
407                  rv = [round(float(ref[0][page, row, 0][i]), 3) for i in (0, 31, 32, 63, 200)]
408                  ent["snapK"] = rv
409                  cur1 = [round(float(KV[1][b * SUB_PAGES + page, row, 0][i]), 3) for i in (0, 200)]
410                  ent["curV"] = cur1
411                  ent["snapV"] = [round(float(ref[1][page, row, 0][i]), 3) for i in (0, 200)]
412              out["rows"][f"blk{j}_r{r}"] = ent
```
| 变量 | 含义 |
|---|---|
| `cur0` / `rv` / `cur1` | 当前 K / 底片 K / 当前 V 的抽样值 |
| `ent` | 一行的输出条目 {curK, snapK, curV, snapV} |
| 抽样维 `(0, 31, 32, 63, 200)` | **精心挑选**：0/31 是一对旋转维（x1 首尾）、32/63 是配对维（x2）、200 是非旋转维（应原样不动） |

输出键 `f"blk{j}_r{r}"`：块号+行号定位一行，对比 curK vs snapK 逐维看旋转是否符合预期。
