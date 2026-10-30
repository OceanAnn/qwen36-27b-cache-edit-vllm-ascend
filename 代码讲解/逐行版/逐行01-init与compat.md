# 逐行精讲 01：`__init__.py`（79 行）+ `compat.py`（165 行）

> 配套概念版：第 1 讲。本版只讲代码力学：每行干什么、每个变量是什么、谁调用谁。

## 读法约定

每个函数先给**档案卡**：

> **输入**：…　**输出**：…　**用途**：…　**调用方**：…（在哪个文件的哪一行被调）

然后逐块讲解。行号 = 源文件真实行号，`→` 表示数据流向。

---

# Part A　`cache_edit_plugin/__init__.py`

## A0. 本文件全景（谁调它、它调谁）

```
vLLM 启动 → 每个进程 import vllm → 入口点机制自动调用 register()
                                      │（本文件唯一的对外入口）
                                      ├─→ compat.check()        ← 拿到探测报告
                                      │
                                      ├─ 引擎侧 4 点全 ok？
                                      │    ├ 是 → serving.register_serving()
                                      │    │      ├ patch_build_app()    （只在 API 进程咬合）
                                      │    │      └ patch_engine_core()  （只在 EngineCore 进程咬合）
                                      │    └ 否 → 打印 DISABLED
                                      │
                                      └─ npu_worker 点 ok？
                                           ├ 是 → NPUWorker 类挂 5 个方法（只在 4 个 Worker 进程咬合）
                                           └ 否 → 打印 DISABLED → return
```

## A1. 模块级代码（28-32 行）

```python
28  import os
```
导入标准库 `os`。后面只用它的两个功能：`os.environ.get`（读环境变量）、`os.getpid`（拿进程号）。

```python
30  from . import compat
```
相对导入：`.` = 当前包 `cache_edit_plugin`。**import 的副作用**：compat.py 整个被执行一遍（它顶层只有常量赋值，执行是安全的）。之后所有访问写成 `compat.函数名`。
**为什么不用 `from .compat import check`**：compat 里函数多，逐个导入麻烦且容易漏；拿模块对象统一访问更清晰。

```python
32  _ENABLED = os.environ.get("CACHE_EDIT_PLUGIN") == "1"
```

| 变量 | 类型 | 含义 |
|---|---|---|
| `_ENABLED` | bool | 插件总开关 |

- `os.environ.get(名字)`：读环境变量，**不存在返回 None，不抛异常**（对比 `os.environ[名字]` 不存在会 KeyError）
- `== "1"`：必须精确等于字符串 `"1"`。`"true"`/`"on"`/`"yes"` 都算关——启动脚本写错值时插件静默关闭，这是故意的保守设计
- `_` 前缀：Python 惯例"模块私有"
- **执行时机**：import 本包时（每个进程各跑一次），此后不再变

## A2. `register()`（35-79 行）

> **输入**：无参数
> **输出**：无返回值（纯副作用函数——给别的类打补丁、打印日志）
> **用途**：vLLM 入口点回调，按进程角色装配插件
> **调用方**：vLLM 的插件加载器——每个进程 import vllm 时自动调用一次（不在我们代码里的任何地方被显式调用）

```python
36      """vllm.general_plugins entry point —— 在每个进程的 vllm import 时调用。"""
37      if not _ENABLED:
38          return
```
开关关闭 → 立即返回。**39 行之后的所有代码都不执行**——这就是"关闭即零足迹"的实现：不 import serving、不碰任何类。

```python
40      ok, report = compat.check()
41      print(f"[cache-edit-plugin] compat probe (pid={os.getpid()}):\n"
42            f"{compat.format_report(report)}", flush=True)
```

| 变量 | 类型 | 含义 |
|---|---|---|
| `ok` | bool | 五个依赖点**全部**通过才 True |
| `report` | dict | `{vllm_version, ascend_version, points:{五点各自状态}, ok}` |

- `os.getpid()`：进程号。六个进程各打一份日志，靠 pid 分辨谁是谁
- `flush=True`：强制立刻输出。**为什么**：子进程的 stdout 有缓冲，不加 flush 日志可能延迟/丢失/乱序——排障时致命
- 注意 `ok` 在这里**拿到但没用**（下面用的是 `report["points"][...]` 逐点判断）——留作可读性

```python
47      if all(report["points"][p]["status"] == "ok"
48             for p in ("hasher_shim", "block_pool", "block_hash",
49                       "engine_core")):
```
- `for p in (...)`：生成器，逐个产出四个依赖点名字
- `all(生成器)`：全部为 True 才 True，遇到第一个 False 短路返回
- **为什么是这四个**：serving.py 的两个补丁（build_app + engine_core）依赖引擎侧的接口形状；`npu_worker` 点是 worker 专用的，分开判断——某进程缺 NPUWorker 不应该挡住 serving 补丁（反之亦然）

```python
50          try:
51              from . import serving
52              serving.register_serving()
53          except Exception as e:
54              print(f"[cache-edit-plugin] serving patch skipped: {e}",
55                    flush=True)
56      else:
57          print("[cache-edit-plugin] serving DISABLED: engine-side compat "
58                "points missing (native server still available)", flush=True)
```
- 51 行 `from . import serving`：**函数体内延迟导入**。探测不过就完全不加载 serving（省资源，也避免在不兼容进程里炸）
- `except Exception` 兜底：serving 内部 patch 失败**只打印不抛**——绝不能因为插件装配失败把宿主进程搞挂
- else 分支：明确说出"原生服务仍可用"——给运维的承诺写进日志

```python
61      if report["points"]["npu_worker"]["status"] != "ok":
62          print("[cache-edit-plugin] NPUWorker patch DISABLED: ...")
64          return
```
npu_worker 点失败 → 打印后 `return`。**为什么敢直接 return**：61 行之后只剩 worker 补丁这一件事了，没有别的路径。

```python
65      cls = compat.get_npu_worker_class()
66      if cls is None:  # pragma: no cover
67          return
68      if getattr(cls, "_cache_edit_patched", False):
69          return
70      from . import worker_ops
```

| 变量 | 类型 | 含义 |
|---|---|---|
| `cls` | type（类对象本身，不是实例） | vllm-ascend 的 NPUWorker 类 |
| `e` | Exception | serving 补丁失败的异常对象（只在 53 行用） |

- 66 行 `# pragma: no cover`：给测试覆盖率工具的注释"这行不会被测试覆盖"——探测 ok 但拿不到类的组合理论上不可达，纯防御
- 68 行 `getattr(cls, "_cache_edit_patched", False)`：**三参数 getattr**——属性存在返回它，**不存在返回默认值 False**（两参数 getattr 不存在会抛 AttributeError）。判"这个类是不是已经被我补过"——**幂等保护**，防止重复装配
- 70 行延迟导入 worker_ops，理由同 51 行

```python
72      cls.cache_edit_probe = worker_ops.cache_edit_probe
73      cls.cache_edit_surgery = worker_ops.cache_edit_surgery
74      cls.cache_edit_snapshot = worker_ops.cache_edit_snapshot
75      cls.cache_edit_compare = worker_ops.cache_edit_compare
76      cls.cache_edit_sample = worker_ops.cache_edit_sample
77      cls._cache_edit_patched = True
78      pid = os.getpid()
79      print(f"[cache-edit-plugin] NPUWorker patched (pid={pid})", flush=True)
```
**本文件的核心五+一行**：
- 72-76：`类.属性 = 模块里的函数`——把普通函数**赋值为类属性**。Python 规则：函数一旦成为类属性就是方法；实例调用 `w.cache_edit_surgery(x)` 时自动变成 `worker_ops.cache_edit_surgery(w, x)`——`w`（实例）被塞进第一个参数，这就是 worker_ops 里 `self` 的来源（上一轮问答讲过）
- 77：打上幂等标记（68 行查的就是它）
- 78-79：打成功日志

## A3. 本文件变量总表

| 变量 | 哪里 | 类型 | 一句话 |
|---|---|---|---|
| `_ENABLED` | 模块级 | bool | 环境变量总开关 |
| `ok` | register | bool | 五点全绿（本函数内未直接使用） |
| `report` | register | dict | 探测报告（逐点判断用） |
| `cls` | register | type | NPUWorker 类对象 |
| `e` | register | Exception | 装配异常（打印用） |
| `pid` | register | int | 进程号（日志用） |

---

# Part B　`cache_edit_plugin/compat.py`

## B0. 本文件全景

```
被调用关系（谁用 compat）：
  __init__.register ─→ check() / format_report() / get_npu_worker_class()
  serving ──────────→ get_engine_core_class() / get_report()
  surgery_planner ──→ make_hasher_shim() / get_block_hash_factory()
                      get_kv_cache_specs()
  compat 内部 ──────→ get_block_pool_class() / get_kvcache_block_class()
                      （只给两个探测函数用）
```

## B1. 模块级代码（20-35 行）

```python
20  from types import SimpleNamespace
```
标准库的"空壳对象"：`SimpleNamespace(a=1, b=2)` 生成一个 `.a`/`.b` 都能访问的对象。B4 的垫片靠它。

```python
23  _VLLM_VER = None
24  _ASCEND_VER = None
```
**懒缓存槽**：第一次调版本函数时填入，之后直接返回。`None` = "还没查过"。

```python
27  _DEP_POINTS = (
28      "hasher_shim", "block_pool", "block_hash",
29      "engine_core", "npu_worker",
30  )
```

| 变量 | 类型 | 含义 |
|---|---|---|
| `_DEP_POINTS` | tuple[str] | 五个依赖点的名字——check() 的遍历顺序、报告的键序都由它定义 |

```python
35  _LAST_REPORT = None
```
**最近一次探测报告的存放处**。check() 结束时写入；serving 的 health 端点经 `get_report()` 读它——让运维不翻启动日志就能看探测结果。

## B2. `get_report()`（38-40 行）

> **输入**：无　**输出**：dict 或 None　**用途**：暴露最近一次探测报告
> **调用方**：serving.py 的 health 端点（`compat.get_report()`）

```python
40      return _LAST_REPORT
```
一行：返回模块全局变量。check() 没跑过就是 None。

## B3. `get_vllm_version()`（43-51 行）/ `get_ascend_version()`（54-62 行）

> **输入**：无　**输出**：版本字符串（或 "unknown" / "error:..."）
> **用途**：探测报告的版本信息栏　**调用方**：check()（146 行）

两个函数结构完全相同，以第一个为例：

```python
43  def get_vllm_version():
44      global _VLLM_VER
45      if _VLLM_VER is None:
46          try:
47              import vllm
48              _VLLM_VER = getattr(vllm, "__version__", "unknown")
49          except Exception as e:  # pragma: no cover
50              _VLLM_VER = f"error:{e}"
51      return _VLLM_VER
```

- 44 行 `global _VLLM_VER`：Python 作用域规则——函数内**给**全局变量赋值必须先声明 global，否则会创建一个同名局部变量（读了但没赋值则不需要）
- 45 行：`None` 兼作"未缓存"标记——**查一次用到底**
- 47 行函数体内 import：懒加载（模块级 import 会在任何进程都执行，有些进程环境缺依赖）
- 48 行 `getattr(vllm, "__version__", "unknown")`：包没写版本号时兜底成字符串
- 49-50：import 失败不抛，把错误编码进返回值（`"error:No module..."`）——探测报告里能看到真实原因

## B4. `make_hasher_shim(token_ids)`（66-72 行）

> **输入**：`token_ids`——token id 的列表（任意 token 流）
> **输出**：一个 SimpleNamespace 实例（伪装成 vLLM Request 的空壳）
> **用途**：喂给 vLLM 的 `request_block_hasher`，让它为"没有 Request 对象的裸 token 流"算块哈希
> **调用方**：surgery_planner.py 的 `chain_hashes()`（85 行：`self.hasher(compat.make_hasher_shim(token_ids))`）

```python
68      return SimpleNamespace(
69          block_hashes=[], all_token_ids=list(token_ids),
70          num_tokens=len(token_ids), mm_features=None, mm_hashes=None,
71          mm_positions=None, mm_items=None, lora_request=None, cache_salt=None,
72          prompt_embeds=None)
```

| 字段 | 值 | vLLM 那边怎么读它 |
|---|---|---|
| `block_hashes` | `[]` | 增量哈希的**结果收集处**——hasher 会往里填每块的哈希 |
| `all_token_ids` | `list(token_ids)` | **唯一带真实数据的字段**——哈希链的内容来源。`list()` 是防御性拷贝，防外部改原列表影响哈希 |
| `num_tokens` | `len(token_ids)` | 长度信息 |
| `mm_*` 四件套 | `None` | 多模态特征——纯文本场景全是 None |
| `lora_request` / `cache_salt` / `prompt_embeds` | `None` | LoRA/缓存盐/提示嵌入——不用 |

**原理**：vLLM 的 hasher 只会访问这些字段名，不检查对象类型——空壳 + 正确字段集 = 骗过它。这是"伪造最小接口面"手法。

## B5. 五个 getter（76-111 行）

五个函数同一个模式：**函数体内 import 内部符号 → 返回它**。逐个档案卡：

### `get_block_hash_factory()`（76-79 行）
> **输入**：无　**输出**：`make_block_hash_with_group_id` **函数对象**
> **用途**：块哈希键的构造器——vLLM 哈希表的键是 `(内容哈希, 缓存组id)` 二元组，同一块内容在 full-attn 组和 mamba 组是**两个不同的键**，必须带组号构造
> **调用方**：surgery_planner.__init__（64 行 `self._mkkey = compat.get_block_hash_factory()`），之后 planner 全程用 `self._mkkey(哈希, 组号)` 造键

### `get_kv_cache_specs()`（82-85 行）
> **输入**：无　**输出**：`(FullAttentionSpec, MambaSpec)` 两个**类**
> **用途**：planner 拿它们做 `isinstance(组.spec, FullAttentionSpec)` 判断——把引擎的缓存组分类成"全注意力"和"GDN"两类
> **调用方**：surgery_planner.__init__（62 行）

### `get_block_pool_class()`（88-91 行）
> **输入**：无　**输出**：`BlockPool` 类（不是实例）
> **用途**：拿**类本身**做接口探测（hasattr 查方法存在性）——实例在引擎里，这里拿不到也不需要
> **调用方**：compat 自己的 `_probe_block_pool()`（116 行）

### `get_kvcache_block_class()`（94-97 行）
> **输入**：无　**输出**：`KVCacheBlock` 类
> **用途**：同上——探测 `block_hash` property / `reset_hash` 方法 / dataclass 字段
> **调用方**：compat 自己的 `_probe_block_hash()`（127 行）

### `get_engine_core_class()`（101-104 行）
> **输入**：无　**输出**：`EngineCore` 类
> **用途**：serving 要钩它的 `get_supported_tasks` 方法（启动握手必经点）来抓实例
> **调用方**：serving.patch_engine_core（1115 行）

### `get_npu_worker_class()`（108-111 行）
> **输入**：无　**输出**：`NPUWorker` 类，或 None
> **用途**：给 `__init__.register` 打 worker 补丁用

```python
109      from vllm_ascend.worker import worker as npu_worker_mod
110      return getattr(npu_worker_mod, "NPUWorker", None)
```
- 109 行：**导入模块**而不是 `from ... import NPUWorker`——后者在类不存在时直接 ImportError 炸掉；前者拿到模块对象后再查
- 110 行：三参数 getattr，类不存在返回 None（调用方 66 行判断 None 就放弃）——**缺失是可表达的结果，不是异常**

## B6. `_probe_block_pool()`（115-123 行）

> **输入**：无　**输出**：`missing`——缺失方法名的列表（空列表 = 全通过）
> **用途**：探测 BlockPool 是否有插件要调的五个方法
> **调用方**：check()（167 行）

```python
116      bp = get_block_pool_class()
117      missing = []
118      for name in ("get_new_blocks", "get_cached_block", "free_blocks",
119                  "touch", "reset_prefix_cache"):
120          if not hasattr(bp, name):
121              missing.append(name)
122      # 实例属性在 __init__ 建立，类层探测到方法即可；属性存在性靠实例运行时验证
123      return missing
```

| 变量 | 类型 | 含义 |
|---|---|---|
| `bp` | type | BlockPool 类 |
| `missing` | list[str] | 缺失的方法名 |
| `name` | str | 当前检查的方法名 |

- `hasattr(bp, name)`：类上有没有这个名字的属性（方法也是属性）
- 五个方法 = planner 对块池的全部调用形状：`get_new_blocks`（领新块）/`get_cached_block`（查缓存块）/`free_blocks`（还块）/`reset_prefix_cache`（清缓存）——**check() 只探测这四个 + touch，但列表里写全了实际要用的五个**
- 122 行注释：类的方法在 class 定义时就存在，所以类层 hasattr 够用；实例属性（如 `cached_block_hash_to_block` 字典）要等构造才有——那些只能运行时碰（planner 直接用，炸了就是 RuntimeError → 409 降级）

## B7. `_probe_block_hash()`（126-143 行）

> **输入**：无　**输出**：`missing`（缺失项列表）
> **用途**：探测 KVCacheBlock 的"哈希 write-once"接口
> **调用方**：check()（176 行）

```python
127      blk = get_kvcache_block_class()
128      missing = []
131      if not hasattr(blk, "block_hash"):
132          missing.append("block_hash(property)")
133      if not hasattr(blk, "reset_hash"):
134          missing.append("reset_hash(method)")
135      from dataclasses import fields as _dc_fields
136      try:
137          names = {f.name for f in _dc_fields(blk)}
138          for f in ("_block_hash", "block_id", "ref_cnt"):
139              if f not in names:
140                  missing.append(f)
141      except TypeError:
142          missing.append("not_dataclass")
143      return missing
```

| 变量 | 类型 | 含义 |
|---|---|---|
| `blk` | type | KVCacheBlock 类 |
| `names` | set[str] | 该 dataclass 的全部字段名（**集合推导式** `{f.name for f in ...}`） |
| `f` | str | 当前检查的字段名（135 行里 f 是 fields 函数，143 行前 f 是字段名——同一字母两个作用域内不同含义，别混） |

- 131-134：查两个方法。`block_hash` 是 **property**（读它走 getter——setter 里有 `assert self.block_hash is None`，强制一块只能设一次哈希，这就是 write-once，planner 注册时依赖这个语义）
- 135 `from dataclasses import fields as _dc_fields`：临时起个别名，避免污染模块命名
- 137：`fields(类)` 返回字段描述符列表；不是 dataclass 的类传进去抛 TypeError → 141 行接住，记 "not_dataclass"
- 138 三个字段：`_block_hash`（property 的底层存储）、`block_id`（物理块号——planner 全程用）、`ref_cnt`（引用计数）

## B8. `check()`（146-208 行）——本文件主流程

> **输入**：无
> **输出**：`(ok, report)` 二元组——ok: bool；report: dict
> **用途**：五点启动探测，产出报告
> **调用方**：`__init__.register`（40 行）

```python
152      report = {
153          "vllm_version": get_vllm_version(),
154          "ascend_version": get_ascend_version(),
155          "points": {},
156      }
```
初始化报告骨架。`points` 先空着，下面逐点填。

```python
159      try:
160          make_hasher_shim([1, 2, 3])
161          report["points"]["hasher_shim"] = {"status": "ok"}
162      except Exception as e:
163          report["points"]["hasher_shim"] = {"status": "error", "detail": repr(e)}
```
**点 1 的探测方式与众不同**：不是查别人，是**真的构造一次垫片**（喂三个假 token id）——能建出来就说明字段集合法。`repr(e)` 把异常转成带类型的字符串（比 str(e) 信息多）。

```python
165      try:
166          missing = _probe_block_pool()
167          report["points"]["block_pool"] = (
168              {"status": "ok"} if not missing
169              else {"status": "missing", "detail": f"methods {missing}"})
170      except Exception as e:
171          report["points"]["block_pool"] = {"status": "error", "detail": repr(e)}
```
**点 2**。注意三态结构，五点全部同构：

| status | 含义 | 谁产出 |
|---|---|---|
| `"ok"` | 通过 | 一切正常 |
| `"missing"` | 接口缺方法/字段 | 探测函数返回 missing 列表 |
| `"error"` | 探测本身炸了（import 失败等） | except 分支 |

```python
174      # 点 3：_probe_block_hash()（同构，略）
183      # 点 4：get_engine_core_class() + hasattr(ec, "get_supported_tasks")
194      # 点 5：get_npu_worker_class()，None → missing
```
点 4 多一步：拿到 EngineCore 类后还要 `hasattr(ec, "get_supported_tasks")`——钩子方法必须存在。点 5：类拿不到就是 missing。

```python
203      ok = all(
204          report["points"][p]["status"] == "ok" for p in _DEP_POINTS)
205      report["ok"] = ok
206      global _LAST_REPORT
207      _LAST_REPORT = report
208      return ok, report
```
- 203：五点全 ok 才 ok（生成器 + all）
- 206-207：**写全局报告缓存**（health 端点的数据源）。206 行 `global` 声明和 B3 讲的一样：函数内给全局变量赋值必须声明

## B9. `format_report(report)`（211-219 行）

> **输入**：report（check() 的产出）　**输出**：多行字符串
> **用途**：把报告排版成日志文本　**调用方**：`__init__.register`（42 行）

```python
212      lines = [f"vllm={report.get('vllm_version')} "
213               f"vllm-ascend={report.get('ascend_version')}"]
214      for p in _DEP_POINTS:
215          pt = report["points"].get(p, {})
216          extra = pt.get("detail", "")
217          lines.append(f"  [{pt.get('status', '?')}] {p}"
218                       + (f" ({extra})" if extra else ""))
219      return "\n".join(lines)
```

| 变量 | 类型 | 含义 |
|---|---|---|
| `lines` | list[str] | 逐行文本（首行版本号，后面五点各一行） |
| `pt` | dict | 单个点的状态 dict `{"status":..., "detail":...}` |
| `extra` | str | 详情文本（ok 状态没有 detail，`get` 默认空串） |

- `.get(p, {})` / `.get('detail', "")`：**全部用 get 带默认值**——报告结构再怎么变也不抛
- 217-218：条件拼接——有详情才加括号

输出效果：
```
vllm=0.25.0 vllm-ascend=0.9.1
  [ok] hasher_shim
  [ok] block_pool
  ...
```

## B10. compat.py 变量总表

| 变量 | 哪里 | 含义 |
|---|---|---|
| `_VLLM_VER` / `_ASCEND_VER` | 模块级 | 版本号懒缓存 |
| `_DEP_POINTS` | 模块级 | 五点名单（遍历依据） |
| `_LAST_REPORT` | 模块级 | 最近报告（health 数据源） |
| `token_ids` | make_hasher_shim 入参 | 要算哈希的 token 流 |
| `bp` / `blk` / `ec` | 探测函数 | 被探测的三个类 |
| `missing` | 探测函数输出 | 缺失项清单 |
| `names` | _probe_block_hash | dataclass 字段名集合 |
| `report` / `ok` | check | 报告与其总判定 |
| `pt` / `extra` / `lines` | format_report | 排版用局部量 |
