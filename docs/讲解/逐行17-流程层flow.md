# 逐行 17：主管线 `flow.py`（逐行注释版，522 行全）

> **⚠️ 契约 v2 注记（purge-legacy-contract，2026-10-30）**：三处
> 分流/清理影响：(1) `is_cache_edit_request` 收敛为「session_id
> 或 cache_control 标记」，退役字段不再参与分流；(2) sid 解析
> 只读 `request.session_id`（cache_edit_id 优先级与 cache_labels
> 告警移除）；(3) 退役字段 400 循环删除，标记扫描保留（对象
> 形态校验）。管线机器删 `_get_bs/_mini_prefill/_fill_holes`
> （洞块补洞）与 skip_blocks/hole_blocks/blocks_skipped 透传
> （delete_spans 纯删除）。先答后删/三态分类/追平/账本语义
> 不变。


> flow = 托管请求的**总指挥**。前面所有部件（协议字段、分流、物化、注册表、
> 账本）都由它编排；后面所有通道（UTILITY、生成）都由它调用。
> 一句话管线：
>
>     门禁 → 契约校验 → 三态分类 → [追平] → 有效 prompt 物化
>     → 生成（先答）→ fresh 手术（后删）→ 注册 + 写账本 → 回执
>
> 建议对照逐行 16（materialize）与逐行 19（kv_cache_editor）阅读——
> flow 对它们各有一个调用点。

---

## §1 模块 docstring（L1-20）

```python
L1    # SPDX-License-Identifier: Apache-2.0
L2    """Cache Edit —— chat 托管流程（multi-instance-cache-edit 契约）。
 
L4    每请求管线（先答后删 + 三态分类 + 追平）：
      # ← ↓ L6-16：管线八步总纲——正文 §5.6 的 handle_chat 逐步对应：
L6        1. 契约校验（退役字段 400 / 标记扫描——非法值 400）
L7        2. 三态分类（本地记录 → carried-local；候选 → 查共享账本一次 →
L8           carried-locally-missing / fresh；账本不可达 → 候选当 fresh 降级）
L9        3. 追平（prefill 前）：本地态物化 → 逐 token 前缀比对守卫 →
L10          delete_spans 剔除别处执行的删除 → 压缩链（失败退全量）
L11        4. 有效 prompt = 共享态物化（carried 剥离、fresh 保留渲染——先答后删）
L12        5. 生成（fresh 内容在本轮上下文，TTFT 与不带删除的请求一致）
L13        6. 生成后：fresh 手术（当前请求链）→ 最终链
L14        7. 注册（链, 本地记录）原子更新；fresh 执行 → 响应前追加写透账本；
L15           手术失败也写透（claim 语义：下轮追平自愈 KV）
L16        8. 回执：cache_deleted_input_tokens 仅计本轮 fresh 删除
      # ← 八步中两个最关键的设计决策：
        #   · 步骤 4/5 = **先答后删**（fresh 内容本轮照常参与生成，手术在
        #     步骤 6 才做）——用户拿到的回答与"没删过"时同质；
        #   · 步骤 7 的 claim 语义 = 手术失败也记账——**账本记录的是
        #     "客户端意图已确认"而非"KV 已改"**，差异由下轮追平抹平
 
L18   命令通道：EngineCoreRequestType.UTILITY（引擎主循环串行，与调度器
L19   天然互斥）——引擎侧零改动，手术复用 delete_span/delete_spans 机器。
      # ← 通道声明：flow 对引擎的全部命令走 UTILITY（逐行19 §2-§4 讲
        #   这条 IPC 的每一跳）——替代插件时代的 ZMQ 侧信道 + drain
L20   """
 
L22   import json
      # ← SSE 帧序列化（§7 的 sse()）
L23   import time
      # ← 回执 created / surgery 耗时
L24   import uuid
      # ← 请求 id（rid）生成
 
L26   from vllm import SamplingParams
      # ← 生成参数（temperature/max_tokens）——flow 自己构造采样参数，
      #   因为托管路径绕开了上游 serving_chat 的参数装配
L28   from . import materialize
      # ← 物化层（逐行16）
L29   from .state import SessionRegistry
      # ← 注册表类（逐行15 §2）
L30   from .ledger import get_ledger
      # ← 账本工厂（逐行15 §3）
 
L32   # 开放范围总开关（internal-only）：定义于包 __init__（单一来源）。
L33   from . import API_ENABLED
      # ← 从包根导入门禁布尔（逐行15 §1 L50）——handle_chat 第一行就查它
```

## §2 API 进程侧全局状态（L35-43）

```python
L35   # ---------------- API 进程侧状态 ----------------
L36   _REGISTRY = SessionRegistry()   # 实例内内存态：链 + 本地记录（追平原料）
      # ← 模块级单例：整个 API 进程的会话注册表。api.py 也直接引用它
      #   （flow._REGISTRY）做 inspect/reset——同一实例同一份态
L37   _LEDGER = get_ledger()          # 共享删除账本（memory/http/redis）
      # ← 模块级单例：import 时按环境变量构造一次（进程生命周期不变）。
      #   多实例部署时三个后端的选择决定"账本是否真的共享"
L38   _BLOCK_SIZE = None
      # ← 引擎块大小缓存（int，如 1536）。None = 未探测——首个需要它的
      #   请求走 _get_bs() 向引擎 probe 一次后冻结
L39   _TOKENIZER = None
      # ← 分词器缓存。None = 未取得——_get_tokenizer() 从 serving_chat
      #   的 renderer 惰性取一次后冻结（分词器进程内不变）
 
L42   def _log(msg):
      # ← 统一日志出口（grep "[cache-edit]" 即得全部托管路径日志）
L43       print(f"[cache-edit] {msg}", flush=True)
      # ← print + flush：容器日志即时可见；不用 logging 保持与其他
      #   cache-edit 模块（ledger._warn）同口径
 
L46   def _get_tokenizer(serving_chat=None):
      # ← 分词器惰性获取器。参数 serving_chat = 上游聊天 handler（可 None，
      #   如 api.py 的 _tok 以 None 初次触发后从此缓存读）。返回 tokenizer
      #   或 None（还取不到）
L47       """API 进程 tokenizer（serving_chat 的 renderer.tokenizer）。"""
L48       global _TOKENIZER
L49       if _TOKENIZER is None:
L50           if serving_chat is not None:
L51               tok = getattr(getattr(serving_chat, "renderer", None),
L52                             "tokenizer", None)
              # ← 双层 getattr 防御：serving_chat → renderer → tokenizer，
              #   任一环节缺失都得 None 而不是 AttributeError
L53               if tok is not None:
L54                   _TOKENIZER = tok
              # ← 拿到才写缓存（拿不到保持 None，下次再试）
L55       return _TOKENIZER
```

## §3 引擎命令与补洞（L58-89）—— UTILITY 通道的 API 侧封装

```python
L58   # ---------------- 引擎命令（UTILITY 通道）----------------
 
L59   async def _rpc_async(eng, cmd, timeout=None):
      # ← UTILITY 调用的统一封装。eng = engine_client（AsyncLLM）；
      #   cmd = 命令 dict（如 {"op": "probe"}）；timeout = 秒或 None。
      #   返回引擎侧 handle() 的回执 dict
L60       import asyncio
      # ← 函数内 import（避免模块顶层为一个小函数拉 asyncio——
      #   顺带让"无任何托管请求"的进程不预载）
L61       if timeout is not None:
L62           return await asyncio.wait_for(eng.cache_edit_async(cmd), timeout)
      # ← 带超时：wait_for 包住 Future——超时抛 TimeoutError（调用方
      #   按异常路径处理，如 reset 端点转 500）
L63       return await eng.cache_edit_async(cmd)
      # ← 不带超时：直接 await。绝大多数调用走这里（引擎主循环串行，
      #   手术 100ms 量级，无需超时）
 
L66   async def _get_bs(eng):
      # ← 块大小惰性获取。返回 int（引擎的 block_size）
L67       global _BLOCK_SIZE
L68       if _BLOCK_SIZE is None:
L69           r = await _rpc_async(eng, {"op": "probe"})
          # ← 首次：向引擎发 probe 命令（kv_cache_editor.handle 的
          #   probe 分支，逐行19 §7）——回执含 block_size 等
L70           _BLOCK_SIZE = r.get("block_size", 1536)
          # ← 取回并缓存；引擎没给（理论不可达）则回退 1536
          #   （910B3 混合架构实测值）
L71       return _BLOCK_SIZE
 
L74   async def _mini_prefill(eng, ids):
      # ← **mini-prefill**：对 ids 前缀发起一次"真生成"（max_tokens=1），
      #   让引擎沿普通请求路径 prefill 并把块哈希注册进前缀缓存。
      #   这是补洞机制的执行单元。ids = token 列表。无返回值（副作用型）
L75       async for _ in eng.generate({"prompt_token_ids": list(ids)},
L76                                   SamplingParams(temperature=0, max_tokens=1),
L77                                   f"ce-mini-{uuid.uuid4().hex[:8]}"):
L78           pass
      # ← 消费输出流到结束（生成 1 个 token 就停；重要的是 prefill 副作用：
      #   洞块的内容被真实前向计算、其 KV 落进新块、请求完成时引擎自动
      #   做哈希注册——与真实请求走完全同一条注册路径，零口径漂移）
      # ← 请求 id 前缀 "ce-mini-" + uuid：日志里可识别、可去重
 
L81   async def _fill_holes(eng, compact, hole_blocks):
      # ← **补洞**：对手术返回的洞块逐个 mini-prefill。compact = 压缩链
      #   token 列表；hole_blocks = 洞块下标集合（回执的 hole_blocks）。
      #   无返回值（引擎缓存态被推进）
L82       """洞块精确重算：升序逐块，mini-prefill 终点 = 洞块边界。"""
L83       if not compact or not hole_blocks:
L84           return
      # ← 无链或无洞：无事可做（最常见的快路径）
L85       bs = await _get_bs(eng)
      # ← 块大小（洞块边界 = (j+1)*bs 的计算基准）
L86       for j in sorted(hole_blocks):
      # ← **升序**逐洞处理：后面的洞的 mini-prefill 前缀覆盖前面的洞——
      #   前面洞补好并注册后，后面这次 mini-prefill 能直接前缀命中它，
      #   每个洞只真正重算自己
L87           end = min((j + 1) * bs, len(compact))
      # ← 本洞的 mini-prefill 终点 = 洞块末边界（链尾最后一个洞可能
      #   不是整块，取 min 截断）
L88           if end > 0:
L89               await _mini_prefill(eng, compact[:end])
      # ← mini-prefill 压缩链前缀 [0, end)。已注入/已缓存的块前缀命中
      #   （零计算），只有洞块（及它之前未注入的部分）被真实重算——
      #   "精确补洞"的含义
```

## §4 标记段定位（L92-155）—— 从字符坐标到 token 坐标

```python
L92   # ---------------- 标记段定位（文档序 + 内部 occurrence 消歧）----------------
 
L93   def _find_occurrence(text, content, n):
      # ← 找 content 在 text 里的第 n 次出现。返回起始下标（0-based）；
      #   不足 n 次返回 -1
L94       """content 第 n 次出现（1-based）的起始下标；不足返回 -1。"""
L95       pos = -1
L96       for _ in range(n):
L97           pos = text.find(content, pos + 1)
      # ← 从上一命中+1 继续找（自动处理重叠出现）；-1 后再 find
      #   仍从 0 找——但下一行会先判负退出
L98           if pos < 0:
L99               return -1
L100      return pos
 
L103  class _TokenIndexer:
      # ← 字符位置 → 其前完整 token 数的转换器（**定位的最后一步**：
      #   手术 span 要的是 token 下标）。构造一次反复调用
L104      """字符位置 → 其前的完整 token 数（全文一次编码 + offset_mapping
      二分；slow tokenizer 不支持 offsets 时降级逐次编码）。"""
      # ← 两种实现：快路径（offset_mapping + bisect，O(log n)/查询）与
      #   降级路径（逐次编码前缀，O(n)/查询）——按 tokenizer 能力自选
 
L107      def __init__(self, tok, text):
          # ← tok = tokenizer；text = 待定位的渲染全文
L108          self.tok, self.text = tok, text
          # ← 存引用（降级路径要用）
L109          self._starts = None
          # ← _starts 的三态：None（还没试）/ list[int]（快路径可用）/
          #   False（试过不可用 → 降级）
L110          try:
L111              enc = tok(text, add_special_tokens=False,
L112                        return_offsets_mapping=True)
              # ← 一次编码全文并要求 offset_mapping（每个 token 的
              #   [起始,结束) 字符区间）——fast tokenizer 支持
L113              self._starts = [o[0] for o in enc["offset_mapping"]]
              # ← 只留每个 token 的起始偏移：单调递增序列——
              #   bisect 的完美输入
L114          except Exception:
L115              self._starts = False
              # ← slow tokenizer 不支持 offsets：捕获一切异常转降级标记
 
L117      def __call__(self, char_pos):
          # ← 转换接口：char_pos（字符位置）→ int（其前的完整 token 数）
L118          if self._starts is False:
L119              return len(self.tok.encode(self.text[:char_pos],
L120                                         add_special_tokens=False))
              # ← 降级路径：直接编码前缀并计数。慢但正确（同分词器
              #   同文本前缀 → 同 token 切分）
L121          import bisect
L122          return bisect.bisect_left(self._starts, char_pos)
          # ← 快路径：bisect_left 找"起始 ≥ char_pos 的第一个 token"
          #   的下标 = 起始严格小于 char_pos 的 token 数 = 完全落在
          #   char_pos 之前的 token 数（段边界若恰在 token 边界上，
          #   该 token 不计入——span 左闭右开 [tokA, tokB) 的正确语义）
 
L125  def _locate_segments(segments, wanted, text, tok):
      # ← **段定位主函数**。segments = materialize 的段清单（文档序）；
      #   wanted = 要定位的 pos_key 集合（catchup 或 fresh）；text = 渲染
      #   全文；tok = 分词器。返回 {pos_key: (tokA, tokB)}——**token
      #   下标 span**（手术的最终输入坐标）；找不到 → ValueError（400）
L126      """标记段（文档序）→ {pos: (tokA, tokB)}；找不到 → ValueError。
 
L128      定位口径与旧版 label 定位一致（occurrence 消歧 + 消息末段 rstrip
L129      降级），span 覆盖段文本（含内部尾随 \n；末段 rstrip 与模板 strip
L130      对齐——手术剔除后与下一轮物化剥离逐字节对齐）。
      # ← 最后半句是正确性闭环：span 必须覆盖"段文本含尾随 \n"——这样
      #   手术删掉的字节与下一轮物化剥离掉的字节完全相同，压缩链 ==
      #   下轮物化结果（state 不变式的根基）
L131      """
L132      idx = _TokenIndexer(tok, text)
      # ← 建索引器（一次编码，全文复用）
L133      want = set(wanted)
L134      out = {}
L135      for seg in segments:
          # ← 按文档序遍历段清单
L136          if seg["pos"] not in want:
L137              continue
          # ← 只处理本次要定位的段（segments 可能包含其他轮的段）
L138          content = seg["text"]
          # ← 段文本（materialize 已做首尾空白对齐）
L139          occurrence = int(seg.get("occurrence") or 1)
          # ← 消歧序号（materialize 的最后一 pass 算好；缺省 1）
L140          pos = _find_occurrence(text, content, occurrence)
          # ← 在全文里找第 occurrence 次出现
L141          if pos < 0:
              # ---- 降级：末段 rstrip ----
L142              stripped = content.rstrip()
L143              if stripped and stripped != content:
              # ← 段文本以空白结尾才值得试（空串或无变化跳过）
L144                  pos = _find_occurrence(text, stripped, occurrence)
L145                  if pos >= 0:
L146                      content = stripped
              # ← 去掉右空白再找一次。为什么会有这情况：materialize 的
              #   段文本带尾随 \n（渲染机器），但**渲染文本末尾**（最后
              #   一条消息的末段）可能被模板整体 rstrip——段文本与渲染
              #   文本在文档末尾差一个空白尾巴。降级找到后同步收缩
              #   content，保证 span 右边界也一致收缩
L147          if pos < 0:
L148              raise ValueError(
L149                  f"marked content at position {seg['pos']} not found "
L150                  f"verbatim in rendered prompt")
          # ← 两次都找不到 = 标记内容与渲染不符（客户端改了已标记内容？
          #   模板行为变化？）→ 显式报错（flow 转 400，不猜不改）
L151          out[seg["pos"]] = (idx(pos), idx(pos + len(content)))
          # ← **字符坐标 → token 坐标**：段的 [起点, 终点) 字符位置过
          #   索引器得 (tokA, tokB)——手术 span 的最终形态
L152      missing = want - set(out)
L153      if missing:
L154          raise ValueError(f"marked positions not renderable: {sorted(missing)}")
      # ← want 里有段清单里没有的 pos（标记挂在物化路径不认识的地方）
      #   → 同样显式报错
L155      return out
```

## §5 错误、分流与告警（L158-202）

```python
L158  # ---------------- 错误与分流 ----------------
L159  def _err(code, msg):
      # ← 统一错误构造器。code = HTTP 状态码；msg = 错误文案。
      #   返回 {"error": {...}, "status_code": code}——api_router 靠
      #   "status_code" in result 识别它（逐行14 §2 L73）
L160      return {"error": {"message": msg, "type": "cache_edit_error",
L161                        "code": code},
L162              "status_code": code}
      # ← error 体三字段（message/type/code）对齐上游 ErrorResponse 的
      #   wire format——客户端错误处理代码可复用
 
L165  def is_cache_edit_request(request) -> bool:
      # ← **分流判据**（api_router 调用，逐行14 §2 L69）。request =
      #   ChatCompletionRequest。返回 True = 进托管路径。**这是原生路径
      #   上唯一的额外工作**——设计目标：判 False 的开销趋近于零
L166      """分流判据：cache_edit_id/session_id/cache_labels 字段存在，或消息
L167      携带 cache_control 标记 / 退役 text_id，或携带任何退役顶层字段
L168      （cache_edits/window_blocks/tombstone/defer——必须进托管路径显式
L169      400，不得静默走原生；客户端误以为删除已生效是最危险状态）。
L170      无任何扩展 → 100% 原生路径。"""
L171      if any(getattr(request, f, None)
L172             for f in ("cache_labels", "session_id", "cache_edit_id",
L173                       "cache_edits", "window_blocks", "tombstone", "defer")):
L174          return True
      # ← 第一判据：七个顶层字段任一 truthy。默认值设计（None/0/False）
      #   使"未携带"自动 falsy——无携带即不触发。注意 session_id 单独
      #   存在也分流：注册表/追平需要每轮跟链，客户端契约就是每轮带 id
L175      try:
L176          msgs = [m if isinstance(m, dict) else dict(m)
L177                  for m in (request.messages or [])]
      # ← 消息归一为 dict 列表（pydantic 可能把消息解析成对象形态；
      #   物化层只认 dict）
L178      except Exception:
L179          return False
      # ← 归一化本身失败（极端形态）→ 不分流（让原生路径去面对它——
      #   我们不替上游消化非托管问题）
L180      return materialize.has_marks(msgs) or materialize.has_retired_text_id(msgs)
      # ← 第二判据：消息携带 cache_control 标记（任意值——非法值也要
      #   摘进来显式 400）或退役 text_id（同上）
 
L183  def _tools_to_dicts(tools):
      # ← pydantic tools 参数 → dict 列表（物化层只吃 dict）。返回
      #   list[dict] 或原值（None/空）
L184      """pydantic tools 参数 → dict 形态（物化层烘焙进 system 用）。"""
L185      if not tools:
L186          return tools
      # ← None/[]：原样返回（下游有 None 判断）
L187      return [t if isinstance(t, dict) else t.model_dump(exclude_none=True)
      #         for t in tools]
      # ← dict 直通；pydantic 对象 model_dump（exclude_none 保持
      #   dict 形态紧凑——None 字段不进烘焙文本）
 
L191  def _warn_dropped(sid, local, marks, n_msgs):
      # ← **漏带标记告警**（每轮三态分类后调用）。sid = 会话 id；
      #   local = 本地记录集合；marks = 本轮标记集合；n_msgs = 消息数。
      #   无返回值（纯日志副作用）
L192      """漏带标记告警：本地已删但请求未标记（客户端纪律排障信号）。"""
L193      for p in sorted(local):
          # ← 本地已删的每个位置（排序 = 确定性日志）
L194          if p not in marks:
          # ← 本轮请求**没有**再带这个标记——客户端违反"设一次永久携带"
L195              try:
L196                  mi = int(p.split(".")[0])
              # ← 从 pos_key 提取消息下标（"3.0" → 3；"3" → 3）
L197              except ValueError:
L198                  continue
              # ← 坐标解析失败（理论不可达）：跳过不告警
L199              if mi < n_msgs:
              # ← 消息还在本轮消息列表里（下标有效）才告警——客户端
              #   把那条消息整个删了不算"漏带"（append-only 的合法操作
              #   是加消息不是减消息，但删整条消息时无从对齐，静默）
L200                  _log(f"WARNING session={sid}: position {p} deleted locally "
L201                       f"but unmarked in this request — deleted content may "
L202                       f"resurrect (client dropped the mark)")
              # ← 告警文案直说后果：**内容可能复活**。DEPLOY.md 的
              #   排障表把这条日志作为"已删内容复活"问题的第一线索
```

## §6 追平与 fresh 手术（L205-283）—— 多实例正确性的两个支柱

```python
L205  # ---------------- 追平（prefill 前，作用于本地旧链）----------------
L206  async def _catchup(eng, tok, sid, request, messages, chain, local,
L207                     carried_local, catchup):
      # ← **追平手术**（prefill 前执行）。参数：eng/tok/sid 常规；
      #   request = 原始请求；messages = dict 化消息；chain = 本地旧链；
      #   local = 本地记录；carried_local = 本地已删位置；catchup =
      #   账本说已删、本地链里还活着的**追平目标**集合。
      #   返回 bool（True = 追平成功，注册表已更新；False = 守卫拒绝
      #   或退全量）；手术 RPC 失败 raise（调用方 catch 后退全量）
L208      """追平手术：本地态物化定位 → 前缀比对守卫 → delete_spans。
 
L210      坐标同源守卫：span 在"同步前本地态"的物化里定位（append-only 下
L211      其前缀恰为旧链——共享态渲染里追平目标不存在，无从表达）。
      # ← 坐标系选择的逻辑：追平目标在**共享态物化**里已被剥离（找不
      #   到），必须在**本地态物化**（只剥离 carried_local）里定位——
      #   它们的文本还活着，可定位
L212      守卫不过 / 手术失败 → False（调用方退全量，注册表不动）。
L213      成功 → 注册表更新为（压缩链, local ∪ catchup），返回 True。
L214      """
L215      ctk = getattr(request, "chat_template_kwargs", None) or {}
      # ← 客户端自定义模板参数（透传给 apply_chat_template）
L216      msgs_local, segs_local = materialize.materialize(
L217          messages, tools=_tools_to_dicts(request.tools),
L218          strip_positions=set(carried_local))
      # ← **本地态物化**：只剥离本地已删（追平目标保留渲染）——
      #   段清单 segs_local 里 therefore 包含追平目标的段
L219      text_local = tok.apply_chat_template(
L220          msgs_local, tokenize=False, add_generation_prompt=True, **ctk)
      # ← 本地态渲染（tokenize=False：先拿文本，token 一会儿统一编）
L221      T_local = tok.encode(text_local, add_special_tokens=False)
      # ← 本地态 token 流
L222      # 生成提示后缀（Qwen3.6 恒带 <think> 脚手架——enable_thinking=False
L223      # 也只是空块）不能与后续历史轮的 assistant 渲染前缀对齐：链尾脚手架
L224      # 对上"历史里同一轮的 assistant 消息"必然分叉。守卫比较前从两侧
L225      # 剥掉等长后缀（当前 cTk 与链渲染时不同 → 长度不符 → 守卫自然拒绝）。
      # ← ↑ 源码注释原文（L222-225）。关键事实：注册的 chain 尾部带
      #   "生成提示脚手架"（上轮渲染 add_generation_prompt=True 的产物，
      #   如 <|im_start|>assistant\n…<think> 部分）。本轮渲染里同一位置
      #   换成了"上轮 assistant 回复 + 新消息"——脚手架与历史 assistant
      #   消息只在开头几个 token 相同，之后必然分叉。所以守卫比较前要
      #   先量出脚手架长度、从两侧对齐剥掉再比
L226      text_nogen = tok.apply_chat_template(
L227          msgs_local, tokenize=False, add_generation_prompt=False, **ctk)
      # ← 同一消息、不带生成提示的渲染文本
L228      n_gen = len(T_local) - len(
L229          tok.encode(text_nogen, add_special_tokens=False))
      # ← n_gen = 两种渲染的 token 长度差 = 生成提示脚手架的 token 数
L230      hist_len = max(0, len(chain) - n_gen)
      # ← hist_len = 链长 - 脚手架 = 链里"纯历史"部分长度（max 防负：
      #   链比脚手架还短时取 0）
L231      if hist_len <= 0:
L232          _log(f"catchup guard: chain shorter than generation prompt "
L233                f"session={sid}; nothing to catch up -> full prefill")
L234          return False
      # ← 守卫一（链太短）：链里没有历史内容，无可追平——退全量
L235      if list(T_local[:hist_len]) != list(chain[:hist_len]):
      # ← **守卫二（前缀比对）**：本地态重渲染的前 hist_len 个 token 必须
      #   与旧链的前 hist_len 个**逐 token 相等**。等价于验证：
      #   ① 消息历史 append-only（没被改写）；
      #   ② 模板/模板参数与上轮一致（cTk 变了 → 渲染变 → 不等）；
      #   ③ 上轮链是这条历史的渲染（换实例首轮本地无链 → 不会走到这）
L236          _log(f"catchup guard: re-render mismatch session={sid} "
L237               f"(history rewritten?); skipping catchup -> full prefill")
L238          return False
      # ← 守卫拒绝：退全量（正确性优先——全量重算永远正确，只是贵）
L239      spans = _locate_segments(segs_local, catchup, text_local, tok)
      # ← 在本地态渲染里定位追平目标 → {pos: (tokA, tokB)}
      #   （定位失败会 raise ValueError——调用方 catch 退全量）
L240      span_list = sorted(spans[p] for p in catchup)
      # ← 按位置排序的 span 列表 [(tokA, tokB), ...]（引擎侧要求升序、
      #   不重叠——catchup 集合天然不重叠）
L241      rec = await _rpc_async(eng, {"op": "delete_spans", "ids": list(chain),
L242                                   "spans": span_list, "skip_blocks": 0})
      # ← **对本地旧链执行手术**：delete_spans op（逐行19 §7），
      #   skip_blocks=0 = 纯 AMORTIZE（能注入的块全部注入）
L243      if rec.get("status") != "ok":
L244          raise RuntimeError(f"catchup surgery failed: {rec.get('error')}")
      # ← 引擎报错 → raise（调用方 handle_chat 的 except 接住退全量）
L245      compact = rec.get("compact_ids") or []
      # ← 压缩链（回执字段；手术输出）
L246      await _fill_holes(eng, compact, rec.get("hole_blocks"))
      # ← 补洞（追平链上的洞块同样需要精确重算）
L247      _REGISTRY.record(sid, compact, set(local) | set(catchup))
      # ← **注册表更新**：链 = 压缩链；本地记录 = local ∪ catchup——
      #   追平执行完，本地态与共享账本对齐（不变式恢复：chain ==
      #   materialize(msgs, local ∪ catchup) 的 token 序列）
L248      _log(f"catchup session={sid}: spans={sorted(catchup)} "
L249           f"chain {len(chain)} -> {len(compact)} tokens, "
L250           f"surgery {rec.get('surgery_ms', 0):.1f}ms")
      # ← 追平日志：删了哪些位置、链长变化、手术耗时
L251      return True
 
L254  # ---------------- fresh 手术（生成后，作用于当前请求链）----------------
L255  async def _execute_fresh(eng, ids, fresh_spans, segments):
      # ← **fresh 手术**（生成后执行——先答后删的后半）。参数：ids = 本轮
      #   prompt token 流；fresh_spans = {pos: (tokA, tokB)}（定位好的
      #   fresh span）；segments = 段清单（取 ref 用）。
      #   返回 (deleted 回执列表, edit_errors 列表, compact_ids 或 None)
L256      """生成后执行 fresh 删除（先答后删的第二半）。
 
L258      返回 (deleted 回执, edit_errors, compact_ids 或 None)。
L259      运行期失败 → 回执 200 + edit_errors（契约不变）；记账由调用方
L260      无条件写透（claim 语义——手术失败时下轮追平自愈 KV）。
      # ← 失败契约：**客户端永远拿 200**（除非契约校验类 400）——运行期
      #   失败降级为 edit_errors 字段；账本照写（claim），下轮自愈
L261      """
L262      if not fresh_spans:
L263          return [], [], None
      # ← 无 fresh span：返回 ([], [], None)。注意 compact=None 的含义
      #   （调用方据此注册**未压缩**的 ids 为链——本轮没有要删的东西）
L264      refs = {s["pos"]: s["ref"] for s in segments}
      # ← pos → ref 映射（回执里显示"删了哪个 tool_call"用人类可读身份）
L265      span_list = sorted(fresh_spans.values())
      # ← 升序 span 列表（同追平）
L266      try:
L267          rec = await _rpc_async(eng, {"op": "delete_spans", "ids": list(ids),
L268                                       "spans": span_list, "skip_blocks": 0})
          # ← 对**本轮请求链**执行手术（注意与追平的区别：追平作用于
          #   旧链，这里作用于刚生成完的当前链）
L269          if rec.get("status") != "ok":
L270              raise RuntimeError(f"surgery failed: {rec.get('error')}")
L271          compact = rec.get("compact_ids") or []
L272          await _fill_holes(eng, compact, rec.get("hole_blocks"))
          # ← 同款补洞
L273          deleted = [{"ref": refs.get(p, p),
L274                      "tokens": B - A,
L275                      "surgery_ms": rec.get("surgery_ms", 0.0),
L276                      "blocks_injected": rec.get("blocks_injected", 0),
L277                      "blocks_skipped": rec.get("blocks_skipped", 0)}
L278                     for p, (A, B) in sorted(fresh_spans.items())]
          # ← 每个删除的回执：ref（显示身份，pos 兜底）/ tokens（span
          #   token 数 B-A）/ 手术耗时 / 注入块数 / 跳过块数——
          #   sorted by pos 确定性输出
L279          return deleted, [], compact
      # ← 成功：回执 + 空错误 + 压缩链
L280      except Exception as e:
L281          _log(f"fresh surgery failed ({e!r}); ledger still records the "
L282               f"deletion (next-turn catchup heals the KV)")
L283          return [], [{"error": str(e)}], None
      # ← 失败：空回执 + 错误列表 + compact=None。**注意调用方仍会写
      #   账本**（fresh 非空就 append）——claim 语义的兑现点；
      #   本轮注册链 = ids（原文，fresh 还在），local 不含 fresh——
      #   下轮这些位置成了 candidates → 账本说已删 → catchup 自愈
```

## §7 托管主入口 `handle_chat`（L286-426）

```python
L286  # ---------------- chat 托管主入口 ----------------
L287  async def handle_chat(serving_chat, request, raw_request=None):
      # ← **托管主入口**（api_router 分流后调用，逐行14 §2 L70）。
      #   serving_chat = 上游 handler；request = ChatCompletionRequest；
      #   raw_request = FastAPI Request。返回：dict（成功响应或 _err）/
      #   StreamingResponse（流式）/ 其他（兜底，见 api_router）
L288      """带在位删除标记的 /v1/chat/completions 处理（先答后删 + 多实例）。
 
L290      返回：非流式 → 完整响应 dict；流式 → StreamingResponse（SSE）；
L291      错误 → _err dict（api_router 转 4xx）。
L292      """
      # ---- 0) 门禁 ----
L293      if not API_ENABLED:
          # ← **第一行就是门禁**：CACHE_EDIT_API=0 的部署对托管请求
          #   显式 400——比静默忽略安全得多（客户端误以为已生效是
          #   最危险状态）
L294          return _err(
L295              400,
L296              "cache-edit API is internal-only and disabled on this deployment "
L297              "(set CACHE_EDIT_API=1 to enable); the request carried cache-edit "
L298              "extension fields, so it is rejected explicitly instead of being "
L299              "silently ignored")
          # ← 错误文案三段式：这是什么部署、怎么开启、为什么显式拒绝
      # ---- 0.5) 基础设施获取 ----
L301      eng = serving_chat.engine_client
      # ← 引擎客户端（AsyncLLM）——UTILITY 调用与生成共用
L302      tok = _get_tokenizer(serving_chat)
L303      if tok is None:
L304          return _err(500, "tokenizer unavailable (cache_edit init failed)")
      # ← 分词器还拿不到（serving_chat 未就绪）——基础设施性 500
L306      sid = request.cache_edit_id or request.session_id or "default"
      # ← 会话 id 三级优先：cache_edit_id > session_id > "default"。
      #   注册表/账本都以它隔离——**同一会话必须恒用同一 id**，否则
      #   状态分裂
L307      model = request.model or "default"
      # ← 回执里的 model 名（镜像请求）
L308      if request.cache_labels:
L309          _log("cache_labels is deprecated and ignored (in-place "
L310               "cache_control marks are the contract now)")
      # ← deprecated 字段的兼容处理：告警 + 忽略（不 400——它是
      #   软弃用，与四个硬退役字段不同）
L312      messages = [m if isinstance(m, dict) else dict(m)
L313                  for m in (request.messages or [])]
      # ← 消息 dict 化（与 is_cache_edit_request 里同款操作——
      #   那边判完丢掉，这里才是真正的工作副本）
L314      body_max_tokens = (request.max_completion_tokens
L315                         if request.max_completion_tokens is not None
L316                         else request.max_tokens)
      # ← max_tokens 双字段兼容（OpenAI 两个名字，优先 completion 变体）
L317      max_tokens = int(body_max_tokens) if body_max_tokens else None
      # ← None → 交引擎默认（max_model_len 尽头）
L318      temperature = float(request.temperature
L319                          if request.temperature is not None else 0.0)
      # ← 温度缺省 0（托管路径是确定性语义优先）
      # ---- 1) 契约校验 ----
L321      # ---- 1) 契约校验：退役字段显式拒绝；标记扫描（非法值/挂法 400）----
L322      for f, hint in (
L323              ("cache_edits", 'in-place marks: cache_control: "delete"'),
L324              ("window_blocks", "not supported by the mark contract"),
L325              ("tombstone", "summaries are ordinary client messages now"),
L326              ("defer", "lazy deletion is retired; deletes are immediate")):
      # ← 四个硬退役字段 → 各自的迁移指引文案
L327          if getattr(request, f, None):
L328              return _err(400, f"{f} is retired; use {hint}")
      # ← 非默认值出现即 400（默认值在 protocol.py 精心设计为 falsy）
L329      try:
L330          marks = materialize.scan_marks(messages)
      # ← 标记扫描（逐行16 §3）：值校验 + 挂法校验 + text_id 检查
L331      except ValueError as e:
L332          return _err(400, str(e))
      # ← ValueError → 400（非法值/非法挂法/退役 text_id 的统一出口）
      # ---- 2) 三态分类 ----
L334      chain, local = _REGISTRY.get(sid)
      # ← 读本地态：chain（旧链或 None）+ local（本地记录）
L336      carried_local = sorted(p for p in marks if p in local)
      # ← 态一 **carried-local**：本地已删的标记——本轮直接剥离
      #   （本地自证零读——集合只增，本地 ⊆ 账本）
L337      candidates = sorted(p for p in marks if p not in local)
      # ← 候选：本地没有的标记——需要查账本定态
L338      catchup, fresh = [], []
L339      if candidates:
L340          shared = await _LEDGER.read(sid)     # None = 不可达（降级）
      # ← **唯一的账本读点**（每请求至多一次）：读共享态。
      #   None = 不可达（http/redis 后端故障）——注意与空集的区别！
L341          if shared is None:
      # ← 态四（降级）：账本不可达 → 候选全部当 fresh
L342              _log(f"ledger unreachable; treating {len(candidates)} "
L343                   f"candidate mark(s) as fresh (degraded, self-healing)")
L344              fresh = candidates
      # ← 为什么当 fresh 而不当 catchup：fresh = 渲染一轮 + 重删——
      #   多删幂等无害；当 catchup 则需要本地链 + 定位，且账本恢复后
      #   与本地态可能不一致。fresh 路径天然自愈
L345          else:
L346              catchup = [p for p in candidates if p in shared]
      # ← 态二 **carried-missing**：账本有、本地无 → 追平目标
      #   （别处实例已执行过这些删除）
L347              fresh = [p for p in candidates if p not in shared]
      # ← 态三 **fresh**：账本也没有 → 本轮首次执行的删除
L348      _warn_dropped(sid, local, marks, len(messages))
      # ← 漏带标记告警（§5 末尾）
      # ---- 3) 追平 ----
L350      # ---- 3) 追平（prefill 前；仅当有本地旧链且存在 missing）----
L351      if catchup and chain:
      # ← 两个前置：有追平目标 + 本地有链。漂到冷实例的首轮（无链）
      #   跳过——没有链可追平，直接走共享态物化（剥离所有 carried）
L352          try:
L353              await _catchup(eng, tok, sid, request, messages, chain, local,
L354                             carried_local, catchup)
L355          except Exception as e:
L356              _log(f"catchup failed -> full prefill: {e!r}")
      # ← 追平失败（定位 ValueError / 手术 RuntimeError）→ 告警 +
      #   **退全量**：本轮照常用共享态物化（下条），注册表不动（还是
      #   旧链旧记录）——正确性无损，只是这轮没有前缀命中
      # ---- 4) 有效 prompt 物化 ----
L358      # ---- 4) 有效 prompt（共享态物化：carried 剥离、fresh 保留渲染）----
L359      strip_all = set(carried_local) | set(catchup)
      # ← 剥离集 = 本地已删 ∪ 追平目标（都是"账本口径已删"的位置）——
      #   追平成功后两者在本地链上都已消失，物化剥离它们正好对齐
L360      ctk = getattr(request, "chat_template_kwargs", None) or {}
L361      if materialize.is_managed(messages):
          # ← 托管形态（块数组/tool/标记）→ 物化管线
L362          try:
L363              msgs_eff, segments = materialize.materialize(
L364                  messages, tools=_tools_to_dicts(request.tools),
L365                  strip_positions=strip_all)
              # ← **共享态物化**：剥离 carried（+catchup），保留 fresh——
              #   "先答后删"的前半：fresh 内容在本轮 prompt 里
L366          except ValueError as e:
L367              return _err(400, str(e))
      # ← 物化层契约错误（未知块型等）→ 400
L368          text = tok.apply_chat_template(
L369              msgs_eff, tokenize=False, add_generation_prompt=True, **ctk)
L370      else:
L371          segments = []
L372          text = tok.apply_chat_template(
L373              messages, tokenize=False, add_generation_prompt=True, **ctk)
      # ← 非托管形态（纯字符串消息）：直通模板（字节与原生一致）。
      #   注意能走到这里当且仅当没有任何托管信号（块数组/tool/
      #   tool_calls/标记）——而任何标记都会使 is_managed 为 True，
      #   所以此刻 marks 必为空 ⇒ fresh/catchup/carried 全空 ⇒
      #   下一步定位对空集操作返回空 dict（这是"仅带 session_id 的
      #   普通轮"：链照常注册，供后续带标记轮追平）
L374      ids = tok.encode(text, add_special_tokens=False)
      # ← 最终 prompt token 流
L375      try:
L376          fresh_spans = _locate_segments(segments, fresh, text, tok)
      # ← 定位 fresh 段 → token span（§4）
L377      except ValueError as e:
L378          return _err(400, str(e))
      # ← 定位失败（标记内容与渲染不符）→ 400（客户端侧问题）
      # ---- 5/6) 生成 ----
L380      # ---- 5/6) 生成（先答后删：fresh 内容在本轮上下文）----
L381      rid = f"chatce-{uuid.uuid4().hex[:12]}"
      # ← 请求 id（前缀 chatce = chat-cache-edit，日志可识别）
L382      sampling = SamplingParams(temperature=temperature, max_tokens=max_tokens)
      # ← 采样参数（前面归一好的两值）
L384      if request.stream:
L385          return _stream_chat_response(eng, rid, ids, fresh_spans, segments,
L386                                       sid, model, sampling, strip_all,
L387                                       sorted(fresh), carried_local)
      # ← 流式：转交 SSE 生成器（§8）——后续逻辑（手术/注册/写账本）
      #   在流结束处发生
 
L389      out_text, cached, n_gen = "", 0, 0
      # ← 生成累积器：回复文本 / 前缀命中数 / 生成 token 数
L390      async for out in eng.generate({"prompt_token_ids": ids}, sampling, rid):
      # ← **生成主循环**：普通请求路径（prefix caching 自然生效——
      #   追平后的压缩链在这里被命中）。每次迭代一个 RequestOutput
L391          if out.outputs:
      # ← 输出列表非空（正常帧）才累积
L392              out_text = out.outputs[0].text
      # ← 累积文本（RequestOutput 每帧给全量文本）
L393              n_gen = len(out.outputs[0].token_ids)
L394          cached = max(cached, _read_cached(out))
      # ← 命中数取最大（各帧报告数单调不减，取最大即最终值）
      # ---- 7) fresh 手术 + 注册 + 账本写透 ----
L396      # ---- 7) 术后 fresh 手术 + 注册 + 账本写透 ----
L397      deleted, edit_errors, compact = await _execute_fresh(
L398          eng, ids, fresh_spans, segments)
      # ← **先答后删的后半**：生成完成后执行 fresh 手术（§6）
L399      new_local = set(strip_all) | (set(fresh) if compact is not None else set())
      # ← 新本地记录 = 剥离集 ∪（fresh——仅当手术成功）。手术失败时
      #   fresh 不进 local：注册链还含 fresh 内容，下轮 candidates
      #   撞账本 → catchup 自愈（claim 闭环）
L400      _REGISTRY.record(sid, compact if compact is not None else list(ids),
L401                       new_local)
      # ← 注册最终链：手术成功 → 压缩链；否则 → 本轮原文 ids。
      #   两种情况都维持不变式 chain == materialize(msgs, new_local)
L402      if fresh:
L403          await _LEDGER.append(sid, set(fresh))   # 响应前写透（claim 语义）
      # ← **账本写透**：fresh 非空就写（无论手术成败——claim）。
      #   "响应前"：客户端收到 200 时账本已含这些删除——多实例下
      #   别的实例立刻可见
      # ---- 8) 回执 ----
L405      del_tok = sum(d["tokens"] for d in deleted)
      # ← 本轮 fresh 删除的 token 总数（回执核心指标）
L406      return {
      # ← 完整响应 dict（api_router 直接 JSONResponse 化）
L407          "id": rid, "object": "chat.completion",
L408          "created": int(time.time()), "model": model,
      # ← OpenAI 兼容的基本字段
L409          "choices": [{"index": 0, "finish_reason": "stop",
L410                       "message": {"role": "assistant",
L411                                   "content": out_text}}],
      # ← 单 choice 回复（托管路径不做 n>1——删除语义与多采样正交）
L412          "usage": {"prompt_tokens": len(ids),
      # ← 本轮 prompt token 数（含 fresh——它们确实参与过计算）
L413                    "completion_tokens": n_gen,
L414                    "total_tokens": len(ids) + n_gen,
L415                    "cached_tokens": cached,
      # ← 前缀命中数（引擎口径）
L416                    "recomputed_tokens": len(ids) - cached,
      # ← 重算数 = prompt - 命中（成本观测量）
L417                    "prompt_tokens_details": {
L418                        "cached_tokens": cached,
L419                        "cache_deleted_input_tokens": del_tok},
      # ← **契约回执字段**：本轮 fresh 删除的 token 数（DEPLOY.md §6
      #   客户端接入的读数点）——仅计 fresh（carried/catchup 是历史
      #   删除，不重复计）
L420                    "cache_deleted_input_tokens": del_tok,
      # ← 同值顶层冗余字段（兼容旧客户端读法）
L421                    "deleted": deleted,
      # ← 每段删除明细（ref/tokens/surgery_ms/blocks_*）
L422                    "edit_errors": edit_errors},
      # ← 手术失败详情（成功为空列表）
L423          "cache_marks": {"fresh": sorted(fresh),
      # ← 三态分类回显（调试/对账：客户端可验证服务端怎么分它的标记）
L424                          "carried_local": sorted(carried_local),
L425                          "caught_up": sorted(catchup)},
L426      }
```

## §8 流式路径（L429-512）

```python
L429  # ---------------- 流式路径 ----------------
L430  def _stream_chat_response(eng, rid, ids, fresh_spans, segments, sid, model,
L431                            sampling, strip_all, fresh, carried_local):
      # ← 流式入口（handle_chat 第 5/6 步转来）。注意它是**同步函数**——
      #   返回 StreamingResponse（内部包装异步生成器 gen）。进入时：
      #   分类/追平/有效 prompt 已完成；流中只做生成 + 帧转发 + 收尾
L432      """流式 chat.completion.chunk（SSE）——先答后删 + 追平/回执契约。
 
L434      进入本函数时分类/追平/有效 prompt 已完成；流中仅生成增量。正常完成
L435      后：fresh 手术 → 注册最终链 → 账本写透 → usage 尾帧 → [DONE]。
L436      客户端提前断开：finally 兜底注册（ids, strip_all）——fresh 未执行
L437      未记账，下轮按 fresh 重来（幂等）。
      # ← 两种收尾：正常完成走全套（手术/注册/写账本/尾帧）；提前断开
      #   走 finally 兜底——**fresh 不写账本**（手术没执行，claim 无从
      #   谈起）→ 下轮这些标记仍是 fresh（重删一遍，幂等无害）
L438      """
L439      from starlette.responses import StreamingResponse
      # ← 函数内 import（同款惰性原则）
 
L441      async def gen():
      # ← SSE 生成器（starlette 逐帧消费它）
L442          base = {"id": rid, "object": "chat.completion.chunk",
L443                  "created": int(time.time()), "model": model}
      # ← 每帧共有的基础字段（OpenAI chunk 形态）
L444          out_text, cached, n_gen, finish = "", 0, 0, None
      # ← 累积器 + 完成原因（None = 还没完成）
L445          registered = False
      # ← 注册旗标：finally 里判断是否需要兜底注册
 
L447          def sse(obj):
      # ← SSE 帧构造器：obj → "data: {json}\n\n" 字符串
L448              return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"
      # ← ensure_ascii=False：中文原样传输（与非流式 JSONResponse 同口径）
L450          # 首帧：role delta（OpenAI 惯例）
L451          yield sse({**base, "choices": [{"index": 0,
L452                     "delta": {"role": "assistant", "content": ""},
L453                     "finish_reason": None}]})
      # ← 首帧发 role delta（客户端 SDK 期待的首帧形态）
L454          try:
L455              async for out in eng.generate({"prompt_token_ids": ids},
L456                                             sampling, rid):
      # ← 生成主循环（与非流式同一条引擎路径）
L457                  cached = max(cached, _read_cached(out))
L458                  if not out.outputs:
L459                      continue
      # ← 空输出帧跳过
L460                  o = out.outputs[0]
L461                  n_gen = len(o.token_ids)
L462                  if o.text.startswith(out_text):
L463                      delta = o.text[len(out_text):]
      # ← 正常情况：o.text 是累积文本，delta = 新后缀
L464                  else:
L465                      delta = o.text
      # ← 异常情况（文本非单调追加——重算/截断）：整帧当 delta 发出
L466                  out_text = o.text
L467                  if delta:
L468                      yield sse({**base, "choices": [{"index": 0,
L469                                 "delta": {"content": delta},
L470                                 "finish_reason": None}]})
      # ← 内容增量帧
L471                  if o.finish_reason:
L472                      finish = o.finish_reason
L473                      break
      # ← 引擎报告完成原因：记录并提前退出循环（后续帧不再有意义）
L474              if finish is None:
L475                  finish = "stop"
      # ← 引擎没给完成原因（流自然结束）→ 默认 stop
      # ---- 先答后删的收尾（与非流式 §7 第 7/8 步同款）----
L476              # 先答后删：正常完成后执行 fresh 手术（回执进 usage 尾帧）
L477              deleted, edit_errors, compact = await _execute_fresh(
L478                  eng, ids, fresh_spans, segments)
L479              new_local = set(strip_all) | \
L480                  (set(fresh) if compact is not None else set())
L481              _REGISTRY.record(sid, compact if compact is not None else list(ids),
L482                               new_local)
L483              registered = True
      # ← 全套收尾完成，置旗（finally 不再兜底）
L484              if fresh:
L485                  await _LEDGER.append(sid, set(fresh))
      # ← 账本写透（claim）
L486              del_tok = sum(d["tokens"] for d in deleted)
L487              yield sse({**base, "choices": [{"index": 0, "delta": {},
L488                         "finish_reason": finish}]})
      # ← 终止帧（空 delta + finish_reason——OpenAI 惯例收尾）
L489              yield sse({**base, "choices": [], "usage": {
      # ← **usage 尾帧**（choices 为空数组——OpenAI stream_options.
      #   include_usage 的帧形态）：内容与非流式 usage 完全一致
      #   （§7 L412-422 的逐字段同款）
L490                  "prompt_tokens": len(ids),
L491                  "completion_tokens": n_gen,
L492                  "total_tokens": len(ids) + n_gen,
L493                  "cached_tokens": cached,
L494                  "recomputed_tokens": len(ids) - cached,
L495                  "prompt_tokens_details": {
L496                      "cached_tokens": cached,
L497                      "cache_deleted_input_tokens": del_tok},
L498                  "cache_deleted_input_tokens": del_tok,
L499                  "deleted": deleted,
L500                  "edit_errors": edit_errors},
L501                  "cache_marks": {"fresh": sorted(fresh),
L502                                  "carried_local": sorted(carried_local),
L503                                  "caught_up": sorted(catchup)}})
      # ← 流式回显的 cache_marks 与非流式对齐（2026-10-30 修复：补
      #   caught_up——此前缺字段，catchup 轮显示空 marks 易误判为异常轮）
L503              yield "data: [DONE]\n\n"
      # ← SSE 终止哨（OpenAI 协议）
L504          except Exception as e:
L505              _log(f"stream {rid} aborted: {e!r}")
      # ← 异常：仅日志（客户端已断开或引擎错误）
L506              # 不发 [DONE]：客户端以流异常终止感知错误
      # ← 错误契约：不发终止哨——客户端 SDK 以"流没正常结束"感知错误
L507          finally:
L508              if not registered:
L509                  _REGISTRY.record(sid, list(ids), set(strip_all))
      # ← **兜底注册**：异常路径（含客户端断开）也把本轮 ids + 剥离集
      #   注册——链与 KV 一致（ids 是真被 prefill 过的流），下轮守卫
      #   可过；fresh 未写账本 → 幂等重来
 
L511      return StreamingResponse(gen(), media_type="text/event-stream",
L512                               headers={"Cache-Control": "no-cache"})
      # ← 返回流式响应对象：SSE media type；no-cache 头防中间层缓冲
 
L515  def _read_cached(out):
      # ← RequestOutput 的前缀命中数读取器。out = RequestOutput。
      #   返回 int（0 = 无命中信息）
L516      """RequestOutput 的前缀命中数：直接属性优先，metrics 兜底。"""
L517      v = getattr(out, "num_cached_tokens", None)
      # ← 直接属性（新版 vLLM 的 RequestOutput 直挂该字段）
L518      if v:
L519          return int(v)
L520      m = getattr(out, "metrics", None)
      # ← 旧路径：metrics 对象
L521      v = getattr(m, "num_cached_tokens", None)
      # ← metrics 上的同名字段
L522      return int(v) if v else 0
      # ← 双路径兜底 0——版本兼容（0.25/0.26 两树的字段位置有差异）
```

## §9 状态机全景（把 §6-§8 的分支收拢）

```
                     marks（本轮标记集合）
                            │
              ┌─────────────┴──────────────┐
              │ in local?                  │ 不在
              ▼                            ▼
       carried-local              candidates ── read 账本一次
       （直接剥离）                        │
                    ┌─────────────────────┼─────────────────────┐
                    │ in shared           │ not in shared       │ read=None
                    ▼                     ▼                     ▼
              catchup 目标              fresh                 fresh（降级）
                    │                     │
        有本地链？──┤                     │
          是        否                    │
          ▼         │（冷实例首轮）        │
      _catchup ─────┼─────────────────────┴──────────────►
      （旧链手术）   │
          │         ▼
          ▼      strip_all = carried ∪ catchup
     [失败→退全量]         │
                           ▼
                 共享态物化（carried 剥离 / fresh 保留）
                           │
                           ▼
                    生成（先答）── stream? ──► SSE（§8）
                           │ 非流式
                           ▼
                 _execute_fresh（后删）
                           │
              成功 ────────┴──────── 失败
               ▼                     ▼
        chain=compact            chain=ids（原文）
        local+=fresh             local 不含 fresh
               └─────────┬───────────────┘
                         ▼
              账本 append（fresh 非空即写 = claim）
                         ▼
                回执（200 + usage）
```
