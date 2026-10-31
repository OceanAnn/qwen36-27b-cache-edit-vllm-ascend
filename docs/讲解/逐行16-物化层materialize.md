# 逐行 16：物化层 `materialize.py`（逐行注释版，453 行全）

> **⚠️ qwen3_xml 方言注记（2026-10-31）**：渲染机器已从 hermes
> JSON 方言**整体切换为 qwen3_xml 方言**（与原生 chat_template.jinja
> 逐字节一致）：assistant tool_calls → XML 形态（`_fmt_arg` +
> `_serialize_assistant`）；tool 消息 → 独立 `role:"tool"`（模板负责
> wrapper 包装与连续合并，pending 并入机器退役）；tools → 原生
> preamble（`_tools_text`，`normalize_tools` 退役），system 组装改为
> **preamble 在前、文本在后**。验收从"对旧实现对拍"升级为"对
> **原生模板**对拍"：deploy/test_render_parity_local.py（本地 jinja
> 快照逐字节）+ deploy/diag_render_diff.py（容器真实 tokenizer）。
> 本文的段机器/occurrence 消歧/保壳讲解仍然有效；渲染字节示例
> （hermes 工具调用文本、合并式 tool 渲染）按"已过时"读。

> **⚠️ 契约 v2 注记（purge-legacy-contract，2026-10-30）**：本文
> 讲解的 materialize.py 已**整体重写为纯 OpenAI 单路径**：内部
> Claude 块形态（tool_use/tool_result/thinking、text_id 寻址、
> normalize_openai/is_openai_native/has_retired_text_id）全部
> 移除；`_mark_value` 只接受对象 `{"type": "delete"}`（type
> 必须等于 "delete"，额外键忽略；裸常量 "delete"（契约 v1
> 形态）→ ValueError → 400）。
> ——本文的渲染/段机器/occurrence 消歧讲解仍然有效，Claude
> 形态相关小节按"已删除"读。


> 物化 = **把客户端的 OpenAI 消息列表变成两样东西**：
> ① 能直接喂 chat template 的"纯字符串消息"（渲染输入）；
> ② 可删段清单 segments（每段在哪、叫什么、第几次出现）——供 flow 在
> 渲染文本里定位手术 span。
>
> 两条红线贯穿全文件：
> - **前缀对齐**：渲染机器与旧版逐字节一致（任何字节漂移 = 缓存 miss）；
> - **标记零渲染影响**：cache_control 标记只改变"可删段注册"，不改变
>   渲染字节。
>
> 配图记忆：`messages --normalize_openai--> 块形态 --materialize--> (out, segments)`
> `out --apply_chat_template+encode--> text/ids`（这步在 flow 里做）。

---

## §1 模块 docstring（L1-27）

```python
L1    # SPDX-License-Identifier: Apache-2.0
L2    """服务端托管上下文物化（multi-instance-cache-edit 契约）。
 
L4    在位删除标记 cache_control: "delete"（唯一合法取值；客户端设一次、
L5    永久携带于每轮全量重发——值永不变）：
      # ← 契约核心：标记是裸常量 "delete"；"设一次、永久携带"是客户端纪律
        #   （漏带 = 已删内容复活，服务端只能告警不能补救）
L6      - 消息级：tool 消息（整条 tool 结果为可删段）/ 字符串 content 的
L7        user 消息（整条消息为一个可删段）
L8      - 块级：user content parts 中的 text part（仅该 part 可删）
      # ← 标记的**三种合法挂法**（多了都 400）：
        #   ① tool 消息上 → 整条 tool 结果可删
        #   ② 字符串 content 的 user 消息上 → 整条消息可删
        #   ③ user content 数组里的 text part 上 → 仅该 part 可删
 
L10   物化职责：
L11     - OpenAI 归一化（连续 tool 消息合并、assistant tool_calls 渲染）——
L12       渲染机器与旧版逐字一致（前缀对齐红线：剥离字节不得漂移）；
L13     - 标记块 = 唯一可删段（内部合成为 tool_result 块，继承既有序列化与
L14       消息壳保留机器——标记不改变渲染字节）；
L15     - strip_positions（carried 标记集合）→ 物化时剥离；整消息全删时保留
L16       空壳占位（手术保留壳语义的物化对偶）；
L17     - 未剥离的标记块 → segments（消息内偏移 + 文档序 + occurrence 内部
L18       消歧），供 flow 按文档序在渲染文本中定位手术 span。
      # ← 四条职责 = 本文件四个部分：归一化（§4）/ 标记合成（§4）/
        #   剥离（§5）/ 段注册（§5）。
        #   "物化对偶"：手术端删段文本但保消息壳（KV 里壳字节还在），
        #   物化端剥离段文本也保壳（渲染出的壳字节不变）——两侧字节对齐，
        #   所以下一轮物化结果 = 手术后的压缩链（追平/命中的根基）
 
L20   退役（相对旧契约）：text_id 寻址、cache_labels 合并、occurrence-label
L21   对外契约——寻址完全由块上标记自含（occurrence 仅保留为内部消歧机器，
L22   不进 wire format）。
      # ← 旧契约用 text_id/label 寻址可删内容；新契约结构坐标（pos_key）
        #   完全由"标记挂在哪"自含，客户端少传一个字段、少一种失配模式
 
L24   结构坐标（账本/本地记录的键）：pos = "<raw_msg_idx>"（消息级）或
L25   "<raw_msg_idx>.<part_idx>"（块级），相对客户端原始请求消息列表——
L26   append-only 全量重发下跨轮、跨实例稳定。
      # ← pos_key 的定义与**稳定性论证**：坐标相对客户端发来的原始
        #   messages 数组；因为客户端每轮全量重发且只 append（约定），
        #   第 i 条消息永远是同一条 → "3" 在两轮之间、两个实例之间
        #   指同一段内容——账本/本地记录/标记三方共享的寻址系统
L27   """
 
L29   import json
      # ← 唯一依赖：tool_result 非文本内容与 tool_call 参数的 JSON 序列化
```

## §2 序列化三兄弟（L32-69）—— 渲染机器（一个字都不许动）

```python
L32   # ---------------- 序列化（与旧版逐字一致——渲染机器不动）----------------
      # ← 分节注释：本节的铁律 = 输出字节与旧版逐字一致（红线）
 
L33   def _serialize_tool_result(b):
      # ← tool_result 块 → 纯文本。参数 b = 块 dict（含 content 字段）。
      #   返回 str（该块渲染进消息的文本）
L34       c = b.get("content")
          # ← c = 块内容；三种形态：str / 块数组 / 其他（结构化对象）
L35       if isinstance(c, str):
L36           return c
          # ← 字符串：原样返回（最常见路径）
L37       if isinstance(c, list):
L38           return "".join(x.get("text", "") for x in c
L39                          if x.get("type") == "text")
          # ← 块数组：只取 text 块拼接（图片等非文本块静默丢弃——tool
          #   结果里的多媒体本就不进文本渲染）
L40       return json.dumps(c, ensure_ascii=False)
          # ← 其他（dict 等）：JSON 序列化。ensure_ascii=False 保留中文
          #   原字符（不转 \uXXXX）——字节确定性的一部分
 
L43   def _serialize_assistant(msg_or_blocks):
      # ← assistant 内容 → 录制回复文本。参数可以是消息 dict（取其
      #   content）或直接的块列表；返回 str（hermes 风格的 assistant 渲染）
L44       """assistant 消息/响应内容 → 录制回复文本（hermes 风格 tool_call）。"""
L45       blocks = (msg_or_blocks.get("content")
L46                 if isinstance(msg_or_blocks, dict) else msg_or_blocks) or []
          # ← 双形态兼容：dict 取 content；list 直接用；None/空 → []。
          #   `or []` 把 None 归一为空列表（后面 for 不炸）
L47       if isinstance(blocks, str):
L48           return blocks
          # ← 纯文本 assistant 消息：原样返回
L49       parts = []
L50       for b in blocks:
          # ← 逐块转换，收集到 parts
L51           t = b.get("type")
L52           if t == "text":
L53               parts.append(b.get("text", ""))
              # ← text 块 → 纯文本
L54           elif t == "tool_use":
              # ← tool_use 块（assistant 发起的工具调用）→ hermes 风格文本
L55               raw = b.get("input")
                  # ← input = 工具参数（可能是 dict，也可能是 JSON 字符串）
L56               try:
L57                   args = json.loads(raw) if isinstance(raw, str) else raw
L58               except Exception:
L59                   args = raw
                  # ← 字符串则尝试解析为对象；解析失败保留原字符串（容错：
                  #   序列化时 json.dumps 一个 str 会得到带引号的字符串——
                  #   与生产网关的历史行为一致）
L60               call = {"name": b.get("name"), "arguments": args}
L61               parts.append(f"<tool_call>\n"
L62                            f"{json.dumps(call, ensure_ascii=False)}\n"
L63                            f"</tool_call>")
              # ← hermes 模板的 tool_call 文本形态：
              #   <tool_call>\n{"name": ..., "arguments": ...}\n</tool_call>
              #   ——与 Qwen chat template 的解析格式严格对齐（模板要能
              #   原样吐回这个格式，训练数据也是这个格式）
L64           # thinking 块：网关未回传给下一轮，跳过（与生产一致）
          # ← 显式跳过 thinking 块：生产链路里推理内容不回传下一轮，
          #   渲染里也没有它——物化对齐生产而非对齐理想
L65       return "\n".join(p for p in parts if p)
          # ← 换行拼接非空片段（空片段过滤：避免连续 \n\n 漂移字节）
 
L68   def _tools_text(tools):
      # ← tools 参数 → 烘焙文本。参数 tools = Claude 形态的 schema 列表
      #   （先经 normalize_tools 转换，见 §4）。返回 str
L69       return "# Tools (JSON schemas)\n" + json.dumps(tools, ensure_ascii=False)
      # ← 固定头 + JSON 序列化。这段文本最终拼进 system 消息（§5 L380-384），
      #   模型靠它知道有哪些工具可调
```

## §3 标记扫描与判别（L72-200）—— raw 消息层的检查器

```python
L72   # ---------------- 在位标记扫描（raw 消息层）----------------
      # ← 本节全部工作在**客户端原始消息**上（归一化之前）——
      #   因为 pos_key 必须相对原始消息列表（L24-26）
 
L73   def _mark_value(m):
      # ← 读一个对象（消息或 part）上的 cache_control 值。
      #   返回 None（无标记）或 "delete"；非法值 raise ValueError
L74       """读取 cache_control 值；非 "delete" → ValueError（显式 400）。"""
L75       v = m.get("cache_control")
L76       if v is None:
L77           return None
          # ← 没有标记 = 正常情况，None
L78       if v != "delete":
L79           raise ValueError(
L80               'cache_control must be the bare constant "delete" '
L81               f"(got {v!r}); set it once and carry it forever")
          # ← 有值但不是裸常量 "delete"（如 "ephemeral"——Anthropic 缓存
          #   语法的串用）→ 显式报错。错误文案三件事：合法值是什么、
          #   你传了什么、正确姿势（设一次永久携带）
L82       return v
          # ← 合法：返回 "delete"
 
L85   def scan_marks(messages):
      # ← **标记扫描主入口**（flow 第 1 步调用）。参数 messages = 客户端
      #   原始消息列表。返回 {pos_key: True}——所有合法标记的位置字典；
      #   text_id 残留 / 非法挂法 / 非法值 → ValueError（flow 转 400）
L86       """扫描原始消息，返回 {pos_key: True}。
 
L88       pos_key = "<msg_idx>"（消息级）或 "<msg_idx>.<part_idx>"（块级）。
L89       text_id（退役字段）与非法挂法 → ValueError（flow 转 400）。
L90       """
L91       out = {}
          # ← 结果容器：{pos_key: True}。用 dict 而非 set 是历史形态
          #   （值恒 True），集合语义
L92       for i, m in enumerate(messages or []):
          # ← i = 消息下标（pos_key 的第一段）；`or []` 容忍 None
L93           if not isinstance(m, dict):
L94               continue
          # ← 非 dict 消息（pydantic 对象等）：跳过（消息层扫描只认 dict；
          #   flow 传入前已把 pydantic 消息 dict() 化，见逐行17 §5.6）
L95           if m.get("text_id") is not None:
L96               raise ValueError(
L97                   "text_id is retired; mark deletable content with "
L98                   'cache_control: "delete" instead')
          # ← text_id 残留（旧契约寻址字段）→ 显式拒绝 + 指路。
          #   放在标记读取**之前**：旧客户端第一时间得到明确错误
L99           role = m.get("role")
L100          if _mark_value(m) is not None:
              # ← 消息级标记存在（值必为 "delete"，否则上一行已抛）
L101              if role == "tool":
L102                  out[str(i)] = True
L103                  continue
              # ← 挂法①：tool 消息 → pos_key = "<i>"（整条 tool 结果可删）
L104              if role == "user":
L105                  if isinstance(m.get("content"), list):
L106                      raise ValueError(
L107                          "message-level cache_control on list-content user "
L108                          "message is unsupported; mark individual text parts")
              # ← user 消息 + 块数组 content + 消息级标记 = **非法挂法**：
                  #   "整条消息删"在块数组下语义含混（图片块怎么办），
                  #   强制降到块级（挂法③）
L109                  out[str(i)] = True
L110                  continue
              # ← 挂法②：字符串 content 的 user 消息 → pos_key = "<i>"
L111              raise ValueError(
L112                  'cache_control "delete" is only supported on tool messages,'
L113                  f" user messages (string content) and user text parts "
L114                  f"(got role {role!r})")
              # ← 其余角色（assistant/system）消息级标记 → 非法。
              #   错误信息列出三种合法挂法 + 实际收到的角色
L115          c = m.get("content")
L116          if isinstance(c, list):
          # ← 消息级没挂 → 检查块级（content 是数组时）
L117              for j, b in enumerate(c):
                  # ← j = part 下标（pos_key 的第二段）
L118                  if isinstance(b, dict) and _mark_value(b) is not None:
                  # ← part 上有合法标记（值校验同上）
L119                      if b.get("type") != "text":
L120                          raise ValueError(
L121                              f"cache_control on unsupported part type "
L122                              f"{b.get('type')!r} (text parts only)")
                  # ← 非 text part（image_url 等）挂标记 → 非法：
                      #   可删段必须是纯文本（手术按 token 剔除）
L123                      out[f"{i}.{j}"] = True
                  # ← 挂法③：user 的 text part → pos_key = "<i>.<j>"
L124      return out
 
L127  def has_marks(messages):
      # ← 是否携带任何 cache_control 标记（**不校验值**）。分流判据
      #   is_cache_edit_request 的组成部分（逐行14 §2 / 逐行17 §4.2）。
      #   返回 bool
L128      """消息是否携带 cache_control 标记（分流判据用；非法值不在此报）。"""
 
L129      for m in messages or []:
L130          if not isinstance(m, dict):
L131              continue
L132          if m.get("cache_control") is not None:
L133              return True
          # ← 消息级有标记（任意值——包括非法值！分流要先把请求摘进来
          #   才能在托管路径里给出显式 400，而不是 pydantic/原生路径的
          #   含混报错）
L134          c = m.get("content")
L135          if isinstance(c, list):
L136              for b in c:
L137                  if isinstance(b, dict) \
L138                          and b.get("cache_control") is not None:
L139                      return True
          # ← 块级同理（列表推导式风格的手写展开）
L140      return False
 
L143  def has_retired_text_id(messages):
      # ← 是否携带退役的 text_id（消息级或块级）。分流判据的另一组成：
      #   带 text_id 的请求必须进托管路径显式 400（不能静默走原生）。
      #   返回 bool
L144      """消息是否携带退役的 text_id（分流到托管路径以显式 400）。"""
 
L145      for m in messages or []:
L146          if not isinstance(m, dict):
L147              continue
L148          if m.get("text_id") is not None:
L149              return True
L150          c = m.get("content")
L151          if isinstance(c, list):
L152              for b in c:
L153                  if isinstance(b, dict) and b.get("text_id") is not None:
L154                      return True
          # ← 结构与 has_marks 完全对称，检查的键换成 text_id
L155      return False
 
L158  # ---------------- 托管形态判别 ----------------
 
L159  def is_managed(messages):
      # ← 是否走"物化管线"渲染（而非直通模板）。flow 第 4 步用
      #   （逐行17 §5.6）：is_managed → materialize()；否则直接
      #   apply_chat_template(messages)。返回 bool
L160      """托管管线判别：content 块数组 / role:"tool" / assistant.tool_calls /
L161      在位标记 → 物化管线。纯字符串消息走直通渲染（行为与原生一致）。"""
L162      for m in messages or []:
L163          if not isinstance(m, dict):
L164              continue
L165          if isinstance(m.get("content"), list):
L166              return True
          # ← content 是数组（块形态）→ 需要物化（模板不认识块数组里的
          #   私有块型）
L167          if (m.get("role") == "tool" or m.get("tool_calls")
L168                  or m.get("cache_control") is not None):
L169              return True
          # ← tool 消息 / assistant 的 tool_calls / 任何标记 → 需要归一化
L170      return False
          # ← 纯字符串消息 + 无任何信号 → 直通（字节与原生渲染一致）
 
L173  def _check_blocks(m):
      # ← 块类型白名单校验（物化路径专用）。参数 m = 块形态消息 dict。
      #   未知类型 → ValueError
L174      """未知块类型明确报错（vision 等非文本块静默丢弃是不可接受的）。"""
      # ← 设计立场：**宁可 400 不可静默丢**——静默丢图片块 = 模型看到的
      #   上下文与客户端以为的不同（一种"无声的正确性事故"）
L175      role = m.get("role")
L176      known = (("text", "tool_use", "thinking") if role == "assistant"
L177               else ("text", "tool_result"))
          # ← 白名单按角色分：assistant 消息可含 text/tool_use/thinking；
          #   其余（user）可含 text/tool_result
L178      for b in m.get("content") or []:
L179          if isinstance(b, dict) and b.get("type") not in known:
L180              raise ValueError(
L181                  f"unsupported block type {b.get('type')!r} in {role} "
L182                  "message (managed path is text/tool_result/tool_use only)")
          # ← 块类型不在白名单（如 image）→ 报错并指明托管路径的边界
 
L185  # ---------------- OpenAI 原生形态归一化 ----------------
 
L186  def is_openai_native(messages):
      # ← 是否需要 normalize_openai 重建。与 is_managed 的差异：**不含
      #   纯块数组信号**（块数组可能是内部形态重入）——只看"OpenAI 原生
      #   才有的信号"。返回 bool
L187      """OpenAI 原生托管信号：role:"tool" / assistant.tool_calls /
L188      消息级或块级 cache_control → 归一化重建（内部块形态）。"""
L189      for m in messages or []:
L190          if not isinstance(m, dict):
L191              continue
L192          if (m.get("role") == "tool" or m.get("tool_calls")
L193                  or m.get("cache_control") is not None):
L194              return True
          # ← 三个 OpenAI 原生信号：tool 消息 / tool_calls / 消息级标记
L195          c = m.get("content")
L196          if isinstance(c, list) and any(
L197                  isinstance(b, dict) and b.get("cache_control") is not None
L198                  for b in c):
L199              return True
          # ← 第四个信号：块级标记
L200      return False
```

## §4 归一化 `normalize_openai` + `normalize_tools`（L203-347）—— OpenAI → 内部块形态

```python
L203  def _tc_input(raw):
      # ← tool_calls[].function.arguments 的解析器。raw = str 或已解析对象。
      #   返回解析后的对象（失败保留原值）
L204      """tool_calls[].function.arguments → 解析值（容错：解析失败保留原值）。"""
L205      if isinstance(raw, str):
L206          try:
L207              return json.loads(raw)
L208          except Exception:
L209              return raw
      # ← 字符串 → 尝试 JSON 解析；坏字符串保留原样（序列化时会被
      #   _serialize_assistant 的容错路径接住）
L210      return raw
      # ← 已是对象（dict）：原样返回
 
L213  def normalize_tools(tools):
      # ← OpenAI tools 参数 → Claude 形态 schema 列表。为什么转 Claude
      #   形态：烘焙文本格式（_tools_text 的 JSON）与生产轨迹逐字一致
      #   （前缀对齐红线——生产网关就是 Claude 形态）。返回 list[dict]
L214      """OpenAI function schema → Claude 形态（烘焙文本与生产轨迹逐字一致）。"""
L215      out = []
L216      for t in tools or []:
L217          if (isinstance(t, dict) and t.get("type") == "function"
L218                  and isinstance(t.get("function"), dict)):
              # ← 标准 OpenAI 形态：{"type": "function", "function": {...}}
L219              fn = t["function"]
L220              out.append({"name": fn.get("name"),
L221                          "description": fn.get("description", ""),
L222                          "input_schema": fn.get("parameters", {})})
              # ← 字段重命名：function.name→name；function.description→
              #   description（缺省 ""）；function.parameters→input_schema
              #   （Claude 的参数字段名）
L223          else:
L224              out.append(t)
          # ← 已经是 Claude 形态（或其他未知形态）：原样通过（幂等 + 容错）
L225      return out
 
L228  def normalize_openai(messages):
      # ← **归一化主函数**：OpenAI 原生消息 → 内部块形态。规则见 docstring。
      #   返回新的消息列表（list[dict]，role ∈ {system,user,assistant}，
      #   user/assistant 的 content 为块数组或字符串）
L229      """OpenAI 原生消息 → 内部块形态（标记随行，位置 = 原始消息下标）。
 
L231      映射规则（渲染与旧版逐字一致；标记只改变"可删段注册"，不改变字节）：
L232        - assistant.tool_calls → tool_use 块（id=call id，content 文本前置）；
L233        - role:"tool" → tool_result 块（tool_use_id=tool_call_id；消息携带
L234          cache_control → 块带 _mark="<msg_idx>"）；连续 tool 消息合并进其
L235          后最近的 user 消息（块序 tool_result 在前）；
L236        - cache_control（块级 parts / 消息级简写）→ 合成 tool_result 块
L237          （_mark=位置键）——结构寻址、序列化、壳保留语义全部继承
L238          tool_result（零新增渲染机器）；
L239      非信号消息（纯字符串 / 无标记块数组）原样通过（幂等）。
         # ↑ 三条映射规则 + 一条幂等声明。核心洞察：**标记块一律合成为
         #   tool_result 块**——tool_result 已经有完整的序列化（§2）、
         #   壳保留（§5）、合并（本函数）机器，复用它 = 标记不引入任何
         #   新渲染字节
L240      """
L241      if not is_openai_native(messages):
L242          return messages
          # ← 无 OpenAI 原生信号 → 原样返回（幂等入口：内部形态重入安全）
L243      out = []
          # ← 输出消息列表
L244      pending = []      # 连续 role:"tool" → 合并进后续 user 消息
          # ← 暂存区：连续 tool 消息先攒着，遇到下一个 user 消息时
          #   一次性合并进去（OpenAI 允许连续多条 tool 结果；内部形态
          #   要求它们住在一个 user 消息里——渲染格式对齐）
 
L246      def _tool_blocks():
          # ← 闭包：把 pending 里的 tool 消息转成块列表。读 pending，
          #   返回 list[dict]（tool_result 块）
L247          blocks = []
L248          for t in pending:
L249              b = {"type": "tool_result",
L250                   "tool_use_id": t.get("tool_call_id"),
L251                   "content": t.get("content") or ""}
              # ← tool 消息 → tool_result 块：tool_call_id 变
              #   tool_use_id（与 tool_use 块的 id 配对）；content
              #   None → ""（空结果）
L252              if t.get("cache_control") is not None:
L253                  b["_mark"] = t["_mark_pos"]
              # ← 标记随行：扫描期记下的原始下标（str(mi)，见 L266）
              #   转存为块的 _mark 字段——标记从 OpenAI 字段名换成
              #   内部坐标，内容（pos_key）不变
L254              blocks.append(b)
L255          return blocks
 
L257      for mi, m in enumerate(messages or []):
          # ← 主循环：mi = **原始**消息下标（pos_key 的基准——归一化会
          #   合并/重排消息，但坐标永远钉在原始列表上）
L258          if not isinstance(m, dict):
L259              continue
          # ← 非 dict 跳过（防御）
L260          role = m.get("role")
L261          if role == "tool":
              # ---- 分支 A：tool 消息 ----
L262              if not m.get("tool_call_id"):
L263                  raise ValueError("role:tool message missing tool_call_id")
              # ← OpenAI 协议要求 tool 消息必须带 tool_call_id——缺失
              #   即坏请求（tool_result 块没有配对 id 无法渲染）
L264              t = dict(m)
              # ← 浅拷贝（不污染调用方的消息 dict）
L265              if t.get("cache_control") is not None:
L266                  t["_mark_pos"] = str(mi)
              # ← 有标记：把原始下标存进拷贝（_tool_blocks 读它）
L267              pending.append(t)
              # ← 入暂存区——**不立即输出**，等后续 user 消息合并
L268              continue
L269          if role == "assistant" and m.get("tool_calls"):
              # ---- 分支 B：带 tool_calls 的 assistant 消息 ----
L270              blocks = []
L271              c = m.get("content")
L272              if isinstance(c, str) and c:
L273                  blocks.append({"type": "text", "text": c})
              # ← assistant 的文本部分（可有可无）→ text 块
L274              elif isinstance(c, list):
L275                  blocks += [{"type": "text", "text": b.get("text", "")}
L276                             for b in c
L277                             if isinstance(b, dict)
L278                             and b.get("type") == "text"]
              # ← 块数组 content：只取 text 块（thinking 等丢弃——生产
              #   网关不回传，对齐）
L279              for tc in m["tool_calls"]:
                  # ← 逐个 tool_call → tool_use 块
L280                  if not isinstance(tc, dict) or not tc.get("id"):
L281                      raise ValueError("tool_calls entry missing id")
                  # ← id 必须有（tool_result 靠它配对）
L282                  fn = tc.get("function") or {}
L283                  blocks.append({"type": "tool_use", "id": tc["id"],
L284                                 "name": fn.get("name"),
L285                                 "input": _tc_input(fn.get("arguments"))})
                  # ← tool_use 块：id = call id；name/input 从 function
                  #   字段取；arguments 过 _tc_input 解析
L286              if pending:      # 后继为 assistant：tool 消息独立成 user 消息
                  # ← 暂存区有 tool 结果而下一个消息是 assistant（不是
                  #   user）→ 没法"合并进 user"了：独立输出成一个
                  #   只含 tool_result 块的 user 消息（Qwen 模板要求
                  #   tool 结果在 user 侧）
L287                  out.append({"role": "user", "content": _tool_blocks()})
L288                  pending = []
L289              out.append({"role": "assistant", "content": blocks})
              # ← 输出重建的 assistant 消息（块形态）
L290              continue
L291          if role == "user":
              # ---- 分支 C：user 消息（三种子形态）----
L292              mark = _mark_value(m)
              # ← 消息级标记（值非法会在此抛——scan_marks 已在 flow
              #   先行校验过，这里是归一化路径的独立防线）
L293              c = m.get("content")
L294              if mark is not None:
                  # ---- C1：消息级标记（简写）----
L295                  # 消息级简写（字符串 content）：整条消息为一个可删段
L296                  if not isinstance(c, str):
L297                      raise ValueError(
L298                          "message-level cache_control requires string "
L299                          "content (mark individual parts for list content)")
                  # ← 块数组 content + 消息级标记 = 非法（scan_marks 同款
                  #   检查的双保险）
L300                  blocks = (_tool_blocks() if pending else []) + \
L301                      [{"type": "tool_result", "_mark": str(mi),
L302                        "tool_use_id": None, "content": c}]
                  # ← 合成输出 = 冲刷暂存的 tool_result 块 + **一个合成
                  #   tool_result 块**（_mark=原始下标、无配对 id、
                  #   content=整条消息文本）——标记内容伪装成 tool
                  #   结果，继承全部 tool_result 机器（序列化/壳/剥离）
L303                  pending = []
L304                  out.append({"role": "user", "content": blocks})
L305                  continue
L306              has_mark_part = isinstance(c, list) and any(
L307                  isinstance(b, dict) and b.get("cache_control") is not None
L308                  for b in c)
              # ---- C2：块级标记 ----
              # ← content 数组里存在带标记的 part？
L309              if has_mark_part:
L310                  blocks = _tool_blocks() if pending else []
L311                  pending = []
                  # ← 先冲刷暂存（同 C1）
L312                  for j, b in enumerate(c):
                  # ← 重建整条消息的块列表（j = part 下标）
L313                      if not isinstance(b, dict) or b.get("type") != "text":
L314                          raise ValueError(
L315                              "unsupported content part in user message "
L316                              "(text only)")
                      # ← 块数组里只允许 text part（image 等到托管路径
                      #   就是 400——边界与 _check_blocks 一致）
L317                      if b.get("cache_control") is not None:
L318                          if b["cache_control"] != "delete":
L319                              raise ValueError(
L320                                  'cache_control must be "delete"')
                          # ← part 级值校验（第三道防线；scan_marks 是
                          #   第一道，_mark_value 是第二道）
L321                          blocks.append({"type": "tool_result",
L322                                         "_mark": f"{mi}.{j}",
L323                                         "tool_use_id": None,
L324                                         "content": b.get("text", "")})
                          # ← 带标记的 text part → 合成 tool_result 块，
                          #   _mark = "<mi>.<j>"（块级坐标）
L325                      else:
L326                          blocks.append({"type": "text",
L327                                         "text": b.get("text", "")})
                          # ← 不带标记的 part → 普通 text 块
L328                  out.append({"role": "user", "content": blocks})
L329                  continue
L330              if pending:
                  # ---- C3：普通 user 消息，但暂存区有 tool 结果 ----
L331                  blocks = _tool_blocks()
L332                  pending = []
L333                  if isinstance(c, str):
L334                      blocks.append({"type": "text", "text": c})
                  # ← 字符串 content → text 块追加在 tool_result 块后
L335                  elif isinstance(c, list):
L336                      blocks += [b for b in c if isinstance(b, dict)]
                  # ← 块数组 content → dict 块原样追加
L337                  out.append({"role": "user", "content": blocks})
                  # ← 输出合并消息：tool_result 在前、正文在后（渲染序：
                  #   工具结果先于用户新输入）
L338                  continue
L339              out.append(m)
              # ---- C4：最普通的 user 消息（无标记无暂存）→ 原样输出 ----
L340              continue
L341          if pending:          # system 等其他角色：先冲刷 tool 消息
              # ---- 分支 D：system 等其他角色 ----
L342              out.append({"role": "user", "content": _tool_blocks()})
L343              pending = []
              # ← 遇到 system（或其他角色）而暂存区非空：tool 结果独立
              #   成 user 消息输出（不能跨过 system 合并——渲染序会错）
L344          out.append(m)
          # ← system 消息原样输出（system 的处理在 §5 的烘焙阶段）
L345      if pending:
          # ---- 收尾：消息列表以 tool 消息结尾 ----
L346          out.append({"role": "user", "content": _tool_blocks()})
      return out
      # ← 返回重建的消息列表。注意不变式：**每个 _mark 的值 = 原始
      #   列表坐标**（消息级 str(mi)、块级 f"{mi}.{j}"）——与
      #   scan_marks 的 pos_key 同一命名空间（对账的基础）
```

## §5 物化主入口 `materialize`（L350-453）

```python
L350  # ---------------- 物化主入口 ----------------
 
L351  def materialize(messages, tools=None, strip_positions=None):
      # ← **物化主入口**（flow 的追平与有效 prompt 两处调用）。返回
      #   (out_messages, segments) 二元组——下游 apply_chat_template 与
      #   span 定位的全部原料
L352      """结构化消息 → (序列化 messages, 标记段列表)。
 
L354      messages：chat 协议形态（首条可为 system；user content 块数组或字符串；
L355      assistant 块数组或字符串）。
L356      tools：body.tools（JSON schemas）——烘焙进 system 消息文本。
L357      strip_positions：{pos_key}——carried 标记集合，物化时剥离
L358      （整消息全删保留空壳占位——与手术的保壳语义对偶）。
L359      返回 (out_messages, segments)；segments 按文档序：
L360        {"pos": pos_key, "ref": 显示身份（tool_call_id 或 pos）,
L361         "mi": out 消息下标, "off": 消息 content 内字符偏移,
L362         "text": 段文本（首尾空白对齐后）, "occurrence": 内部消歧序号}
L363      """
      # ← 参数三件套：消息（原始或内部形态都吃）/ tools（烘焙）/ 
      #   strip（剥离集）。segments 六字段是 flow._locate_segments 的
      #   消费契约（逐行17 §4.3）
L364      strip = strip_positions or set()
          # ← None → 空集（无剥离）
L365      msgs = normalize_openai(
L366          [m for m in (messages or []) if isinstance(m, dict)])
          # ← 先过滤非 dict（防御）再归一化（幂等：已是内部形态则直通）
L367      tools = normalize_tools(tools)
          # ← tools 转 Claude 形态（§4）
L368      out = []
          # ← 输出消息列表（纯字符串 content——可直接进 chat template）
L369      segments = []
          # ← 可删段清单（文档序 = out 构建序）
 
L371      # ---- system 消息 + tools 烘焙（与旧版逐字一致）----
L372      rest = msgs
          # ← rest = system 之外的消息（默认全部）
L373      sys_txt = None
          # ← system 文本累积器；None = 没有 system 也没有 tools
L374      if msgs and msgs[0].get("role") == "system":
          # ← 只认**第一条**是 system（chat 协议惯例）
L375          c = msgs[0].get("content")
L376          sys_txt = c if isinstance(c, str) else \
L377              "\n".join(b.get("text", "") for b in c or []
L378                        if isinstance(b, dict))
          # ← 字符串直用；块数组取 text 块拼接
L379          rest = msgs[1:]
          # ← 剩余消息 = 第 2 条起
L380      if tools:
L381          t = _tools_text(tools)
          # ← tools → 烘焙文本（§2）
L382          sys_txt = (sys_txt + "\n\n" + t) if sys_txt else t
          # ← 有 system 则追加（\n\n 分隔），无则 tools 文本独挑
L383      if sys_txt is not None:
L384          out.append({"role": "system", "content": sys_txt})
          # ← 输出唯一一条 system 消息（或没有）
 
L386      for m in rest:
          # ← 主循环：逐消息序列化。**顺序 = 最终文档序**（segments 的
          #   mi/off 都以此为基准）
L387          if m.get("role") == "assistant":
L388              out.append({"role": "assistant",
L389                          "content": _serialize_assistant(m)})
              # ← assistant → hermes 文本（§2；tool_call 渲染成
              #   <tool_call> 块）。content 变纯字符串——模板可直接吃
L390              continue
L391          c = m.get("content")
L392          if isinstance(c, str):
L393              out.append({"role": m.get("role") or "user", "content": c + "\n"})
              # ← 字符串 content 的非 assistant 消息：原文 + "\n"。
              #   这个 \n 是渲染机器的一部分（模板对 user 消息的
              #   strip 行为与旧版对齐靠它）——**一个字节都不许动**
L394              continue
          # ↓ 块数组 content 的消息（user 侧）：
L395          _check_blocks(m)
          # ← 白名单校验（§3；未知块型在此抛）
L396          segs, dropped_here = [], False     # [txt, pos, ref]
          # ← segs = 三元组列表 [段文本, pos_key 或 None, ref 或 None]；
          #   dropped_here = 本消息是否发生过剥离（保壳判定用）
L397          for b in c or []:
          # ← 逐块转成"段"
L398              t = b.get("type")
L399              if t == "tool_result":
              # ---- tool_result 块（含合成标记块）----
L400                  pos = b.get("_mark")
                  # ← pos = 块的标记坐标（无标记 → None）
L401                  if pos is not None:
L402                      if pos in strip:
                      # ---- 剥离路径（carried 标记）----
                      # carried 标记：物化剥离（消息壳保留——手术保壳
                      # 语义的对偶；不追加 \n，被删 span 含原尾随 \n）
                          # ← 注释讲"为什么剥离时不加 \n"：手术端删的
                          #   span 覆盖 [段文本 + 尾随 \n]（L407 的 +"\n"），
                          #   物化端剥离同样连 \n 一起去掉——两侧删的
                          #   字节范围必须一致，下轮渲染才能对上压缩链
L405                          dropped_here = True
L406                          continue
                          # ← 记剥离标记 + 跳过（该块不产生任何文本）
L407                      segs.append([_serialize_tool_result(b) + "\n", pos,
L408                                   b.get("tool_use_id") or pos])
                      # ---- 未剥离的标记块 → 注册为可删段 ----
                      # ← 三元组：[序列化文本+"\n"（尾随 \n 在段内——
                      #   手术 span 覆盖它，删后与剥离路径字节一致），
                      #   pos_key, ref（显示身份：配对的 call id，
                      #   合成块退化为 pos）]
L409                      continue
L410                  segs.append([_serialize_tool_result(b) + "\n", None, None])
                  # ← 无标记的 tool_result：普通段（pos=None → 不进
                  #   segments，但文本照常渲染）
L411              elif t == "text":
                  # ---- text 块 ----
L412                  segs.append([b.get("text", "") + "\n", None, None])
                  # ← 同样 +"\n" 成段（与 tool_result 段的拼接规则一致）
L413          # 首尾空白对齐渲染（chat template strip 整条消息 content 首尾空白——
L414          # 与旧版逐字一致，前缀对齐红线）
          # ← Qwen 模板会把整条消息 content 的首尾空白 strip 掉——
          #   物化必须**预对齐**（提前 strip），否则段文本（带空白）与
          #   渲染文本（被 strip）对不上，定位全错
L415          while segs and not segs[0][0].strip():
L416              segs.pop(0)
          # ← 头部纯空白段整段丢弃（段内容 strip 后为空 = 纯空白）
L417          if segs:
L418              segs[0][0] = segs[0][0].lstrip()
          # ← 首段去左空白（模拟模板对消息头的 strip）
L419          while segs and not segs[-1][0].strip():
L420              segs.pop()
          # ← 尾部纯空白段丢弃
L421          if segs:
L422              segs[-1][0] = segs[-1][0].rstrip()
          # ← 末段去右空白
          # ↑ 四步合起来 = "消息首尾空白被模板 strip" 的物化预演——
          #   段文本与渲染字节在消息边界处对齐
L423          if segs:
          # ---- 有内容：注册段 + 输出消息 ----
L424              off = 0
          # ← off 游标：当前段在消息 content 内的字符偏移
L425              for txt, pos, ref in segs:
L426                  if pos is not None:
          # ← 只有标记段（pos 非 None）进 segments
L427                      segments.append({"pos": pos, "ref": ref,
L428                                       "mi": len(out), "off": off,
L429                                       "text": txt})
          # ← 段记录六字段的头五个：pos（坐标）/ref（显示身份）/
          #   mi（**out 列表**下标——注意不是原始消息下标！定位用
          #   它把段锚到具体消息）/off（消息内字符偏移）/text（段文本）
L430                  off += len(txt)
          # ← 游标推进（空段/纯空白段也已 pop，不影响对齐）
L431              out.append({"role": m.get("role") or "user",
L432                          "content": "".join(txt for txt, _, _ in segs)})
          # ← 消息输出：全部段文本拼接（`_` 占位 pos/ref 两列）——
          #   content 又变回纯字符串
L433          elif dropped_here:
          # ---- 无内容但发生过剥离：保壳 ----
          # 消息壳保留：手术只删段文本不删 <|im_start|>user…<|im_end|> 壳；
          # 跳过空消息会使序列分叉 → 命中崩到全重算（AMORTIZE 语义）
          # ← **保壳的物化侧**：整条消息的段全被剥离 → content 为空，
          #   但消息本身必须保留（role:user, content:""）——渲染出的
          #   <|im_start|>user\n<|im_end|> 壳字节与手术端保留的壳对齐。
          #   如果跳过整条消息，模板渲染的 token 序列与压缩链分叉
          #   → 前缀缓存全 miss（正确但昂贵；且追平守卫会拒绝）
L436              out.append({"role": m.get("role") or "user", "content": ""})
          # ← 空壳消息输出（role 兜底 user——归一化后块消息只可能是
          #   user 侧）
          # （else：无内容且无剥离 = 原本就是空消息 → 什么都不输出）
 
L438      # ---- occurrence 内部消歧：按全文实际出现序（文档序定位所需，
L439      #      不进 wire format；与旧版同口径）----
      # ← 最后一 pass：给每个段算 occurrence（它是全文第几次出现）。
      #   为什么需要：段文本（如 "42"）可能在渲染文本里出现多次，
      #   只给文本无法唯一定位；occurrence 让 flow 的 _find_occurrence
      #   能锁定正确的那一次
L440      SEP = "\x00"
          # ← NUL 分隔符：内容里不可能出现的控制字符——用它拼 out 的
          #   全部 content，段统计不会跨消息误计数（\n 可能出现在内容里）
L441      full = SEP.join(m.get("content") or "" for m in out)
          # ← 全文 = 所有消息 content 用 SEP 连接的字符串
L442      base, acc = [], 0
          # ← base = 每条消息在 full 中的起始偏移；acc = 游标
L443      for m in out:
L444          base.append(acc)
L445          acc += len(m.get("content") or "") + len(SEP)
          # ← 累加：消息长度 + 分隔符长度
L446      for seg in segments:
          # ← 逐段计算 occurrence
L447          own = base[seg["mi"]] + seg["off"]
          # ← own = 该段在 full 中的绝对起始位置（消息基址 + 段偏移）
L448          cnt, p = 0, full.find(seg["text"])
          # ← cnt = 该段之前出现的次数；p = find 游标
L449          while 0 <= p < own:
L450              cnt += 1
L451              p = full.find(seg["text"], p + 1)
          # ← 从头 find：每次找到一个严格早于 own 的出现就计数，
          #   直到找不到或找到的位置 ≥ own
L452          seg["occurrence"] = cnt + 1
          # ← occurrence = 之前的出现数 + 1（1-based：第一次出现 = 1）。
          #   flow._locate_segments 用 (text, occurrence) 二元组唯一定位
L453      return out, segments
```

## §6 一次完整物化的走查示例

消息（客户端原始）：
```jsonc
[{"role":"user","content":"查一下天气"},                        // 0
 {"role":"assistant","tool_calls":[{"id":"c1","function":
   {"name":"weather","arguments":"{\"city\":\"北京\"}"}}]},     // 1
 {"role":"tool","tool_call_id":"c1","content":"北京 晴 22C",
  "cache_control":"delete"},                                    // 2 ← 标记
 {"role":"user","content":[{"type":"text","text":"谢谢",
  "cache_control":"delete"}]}]                                  // 3 ← 标记
```

- `scan_marks` → `{"2": True, "3.0": True}`（一个消息级、一个块级坐标）
- `normalize_openai` → tool 消息②与 user 消息③合并：
  `[user("查一下天气"), assistant([tool_use]), user([tool_result(_mark="2"),
  tool_result(_mark="3.0"), ])]`
- `materialize(strip={"2"})`（假设 "2" 是 carried）→
  `out = [user("查一下天气\n"), assistant(...), user("谢谢\n")]`，
  `segments = [{"pos":"3.0","ref":"3.0","mi":2,"off":0,"text":"谢谢\n",
  "occurrence":1}]`——"2" 被剥离（保壳逻辑没触发：消息③还有其他段），
  "3.0" 留给 flow 做 fresh 手术定位。
