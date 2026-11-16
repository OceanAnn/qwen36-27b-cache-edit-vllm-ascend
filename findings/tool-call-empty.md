# tool-call 返回为空：cache-edit 非托管直通渲染丢 tools（2026-11-16）

> 现象（用户报告）：带 `session_id`（cache-edit 分流）+ `tools` +
> `tool_choice=auto` 的请求，首轮返回 `finish_reason=stop`、
> `tool_calls` 空；同请求去掉 `session_id` 走原生路径则正常发工具调用。
> 复现机：10007 910B3 **卡 6-7**（最后两卡，TP=2，端口 8917），
> 0.25.1 侵入式栈，qwen3_xml tool parser。

## 一、复现（deploy/repro_tool_call_empty.py，三组对照）

| 组 | 路径 | prompt_tokens | finish_reason | tool_calls |
|---|---|---|---|---|
| T1 cache-edit 分流（session_id，首轮纯字符串消息） | flow raw 分支 | **25** | stop | **空** |
| T2 原生（无 session_id） | online_renderer | 295 | tool_calls | get_weather(西安) ✓ |
| T3 cache-edit 托管 managed（历史带 tool 消息） | materialize 分支 | 365 | tool_calls | get_weather(北京) ✓ |

请求体即用户样例（get_weather 单工具 + "查一下西安天气…"）。
T1 的 25 个 prompt token = 用户消息 + 生成提示，**无任何工具定义**。

## 二、根因（逐层定位）

1. 分流：`api_router._cache_edit_response` → `is_cache_edit_request()`
   ——顶层带 `session_id` 即进托管流程（`flow.handle_chat`）。
2. `_effective_prompt()` 按 `materialize.is_managed(messages)` 判别管线：
   纯字符串消息、无 cache_control、无 tool role / assistant.tool_calls
   → **False → 非托管直通分支**。
3. 非托管分支原实现：
   `tok.apply_chat_template(messages, tokenize=False,
   add_generation_prompt=True, **ctk)`——**`request.tools` 没有进模板
   kwargs**（ctk = 客户端 chat_template_kwargs，普通请求为空）。
4. qwen3.6 模板（chat_template.jinja L45-52）**只在收到 `tools` kwarg
   时渲染 `# Tools` 前言**；原生路径由
   `renderers/online_renderer.py::render_chat → preprocess_chat` 以
   `merge_kwargs(..., dict(tools=tool_dicts))` 注入，托管 managed 分支由
   `materialize._tools_text` 烘焙 system——**唯独 raw 分支漏注**。
5. 模型看不到工具定义 → 不产生 `<function=…>` 调用文本 →
   `_parse_tool_calls` 解析不到 calls → 响应无 `tool_calls` 字段。

静态佐证（deploy/diag_render_tools.py，容器内实测）：raw 分支等价渲染
25 tok、无 `# Tools`；原生口径 295 tok、含前言——**丢失 270 tok 工具
前言**。dump 形态核实（deploy/diag_tools_dump_form.py）：0.25 tools
pydantic 的 `model_dump()` 与 `exclude_none` 版本对本例逐字节相同，
`_tools_to_dicts` 与原生 `tool_dicts` 注入形态兼容。

### 连带影响（除"tool-call 为空"外）

- **agent 环路断裂**：首轮不发调用，客户端拿不到 tool_call_id，
  多轮工具循环根本走不起来。
- **raw→managed 跨轮链前缀分叉**：首轮 raw 渲染（无前言）与次轮
  managed 渲染（有前言）在 system 块即分叉 → 前缀缓存全 miss +
  catchup 守卫退全量。修复后两分支渲染逐字节一致（render parity
  红线）+ 模板 L82 `|trim` 保证纯字符串消息两分支同渲染。

## 三、修复（overlay×3 树同步）

`flow.py` 新增 `_tools_template_kwargs(request, ctk)`：

- `ctk` 含 `"tools"` 键（客户端显式指定）→ 不注入（原生
  `with_defaults` 语义：客户端优先）；
- 否则 `request.tools` 非空 → 注入 `{"tools": _tools_to_dicts(...)}`。

`_effective_prompt` 非托管分支：
`kw = dict(ctk); kw.update(_tools_template_kwargs(request, ctk))`
后整体展开进 `apply_chat_template`。托管分支不动（materialize 烘焙）。
overlay / overlay-026 / overlay-030 三树同打（flow.py 内容三树一致，
仅行尾差异）。

## 四、验收

- **本地**：flow mock 33→**38**（新增 tools-kwarg 组 5 项：非托管注入/
  客户端优先/无 tools 零注入/托管 kwargs 不带 tools/托管 system 烘焙
  `# Tools`）；local units **38/38**；render parity **13/13**；
  lint **OK**（R1-R6 零违例）。
- **远端 10007 卡 6-7 实测**（修复重启后）：T1 `finish_reason=
  tool_calls` + `get_weather(city=西安)`，prompt_tokens 25→**295**
  与原生 T2 逐 token 一致。

## 五、残余差异（记录不修，原生侧同理）

- `tool_choice="required"/具名` 下原生经 `parser.adjust_request` 可能
  改写请求（约束解码等）；托管路径 `_sampling_params` 只解析
  temperature/max_tokens，工具选择强度不生效（auto 不受影响）。
- T1/T2 content 均含模型 thinking 文本：托管路径未接 reasoning
  parser（原生可配 `--reasoning-parser`），输出侧剥理由为独立议题。

## 六、远端复验回填（10007 卡 6-7，TP=2，qwen3_xml + 131072）

- **T1 复现反转**：`finish_reason=tool_calls` +
  `get_weather(city=西安)`；prompt_tokens **295** == 原生 T2（同轮
  295，逐 token 一致——两分支渲染对齐的红线兑现）。
- **契约冒烟 47/47**（`TEST_HOST=http://localhost:8917
  python deploy/test_openai_contract.py`，冷启动口径，含 S2b 删除量
  对账 + S3 冷启动首轮命中 cached>0）。
- **edit_blocks 5/5**（B1-B5 引擎块级判定；test_openai_contract.py
  本轮起支持 `TEST_HOST` 覆盖端口——共享机多实例避让 0.30 实例的
  8915）。
- 与修复前同机数据对照：T1 25 tok / finish=stop / tool_calls 空 →
  295 tok / tool_calls ✓；T2/T3 前后不变。
