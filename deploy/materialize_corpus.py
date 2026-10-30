# SPDX-License-Identifier: Apache-2.0
"""新旧 materialize 对拍语料（purge-legacy-contract / 任务 1.2）。

形态中立：用 `_mark_msg` / `_mark_part` 布尔旗标标记"这里挂删除标记"，
由 concretize() 按实现版本的具体契约**值形态**物化——
旧实现（legacy_materialize_v1）打裸常量 "delete"；
新实现打对象 {"type": "delete"}。
两侧渲染输出（out 消息 + segments）必须逐字节/逐字段相等。

每条用例：
    {"name": str,
     "messages": 模板消息列表（dict，含 _mark_msg / part._mark_part 旗标）,
     "tools":    OpenAI function tools 或 None,
     "strip":    位置键集合（carried 剥离集，对两种值形态相同）}
"""

_DELETE = {"type": "delete"}   # 新契约标记值（旧契约为 "delete"，由调用方选择）


def _part(text, mark=False):
    return {"type": "text", "text": text, "_mark_part": mark}


def concretize(case, mark_value):
    """把模板用例物化为具体消息列表（去掉旗标、写入给定标记值形态）。"""
    msgs = []
    for m in case["messages"]:
        m = dict(m)
        if m.pop("_mark_msg", False):
            m["cache_control"] = mark_value
        c = m.get("content")
        if isinstance(c, list):
            m["content"] = [dict({k: v for k, v in p.items()
                                  if k != "_mark_part"},
                                 **({"cache_control": mark_value}
                                    if p.get("_mark_part") else {}))
                            for p in c]
        msgs.append(m)
    return msgs, case.get("tools"), set(case.get("strip") or ())


CASES = [
    # ---- 三种挂法 ----
    {
        "name": "tool-message-mark",
        "messages": [
            {"role": "user", "content": "查一下天气"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_001", "type": "function",
                 "function": {"name": "weather",
                              "arguments": "{\"city\": \"北京\"}"}}]},
            {"role": "tool", "tool_call_id": "call_001",
             "content": "北京 晴 22C", "_mark_msg": True},
            {"role": "user", "content": "谢谢"},
        ],
        "tools": None, "strip": [],
    },
    {
        "name": "part-mark",
        "messages": [
            {"role": "user", "content": "查询终端状态"},
            {"role": "user", "content": [
                _part("<这段文本以后可能要删>", mark=True),
                _part("数据入库。"),
            ]},
        ],
        "tools": None, "strip": [],
    },
    {
        "name": "marked-string-user",
        "messages": [
            {"role": "user", "content": "查询终端状态"},
            {"role": "user", "content": "<临时备忘全文>", "_mark_msg": True},
        ],
        "tools": None, "strip": [],
    },
    # ---- 连续 tool 消息合并 / 冲刷边界 ----
    {
        "name": "consecutive-tools-merge",
        "messages": [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "f", "arguments": "{}"}},
                {"id": "c2", "type": "function",
                 "function": {"name": "g", "arguments": "{\"x\": 1}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "结果一"},
            {"role": "tool", "tool_call_id": "c2", "content": None},
            {"role": "user", "content": "继续"},
        ],
        "tools": None, "strip": [],
    },
    {
        "name": "tools-then-assistant-flush",
        "messages": [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1",
             "content": "结果一", "_mark_msg": True},
            {"role": "assistant", "content": "收到"},
        ],
        "tools": None, "strip": [],
    },
    {
        "name": "tools-trailing-flush",
        "messages": [
            {"role": "user", "content": "跑"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "结果一"},
        ],
        "tools": None, "strip": [],
    },
    # ---- assistant 形态 ----
    {
        "name": "assistant-text-plus-tool-calls",
        "messages": [
            {"role": "user", "content": "跑"},
            {"role": "assistant", "content": "我先查一下",
             "tool_calls": [
                 {"id": "c1", "type": "function",
                  "function": {"name": "f",
                               "arguments": "{\"a\": [1, 2]}"}}]},
            {"role": "user", "content": "好"},
        ],
        "tools": None, "strip": [],
    },
    {
        "name": "assistant-plain-string",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "你好"},
            {"role": "user", "content": "bye"},
        ],
        "tools": None, "strip": [],
    },
    # ---- tools 烘焙 ----
    {
        "name": "tools-baking-with-system",
        "messages": [
            {"role": "system", "content": "你是助手"},
            {"role": "user", "content": "跑"},
        ],
        "tools": [
            {"type": "function", "function": {
                "name": "query", "description": "查询",
                "parameters": {"type": "object",
                               "properties": {"q": {"type": "string"}}}}},
        ],
        "strip": [],
    },
    {
        "name": "tools-baking-no-system",
        "messages": [{"role": "user", "content": "跑"}],
        "tools": [
            {"type": "function", "function": {
                "name": "query", "description": "查询",
                "parameters": {"type": "object", "properties": {}}}},
        ],
        "strip": [],
    },
    # ---- 剥离与保壳 ----
    {
        "name": "strip-tool-keeps-shell",
        "messages": [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1",
             "content": "结果一", "_mark_msg": True},
            {"role": "user", "content": "继续"},
        ],
        "tools": None, "strip": ["1"],
    },
    {
        "name": "strip-all-parts-empty-shell",
        "messages": [
            {"role": "user", "content": "前情"},
            {"role": "user", "content": [
                _part("段一", mark=True), _part("段二", mark=True)]},
            {"role": "user", "content": "后情"},
        ],
        "tools": None, "strip": ["1.0", "1.1"],
    },
    {
        "name": "strip-marked-string-shell",
        "messages": [
            {"role": "user", "content": "前情"},
            {"role": "user", "content": "备忘", "_mark_msg": True},
            {"role": "user", "content": "后情"},
        ],
        "tools": None, "strip": ["1"],
    },
    {
        "name": "strip-partial-parts",
        "messages": [
            {"role": "user", "content": [
                _part("保留段"), _part("删除段", mark=True),
                _part("又一段")]},
        ],
        "tools": None, "strip": ["0.1"],
    },
    # ---- 空消息 / 空白 ----
    {
        "name": "empty-string-user",
        "messages": [{"role": "user", "content": ""}],
        "tools": None, "strip": [],
    },
    {
        "name": "none-content-user-vanishes",
        "messages": [
            {"role": "user", "content": "前"},
            {"role": "user", "content": None},
            {"role": "user", "content": "后"},
        ],
        "tools": None, "strip": [],
    },
    {
        "name": "whitespace-alignment",
        "messages": [
            {"role": "user", "content": [
                _part("  \n  "), _part("正文"), _part("尾随  \n")]},
        ],
        "tools": None, "strip": [],
    },
    {
        "name": "marked-whitespace-only-vanishes",
        "messages": [
            {"role": "user", "content": [_part("  ", mark=True)]},
            {"role": "user", "content": "尾"},
        ],
        "tools": None, "strip": [],
    },
    # ---- occurrence 消歧 ----
    {
        "name": "occurrence-disambiguation",
        "messages": [
            {"role": "user", "content": [
                _part("重复文本"), _part("中段"),
                _part("重复文本", mark=True)]},
            {"role": "user", "content": "尾"},
        ],
        "tools": None, "strip": [],
    },
    # ---- 综合会话（多形态并存）----
    {
        "name": "mixed-conversation",
        "messages": [
            {"role": "system", "content": "系统提示"},
            {"role": "user", "content": "查询终端状态"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_001", "type": "function",
                 "function": {"name": "query",
                              "arguments": "{\"target\": \"t1\"}"}}]},
            {"role": "tool", "tool_call_id": "call_001",
             "content": "<工具结果全文>", "_mark_msg": True},
            {"role": "user", "content": [
                _part("<这段文本以后可能要删>", mark=True),
                _part("数据入库。")]},
            {"role": "user", "content": "<临时备忘全文>", "_mark_msg": True},
            {"role": "assistant", "content": "已完成"},
            {"role": "user", "content": "总结一下"},
        ],
        "tools": [
            {"type": "function", "function": {
                "name": "query", "description": "查",
                "parameters": {"type": "object",
                               "properties": {"t": {"type": "string"}}}}},
        ],
        "strip": [],
    },
]
