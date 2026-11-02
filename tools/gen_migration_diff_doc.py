# -*- coding: utf-8 -*-
"""生成 qwen3_xml 迁移代码对比文档。

每个【修改类】文件给出完整 git diff（基线 6ea8a51 → 提交 6ff2eb2）；
新增/退役删除类文件列入汇总表（不做全文对比）。diff 内容全部运行时
从 git 提取——本脚本不含任何方言标签字面量。
"""
import subprocess

OLD_C = "6ea8a51"
NEW_C = "6ff2eb2"


def git(*args):
    r = subprocess.run(["git", *args], capture_output=True, text=True,
                       encoding="utf-8")
    return r.stdout


def diff_of(path):
    return git("diff", f"{OLD_C}..{NEW_C}", "--", path).rstrip("\n")


def stats():
    return git("diff", "--stat", f"{OLD_C}..{NEW_C}").rstrip()


# 修改类文件：完整对比（核心在前，测试/工具在后）
FILES = [
    ("overlay/vllm/vllm/entrypoints/openai/cache_edit/materialize.py",
     "核心①：输入侧渲染方言整体切换（hermes JSON → qwen3_xml）。"
     "五处：模块 docstring 方言声明；_fmt_arg 新增（参数值口径）；"
     "_serialize_assistant 重写（XML 工具调用形态）；_tools_text 重写 + "
     "_TOOLS_PREAMBLE_TAIL 常量、normalize_tools 退役；materialize() 主体"
     "（system 组装顺序翻转 + _emit_tool 独立发射 + pending 机器退役）。",
     "overlay-026/ 同名文件内容逐字节一致（双树同步），diff 不重复给出。"),
    ("overlay/vllm/vllm/entrypoints/openai/cache_edit/flow.py",
     "核心②：输出侧 tool parser 接入托管路径。六处：F1 三 helper"
     "（_tool_parser_ctx / _tool_calls_wire / _dm_tool_calls_wire）；"
     "F2 tparser 构造 + 流式透传；F3 非流式 parse + tool_calls 装配；"
     "F4 响应 message/finish_reason 组装；F5 流式签名扩位；F6 流式增量 "
     "parse_delta 循环（含闭包陷阱修复 tp = tparser）。",
     "overlay-026/ 同名文件内容逐字节一致（双树同步），diff 不重复给出。"),
    ("deploy/test_local_units.py",
     "本地单测：旧「新旧对拍」节（对 legacy hermes 实现）替换为"
     "「qwen3_xml 方言结构钉死」节；头部覆盖清单同步。38 项全绿。", None),
    ("deploy/diag_render_diff.py",
     "CPU 逐字节验收：原生侧改为保壳变体（保留空 content 的 tool 消息，"
     "必须逐字节一致）+ 整删变体（参考，分叉于空壳所在块）+ 机器可读 "
     "PASS/FAIL 行。", None),
    ("deploy/verify_plain_hit.py",
     "跨管线命中验证：场景 1 双口径——保壳（主验收）+ 整删（参考）；"
     "docstring 同步迁移后语义。", None),
    ("deploy/diag_tool_parser.py",
     "双管线工具调用链路对照：docstring 更新（托管线此前不经 parser 的"
     "描述已过时）+ 托管线机器可读验收行。", None),
    ("deploy/test_concurrency.py",
     "并发压测数字校准：C2 chain=7026（旧 7014）；C3/C4 压缩链 "
     "2606（旧 2580，±16 容差不变）。", None),
    ("deploy/test_edit_blocks.py",
     "块级物理证据测试：v2 化（退役字段 cache_edit_id → session_id ×3、"
     "裸常量标记 → 对象形态）+ 预期数字校准（7026/2592）。", None),
    ("deploy/edit_bodies/README.md",
     "手工演示操作手册数字校准：t0 7026 / t1 7032 / 压缩链 7026→2592"
     "（壳开销 +6）/ 判定汇总表更新为 qwen3_xml 实测行。", None),
]

doc = []
A = doc.append

A("# qwen3_xml 迁移代码对比（6ea8a51 → 6ff2eb2，2026-10-31）")
A("")
A("> 全部【修改类】文件的完整前后对比（unified diff）。逐行语义标注见"
  "配套文档 `docs/讲解/qwen3_xml迁移逐行标注.md`；本文件只放对比原文，"
  "按文件分节。")
A("> 复现：`git diff 6ea8a51..6ff2eb2 -- <file>`。")
A("> 方言标签字节以 diff 原文为准（本类标签在部分显示链路会被吞或误"
  "解析，肉眼对拍不可靠——权威快照 `deploy/qwen36_chat_template.jinja`）。")
A("")
A("## 0. 全量改动汇总")
A("")
A("```")
A(stats())
A("```")
A("")
A("三类改动：")
A("")
A("| 类别 | 文件 | 说明 |")
A("|---|---|---|")
A("| 修改（下文全对比） | 核心生产 2 + 测试/工具 7 + 文档 3 + patch 1 |"
  " 见 §1-§9 与汇总（文档与 patch 为说明性改动，不展开） |")
A("| 新增 | `deploy/test_render_parity_local.py`（+224，对原生模板"
  "逐字节对拍 13 项）、`deploy/qwen36_chat_template.jinja`（+154，模板"
  "权威快照） | 仓库内即全文 |")
A("| 退役删除 | `deploy/legacy_materialize_v1.py`（-458）、"
  "`deploy/materialize_corpus.py`（-273）、"
  "`deploy/test_materialize_parity.py`（-86） | hermes 时代对旧实现的"
  "对拍三件套；git 历史 `6ea8a51` 可查全文 |")
A("")

for i, (path, purpose, note) in enumerate(FILES, start=1):
    d = diff_of(path)
    A(f"## {i}. `{path}`")
    A("")
    A(purpose)
    if note:
        A("")
        A(f"> {note}")
    A("")
    if d:
        A("```diff")
        A(d)
        A("```")
    else:
        A("（diff 为空——EXTRACT-FAIL）")
    A("")

A("---")
A("")
A(f"*生成：tools/gen_migration_diff_doc.py（diff 全文运行时取自 git "
  f"{OLD_C}..{NEW_C}；EXTRACT-FAIL 零出现为通过）*")

out = "\n".join(doc)
path_out = "docs/讲解/qwen3_xml迁移代码对比.md"
open(path_out, "w", encoding="utf-8", newline="\n").write(out)
print(f"written: {path_out} ({len(out.splitlines())} lines)")
print(f"self-check failures: {out.count('（diff 为空——EXTRACT-FAIL）')}")
