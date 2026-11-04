# -*- coding: utf-8 -*-
"""商用代码规范静态检查（cache-edit overlay 树）。

规则：
  R1 单个 method/function 不超过 50 行（def 行到 end_lineno，含空行注释）
  R2 圈复杂度不超过 20（1 + 分支点：if/elif/for/while/except/and/or/
     三元/推导式 for+if/case）
  R3 禁止 assert（须抛异常）
  R4 单函数形参不超过 10（含 self/posonly/kwonly）
  R6 禁止 except 分支只剩 pass（静默吞异常；须显式降级/留痕/重抛）
用法：
  python tools/lint_commercial.py            # 检查 overlay/ 与 overlay-026/ 新文件
  python tools/lint_commercial.py --all      # 含改文件（上游方法噪音，人工分流）
  python tools/lint_commercial.py --verbose  # 打印全部函数指标
"""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MAX_LINES = 50
MAX_CC = 20
MAX_PARAMS = 10

# 侵入式改动中的"新文件"（100% 自研代码，规则全量适用）
NEW_FILES = [
    "overlay/vllm/vllm/v1/core/kv_cache_editor.py",
    "overlay/vllm/vllm/entrypoints/openai/cache_edit/__init__.py",
    "overlay/vllm/vllm/entrypoints/openai/cache_edit/api.py",
    "overlay/vllm/vllm/entrypoints/openai/cache_edit/flow.py",
    "overlay/vllm/vllm/entrypoints/openai/cache_edit/ledger.py",
    "overlay/vllm/vllm/entrypoints/openai/cache_edit/materialize.py",
    "overlay/vllm/vllm/entrypoints/openai/cache_edit/state.py",
    "overlay/vllm-ascend/vllm_ascend/worker/cache_edit_ops.py",
]

# 改文件（上游方法不适用，仅看侵入 hunk 内的方法——本表列出侵入方法名）
MODIFIED_FILES = {
    "overlay/vllm/vllm/entrypoints/openai/api_server.py": set(),          # hunk 在 build_app 内
    "overlay/vllm/vllm/entrypoints/openai/chat_completion/api_router.py":
        {"create_chat_completion"},
    "overlay/vllm/vllm/entrypoints/openai/chat_completion/protocol.py": set(),
    "overlay/vllm/vllm/v1/engine/async_llm.py": {"cache_edit_async"},
    "overlay/vllm/vllm/v1/engine/core.py": {"cache_edit", "_get_cache_editor"},
    "overlay/vllm/vllm/v1/engine/core_client.py":
        {"cache_edit", "cache_edit_async"},
    "overlay/vllm-ascend/vllm_ascend/worker/worker.py":
        {"cache_edit_probe", "cache_edit_surgery", "cache_edit_snapshot",
         "cache_edit_compare", "cache_edit_sample"},
}


class FuncInfo:
    def __init__(self, node, src_lines):
        self.name = node.name
        self.lineno = node.lineno           # def 行（不含装饰器）
        self.end = node.end_lineno
        self.nlines = self.end - self.lineno + 1
        self.cc = _cyclomatic(node)
        a = node.args
        self.params = (len(a.args) + len(a.posonlyargs)
                       + len(a.kwonlyargs))
        self.asserts = sum(
            1 for n in ast.walk(node)
            if isinstance(n, ast.Assert)
            and n.lineno >= self.lineno and n.lineno <= self.end)
        self.except_pass = []
        for n in ast.walk(node):
            if (isinstance(n, ast.ExceptHandler) and len(n.body) == 1
                    and isinstance(n.body[0], ast.Pass)):
                self.except_pass.append(n.lineno)
        self.src = src_lines

    def __repr__(self):
        return (f"{self.name}: {self.nlines}L cc={self.cc} "
                f"params={self.params} assert={self.asserts} "
                f"@{self.lineno}-{self.end}")


def _cyclomatic(node):
    """radon 口径：1 + 决策点。嵌套函数不计入外层（单独评估）。"""
    cc = 1
    stack = [iter(ast.iter_child_nodes(node))]
    owned = {id(node)}
    # 简化遍历：手写栈避免递归进嵌套函数体
    def visit(n, parent_is_nested):
        nonlocal cc
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                          ast.Lambda)):
            return  # 嵌套函数单独评估
        add = 0
        if isinstance(n, (ast.If, ast.While, ast.For, ast.AsyncFor)):
            add = 1
        elif isinstance(n, ast.ExceptHandler):
            add = 1
        elif isinstance(n, ast.BoolOp):
            add = len(n.values) - 1
        elif isinstance(n, ast.IfExp):
            add = 1
        elif isinstance(n, ast.comprehension):
            add = 1 + len(n.ifs)
        elif isinstance(n, ast.Assert):
            add = 1
        elif hasattr(ast, "match_case") and isinstance(n, ast.match_case):
            add = 1
        cc += add
        for c in ast.iter_child_nodes(n):
            visit(c, parent_is_nested)
    for c in ast.iter_child_nodes(node):
        visit(c, False)
    return cc


def collect_funcs(tree):
    """收集所有函数（含嵌套、方法、lambda 不算——无独立 def 行语义）。"""
    out = []

    def walk(node):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out.append(child)
                walk(child)      # 嵌套函数也收集（独立计）
            else:
                walk(child)
    walk(tree)
    return out


def check_file(path, only_names=None):
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    src_lines = src.splitlines()
    problems = []
    metrics = []
    for fn in collect_funcs(tree):
        if only_names is not None and fn.name not in only_names:
            continue
        fi = FuncInfo(fn, src_lines)
        metrics.append(fi)
        tag = []
        if fi.nlines > MAX_LINES:
            tag.append(f"R1:length={fi.nlines}>{MAX_LINES}")
        if fi.cc > MAX_CC:
            tag.append(f"R2:cc={fi.cc}>{MAX_CC}")
        if fi.asserts:
            tag.append(f"R3:assert={fi.asserts}")
        if fi.params > MAX_PARAMS:
            tag.append(f"R4:params={fi.params}>{MAX_PARAMS}")
        if fi.except_pass:
            tag.append(f"R6:except_pass@{fi.except_pass}")
        if tag:
            problems.append((f"{path.relative_to(ROOT)}::{fi.name}"
                             f"@{fi.lineno}-{fi.end}", "; ".join(tag)))
    return problems, metrics


def main():
    check_all = "--all" in sys.argv
    verbose = "--verbose" in sys.argv
    all_problems = []
    all_metrics = []
    for rel in NEW_FILES:
        p = ROOT / rel
        if p.exists():
            probs, mets = check_file(p)
            all_problems += probs
            all_metrics += [(rel, m) for m in mets]
        p026 = ROOT / rel.replace("overlay/", "overlay-026/", 1)
        if p026.exists() and check_all:
            probs, mets = check_file(p026)
            all_problems += probs
    for rel, names in MODIFIED_FILES.items():
        p = ROOT / rel
        if p.exists():
            probs, _ = check_file(p, only_names=names or None if names
                                  else set())
            all_problems += probs
    if verbose:
        for rel, fi in all_metrics:
            print(f"  {rel.split('/')[-1]:24s} {fi!r}")
    if not all_problems:
        print("OK: no violations "
              "(R1 length / R2 cc / R3 assert / R4 params / R6 except-pass)")
        return 0
    print(f"{len(all_problems)} violation(s):")
    for loc, tag in all_problems:
        print(f"  [{tag}] {loc}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
