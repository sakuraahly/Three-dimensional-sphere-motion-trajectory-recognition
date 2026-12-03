"""中文未纳入多语言系统的硬门禁（补 ``i18n_extract.py --check`` 的盲区）。

## 为什么还要一个工具

``i18n_extract.py --check`` 只问"这句中文在词典里有没有译文"。
它没有问"界面写入点到底有没有调用 ``i18n.t()``"。结果就是：
一句中文即使已经登记进词典，只要代码里直接写
``self.status.set_status("……")`` / ``_events.put(("pstatus", i, "……"))``，
英文模式照样显示中文——2026-11-25 的 GenTL 状态句就是这么漏的。

本工具只盯**用户看得见的写入点**，用 AST 判断中文字符串有没有经过
翻译层（旧 ``i18n.t/tf/dynamic`` 或新 ``localization.L/T``），
没有就报文件+行号+原文+怎么修。它不管算法库内部的报错、日志与命令行 help，
所以噪声可控；界面模块名单直接复用提取器，避免两边漂移。

## 用法

    python apps/tools/i18n_guard.py --check     # 中文没进词典/新表 → 退出 1
    python apps/tools/i18n_guard.py --check --strict  # 再加"写入点没调 i18n.t"
    python apps/tools/i18n_guard.py --stats     # 只看统计，不判红

    run.bat i18n-guard                          # 同上（独立入口）
    run.bat gate                                # 已接进提交前门禁

修法二选一：
    i18n.t("新文案")                    # 旧系统，整句
    i18n.tf("新文案 {name}", name=v)    # 旧系统，带变量
    localization.L("ui.something")      # 新系统，稳定语义 id（先 T() 注册）
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "src" / "sphere_tracker").is_dir())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_CN = re.compile(r"[\u4e00-\u9fff]")
EXTRACTOR = ROOT / "apps" / "tools" / "i18n_extract.py"


def _load_extractor():
    """复用提取器的白名单，避免"两个工具扫的文件不一样"再次制造假绿。"""
    spec = importlib.util.spec_from_file_location("_i18n_extract_for_guard", EXTRACTOR)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod            # dataclass/类型注解需要模块先登记
    spec.loader.exec_module(mod)
    return mod


_EXT = _load_extractor()
SCAN_NAMES = set(_EXT.SCAN_NAMES)
DATA_CONSTS = set(_EXT.DATA_CONSTS)
TEXT_POSITIONAL = dict(_EXT.TEXT_POSITIONAL)

#: 界面写入点里的关键字参数（含中文就是要翻译）。
UI_KWARGS = frozenset({
    # 不放 "help"：argparse 的 help= 是命令行帮助，不是 GUI 文案。
    "text", "title", "message", "label", "values", "hint",
    "summary", "status", "tooltip", "description", "placeholder",
})
#: 异步状态事件的首个元素：这些 tuple 的第三项起是给用户看的状态句。
STATUS_TAGS = frozenset({"pstatus", "perror", "pstate", "pinfo", "status"})
#: 翻译函数：第一参是原文 key / 语义 id。
TRANSLATE_CALLS = frozenset({"t", "tf", "dynamic", "L", "T"})


def _registered() -> set[str]:
    """两份资源里任意一份收了这句中文，就算"已纳入系统"。"""
    from apps import i18n, localization                    # 延迟导入，避免环
    out = set(i18n.table("en-US"))                         # 旧词典的 key 就是中文原文
    for entry in localization.catalog.entries():
        if _CN.search(entry.source):
            out.add(entry.source)
        out.update(a for a in entry.aliases if _CN.search(a))
    return out


@dataclass(frozen=True)
class Finding:
    rel: str
    line: int
    text: str
    reason: str

    def render(self) -> str:
        shown = self.text.replace("\n", "\\n")[:70]
        return f"  {self.rel}:{self.line}  {shown!r}  ← {self.reason}"


def _call_name(node: ast.Call) -> str:
    fn = node.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        return fn.attr
    return ""


def _parents(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    out: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            out[child] = parent
    return out


def _translated(tree: ast.AST) -> tuple[set[int], set[str]]:
    """返回 (已经当翻译 key 的字面量 id, 已知被翻译过的变量名)。"""
    covered: set[int] = set()
    names: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _call_name(node) not in TRANSLATE_CALLS:
            continue
        if node.args:
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                covered.add(id(first))
            if isinstance(first, ast.Name):
                names.add(first.id)          # i18n.t(REASON_X)
        if isinstance(node.func, ast.Attribute) and node.func.attr in TRANSLATE_CALLS:
            names.add(node.func.attr)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        if _call_name(node.value) not in TRANSLATE_CALLS:
            continue
        for target in node.targets:
            if isinstance(target, ast.Name):
                names.add(target.id)         # LABEL = i18n.t("...")
    return covered, names


def _is_ui(node: ast.Constant, parents: dict[ast.AST, ast.AST],
           translated_names: set[str]) -> bool:
    """这句中文是否会走到用户眼前？只认明确的界面写入点。"""
    parent = parents.get(node)
    if parent is None:
        return False
    if isinstance(parent, ast.Assign):
        for target in parent.targets:
            if isinstance(target, ast.Name):
                if target.id in DATA_CONSTS or target.id in translated_names:
                    return True
        return False
    if isinstance(parent, ast.keyword):
        return parent.arg in UI_KWARGS
    if isinstance(parent, ast.Tuple):
        call = parents.get(parent)
        if not isinstance(call, ast.Call) or _call_name(call) != "put":
            return False
        first = parent.elts[0] if parent.elts else None
        return (isinstance(first, ast.Constant) and first.value in STATUS_TAGS
                and parent.elts.index(node) >= 2)
    if isinstance(parent, ast.Call):
        name = _call_name(parent)
        positions = TEXT_POSITIONAL.get(name, ())
        for i, arg in enumerate(parent.args):
            if arg is node and i in positions:
                return True
        # x.set_status("...") 这类嵌套调用 parent 仍是 Call，上面已覆盖。
        return name == "put"
    return False


def _inside_translate(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    cur = node
    while cur in parents:
        cur = parents[cur]
        if isinstance(cur, ast.Call) and _call_name(cur) in TRANSLATE_CALLS:
            return True
    return False


def check_source(source: str, rel: str, *, strict: bool = False,
                 registered: set[str] | None = None) -> list[Finding]:
    """纯函数：给一段源码，列出未纳入系统的界面中文。

    ``strict=False``（门禁档）只报"中文压根没进资源表"；
    ``strict=True`` 额外报"中文虽已登记但写入点没调翻译函数"。
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [Finding(rel, exc.lineno or 1, "<语法错误>", str(exc))]

    docs = _EXT._docstring_ids(tree)
    parents = _parents(tree)
    covered, translated_names = _translated(tree)
    findings: list[Finding] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
            continue
        if id(node) in docs or not _CN.search(node.value):
            continue
        if not _EXT._clean(node.value):
            continue
        value = node.value.strip()

        # f-string 直接进 i18n.t() 会让 key 变形（历史踩过四次）。
        if isinstance(parents.get(node), ast.JoinedStr) \
                and _inside_translate(node, parents):
            findings.append(Finding(
                rel, node.lineno, value,
                "f-string 不能进 i18n.t()，改用 i18n.tf() 整句模板"))
            continue

        if id(node) in covered:
            continue
        if not _is_ui(node, parents, translated_names):
            continue
        if not strict and registered is not None \
                and (value in registered or node.value in registered):
            continue

        findings.append(Finding(
            rel, node.lineno, value,
            "界面写入点直接写中文，未走 i18n.t/tf 或 localization.L"
            if strict else "界面中文未登记进词典/新系统"))
    return findings


def _scan_files() -> list[tuple[str, Path]]:
    files: list[tuple[str, Path]] = []
    for path in sorted((ROOT / "apps").glob("*.py")):
        name = path.name
        if name in SCAN_NAMES or name.startswith("_gui_") or name.endswith("_dialog.py"):
            files.append((path.relative_to(ROOT).as_posix(), path))
    return files


def check_surface_factories() -> list[str]:
    """`Surface` 里那些「第一个位置参数就是界面文字」的工厂，必须都进 `TEXT_POSITIONAL`。

    ## 为什么（2026-12-01，B-187 收尾）

    `i18n_extract` 只认两种来源：`text=` 关键字，以及 `TEXT_POSITIONAL` 里登记的
    「第 N 个位置参数是显示文本」。`Surface.param_entry(parent, label, ...)` 这类
    工厂的标签是**位置参数**，不登记就**永远进不了词典** —— 而 `--check` 照样报
    "与源码一致"，因为提取器根本不知道那里有文字。

    这一条抓的就是那个状态：`--check` 说一致，英文界面却是中文。
    实测（2026-12-01 补登记后立刻暴露）：12 条标签此前完全不在资源里 ——
    `输出目录` / `保存到` / `纸张` / `世界 Z 轴` / `备注` …

    **按方法名守，不写死清单**：以后加 `param_slider(parent, label, …)` 也会红，
    而不是等下一个人想起来。
    """
    root = Path(__file__).resolve().parent.parent.parent
    widgets = root / "apps" / "_gui_widgets.py"
    if not widgets.is_file():
        return []
    try:
        tree = ast.parse(widgets.read_text(encoding="utf-8"))
    except SyntaxError as exc:
        return [f"`apps/_gui_widgets.py` 语法错误，判据无法生效（{exc}）"]

    ex = _load_extractor()
    table = getattr(ex, "TEXT_POSITIONAL", {})

    problems: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef) or node.name != "Surface":
            continue
        for item in node.body:
            if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            name = item.name
            # `param_*` 全是「标签 + 控件」；`readonly_row` 同型（标签 + 值）。
            if not (name.startswith("param_") or name == "readonly_row"):
                continue
            args = [a.arg for a in item.args.args]
            if len(args) < 3:
                continue          # (self, parent) 这种没有文字参数
            if name not in table:
                problems.append(
                    f"`Surface.{name}()` 的第 2 个位置参数是界面文字，"
                    f"但不在 `i18n_extract.TEXT_POSITIONAL` 里 —— "
                    f"它的标签永远进不了双语资源，英文界面会留中文"
                    f"（修法：在 TEXT_POSITIONAL 加 `\"{name}\": (1,)`）"
                )
    return problems


def scan_repo(*, strict: bool = False,
              registered: set[str] | None = None) -> list[Finding]:
    out: list[Finding] = []
    for rel, path in _scan_files():
        out.extend(check_source(path.read_text(encoding="utf-8"), rel,
                                strict=strict, registered=registered))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="扫描界面中文是否已纳入多语言系统")
    ap.add_argument("--check", action="store_true", help="有未纳入的中文就退出 1")
    ap.add_argument("--strict", action="store_true",
                    help="连'已登记但写入点没调 i18n.t'也报（开发用，门禁默认不报）")
    ap.add_argument("--stats", action="store_true", help="只打印统计")
    args = ap.parse_args(argv)

    files = _scan_files()
    registered = None if args.strict else _registered()
    findings = scan_repo(strict=args.strict, registered=registered)
    structural = check_surface_factories()
    mode = "严格档（含已登记但未走翻译）" if args.strict else "门禁档（只看是否登记）"
    print(f"{mode}：扫描 {len(files)} 个界面文件；"
          f"未纳入系统的中文 {len(findings)} 处；"
          f"不会进资源的标签工厂 {len(structural)} 个")
    if args.stats:
        return 0
    if structural:
        print("[不达标] 这些标签工厂的显示参数不会被提取器看见（--check 会说「一致」）：")
        for msg in structural:
            print(f"  · {msg}")
    if findings:
        print("[不达标] 按文件:行号列出，修法见本文件顶部说明：")
        for item in findings[:25]:
            print(item.render())
        if len(findings) > 25:
            print(f"  ... 另有 {len(findings) - 25} 处")
    if structural or findings:
        return 1
    print("全部界面中文都走了翻译层。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
