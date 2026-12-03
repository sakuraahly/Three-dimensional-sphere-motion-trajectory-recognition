"""B-25：文档事实的可执行断言。

## 为什么单独一个模块

`check_standards` 的 A/B/C/D 四类都是**结构性**检查（引用存不存在、计数对不对、
待办登记没登记）。它们查不出真正危险的那种漂移：

> `docs/API.md` 说检测器默认是 `fusion`，而代码默认是 `color`。

这类漂移**每条单独看都"文档写得很清楚"**，但读者按它写代码就会用错法，
而且症状是"结果看着还行但不对"—— 与项目最贵的教训同型。

## 本模块的做法

把文档里**本来就已经存在**的表格当成机器可读的事实表，逐项真跑代码验：

1. 插件表（`docs/API.md` §1）：`| kind | a / b / c | ``default``|`
2. 配置默认值表（`docs/API.md` §3）：`` `XConfig` | `a=1`、`b="x"`、… ``
3. 判据清单（`AGENTS.md` §7）：测试表里登记的判据文件必须真实存在

**不做**自由文本解析 —— 散文里"默认是 fusion"这种句子没有稳定形态，
硬解析只会写出一个脆弱又爱误报的东西。表格是作者本来就要维护的，
把它变成断言只是**把已有的维护动作变成可校验的**。

## 明确不做

* 不校验散文段落里的数值（脚注、坑、解释性文字）；
* 不校验"应该是什么"，只校验"文档声称的是什么 vs 代码实际是什么"；
* 修不了就报出来让人改，**不自动改文档**（语义的判断只能人做：
  `ball_diameter_m=0.04` 也许是文档旧了，也许是代码写错了）。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "sphere_tracker").is_dir())

# 本脚本在 `apps/tools/` 下，而 `sphere_tracker/` 在仓库根 —— 不加这条
# `import sphere_tracker` 会 ModuleNotFoundError（第一版就是这样）。
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


# --------------------------------------------------------------------------
# 1. 插件表
# --------------------------------------------------------------------------
def _import_plugin_modules() -> list[str]:
    """import 所有"自己登记插件"的模块。

    这一步不能省：`@plugin(...)` 是**在实现所在模块 import 时**执行的
    （`docs/API.md` §1 的三步法明确要求这样），所以不 import 就一张空表。
    第一版探针只 import 了 `sphere_tracker.detectors`，于是 `source` /
    `calib_method` / `exporter` 全报"0 个默认项"—— 那是探针的错，不是文档的错。
    """
    mods = [
        "sphere_tracker.detectors",
        "sphere_tracker.sources",
        "sphere_tracker.predict",
        "calib.methods",
        "calib.export",
        "sphere_tracker.track",
    ]
    problems: list[str] = []
    for m in mods:
        try:
            __import__(m)
        except Exception as exc:  # noqa: BLE001 - 报告就好，不要中断整轮检查
            problems.append(f"import {m} 失败（{type(exc).__name__}: {exc}）")
    return problems


def plugin_table(api_md: Path) -> tuple[dict[str, dict], list[str]]:
    """从 `docs/API.md` 读「当前六类的实际内容」那张表。

    只认**行首是 `| \\`kind\\` |`** 的行，且第二列是 `a / b / c` 形态。
    这样不会误抓配置默认值表（它的第一列是 `\\`DetectorConfig\\`` 而不是普通名字）。
    返回 `{kind: {"names": [...], "default": "..."}}`。
    """
    text = api_md.read_text(encoding="utf-8")
    out: dict[str, dict] = {}
    problems: list[str] = []
    # | `detector` | color / specular / hough | `color` |
    row = re.compile(
        r"^\|\s*`([a-z_]+)`\s*\|\s*([a-z0-9_ /+-]+?)\s*\|\s*`([a-z0-9_]+)`\s*\|\s*$",
        re.MULTILINE,
    )
    for m in row.finditer(text):
        kind, members, dflt = m.group(1), m.group(2), m.group(3)
        names = [x.strip() for x in members.split("/") if x.strip()]
        if not names:
            continue
        if kind in out:
            problems.append(f"插件表里 `{kind}` 出现了两次")
            continue
        out[kind] = {"names": names, "default": dflt}
    if not out:
        problems.append("`docs/API.md` 里找不到插件表（格式变了？本检查失效）")
    return out, problems


def check_plugin_table(verbose: bool = True) -> list[str]:
    """文档声称的 kind 成员与默认值，与 `plugins.names()/default()` 是否一致。"""
    api_md = ROOT / "docs" / "API.md"
    if not api_md.is_file():
        return []

    import_problems = _import_plugin_modules()
    try:
        from sphere_tracker.plugins import default, names  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        return [f"无法 import sphere_tracker.plugins（{type(exc).__name__}: {exc}）"]

    claimed, problems = plugin_table(api_md)
    problems = import_problems + problems
    missing: list[str] = []

    for kind, claim in sorted(claimed.items()):
        actual_names = list(names(kind))
        claimed_names = claim["names"]
        if actual_names != claimed_names:
            extra = [x for x in actual_names if x not in claimed_names]
            gone = [x for x in claimed_names if x not in actual_names]
            detail = []
            if extra:
                detail.append(f"代码多了 {extra}")
            if gone:
                detail.append(f"代码少了 {gone}")
            if actual_names != claimed_names and not detail:
                detail.append("顺序不同")
            problems.append(
                f"`docs/API.md` 的插件表与代码不符 —— `{kind}`："
                f"文档写 {claimed_names}，代码是 {actual_names}"
                + (f"（{'；'.join(detail)}）" if detail else "")
            )
            missing.append(kind)
            continue
        try:
            actual_default = default(kind)
        except Exception as exc:  # noqa: BLE001 - 零个/多个默认都要报
            problems.append(
                f"`docs/API.md` 声称 `{kind}` 的默认是 `{claim['default']}`，"
                f"但 `default('{kind}')` 抛了 {type(exc).__name__}: {exc}"
            )
            missing.append(kind)
            continue
        if actual_default != claim["default"]:
            problems.append(
                f"`docs/API.md` 的插件表与代码不符 —— `{kind}` 默认："
                f"文档写 `{claim['default']}`，代码是 `{actual_default}`"
            )
            missing.append(kind)

    if verbose:
        mark = "不达标" if problems else "通过"
        print(f"    [{mark}] 插件表：{len(claimed)} 类逐项核对"
              + ("" if not problems else f"，{len(missing)} 类不符"))
    return problems


# --------------------------------------------------------------------------
# 2. 配置默认值表
# --------------------------------------------------------------------------
def _parse_literal(raw: str):
    """把文档里写的默认值解析成 Python 对象。

    支持：数字（含科学计数法与负号）、`True`/`False`/`None`、双引号字符串、
    方括号列表（元素同规则）。**不支持**嵌套表达式 —— 遇到就返回一个哨兵，
    让调用方跳过而不是乱判。
    """
    raw = raw.strip()
    if not raw:
        return _UNPARSEABLE
    if raw in ("True", "False"):
        return raw == "True"
    if raw == "None":
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "\"'":
        return raw[1:-1]
    if raw.startswith("[") and raw.endswith("]"):
        inner = raw[1:-1].strip()
        if not inner:
            return []
        items = [_parse_literal(x) for x in inner.split(",")]
        if any(x is _UNPARSEABLE for x in items):
            return _UNPARSEABLE
        return items
    return _UNPARSEABLE


class _Unparseable:
    def __repr__(self) -> str:
        return "<无法解析>"


_UNPARSEABLE = _Unparseable()

# `DetectorConfig` | `method="color"`、`min_radius=8.0`、… |
_CONFIG_ROW = re.compile(
    r"^\|\s*`([A-Z][A-Za-z]+Config)`\s*\|\s*(.+?)\s*\|\s*$", re.MULTILINE
)
# `key=value`，value 可以是 "..." / 1.5 / True / [a,"b"]
_FIELD = re.compile(
    r"`([a-z_][a-z0-9_]*)\s*=\s*"
    r"(\"[^\"]*\"|\[[^\]]*\]|[-\w.+eE]+)"
)


def check_config_defaults(verbose: bool = True) -> list[str]:
    """`docs/API.md` 的「配置默认值」表与 dataclass 实例是否一致。"""
    api_md = ROOT / "docs" / "API.md"
    if not api_md.is_file():
        return []

    try:
        import sphere_tracker.config as cfgmod  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        return [f"无法 import sphere_tracker.config（{type(exc).__name__}: {exc}）"]

    text = api_md.read_text(encoding="utf-8")
    problems: list[str] = []
    checked = 0
    skipped: list[str] = []

    for row in _CONFIG_ROW.finditer(text):
        cname, body = row.group(1), row.group(2)
        cls = getattr(cfgmod, cname, None)
        if cls is None:
            problems.append(f"`docs/API.md` 列了 `{cname}`，但 `config.py` 里没有这个类")
            continue
        try:
            inst = cls()
        except Exception as exc:  # noqa: BLE001
            problems.append(f"`{cname}()` 构造失败（{type(exc).__name__}: {exc}）")
            continue
        for fm in _FIELD.finditer(body):
            key, raw = fm.group(1), fm.group(2)
            want = _parse_literal(raw)
            if want is _UNPARSEABLE:
                skipped.append(f"{cname}.{key}={raw}")
                continue
            if not hasattr(inst, key):
                problems.append(
                    f"`docs/API.md` 写了 `{cname}.{key}`，但该 dataclass 没有这个字段"
                    f"（文档旧了？或键名拼错）"
                )
                continue
            got = getattr(inst, key)
            checked += 1
            if got != want:
                problems.append(
                    f"`docs/API.md` 的配置默认值与代码不符 —— `{cname}.{key}`："
                    f"文档写 `{raw}`，实际是 `{got!r}`"
                )

    if verbose:
        mark = "不达标" if problems else "通过"
        tail = f"，跳过 {len(skipped)} 项（值形态太复杂）" if skipped else ""
        print(f"    [{mark}] 配置默认值：核对 {checked} 项{tail}")
    return problems


# --------------------------------------------------------------------------
# 3. 判据清单（AGENTS.md §7 的表）
# --------------------------------------------------------------------------
_TEST_ROW = re.compile(r"^\|\s*`(selftest_[A-Za-z0-9_]+\.(?:py|js))`\s*\|", re.MULTILINE)


def check_test_registry(verbose: bool = True) -> list[str]:
    """`AGENTS.md` §7 的判据表里，每个文件必须真实存在；磁盘上每个判据也要登记。

    **两个方向都查**：登记了但没文件 -> 读者找不到判据；
    有文件但没登记 -> 下一个人不知道它守什么，也不知道该不该跑。
    """
    agents = ROOT / "AGENTS.md"
    tests_dir = ROOT / "tests"
    if not agents.is_file() or not tests_dir.is_dir():
        return []

    text = agents.read_text(encoding="utf-8")
    registered = set(_TEST_ROW.findall(text))
    on_disk = {p.name for p in tests_dir.iterdir()
               if p.is_file() and re.fullmatch(r"selftest_[A-Za-z0-9_]+\.(py|js)", p.name)}

    problems: list[str] = []
    for name in sorted(registered - on_disk):
        problems.append(f"`AGENTS.md` §7 登记了 `{name}`，但 `tests/` 里没有这个文件")
    for name in sorted(on_disk - registered):
        problems.append(
            f"`tests/{name}` 存在，但 `AGENTS.md` §7 的判据表没有登记它"
            f"（没人知道它守什么，也不知道该不该跑）"
        )

    if verbose:
        mark = "不达标" if problems else "通过"
        print(f"    [{mark}] 判据清单：登记 {len(registered)} 个，磁盘 {len(on_disk)} 个")
    return problems


# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    import argparse  # noqa: PLC0415

    ap = argparse.ArgumentParser(description="文档事实的可执行断言（B-25）")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    verbose = not args.quiet

    if not (ROOT / "docs" / "交接文档.md").is_file():
        print("[跳过] 本环境没有 docs/（交付包不含开发文档）")
        print("判定结果：跳过（未验证，不算通过）")
        return 2

    print("=" * 78)
    print("文档事实的可执行断言（文档声称的值 vs 代码实际的值）")
    print("=" * 78)

    problems: list[str] = []
    problems += check_plugin_table(verbose)
    problems += check_config_defaults(verbose)
    problems += check_test_registry(verbose)

    print()
    if problems:
        print(f"发现 {len(problems)} 处文档与代码不符：")
        for i, msg in enumerate(problems, 1):
            print(f"  {i}) {msg}")
        print()
        print("判定结果：有不达标项")
        return 1
    print("文档事实与代码一致：插件表、配置默认值、判据清单。")
    print("判定结果：全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
