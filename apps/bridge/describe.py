"""桥的**自描述清单**：命令 / 动作 / 参数名 / schema 版本，全部**导出**得来。

为什么需要它
------------
现有桥的白名单在两侧各写一份，已经出过事（只列最刺眼的几处）：

    Python 侧                                  JS 侧
    apps/tools/query_app_state.py:225          electron/src/main.js:102   PY_COMMANDS
    apps/tools/app_command.py:219  ACTIONS     electron/src/main.js:255   APP_COMMANDS
    apps/tools/app_command.py:619-641 参数表    electron/src/main.js:112-121 APP_ARGS

后果：Python 侧改一个键名 → JS 拿到 ``undefined`` → 界面显示 0 条、
退出码 0、**没有任何报错**。这不是"要小心"能防住的 —— 两份手抄必然漂。

所以本模块的契约是：**清单只从现有实现读，一个字都不手抄**。

* 命令名：``query_app_state.COMMANDS`` / ``app_command.COMMANDS`` 的键；
* 动作名：``app_command.ACTIONS`` 的元素（它是元组，不是 dict）；
* 参数名：**从现有代码里读出来**，见下。

参数名怎么"读"（两条都做过实测，不是猜）
----------------------------------------
1. `query_app_state.COMMANDS` 的值是**具名函数**（``_sessions`` / ``_status`` …），
   一律零参 —— 参数表就是空表。**不能**按"读它体内访问的属性"来推断：
   ``_sessions()`` 体内会访问 ``read_text`` / ``as_posix``，那是文件对象的属性，
   不是参数（实测过一次，报出来的 10 个"参数"全是假的）。所以具名函数读
   `inspect.signature`。
2. `app_command.COMMANDS` 的值是 ``lambda a: _pin_camera(a.role, a.value)`` ——
   这类**无签名可用**（形参统一叫 ``a``），参数名就在 lambda 体的属性访问里。
   用 `dis` 取 ``LOAD_ATTR`` 指令即可（实测：cameras 为 ``()``、
   pin-camera 为 ``('role', 'value')`` ……）。
3. 动作的参数键写在 ``app_command._build`` 的 ``if action == "…"`` 分支里
   （``params.get("label", "")``）。用 `ast` 扫该函数的分支，取字面量键。
   同一分支里 ``for key, default, … in (("width", …), ("fps", …))`` 这种循环
   的元组首元素也一并算进来（``app_command.py:388/430/431`` 就是这么写的），
   并集 ``_preflight`` 里同一分支校验过的键。

读不出来时**如实标** ``"derivation": "unavailable"``，返回空参数表 ——
静默回落到"没有参数"会让界面把必填项藏起来，比报错更难查。

与旧实现的边界
--------------
本模块**只读**：不 import 时不 spawn、不写盘、不改任何模块的状态。
`apps/tools/*` 想接新信封时才由它们来调这里；在那之前它是并存的第二套契约。
"""

from __future__ import annotations

import ast
import dis
import json
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from .envelope import BRIDGE_SCHEMA, BRIDGE_VERSION, ErrorCode

__all__ = [
    "SCHEMA",
    "VERSION",
    "commands",
    "tool_commands",
    "actions",
    "spec",
    "to_json",
]

#: 与 `envelope` 同一份常量（re-export，不是第二份）。
SCHEMA = BRIDGE_SCHEMA
VERSION = BRIDGE_VERSION

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "sphere_tracker").is_dir())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

QUERY_MODULE = "apps.tools.query_app_state"
COMMAND_MODULE = "apps.tools.app_command"


# --------------------------------------------------------------------------
# 读参数名
# --------------------------------------------------------------------------
def _attr_names(fn: Callable[..., Any]) -> tuple[str, ...]:
    """``lambda a: _pin_camera(a.role, a.value)`` -> ``('role', 'value')``。**去重保序**。

    只对 **lambda** 用它：lambda 没有形参名以外的"输入约定"，它对参数对象的
    全部要求就是"我要能 `.role`" —— 那正是要抄进白名单的东西。
    具名函数不能这么读（``_sessions()`` 的体内会访问一堆文件对象属性，
    读出来 `"read_text"` / `"as_posix"` 全不是参数），所以具名函数走 `_signature`。
    """
    try:
        code = getattr(fn, "__code__", None)
        if code is None:
            return ()
        out: list[str] = []
        for ins in dis.get_instructions(code):
            if ins.opname in ("LOAD_ATTR", "LOAD_METHOD"):
                name = str(ins.argval)
                if name.startswith("__"):
                    continue
                if name not in out:
                    out.append(name)
        return tuple(out)
    except Exception:                                       # noqa: BLE001
        return ()


def _signature(fn: Callable[..., Any]) -> tuple[str, ...]:
    """具名函数 -> 真的形参名（排除 ``*args`` / ``**kwargs`` / 纯 self）。"""
    import inspect

    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return ()
    out: list[str] = []
    for p in params:
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        if p.name == "self":
            continue
        out.append(p.name)
    return tuple(out)


def _param_names(fn: Callable[..., Any]) -> tuple[str, ...]:
    """统一入口：lambda 读属性访问，具名函数读签名。"""
    name = getattr(fn, "__name__", "")
    if name == "<lambda>":
        return _attr_names(fn)
    return _signature(fn)


def _module_file(name: str) -> Path | None:
    mod = sys.modules.get(name)
    path = getattr(mod, "__file__", None)
    return Path(path) if path else None


def _branch_params(path: Path, func: str) -> dict[str, tuple[str, ...]]:
    """扫 ``def <func>`` 里 ``if action == "X":`` 分支，取该动作的 ``params`` 键。

    返回 ``{"X": ("label", "width", ...), ...}``；扫不出来返回 ``{}``。
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError):
        return {}
    node = next((n for n in ast.walk(tree)
                 if isinstance(n, ast.FunctionDef) and n.name == func), None)
    if node is None:
        return {}
    out: dict[str, tuple[str, ...]] = {}
    for branch in ast.walk(node):
        if not isinstance(branch, ast.If):
            continue
        test = branch.test
        if not (isinstance(test, ast.Compare) and isinstance(test.left, ast.Name)
                and test.left.id == "action" and len(test.comparators) == 1):
            continue
        tag = test.comparators[0]
        if not (isinstance(tag, ast.Constant) and isinstance(tag.value, str)):
            continue
        keys: list[str] = []
        for sub in ast.walk(branch):
            # params.get("label", "")
            if (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "get"
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id == "params" and sub.args):
                first = sub.args[0]
                if isinstance(first, ast.Constant) and isinstance(first.value, str):
                    keys.append(first.value)
            # for key, default, low, high in (("cols", ...), ("rows", ...)):
            if isinstance(sub, ast.For) and isinstance(sub.target, ast.Tuple):
                first_name = sub.target.elts[0] if sub.target.elts else None
                if not (isinstance(first_name, ast.Name) and first_name.id == "key"):
                    continue
                items = sub.iter.elts if isinstance(sub.iter, (ast.Tuple, ast.List)) else []
                for item in items:
                    head = item.elts[0] if isinstance(item, ast.Tuple) and item.elts else item
                    if isinstance(head, ast.Constant) and isinstance(head.value, str):
                        keys.append(head.value)
        merged: list[str] = []
        for k in keys:
            if k not in merged:
                merged.append(k)
        out[tag.value] = tuple(merged)
    return out


def _summary(fn: Any) -> str:
    """一行说明：优先取 callable 自己的文档串首行（现有实现里就有）。"""
    doc = getattr(fn, "__doc__", None) or ""
    line = doc.strip().splitlines()[0].strip() if doc.strip() else ""
    return line[:160]


def _derivation(fn: Callable[..., Any]) -> str:
    """这条的参数名是从哪读来的 —— 消费方据此判断能不能信。"""
    return "lambda-attributes" if getattr(fn, "__name__", "") == "<lambda>" \
        else "signature"


# --------------------------------------------------------------------------
# 三个清单
# --------------------------------------------------------------------------
def commands() -> dict[str, dict]:
    """**只读查询桥**的命令清单。键集合 == ``query_app_state.COMMANDS`` 的键集合。

    在**调用时**读 ``COMMANDS``（不是 import 时缓存）：这样往那份 dict 里
    新增一个命令，清单立刻包含它 —— 判据用它证明"是导出的，不是手抄的"。
    """
    from apps.tools import query_app_state as mod          # noqa: WPS433

    table = getattr(mod, "COMMANDS", {})
    out: dict[str, dict] = {}
    for name in sorted(table):
        fn = table[name]
        params = list(_param_names(fn))
        out[name] = {
            "name": name,
            "bridge": "query",
            "params": params,
            "required": list(params),
            "summary": _summary(fn),
            "derivation": _derivation(fn),
            "schema": SCHEMA,
            "version": VERSION,
        }
    return out


def tool_commands() -> dict[str, dict]:
    """**受控动作桥**的命令清单。键集合 == ``app_command.COMMANDS`` 的键集合。"""
    from apps.tools import app_command as mod             # noqa: WPS433

    table = getattr(mod, "COMMANDS", {})
    out: dict[str, dict] = {}
    for name in sorted(table):
        fn = table[name]
        params = list(_param_names(fn))
        out[name] = {
            "name": name,
            "bridge": "command",
            "params": params,
            "required": params,
            "summary": _summary(fn),
            "derivation": _derivation(fn),
            "schema": SCHEMA,
            "version": VERSION,
        }
    return out


def actions() -> dict[str, dict]:
    """受控动作清单。键集合 == ``app_command.ACTIONS``。

    每个动作带 ``params``：``_build``（argv 产地）里该分支用到的键，
    加上 ``_preflight`` 里该分支校验过的键（**并集**，保序去重）——
    界面表单既要能拼 argv、也要能提前拦住非法值，缺一半就会漏项。
    """
    from apps.tools import app_command as mod             # noqa: WPS433

    names = tuple(getattr(mod, "ACTIONS", ()))
    path = _module_file(COMMAND_MODULE)
    build = _branch_params(path, "_build") if path else {}
    pre = _branch_params(path, "_preflight") if path else {}

    out: dict[str, dict] = {}
    for name in names:
        keys: list[str] = []
        for k in (*build.get(name, ()), *pre.get(name, ())):
            if k not in keys:
                keys.append(k)
        out[name] = {
            "name": name,
            "bridge": "command",
            "params": keys,
            "required": [],
            "summary": "",
            "derivation": "ast-branches" if keys else "unavailable",
            "schema": SCHEMA,
            "version": VERSION,
        }
    return out


# --------------------------------------------------------------------------
def spec() -> dict:
    """完整自描述；Device90 会话 RPC 也由 daemon_v1.export_schema 动态导出。"""
    from .daemon_v1 import export_schema
    return {
        "schema": SCHEMA,
        "version": VERSION,
        "error_codes": [c.value for c in ErrorCode],
        "envelope_keys": ["schema", "version", "ok", "code", "data", "error", "hint"],
        "bridges": {
            "query": {
                "module": QUERY_MODULE,
                "commands": commands(),
            },
            "command": {
                "module": COMMAND_MODULE,
                "commands": tool_commands(),
                "actions": actions(),
            },
        },
        "daemon_v1": export_schema(),
    }


def to_json() -> str:
    """``spec()`` 的一行 JSON（UTF-8 原样）—— JS 侧照它渲染表单。"""
    return json.dumps(spec(), ensure_ascii=False)
