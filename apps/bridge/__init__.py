"""`apps.bridge` —— 新的桥接标准：信封（schema / version / 错误码）+ 自描述清单。

它解决的具体问题
----------------
现有两个桥（`apps/tools/query_app_state.py`、`apps/tools/app_command.py`）
的信封只有 ``{"ok": ...}``：

* **没有 schema、没有 version** —— 一侧改键名，另一侧拿到 ``undefined``，
  界面显示 0 条、退出码 0、**无任何报错**；
* **没有错误码** —— 失败只有 ``f"{type(exc).__name__}: {exc}"`` 一个字符串，
  想区分"参数错"与"相机没插"只能正则匹配人话（i18n 一覆盖就失效）；
* **白名单两侧各写一份** —— `query_app_state.py:225` vs `main.js:102`、
  `app_command.py:219` vs `main.js:255`、参数表 `app_command.py:619-641`
  vs `main.js:112-121`；两份手抄必然漂。

本包给出的替代（**并存，不替换**）：

| 问题 | 这里给什么 |
| --- | --- |
| 信封无版本 | `envelope.Envelope`（`schema` + `version` + `ok` + `code` + `data` + `error` + `hint`） |
| 无错误码 | `envelope.ErrorCode`（7 个稳定取值，`from_exception` 只按异常类型分档） |
| 白名单两份 | `describe.commands()` / `describe.actions()` —— **从现有 `COMMANDS`/`ACTIONS` 导出** |

与旧实现的边界
--------------
* **一个字节都不改** `apps/tools/query_app_state.py` / `apps/tools/app_command.py`
  / `electron/src/main.js`。新契约要等旧实现"准备切"的时候才接上去。
* 本包**只读现有模块的常量表**（`COMMANDS` / `ACTIONS`）与源码 AST，
  不 spawn、不写盘、不启动硬件。
* 依赖方向：`apps/` 在最上层，可以 import `sphere_tracker/` / `calib/` / `stereo/`；
  反过来不行（AGENTS.md §5）。
"""

from __future__ import annotations

from .envelope import BRIDGE_SCHEMA, BRIDGE_VERSION, Envelope, ErrorCode
from .describe import actions, commands, spec, to_json, tool_commands

#: 本包对外承诺的全部名字。判据（`tests/selftest_bridge_contract.py`）断言
#: 每个名字真的存在 —— 手抄白名单就是这么漂的。
PUBLIC_NAMES = (
    "BRIDGE_SCHEMA",
    "BRIDGE_VERSION",
    "ErrorCode",
    "Envelope",
    "commands",
    "tool_commands",
    "actions",
    "spec",
    "to_json",
)

__all__ = list(PUBLIC_NAMES)
