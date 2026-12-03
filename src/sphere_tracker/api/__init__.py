"""`sphere_tracker.api` —— 新内核的**公开契约面**（与现有实现并存，不替换）。

它解决的问题
------------
现有三条链路把"结果"写进**给人看的通道**，于是每个新消费方都得把它猜回来：

| 污染形态 | 旧位置 | 新内核给出的替代 |
| --- | --- | --- |
| 吃 `argparse.Namespace` 并**写回** | `stereo/pair_source.py:1411,1432-1437` | `open_pair(...)` 显式参数 + `OpenPairResult.applied` |
| 中文枚举当判定结果 | `calib/stereo_calib.py:891,1474-1484` | `CalibQuality.code`（`GRADE_CODES`） |
| `print` 当输出通道，GUI 正则反解 | `calib/capture.py:325` → `apps/_workbench.py:103` | `FrameCheck`（数值）/ `PairEvent`（事件） |

与旧实现的边界（重要）
----------------------
* **不重写算法、不重写判定**。三个入口全是"包装"：`assess_calibration` 读
  `calib/stereo_calib.py` 的判定（必要时直接调 `_apply_chain_verdict`），
  `check_frame` 调 `calib/board.detect_board()` 的真实测量，
  `open_pair` 调 `stereo/pair_source.from_args()`，只把 print 转成事件。
* 旧实现一行未改 —— 谁都不许在新内核里"顺手修一下旧的"。
* 依赖方向（AGENTS.md §5）：本包**不 import `apps/`**。`calib` / `stereo`
  是函数内惰性 import，所以 ``import sphere_tracker.api`` 只拉标准库。

为什么 `API_VERSION` 是整数且单独存在
-------------------------------------
Python 侧与 JS/Tk 侧各写一份白名单（`apps/tools/query_app_state.py:225` vs
`electron/src/main.js:102`）已经出过一次"改键名 → 界面显示 0 条、退出码 0、
无任何报错"。版本号是唯一能让这种漂移**立刻可见**的东西：
消费方拿到不认识的 ``api_version`` 必须报错，而不是猜着用。
"""

from __future__ import annotations

from .events import DEFAULT_RULES, EVENT_CODES, Rule, capture_prints, classify
from .kernel import OpenPairResult, ParamShim, assess_calibration, check_frame, open_pair
from .result import (CODE_TO_LEGACY_GRADE, GRADE_CODES, LEGACY_GRADE_TO_CODE,
                     CalibQuality, FrameCheck, PairEvent, grade_code_of)

#: 新内核的接口版本。**任何破坏性改动都必须 +1**：
#: 字段改名 / 语义变化 / 删掉一个导出名。加字段不算（向后兼容）。
API_VERSION = 1

#: 本包对外承诺的全部名字。`tests/selftest_api_kernel.py` 断言它 == `__all__`，
#: 且每个名字真的存在 —— 白名单手抄两份就是这么漂的。
PUBLIC_NAMES = (
    "API_VERSION",
    "GRADE_CODES",
    "LEGACY_GRADE_TO_CODE",
    "CODE_TO_LEGACY_GRADE",
    "EVENT_CODES",
    "DEFAULT_RULES",
    "CalibQuality",
    "FrameCheck",
    "PairEvent",
    "OpenPairResult",
    "ParamShim",
    "assess_calibration",
    "check_frame",
    "open_pair",
    "grade_code_of",
)

__all__ = list(PUBLIC_NAMES)
