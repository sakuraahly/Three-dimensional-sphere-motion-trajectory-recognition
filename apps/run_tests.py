"""回归测试运行器兼容入口 —— 实际实现已迁至 ``tests/runner.py``（2026-12-03 架构阶段 1B）。

保留本文件作为薄转发垫片，确保 ``run.bat test``、``apps/cli_main.py``、
``apps/gui_main.py`` 与既有脚本零破坏过渡；新代码请直接使用 ``python tests/runner.py``。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "sphere_tracker").is_dir())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from tests import runner as _runner  # noqa: E402

globals().update(
    {k: v for k, v in vars(_runner).items()
     if k not in ("__name__", "__file__", "__spec__", "__package__", "__loader__")}
)

if __name__ == "__main__":
    raise SystemExit(_runner.main())
