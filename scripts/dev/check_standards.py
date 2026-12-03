"""研发门禁入口 —— 规范落差自查（转发至 apps/tools/check_standards.py）。"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "sphere_tracker").is_dir())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from apps.tools.check_standards import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
