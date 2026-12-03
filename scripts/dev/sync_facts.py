"""研发门禁入口 —— 派生事实校验与同步（转发至 apps/tools/sync_facts.py）。"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "sphere_tracker").is_dir())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from apps.tools.sync_facts import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
