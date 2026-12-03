"""发布工程入口 —— 纯净发布包构建与校验（转发至 apps/tools/make_clean_bundle.py）。"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "sphere_tracker").is_dir())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from apps.tools.make_clean_bundle import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
