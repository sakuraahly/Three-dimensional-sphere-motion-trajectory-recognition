"""一键研发门禁（scripts/dev/gate.py）：standards + i18n-guard + 单元测试/fast。

默认跑秒级 `unit` 层（约 15 秒）；加 `--fast` 跑完整 `fast` 层（与 `run.bat gate` 同口径）。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "sphere_tracker").is_dir())


def _run(label: str, cmd: list[str]) -> int:
    print(f"\n=== [gate] {label} ===")
    return subprocess.run(cmd, cwd=str(ROOT), check=False).returncode


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="一键研发门禁（规范 + 多语言 + 分层测试）")
    ap.add_argument("--fast", action="store_true", help="跑 fast 档回归（默认只跑 unit 层）")
    ap.add_argument("-j", "--jobs", default="2", help="并行路数（默认 2）")
    args = ap.parse_args(argv)

    py = sys.executable
    steps = [
        ("规范自查", [py, "-B", str(ROOT / "apps" / "tools" / "check_standards.py"), "--quiet"]),
        ("多语言门禁", [py, "-B", str(ROOT / "apps" / "tools" / "i18n_guard.py")]),
        ("回归测试", [py, "-B", str(ROOT / "tests" / "runner.py"),
                   "fast" if args.fast else "unit", "-j", str(args.jobs)]),
    ]
    for label, cmd in steps:
        rc = _run(label, cmd)
        if rc != 0:
            print(f"\n[gate] 失败：{label}（退出码 {rc}）")
            return rc
    print("\n[gate] 全部通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
