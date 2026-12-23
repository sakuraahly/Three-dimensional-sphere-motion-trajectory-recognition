"""Stage 17 cold GUI import and real splash-ready latency check."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "installer"))
from verify_installed_copy import measure_startup_phases  # noqa: E402


def main() -> int:
    probe = """import sys
from pathlib import Path
root = Path.cwd()
sys.path[:0] = [str(root), str(root / 'src')]
import apps.gui_main, apps._gui_app
for name in ('cv2', 'scipy', 'matplotlib', 'numpy', 'sphere_tracker.harvester_camera'):
    assert not any(key == name or key.startswith(name + '.') for key in sys.modules), name
print('PASS cold GUI imports contain no heavy modules')
"""
    result = subprocess.run([sys.executable, "-c", probe], cwd=ROOT,
                            capture_output=True, text=True, timeout=30)
    print(result.stdout + result.stderr, end="")
    import_ok = result.returncode == 0

    source = (ROOT / "native/launcher/main.go").read_text(encoding="utf-8")
    worker = source.split("func guiWorker(", 1)[1].split("\nfunc ", 1)[0]
    fast, fallback = worker.split("py, _ := findPython(root)", 1)
    assert "pointerPython(root)" in fast
    assert "exec.Command(guiPython(py), script)" in fast and "c.Start()" in fast
    assert "run.bat" not in fast and "findPython(root)" not in fast
    assert "launchRunBat" in fallback
    print("PASS pointer fast path launches guiPython directly")

    executable = Path(sys.executable).with_name("SphereMotion.exe")
    assert executable.is_file(), executable
    wait_rc, popen_s, ready_s = measure_startup_phases(ROOT, executable)
    print(f"{'PASS' if wait_rc == 0 and ready_s <= 2.5 else 'FAIL'} "
          f"real GUI splash-ready: wait_rc={wait_rc}, popen={popen_s:.3f}s, "
          f"ready={ready_s:.3f}s (limit 2.5s)")
    return 0 if import_ok and wait_rc == 0 and ready_s <= 2.5 else 1


if __name__ == "__main__":
    raise SystemExit(main())
