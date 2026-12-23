"""Verify source, binaries and an isolated bundled Python in an installed copy."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps/tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_runtime  # noqa: E402
import make_clean_bundle  # noqa: E402

DLL = Path("native/core_rs/target/x86_64-pc-windows-gnu/release/sphere_core.dll")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def isolated_env(installed: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if not (k.upper().startswith("CONDA_") or k.upper() in
                   {"PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "PYTHONSTARTUP"})}
    win = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    py = installed / "runtime/python"
    env["PATH"] = os.pathsep.join(map(str, (py, py / "Scripts", win / "System32", win)))
    env["PYTHONNOUSERSITE"] = "1"
    return env


def command(argv: list[str], installed: Path, timeout: int = 180) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, cwd=installed, env=isolated_env(installed), input="",
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout)


def measure_startup(installed: Path, executable: Path, timeout_ms: int = 5000) -> tuple[int, float]:
    """Return the total launch and splash-ready time for existing callers."""
    wait_rc, popen_s, ready_s = measure_startup_phases(installed, executable, timeout_ms)
    return wait_rc, popen_s + ready_s


def measure_startup_phases(installed: Path, executable: Path,
                           timeout_ms: int = 10000) -> tuple[int, float, float]:
    """Time OS process creation separately from GUI splash readiness."""
    if sys.platform != "win32":
        raise RuntimeError("Win32 splash event requires Windows")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateEventW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p]
    kernel.CreateEventW.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel.WaitForSingleObject.restype = ctypes.c_uint32
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel.CloseHandle.restype = ctypes.c_int
    name = "Local\\SphereMotionStartupTest_" + uuid.uuid4().hex
    event = kernel.CreateEventW(None, 1, 0, name)
    if not event:
        raise ctypes.WinError(ctypes.get_last_error())
    proc = None
    try:
        env = isolated_env(installed)
        env.update(SM_SPLASH_READY_EVENT=name, SM_RUN_MODE="user",
                   SPHERE_LAUNCHED_BY="launcher")
        t0 = time.perf_counter()
        proc = subprocess.Popen([str(executable), str(installed / "apps/gui_main.py")],
                                cwd=installed, env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        popen_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        wait_rc = kernel.WaitForSingleObject(event, timeout_ms)
        ready_s = time.perf_counter() - t1
        return wait_rc, popen_s, ready_s
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        kernel.CloseHandle(event)


def verify(installed: Path, dev: Path) -> int:
    installed, dev = installed.resolve(), dev.resolve()
    failures = 0

    def check(label: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        print(f"{'PASS' if ok else 'FAIL'} {label}{': ' + detail if detail else ''}", flush=True)
        failures += not ok

    missing = []
    files = make_clean_bundle.collect()
    for source in files:
        rel = source.relative_to(dev)
        original = dev / "docs/GitHub-README.md" if rel == Path("README.md") else source
        target = installed / rel
        if not target.is_file() or digest(original) != digest(target):
            missing.append(str(rel))
    check("source and asset SHA256 parity", not missing,
          f"{len(files)} files, mismatches: {', '.join(missing[:8])}")

    for rel in (Path("launcher.exe"), DLL):
        original, target = dev / rel, installed / rel
        check(f"{rel.name} SHA256 parity", original.is_file() and target.is_file()
              and digest(original) == digest(target))
    launcher = installed / "launcher.exe"
    data = launcher.read_bytes() if launcher.is_file() else b""
    offset = int.from_bytes(data[60:64], "little") if len(data) >= 64 else -1
    check("launcher PE and administrator manifest", data[:2] == b"MZ"
          and data[offset:offset+4] == b"PE\0\0" and b"requireAdministrator" in data
          and len(data) >= 100_000)

    runtime = installed / "runtime/python"
    pointer = installed / "config/python_env.txt"
    lines = pointer.read_text(encoding="utf-8-sig").splitlines() if pointer.is_file() else []
    values = dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))
    py = Path(values.get("python", ""))
    if not py.is_absolute():
        py = installed / py
    check("bundled runtime pointer", values.get("kind") == "bundled"
          and py.resolve() == (runtime / "python.exe").resolve())
    check("runtime executables", all((runtime / name).is_file()
          for name in ("python.exe", "pythonw.exe", "SphereMotion.exe")))
    if not (runtime / "python.exe").is_file():
        return 1
    gui_exe = runtime / "SphereMotion.exe"
    if not gui_exe.is_file():
        gui_exe = runtime / "pythonw.exe"
    if gui_exe.is_file():
        try:
            rc1, popen1, ready1 = measure_startup_phases(installed, gui_exe)
            check("installed GUI cold splash-ready", rc1 == 0,
                  f"wait_rc={rc1}, popen={popen1:.3f}s, ready={ready1:.3f}s")
        except OSError as exc:
            check("installed GUI cold splash-ready", False, str(exc))
    else:
        check("installed GUI cold splash-ready", False, "GUI executable missing")
    result = command(["cmd", "/c", "run.bat", "env"], installed)
    check("run.bat env isolation", result.returncode == 0
          and str(runtime).lower() in result.stdout.lower(), result.stdout[-300:])

    probe = f"""import sys
from pathlib import Path
sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / 'src')]
import cv2, numpy, scipy, matplotlib, yaml, tkinter
from PIL import ImageTk
import sphere_tracker, calib, stereo, apps.gui_main, apps.cameras_dialog
import apps._gui_device90_capture, apps.tools.capture_board, apps._task_registry, apps.data_manager
from sphere_tracker import _native_core as n
assert cv2.__version__ == {build_runtime.EXPECTED_CV2!r}, cv2.__version__
assert n.available() and n.version() >= 5, n.version()
assert sys.executable.lower().startswith(sys.argv[1].lower()), sys.executable
print(f'Rust v{{n.version()}} ready')
"""
    result = command([str(runtime / "python.exe"), "-c", probe, str(runtime)], installed)
    check("isolated dependencies and native v5", result.returncode == 0,
          (result.stdout + result.stderr)[-700:])
    result = command([str(runtime / "python.exe"), "-m", "compileall", "-q",
                      "apps", "src"], installed)
    check("installed syntax smoke", result.returncode == 0,
          (result.stdout + result.stderr)[-300:])
    if gui_exe.is_file():
        try:
            rc2, popen2, ready2 = measure_startup_phases(installed, gui_exe)
            check("installed GUI warm splash-ready <= 2.5s", rc2 == 0 and ready2 <= 2.5,
                  f"wait_rc={rc2}, popen={popen2:.3f}s, ready={ready2:.3f}s")
        except OSError as exc:
            check("installed GUI warm splash-ready <= 2.5s", False, str(exc))
    else:
        check("installed GUI warm splash-ready <= 2.5s", False, "GUI executable missing")
    smoke = """import sys
from pathlib import Path
sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / 'src')]
import numpy as np
from sphere_tracker import _native_core as n
frame = np.zeros((64, 64, 3), dtype=np.uint8)
frame[20:40, 20:40] = (0, 255, 0)
assert n.available() and n.version() >= 5, n.version()
assert n.color_mask_centroid(frame, 50, 80) is not None
print('synthetic frame and native detector ready')
"""
    result = command([str(runtime / "python.exe"), "-c", smoke], installed)
    check("synthetic native detector smoke", result.returncode == 0,
          (result.stdout + result.stderr)[-300:])
    functional = '''import json, os, subprocess, sys, tempfile
from pathlib import Path
sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "src")]
from PIL import ImageTk
from apps import _actions, _task_registry
from apps.tools import capture_board
from apps._gui_device90_capture import Device90CaptureController
from sphere_tracker.camera_registry import no_window_kwargs
with tempfile.TemporaryDirectory(prefix="sphere-functional-") as folder:
    root = Path(folder)
    argv = _actions.capture_board(out=root / "frames", cols="8", rows="5",
                                  square="25", target="12")
    assert "--out" in argv and argv[argv.index("--out") + 1] == str(root / "frames")
    parsed = capture_board._build_parser().parse_args(argv[2:])
    assert Path(parsed.out) == root / "frames"
    assert capture_board._reason_tag("") == ""
    original = _task_registry.REGISTRY_PATH
    try:
        _task_registry.REGISTRY_PATH = root / "registry.jsonl"
        handle = _task_registry.register_action_start("E2E action", source="verify")
        _task_registry.register_action_end(handle, status="done")
        rows = [json.loads(line) for line in _task_registry.REGISTRY_PATH.read_text(encoding="utf-8").splitlines()]
        assert [row["op"] for row in rows] == ["start", "end"]
        assert rows[0]["key"] == rows[1]["key"] and rows[1]["status"] == "done"
    finally:
        _task_registry.REGISTRY_PATH = original
    if os.name == "nt":
        assert no_window_kwargs()["creationflags"] & subprocess.CREATE_NO_WINDOW
    controller = Device90CaptureController(root / "device90")
    assert controller.active_stage == "A" and controller.current_k == 0
print("functional parity ready")
'''
    result = command([str(runtime / "python.exe"), "-c", functional], installed)
    check("installed functional parity", result.returncode == 0,
          (result.stdout + result.stderr)[-700:])
    print(f"RESULT: {failures} failed")
    return int(bool(failures))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--installed", type=Path)
    group.add_argument("--setup-exe", type=Path)
    ap.add_argument("--dev", type=Path, default=ROOT)
    ap.add_argument("--keep-temp", action="store_true")
    args = ap.parse_args()
    if args.installed:
        return verify(args.installed, args.dev)
    temp = Path(tempfile.mkdtemp(prefix="sphere-motion-e2e-"))
    runner_dir = Path(tempfile.mkdtemp(prefix="sphere-setup-runner-"))
    try:
        setup_copy = runner_dir / args.setup_exe.name
        shutil.copy2(args.setup_exe.resolve(), setup_copy)
        setup = subprocess.run([str(setup_copy), "/VERYSILENT",
                                "/SUPPRESSMSGBOXES", "/NORESTART", "/CURRENTUSER",
                                "/NOICONS", "/TASKS=", f"/DIR={temp}"],
                               capture_output=True, text=True, encoding="utf-8",
                               errors="replace", timeout=1200)
        if setup.returncode:
            print(f"FAIL silent installation: {setup.returncode}\n{setup.stdout}\n{setup.stderr}")
            return 1
        return verify(temp, args.dev)
    finally:
        if args.keep_temp:
            print(f"Kept isolated installation: {temp}")
        else:
            uninstaller = temp / "unins000.exe"
            if uninstaller.is_file():
                try:
                    subprocess.run([str(uninstaller), "/VERYSILENT", "/SUPPRESSMSGBOXES",
                                    "/NORESTART"], capture_output=True, timeout=1200)
                except (OSError, subprocess.SubprocessError):
                    pass
            shutil.rmtree(temp, ignore_errors=True)
        shutil.rmtree(runner_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
