# -*- coding: utf-8 -*-
"""构建内嵌 Python 运行时（安装包里"开箱即用"的那一份）。

单一真相：版本、下载地址、sha256、依赖、精简策略全在本文件顶部。
产物：outputs/release_stage/runtime/python/（构建产物，gitignore，不入库）。
缓存：outputs/runtime_cache/<archive>（重复构建不重下）。

用法：
    python installer/build_runtime.py            # 缺则构建，有则跳过
    python installer/build_runtime.py --force    # 强制重建
    python installer/build_runtime.py --check    # 只校验现有产物，不改动

为什么要自己下载而不是复制开发机 conda 环境：
    开发机 myenv 有 5.1 GB（含 CUDA 等无关大包），不能塞进安装包。
    python-build-standalone 的 install_only_stripped 是可重定位的完整 CPython
    （含 tkinter + pip），这里再装齐 requirements.txt 即可，约 390 MB。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE_TAG = "20261110"
PY_VERSION = "3.14.10"
# 与 requirements.txt 的 pin 保持一致；版本不符时必须重建，不能复用旧 stage。
EXPECTED_CV2 = "5.0.0"
ARCHIVE = f"cpython-{PY_VERSION}+{RELEASE_TAG}-x86_64-pc-windows-msvc-install_only_stripped.tar.gz"
URL = (f"https://github.com/astral-sh/python-build-standalone/releases/download/"
       f"{RELEASE_TAG}/cpython-{PY_VERSION}%2B{RELEASE_TAG}-x86_64-pc-windows-msvc-install_only_stripped.tar.gz")
SHA256 = "32b6cf90a03e2bc15fda8d2ab7ff78c4870f138887d612932650ce764efaab8f"

CACHE = ROOT / "outputs" / "runtime_cache" / ARCHIVE
STAGE = ROOT / "outputs" / "release_stage" / "runtime" / "python"
REQUIREMENTS = ROOT / "requirements.txt"
# 必须能 import 的模块（与 setup_env.py 的 CORE_IMPORTS 对齐）
# 版本断言必须引用 EXPECTED_CV2 本身：在这里再写一次字面量的话，
# 升级 pin 时只会改上面那个常量，PROBE 会继续断言旧版本，构建在
# "临时运行时验证失败" 处红 —— 而报错看起来像网络/依赖问题。
PROBE = ("import cv2, numpy, scipy, tkinter, matplotlib, yaml; "
         "from PIL import ImageTk; "
         f"assert cv2.__version__ == {EXPECTED_CV2!r}; print('OK')")


def log(msg: str) -> None:
    print(f"[runtime] {msg}", flush=True)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download() -> None:
    if CACHE.is_file() and sha256_of(CACHE) == SHA256:
        log(f"命中缓存 {CACHE.name}")
        return
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    log(f"下载 {URL}")
    tmp = CACHE.with_suffix(".part")
    urllib.request.urlretrieve(URL, tmp)
    got = sha256_of(tmp)
    if got != SHA256:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"sha256 不符：期望 {SHA256}，实际 {got}")
    tmp.replace(CACHE)
    log("sha256 校验通过")


def size_mb(base: Path) -> float:
    total = 0
    for root, _dirs, files in os.walk(base):
        for f in files:
            try:
                total += (Path(root) / f).stat().st_size
            except OSError:
                pass
    return total / 1024 / 1024


def prune_runtime(stage: Path = STAGE) -> int:
    """删掉运行时不需要的东西，尤其是会触发 Windows MAX_PATH 的深层文件。

    为什么必须在 import 探针**之后**再跑一次：Python 导入 numpy/scipy 时会
    重新生成 `__pycache__`；只在 pip 后清理，最终 staging 里又会冒出几十层
    `__pycache__`。CI 上 Inno 正是在压缩这些深层路径时失败。
    """
    removed = 0
    for root, dirs, files in os.walk(stage, topdown=True):
        root_path = Path(root)
        for d in list(dirs):
            full = root_path / d
            rel = full.relative_to(stage).as_posix()
            drop = d == "__pycache__" and "site-packages" in full.parts
            # 包自带测试/头文件不参与运行；它们的路径最深，直接去掉。
            if rel.startswith("Lib/site-packages/") and d in {"tests", "test"}:
                drop = True
            if rel.startswith("Lib/site-packages/numpy/") and d == "include":
                drop = True
            if rel == "Lib/site-packages/numpy/_pyinstaller":
                drop = True
            if drop:
                shutil.rmtree(full, ignore_errors=True)
                removed += 1
                if d in dirs:
                    dirs.remove(d)
        for f in files:
            if f.endswith(".pyc") and "site-packages" in root_path.parts:
                try:
                    (root_path / f).unlink()
                    removed += 1
                except OSError:
                    pass
    # 兼容旧的显式清理项（即使上面的通用规则改坏也仍能减掉这些）
    for rel in ("Lib/site-packages/scipy/_lib/tests",
                "Lib/site-packages/numpy/_core/tests",
                "Lib/site-packages/matplotlib/tests",
                "Lib/site-packages/cv2/data",
                "Lib/site-packages/numpy/_core/include"):
        p = stage / rel
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
            removed += 1
    return removed


def cv2_version(stage: Path = STAGE) -> str:
    exe = stage / "python.exe"
    if not exe.is_file():
        return ""
    r = subprocess.run(
        [str(exe), "-c", "import cv2; print(cv2.__version__)"],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.stdout.strip() if r.returncode == 0 else ""


def install_process_name(stage: Path = STAGE) -> None:
    """给 GUI 进程一个专用名字，而不是任务管理器里的 pythonw.exe。

    只复制同一目录下的 pythonw.exe 为 SphereMotion.exe：Python 会按 exe
    所在目录找 python3xx.dll / Lib，因此可重定位运行时仍然成立；进程名变成
    SphereMotion.exe，卸载器不必再按“所有 python.exe”猜。
    """
    src = stage / "pythonw.exe"
    dst = stage / "SphereMotion.exe"
    if not src.is_file():
        return
    icon = ROOT / "assets" / "icons" / "app.ico"
    patcher = ROOT / "apps" / "tools" / "make_app_exe.py"
    if icon.is_file() and patcher.is_file():
        subprocess.run([sys.executable, str(patcher), str(src), str(dst),
                        "--icon", str(icon)],
                       check=True, cwd=ROOT)
    elif not dst.is_file() or sha256_of(src) != sha256_of(dst):
        shutil.copy2(src, dst)
    log("已生成 GUI 专用进程名：SphereMotion.exe")


PACKAGES = ("cv2", "numpy", "scipy", "matplotlib", "PIL", "yaml")


def manifest_valid(stage: Path = STAGE) -> bool:
    try:
        manifest = json.loads((stage / "_runtime_manifest.json").read_text(encoding="utf-8"))
        return (manifest == {"py_version": PY_VERSION, "expected_cv2": EXPECTED_CV2,
                             "requirements_sha256": sha256_of(REQUIREMENTS), "probe_ok": True,
                             "stdlib_pyc": True}
                and all((stage / name).is_file() for name in
                        ("python.exe", "pythonw.exe", "SphereMotion.exe"))
                and all((stage / "Lib" / "site-packages" / name).exists()
                        for name in PACKAGES))
    except (OSError, ValueError, TypeError):
        return False


def restricted_failure(result: subprocess.CompletedProcess[str]) -> bool:
    return (result.returncode == 3228369022 or
            "DLL load failed" in (result.stderr + result.stdout))


def stage_valid(stage: Path = STAGE) -> bool:
    if not (stage / "python.exe").is_file():
        return False
    try:
        result = subprocess.run([str(stage / "python.exe"), "-c", PROBE],
                                capture_output=True, text=True, encoding="utf-8",
                                errors="replace")
        if result.returncode == 0:
            return cv2_version(stage) == EXPECTED_CV2 and manifest_valid(stage)
        return restricted_failure(result) and manifest_valid(stage)
    except OSError:
        return False


def build(force: bool) -> None:
    if not force and stage_valid():
        log(f"已有有效运行时 {STAGE}，跳过构建")
        return
    download()
    with tempfile.TemporaryDirectory(prefix="sphere_rt_build_") as tmp_dir:
        work_root = Path(tmp_dir)
        work_py = work_root / "python"
        log(f"解压到临时目录 {work_root}…")
        with tarfile.open(CACHE, "r:gz") as tf:
            tf.extractall(work_root)
        if not (work_py / "python.exe").is_file():
            raise SystemExit(f"解压后没找到 {work_py / 'python.exe'}")
        py = work_py / "python.exe"
        log("安装依赖…")
        subprocess.run([str(py), "-m", "pip", "install", "--no-cache-dir",
                        "--disable-pip-version-check", "-r", str(REQUIREMENTS)],
                       check=True, cwd=ROOT)
        log(f"首次清理 {prune_runtime(work_py)} 处")
        result = subprocess.run([str(py), "-c", PROBE + "; print(cv2.__version__)"],
                                capture_output=True, text=True, encoding="utf-8",
                                errors="replace")
        if result.returncode != 0 or result.stdout.splitlines()[-1:] != [EXPECTED_CV2]:
            raise SystemExit(f"临时运行时验证失败 ({result.returncode}): {result.stdout}\n{result.stderr}")
        log(f"临时运行时 import OK，OpenCV {EXPECTED_CV2}")
        log(f"验证后清理 {prune_runtime(work_py)} 处")
        subprocess.run([str(py), "-m", "compileall", "-q", str(work_py / "Lib"),
                        "-x", r"site-packages"], check=True)
        log(f"编译后清理 {prune_runtime(work_py)} 处")
        install_process_name(work_py)
        (work_py / "_runtime_manifest.json").write_text(json.dumps({
            "py_version": PY_VERSION, "expected_cv2": EXPECTED_CV2,
            "requirements_sha256": sha256_of(REQUIREMENTS), "probe_ok": True,
            "stdlib_pyc": True,
        }, indent=2), encoding="utf-8")
        STAGE.parent.mkdir(parents=True, exist_ok=True)
        if STAGE.exists():
            shutil.rmtree(STAGE)
        shutil.copytree(work_py, STAGE)
        log(f"完成：{size_mb(STAGE):.0f} MB @ {STAGE}")


def check() -> int:
    ok = stage_valid()
    print(f"[runtime] {size_mb(STAGE):.0f} MB, manifest "
          f"{'OK' if manifest_valid() else 'FAIL'}, stage {'OK' if ok else 'FAIL'}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="强制重建运行时")
    ap.add_argument("--check", action="store_true", help="只校验现有产物")
    args = ap.parse_args()
    if args.check:
        return check()
    build(args.force)
    rc = check()
    # check 会 import cv2/scipy，重新生成 __pycache__；必须在打包前再清一次，
    # 否则 Inno 会去压缩几百个深层 .pyc（CI 的 MAX_PATH 就是这么爆的）。
    if rc == 0:
        removed = prune_runtime()
        log(f"check 后清理 {removed} 处")
    return rc


if __name__ == "__main__":
    sys.exit(main())
