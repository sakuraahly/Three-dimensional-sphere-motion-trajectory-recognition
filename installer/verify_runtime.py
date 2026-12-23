"""安装前/安装后的运行时与相机能力自检（打包机和目标机共用）。

硬检查失败返回 1：核心依赖、OpenCV 版本、Windows 相机后端、Rust 原生核 DLL。
软提示不阻塞安装：Media Foundation 系统组件、MVS/Harvesters 可选依赖、
运行时所在盘符。这样"import cv2 成功但相机后端是空"不会再次被当成可用运行时。

Rust 原生核的版本口径（2026-12-14，v6）：**最低 v5**。安装包带的是 v6，
但 Python 层对每个 v6 符号都做了 `hasattr` 探测并在缺失时透明回退，所以一台
装着旧 v5 DLL 的机器仍然能跑（只是少了快 5~7 倍的 v6 核）。这里要求"能跑"，
不要求"跑得快"；版本太低（<5）才算硬错误。
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

EXPECTED_CV2 = "5.0.0"
#: 交付的 DLL 是 v6；v5 仍完全可用（v6 符号全部是可选加速），更低才算失败。
MIN_NATIVE_VERSION = 5
HARD_IMPORTS = ("numpy", "scipy", "tkinter", "matplotlib", "yaml", "PIL")
OUTPUT: list[str] = []


def say(message: str) -> None:
    print(message)
    OUTPUT.append(message)


def finish(rc: int) -> int:
    # 安装时 Exec 是隐藏窗口，必须留一份可发给开发排查的报告。
    try:
        report = ROOT / "outputs" / "install_runtime_check.txt"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text("\n".join(OUTPUT) + "\n", encoding="utf-8")
    except OSError:
        pass
    return rc


def main() -> int:
    errors: list[str] = []
    warnings: list[str] = []
    say(f"Python: {sys.executable}")
    say(f"Root:   {ROOT}")

    for name in HARD_IMPORTS:
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - 自检必须把任一导入失败报全
            errors.append(f"缺少/损坏依赖 {name}: {type(exc).__name__}: {exc}")

    # 2026-12-16：只 import tkinter 不够（它能导入但 _tkinter.pyd / tcl9 DLL
    # 缺失时 Tk() 才炸）。真实创建、查询版本、销毁一次窗口才算 Tk 可用。
    try:
        import _tkinter  # noqa: F401
        import tkinter
        root = tkinter.Tk()
        try:
            tk_ver = root.tk.call("info", "patchlevel")
        finally:
            root.destroy()
        say(f"Tk: {tk_ver}")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"tkinter/Tk 不可用: {type(exc).__name__}: {exc}")

    try:
        import cv2
        say(f"OpenCV: {cv2.__version__}")
        if cv2.__version__ != EXPECTED_CV2:
            errors.append(f"OpenCV 版本应为 {EXPECTED_CV2}，实际 {cv2.__version__}")
        if os.name == "nt":
            ids = list(cv2.videoio_registry.getCameraBackends())
            names = {str(cv2.videoio_registry.getBackendName(i)).upper() for i in ids}
            say(f"Camera backends: {', '.join(sorted(names)) or '(none)'}")
            if not ({"MSMF", "DSHOW"} & names):
                errors.append("OpenCV 没有可用的 Windows 相机后端（MSMF/DSHOW 均缺失）")
            elif "MSMF" not in names:
                warnings.append("OpenCV 缺少 MSMF；部分相机只能用 DSHOW，换机可能失败")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"OpenCV 导入/后端检查失败: {type(exc).__name__}: {exc}")

    try:
        from sphere_tracker import _native_core as native
        ver = native.version()
        if not native.available() or ver < MIN_NATIVE_VERSION:
            errors.append(
                f"Rust 原生核 sphere_core.dll 不可用或版本低于 v{MIN_NATIVE_VERSION}"
                f"（实际 {ver}）")
        else:
            say(f"Rust core: v{ver}")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"Rust 原生核 DLL 检查失败: {type(exc).__name__}: {exc}")

    if os.name == "nt":
        exe = Path(sys.executable)
        if exe.drive.upper() != "C:":
            warnings.append(
                f"运行时在 {exe.drive.upper()}: 盘；部分 Windows 机器会拒绝非系统盘进程访问相机。"
                "生产安装应使用 %LOCALAPPDATA%\\SphereMotion\\runtime")
        try:
            import ctypes
            for dll in ("mf.dll", "mfplat.dll", "mfreadwrite.dll"):
                ctypes.WinDLL(dll)
            say("Media Foundation system DLLs: OK")
        except Exception as exc:  # noqa: BLE001
            warnings.append(
                f"Media Foundation 系统组件不全: {exc}。Windows N 版需安装媒体功能包；"
                "这不是安装包漏文件")

        optional = {name: importlib.util.find_spec(name) is not None
                    for name in ("harvesters", "genicam")}
        cti = Path(r"C:\Program Files (x86)\Common Files\MVS\Runtime\Win64_x64\MvProducerU3V.cti")
        if not all(optional.values()) or not cti.is_file():
            warnings.append(
                "Hikrobot/GenTL 可选链路未齐："
                f"harvesters={optional['harvesters']}, genicam={optional['genicam']}, "
                f"MVS CTI={cti.is_file()}。普通 UVC/aoni 相机不受影响；"
                "工业相机需按 requirements-mvs.txt 安装 MVS 与 Harvesters")

    for warning in warnings:
        say(f"WARN: {warning}")
    for error in errors:
        say(f"FAIL: {error}")
    if errors:
        say("RESULT: FAIL")
        return finish(1)
    say("RESULT: OK")
    return finish(0)


if __name__ == "__main__":
    raise SystemExit(main())
