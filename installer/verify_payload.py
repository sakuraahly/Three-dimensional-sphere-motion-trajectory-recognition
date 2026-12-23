"""安装程序 payload 自检：不依赖 Inno Setup，先把"要装的东西齐不齐"验完。

为什么需要它（2026-11-22）：
  编译 setup.exe 的前置是 Inno Setup，但那台机器可能没装。
  把"payload 完整性"从编译步骤里拆出来，就能在装 Inno 之前先把
  最容易错的部分（纯净包漏文件 / launcher.exe 没重建 / 脚本引用的图标不存在）
  验掉 —— 装好 Inno 后编译一次就过，不用来回试。

用法::

    python installer/verify_payload.py

它会检查：
  1. staging 目录存在且含关键入口（run.bat / install.bat / apps/gui_main.py / launcher.exe）；
  2. launcher.exe 是合法 PE（MZ 头 + PE 偏移），不是 0 字节占位；
  3. .iss 里 Source/SetupIconFile 引用的相对路径在 staging 里都能找到；
  4. .iss 的 AppId 是合法 GUID（Inno 对格式敏感，写错编译期才报太晚）。
"""

from __future__ import annotations

import re
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INSTALLER_DIR = Path(__file__).resolve().parent
if str(INSTALLER_DIR) not in sys.path:
    sys.path.insert(0, str(INSTALLER_DIR))
# 版本/依赖的**唯一产地**是 build_runtime.py；这里再抄一份字面量，
# 升级 Python/OpenCV 时就会一边改、一边漏，manifest 永远对不上。
import build_runtime  # noqa: E402

STAGE = ROOT / "outputs" / "release_stage"
ISS = INSTALLER_DIR / "sphere_motion.iss"

REQUIRED = (
    "run.bat", "install.bat", "uninstall.bat", "launcher.exe",
    "installer/stop_app.ps1",
    "runtime/python/SphereMotion.exe",
    "runtime/python/python.exe",
    "runtime/python/pythonw.exe",
    # 2026-12-16：Tk 9.0 + Python 3.14 运行时的关键文件。缺任何一个都会在
    # 目标机表现为 "No module named 'tkinter'" / "_tkinter 导入失败" / 缺 VC 运行库，
    # 而旧清单只查了 python.exe，打包漏文件也一路绿灯。
    "runtime/python/DLLs/_tkinter.pyd",
    "runtime/python/DLLs/tcl90.dll",
    "runtime/python/DLLs/tcl9tk90.dll",
    "runtime/python/vcruntime140.dll",
    "runtime/python/vcruntime140_1.dll",
    "native/core_rs/target/x86_64-pc-windows-gnu/release/sphere_core.dll",
    "pyproject.toml",
    "src/sphere_tracker/__init__.py",
    "src/calib/__init__.py",
    "src/stereo/__init__.py",
    "apps/gui_main.py", "apps/cli_main.py", "README.md", "LICENSE",
    "requirements.txt", "assets/boards/chessboard_8x5_20mm_a4-portrait.png",
    # 2026-11-29：`[Icons]` 三处 + `UninstallDisplayIcon` 都引用这两个文件。
    # 它们曾经**没被打进 payload**，于是装完快捷方式还是白纸/羽毛
    # （正是 2026-11-28「图标还是没改」的复发形态），而没有任何检查会红。
    # 缺这两个不是"少两个文件"，是"用户看到的图标就是错的"。
    "assets/icons/app.ico",
    "assets/icons/app.png",
)


def main() -> int:
    problems: list[str] = []

    if not STAGE.is_dir():
        return _fail([f"找不到 staging 目录：{STAGE}（先跑 installer\\build_installer.bat 的 [1/3][2/3]）"])

    for rel in REQUIRED:
        if not (STAGE / rel).is_file():
            problems.append(f"payload 缺关键文件：{rel}")

    exe = STAGE / "launcher.exe"
    if exe.is_file():
        head = exe.read_bytes()[:64]
        if head[:2] != b"MZ":
            problems.append("launcher.exe 不是 PE 文件（没有 MZ 头）")
        else:
            pe = int.from_bytes(head[60:64], "little")
            if not (0 < pe < exe.stat().st_size):
                problems.append(f"launcher.exe PE 偏移非法：{pe}")
        if exe.stat().st_size < 100_000:
            problems.append("launcher.exe 体积异常小，可能是占位文件")
        if not (ROOT / "launcher.exe").is_file():
            problems.append("缺少开发版 launcher.exe，无法校验 SHA256")
        elif _sha(exe) != _sha(ROOT / "launcher.exe"):
            problems.append("launcher.exe 与开发版 SHA256 不同")
    # 2026-12-16：过期的 launcher.exe（源码改了没重编）会把旧启动逻辑打进安装包。
    # 允许 1 秒误差避免文件系统时间戳精度抖动。
    dev_exe = ROOT / "launcher.exe"
    if dev_exe.is_file():
        try:
            exe_mtime = dev_exe.stat().st_mtime
            stale: list[str] = []
            for rel in ("native/launcher/main.go", "native/launcher/splash_windows.go"):
                src = ROOT / rel
                if src.is_file() and src.stat().st_mtime > exe_mtime + 1.0:
                    stale.append(rel)
            if stale:
                problems.append(
                    "launcher.exe 已过期（比 " + "、".join(stale) +
                    " 旧），请先运行 native\\launcher\\build.bat 重建后再打包")
        except OSError as exc:
            problems.append(f"无法检查 launcher.exe 是否过期：{exc}")
    dll_rel = "native/core_rs/target/x86_64-pc-windows-gnu/release/sphere_core.dll"
    dll = ROOT / dll_rel
    staged_dll = STAGE / dll_rel
    if dll.is_file() and staged_dll.is_file() and _sha(dll) != _sha(staged_dll):
        problems.append("sphere_core.dll 与开发版 SHA256 不同")
    py = STAGE / "runtime/python/python.exe"
    runtime = py.parent
    for package in ("cv2", "numpy", "scipy", "matplotlib", "PIL", "yaml"):
        if not (runtime / "Lib" / "site-packages" / package).exists():
            problems.append(f"内嵌运行时缺少包：{package}")
    manifest = runtime / "_runtime_manifest.json"
    manifest_ok = False
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            expected_sha = _sha(ROOT / "requirements.txt")
            manifest_ok = (data.get("py_version") == build_runtime.PY_VERSION
                           and data.get("expected_cv2") == build_runtime.EXPECTED_CV2
                           and data.get("requirements_sha256") == expected_sha
                           and data.get("probe_ok") is True)
        except (OSError, ValueError, TypeError):
            pass
        if not manifest_ok:
            problems.append("内嵌运行时 manifest 无效或依赖已变化")
    else:
        # 以前这里整个 if 跳过后不记问题：manifest 文件**不存在**时
        # manifest_ok 一直是 False，却没有任何 problem，payload 自检照样通过。
        # 那份 manifest 是"这套运行时确实 import 过 cv2/numpy/scipy"的唯一证据。
        problems.append("内嵌运行时缺少 _runtime_manifest.json（无法证明版本与依赖）")
    if py.is_file() and staged_dll.is_file():
        probe = subprocess.run([str(py), "-c",
            "import sys; from pathlib import Path; sys.path.insert(0,str(Path.cwd()/'src')); "
            "from sphere_tracker import _native_core as n; assert n.available() and n.version()>=5"],
            cwd=STAGE, capture_output=True, text=True, encoding="utf-8", errors="replace")
        restricted = (probe.returncode == 3228369022 or
                      "DLL load failed" in (probe.stderr + probe.stdout))
        if probe.returncode and not (restricted and manifest_ok):
            problems.append("staging Rust DLL 加载/version>=5 检查失败：" + probe.stderr[-300:])
        elif restricted and manifest_ok:
            print("staging 位于受限目录；使用已在临时目录通过 import 的运行时 manifest")

    if not ISS.is_file():
        problems.append(f"找不到安装脚本：{ISS}")
    else:
        txt = ISS.read_text(encoding="utf-8")
        m = re.search(r'#define\s+AppId\s+"([0-9A-Fa-f-]{36})"', txt)
        if not m:
            problems.append(".iss 的 AppId 不是 36 位 GUID（Inno 编译期会报）")
        icon = re.search(r'SetupIconFile=([^\r\n]+)', txt)
        if icon:
            rel = icon.group(1).strip().replace("{#StageDir}\\", "").replace("/", "\\")
            if not (STAGE / rel).is_file():
                problems.append(f".iss 引用的图标不存在：{rel}")
        if "{#StageDir}\\*" not in txt:
            problems.append(".iss 的 [Files] Source 没指向整个 staging 目录")

    if problems:
        return _fail(problems)

    # runtime 是几百 MB 的构建产物，单独报，不计入源码文件数
    n = sum(1 for p in STAGE.rglob("*") if p.is_file() and "runtime" not in p.relative_to(STAGE).parts)
    print(f"payload 自检通过：{n} 个源码文件，关键入口齐全，launcher.exe 合法，.iss 引用可达")
    rt = STAGE / "runtime" / "python" / "python.exe"
    print(f"内嵌运行时：{'已就绪 ' + str(round(rt.stat().st_size/1024/1024,1)) + ' MB' if rt.is_file() else '未构建（运行 build_runtime.py 或 build_installer.bat 会补上）'}")
    print("下一步：装好 Inno Setup 6 后双击 installer\\build_installer.bat")
    return 0


def _fail(problems: list[str]) -> int:
    print(f"[失败] payload 自检不通过（{len(problems)} 项）：", file=sys.stderr)
    for p in problems:
        print("  - " + p, file=sys.stderr)
    return 1


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
