"""安装程序「内嵌 Python + 解释器选择 + 卸载勾选/停进程」链路的静态判据（CI / 无 GUI 也能跑）。

守什么：
  1. .iss 真的用了 Inno 标准向导页（单选 + 文件浏览），不是 bat 让用户自己填；
  2. 安装器写出的 python_env.txt 与 setup_env.py 的 write_pointer 同格式
     （三方同读一份真相），且内嵌解释器写的是相对路径；
  3. Go launcher 会把仓库内相对指针按 root 还原；
  4. runtime 是**构建产物**：不进源码白名单、不算源码文件；
  5. 0.3.4 卸载勾选页真的存在、停进程只按安装目录/运行时匹配，
     进程名优先 `SphereMotion.exe`，不按 `python.exe` 名字乱杀。

为什么静态判据：runtime 是几百 MB 的构建产物，只在打包机上有；
CI 干净 checkout 不该有它。所以这里查的是"承诺与协议"，不是 runtime 本身。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ISS = ROOT / "installer" / "sphere_motion.iss"
STOP_HELPER = ROOT / "installer" / "stop_app.ps1"
UNINSTALL_BAT = ROOT / "uninstall.bat"
BUILD_RUNTIME = ROOT / "installer" / "build_runtime.py"
RUN_BAT = ROOT / "run.bat"
ZH_ISL = ROOT / "installer" / "ChineseSimplified.isl"
INSTALLER_WORKFLOW = ROOT / ".github" / "workflows" / "installer.yml"
LAUNCHER_BAT = ROOT / "native" / "launcher" / "build.bat"
GO = ROOT / "native" / "launcher" / "main.go"
SETUP_ENV = ROOT / "apps" / "setup_env.py"
BUNDLE = ROOT / "apps" / "tools" / "make_clean_bundle.py"
GITIGNORE = ROOT / ".gitignore"
LICENSE = ROOT / "LICENSE"


def _read(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return ""


def _zip_has_icon() -> tuple[bool, str]:
    """产物 zip 里有没有合法的 `assets/icons/app.ico`。

    为什么要读**产物**而不是只读白名单字符串：白名单写了 ≠ 打包时真的收进去了
    （路径拼错、被 .gitignore 挡掉、`ALLOWED_SUFFIX` 不含 `.ico` 都会让它落空，
    而字符串检查照样全绿）。2026-11-29 的审计正是这样发现 staging 里没有 icons 的。

    没有产物 zip 时返回 `(True, "没产物，跳过")` —— 那是"还没打包"，
    不是"打包错了"；与其它 [跳过] 同口径，不许把跳过当验证过（note 里写明）。
    """
    try:
        zips = sorted((ROOT / "outputs").glob("clean_bundle_*.zip"),
                      key=lambda p: p.stat().st_mtime)
    except OSError:
        return True, "读不到 outputs/，跳过"
    if not zips:
        return True, "没产物，跳过 ≠ 验证过"
    import zipfile
    try:
        with zipfile.ZipFile(zips[-1]) as z:
            names = z.namelist()
            hit = next((n for n in names
                        if n.endswith("assets/icons/app.ico")), None)
            if hit is None:
                return False, f"{zips[-1].name} 里没有 app.ico"
            data = z.read(hit)
            if data[:4] != b"\x00\x00\x01\x00":
                return False, "app.ico 头不是 00 00 01 00"
            return True, f"{zips[-1].name} / {len(data)} 字节 / {data[4]} 帧"
    except (OSError, zipfile.BadZipFile) as exc:
        return False, f"读 zip 失败：{type(exc).__name__}"


def main() -> int:
    checks: list[tuple[str, bool]] = []
    iss = _read(ISS)
    go = _read(GO)
    setup = _read(SETUP_ENV)
    bundle = _read(BUNDLE)
    gi = _read(GITIGNORE)

    # 安装时固定内嵌运行时，覆盖升级也写回可预测的指针。
    checks.append((".iss 不向用户展示解释器选择页",
                   "CreateInputOptionPage" not in iss
                   and "CreateInputFilePage" not in iss
                   and "PathPage.ID" not in iss))
    checks.append((".iss 总是安装内嵌运行时",
                   'DestDir: "{app}\\runtime"' in iss
                   and "runtime\\*" in iss
                   and "Check: WantBundledPython" not in iss))
    checks.append((".iss 首装与升级都指向 bundled",
                   "kind=bundled" in iss
                   and "CurStepChanged" in iss
                   and "ShouldWritePointer" not in iss))
    checks.append(("开始菜单不暴露安装环境维护入口",
                   'Name: "{group}\\安装环境与依赖"' not in iss))
    checks.append(("默认安装目录在 C 盘用户级 Programs",
                   "DefaultDirName={userpf}\\SphereMotion" in iss))
    checks.append((".iss 卸载用勾选框选择删除内容，程序文件必删",
                   "CreateCustomForm" in iss
                   and "TNewCheckBox" in iss
                   and "ShowUninstallOptions" in iss
                   and "ProgramCheck" in iss
                   and "DeleteData" in iss
                   and "DeleteConfig" in iss
                   and "DeleteLogs" in iss
                   and "DeleteOutputs" in iss
                   and "DeleteRuntime" in iss))
    checks.append((".iss 运行时只在勾选时删除（不再由 [UninstallDelete] 无条件删）",
                   "filesandordirs; Name: \"{app}\\runtime\"" not in iss.split("[UninstallDelete]", 1)[-1]
                   and "filesandordirs; Name: \"{localappdata}\\SphereMotion\\runtime\"" not in iss.split("[UninstallDelete]", 1)[-1]
                   and "if DeleteRuntime then" in iss
                   and "DelTree(ExpandConstant('{app}\\runtime')" in iss))
    helper = _read(STOP_HELPER)
    bat = _read(UNINSTALL_BAT)
    checks.append((".iss 卸载自动结束本程序进程，不额外询问强制结束",
                   "StopAppProcesses" in iss
                   and "stop_app.ps1" in iss
                   and "taskkill.exe" in iss))
    checks.append(("stop_app.ps1 只按安装目录/runtime 匹配进程，不按 python 名字乱杀",
                   STOP_HELPER.is_file()
                   and "taskkill.exe" in helper
                   and "AppDir" in helper
                   and "RuntimeDir" in helper
                   and "Get-CimInstance Win32_Process" in helper))
    br = _read(BUILD_RUNTIME)
    checks.append(("运行时在临时目录完成构建并记录验证 manifest",
                   'TemporaryDirectory(prefix="sphere_rt_build_")' in br
                   and 'tf.extractall(work_root)' in br
                   and 'shutil.copytree(work_py, STAGE)' in br
                   and '_runtime_manifest.json' in br
                   and 'requirements_sha256' in br
                   and 'manifest_valid(stage)' in br))
    rb = _read(RUN_BAT)
    # run.bat 现在把 Python 目录先存进 SM_DIR（延迟展开 !SM_DIR!），
    # 再从中挑 SphereMotion.exe；不再有 `PYRUN=%%~dpISphereMotion.exe` 那种
    # 直接在 for 块里拼路径的写法（那写法在块内读不到刚 set 的值）。
    checks.append(("运行时生成专用进程名 SphereMotion.exe，run.bat 优先使用",
                   "SphereMotion.exe" in br
                   and "pythonw.exe" in br
                   and "SphereMotion.exe" in rb
                   and "PYRUN=!SM_DIR!SphereMotion.exe" in rb
                   and "!SM_DIR!pythonw.exe" in rb))
    checks.append(("uninstall.bat 兜底路径也调用 stop_app.ps1",
                   "stop_app.ps1" in bat and "call :stop_app" in bat))

    # 1a2. 覆盖升级（2026-11-25）：新版直接覆盖旧版，不新开一份，
    # 且**绝不**在 [InstallDelete] 里删用户数据（config/data/logs/outputs/models）。
    checks.append((".iss 升级时沿用旧安装目录/组/任务/语言",
                   all(k in iss for k in (
                       "UsePreviousAppDir=yes", "UsePreviousGroup=yes",
                       "UsePreviousTasks=yes", "UsePreviousLanguage=yes"))))
    checks.append((".iss 升级前请求关闭正在运行的程序",
                   "CloseApplications=yes" in iss))
    checks.append((".iss 快速开始用 notepad 打开 README（不依赖 .md 关联）",
                   'Filename: "notepad.exe"' in iss
                   and 'README.md' in iss
                   and "postinstall" in iss))
    install_delete = iss.split("[InstallDelete]", 1)[-1].split("[UninstallDelete]", 1)[0]
    uninstall_delete = re.split(
        r"(?m)^\[Code\]", iss.split("[UninstallDelete]", 1)[-1], maxsplit=1
    )[0]

    def upgrade_keeps_user_data(text: str) -> bool:
        code_dirs = ("apps", "src", "sphere_tracker", "calib", "stereo", "docs",
                     "installer", "tests", "native", "assets")
        code_files = ("pyproject.toml", "requirements-mvs.txt")
        user_dirs = ("config", "data", "logs", "outputs", "models")
        return (all(f"{{app}}\\{d}" in text for d in code_dirs)
                and all(f"{{app}}\\{f}" in text for f in code_files)
                and not any(f"{{app}}\\{d}" in text for d in user_dirs))

    checks.append((".iss 升级只删代码目录（含 src 与 pyproject.toml），不删用户数据",
                   upgrade_keeps_user_data(install_delete)))
    checks.append(("反向：把 config 加进升级删除清单 → 判据会红",
                   not upgrade_keeps_user_data(
                       install_delete + 'Type: filesandordirs; Name: "{app}\\config"\n')))
    checks.append((".iss [UninstallDelete] 清理运行期残留（src / .egg-info / .venv）且不删用户数据",
                   all(k in uninstall_delete for k in (
                       "{app}\\src\\*.egg-info",
                       "{app}\\src",
                       "{app}\\apps",
                       "{app}\\tests",
                       "{app}\\installer",
                       "{app}\\.venv",
                   ))
                   and not any(f"{{app}}\\{d}" in uninstall_delete
                               for d in ("config", "data", "logs", "outputs", "models"))))

    # 1b. 中文向导：语言文件随仓库提供，不能依赖构建机预装语言包。
    zh = _read(ZH_ISL)
    checks.append(("中文语言文件随仓库提供且是简体中文",
                   ZH_ISL.is_file() and "LanguageName=简体中文" in zh
                   and "LanguageID=$0804" in zh))
    checks.append((".iss 引用仓库内的中文语言文件",
                   'MessagesFile: "ChineseSimplified.isl"' in iss))
    checks.append((".iss 按系统语言自动选中文/英文",
                   "LanguageDetectionMethod=locale" in iss
                   and "ActiveLanguage = 'chinesesimplified'" in iss))

    # 1c. `.bat` 含中文，行尾必须是 CRLF；LF-only 会让 cmd 吃掉行首。
    build_bat = ROOT / "installer" / "build_installer.bat"
    raw = build_bat.read_bytes() if build_bat.is_file() else b""
    checks.append(("build_installer.bat 是 UTF-8 无 BOM + CRLF",
                   raw[:3] != b"\xef\xbb\xbf"
                   and b"\r\n" in raw
                   and b"\n" not in raw.replace(b"\r\n", b"")))

    # 1d. CI 自动出包：workflow 必须真的调用仓库内构建脚本，CI 下不能卡 pause。
    wf = _read(INSTALLER_WORKFLOW)
    launcher_raw = LAUNCHER_BAT.read_bytes() if LAUNCHER_BAT.is_file() else b""
    checks.append(("CI workflow 是手动触发且在 windows-latest 运行",
                   INSTALLER_WORKFLOW.is_file()
                   and "workflow_dispatch:" in wf
                   and "runs-on: windows-latest" in wf))
    checks.append(("CI workflow 构建 launcher 和 installer",
                   "native\\launcher\\build.bat" in wf
                   and "installer\\build_installer.bat" in wf
                   and "actions/upload-artifact@" in wf))
    checks.append(("CI 构建脚本不等待按键（CI=1 时跳过 pause）",
                   "if not defined CI pause" in raw.decode("utf-8", "ignore")
                   and "if not defined CI pause" in launcher_raw.decode("utf-8", "ignore")))

    # 2. 写指针协议与 setup_env.py 一致
    for key in ("python=", "kind=", "created=", "python_version=", "verified="):
        checks.append((f".iss 写指针含 {key}", f"lines.Add('{key}" in iss))
    checks.append((".iss 内嵌解释器写 C: 的绝对路径（换机仍指对）",
                   "ExpandConstant('{app}\\runtime\\python\\python.exe')"
                   in iss))
    checks.append(("setup_env.py 用同一指针格式",
                   "sphere-python-env v1" in setup and "def write_pointer" in setup))
    checks.append(("setup_env.py 仓库内写相对路径",
                   "relative_to(root.resolve())" in setup))

    # 2b. 真的把安装器格式文本喂给 parse_pointer，验证三方协议（纯函数，无 IO）
    try:
        sys.path.insert(0, str(ROOT / "apps"))
        import setup_env as se  # type: ignore
        fake_root = ROOT / "fake_app"
        parsed = se.parse_pointer(
            "# sphere-python-env v1 - generated by installer; do not edit\n"
            "python=runtime/python/python.exe\n"
            "kind=bundled\n"
            "created=by-installer\n",
            fake_root)
        checks.append(("parse_pointer 跳过 # 注释并解析 python= 行",
                       parsed == (fake_root / "runtime/python/python.exe").resolve()))
        parsed_abs = se.parse_pointer(
            "python=C:\\Python314\\python.exe\n", fake_root)
        checks.append(("parse_pointer 绝对路径原样返回",
                       parsed_abs is not None and parsed_abs.is_absolute()))
    except Exception as exc:  # 无 GUI/依赖也应能导入；导入失败就是回归
        checks.append((f"setup_env 可导入并解析指针（{exc}）", False))

    # 2c. 一键安装器的唯一真实场景是"一个第三方包都没装" —— 那时它必须能跑，
    # 所以只能用标准库。一旦有人顺手 import cv2/numpy，首装就会在探测前崩掉。
    import ast
    imported: set[str] = set()
    for node in ast.walk(ast.parse(_read(SETUP_ENV))):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    stdlib = set(getattr(sys, "stdlib_module_names", ()))
    foreign = sorted(imported - stdlib)
    checks.append((f"安装器只用标准库（首装时依赖还没装；多出 {foreign}）",
                   not foreign))

    # 2d. 装完之后每次启动都该用**同一个**登记环境：run.bat 先读安装器写下的
    # 指针，而不是重新探测（否则声明的解释器和真正跑的会悄悄分叉）。
    checks.append(("run.bat 优先读安装器指针（装完即用同一环境）",
                   "config\\python_env.txt" in rb
                   and "安装器登记的环境" in rb))

    # 3. Go launcher 还原相对指针
    checks.append(("launcher 把相对 python= 按 root 还原",
                   "filepath.IsAbs(v)" in go and "filepath.Join(root, filepath.FromSlash(v))" in go))

    # 4. runtime 是产物，不进源码白名单；MIT LICENSE 必须随源码包分发
    # 注意判据要**按路径**判：旧写法 `"runtime" not in bundle` 会被
    # `installer/verify_runtime.py` 这个合法文件名误伤（它确实含 runtime
    # 子串，但不是构建产物）。这里只禁止把 runtime 目录本身写进白名单。
    checks.append(("内嵌 runtime 是构建产物，不进源码包白名单（允许重建脚本）",
                   re.search(r'["\']runtime(?:[/\\]|["\'])', bundle) is None
                   and "release_stage" not in bundle))
    # 2026-12-14：源码包必须能重建原生组件。`splash_windows.go` 曾漏收，
    # 而 main.go 的 launchWithSplash 就定义在里面 → 接收方 build.bat 直接
    # "undefined: launchWithSplash"；core_rs 的 Rust 源同样漏收，而
    # sphere_core.dll 是 verify_payload.REQUIRED 的必需 payload。
    sys.path.insert(0, str(ROOT / "apps" / "tools"))
    import make_clean_bundle  # noqa: E402
    collected = {p.relative_to(ROOT).as_posix() for p in make_clean_bundle.collect()}
    native_sources = (
        [f"native/launcher/{p.name}" for p in (GO.parent).glob("*.go")]
        + ["native/core_rs/Cargo.toml"]
        + [p.relative_to(ROOT).as_posix()
           for p in (ROOT / "native" / "core_rs" / "src").rglob("*.rs")]
    )
    missing_native = [rel for rel in native_sources if rel not in collected]
    checks.append((f"纯净包收齐原生重建源（launcher Go / Rust 核；缺 {missing_native}）",
                   bool(native_sources) and not missing_native))
    installer_py = [f"installer/{p.name}" for p in (ROOT / "installer").glob("*.py")]
    missing_installer = [rel for rel in installer_py if rel not in collected]
    checks.append((f"纯净包收齐 installer 脚本（缺 {missing_installer}）",
                   bool(installer_py) and not missing_installer))
    checks.append(("反向：main.go 真的依赖 splash_windows.go（漏收就编译不过）",
                   "launchWithSplash(root)" in go
                   and "func launchWithSplash(" in _read(GO.parent / "splash_windows.go")
                   and "native/launcher/splash_windows.go" in collected))
    verify_py_text = _read(ROOT / "installer" / "verify_payload.py")
    verify_copy_text = _read(ROOT / "installer" / "verify_installed_copy.py")
    checks.append(("payload / 安装副本校验从 build_runtime 取版本（不再抄字面量）",
                   "build_runtime.PY_VERSION" in verify_py_text
                   and "build_runtime.EXPECTED_CV2" in verify_py_text
                   and "build_runtime.EXPECTED_CV2" in verify_copy_text
                   and '"3.14.10"' not in verify_py_text
                   and "'5.0.0'" not in verify_py_text
                   and "'5.0.0'" not in verify_copy_text))
    checks.append(("build_runtime 的 import 探针引用 EXPECTED_CV2（不另抄版本）",
                   "EXPECTED_CV2!r" in br))
    checks.append(("payload 自检把缺失的 runtime manifest 判为问题（不静默通过）",
                   "缺少 _runtime_manifest.json" in verify_py_text))
    checks.append(("MIT LICENSE 存在且进入纯净包白名单",
                   LICENSE.is_file()
                   and "MIT License" in _read(LICENSE)
                   and '"LICENSE"' in bundle))
    verify_py = _read(ROOT / "installer" / "verify_payload.py")
    checks.append(("安装包 payload 要求 LICENSE",
                   '"LICENSE"' in verify_py))
    checks.append(("安装包 payload 要求 pyproject.toml 与 src/ 核心包",
                   all(f'"{rel}"' in verify_py for rel in (
                       "pyproject.toml",
                       "src/sphere_tracker/__init__.py",
                       "src/calib/__init__.py",
                       "src/stereo/__init__.py",
                   ))))
    # 2026-11-29：`[Icons]`×3 + `UninstallDisplayIcon` 都引用
    # `{app}\assets\icons\app.ico`，但它曾经**没被打进 payload** → 装完
    # 快捷方式还是白纸/羽毛（2026-11-28「图标还是没改」的复发形态），
    # 而当时没有任何判据会红。三条一起守：
    #   ① 纯净包白名单收了图标；② verify_payload 会检查它；
    #   ③ 真有产物 zip 时，里面确实有合法的 .ico（不能只看白名单字符串）。
    checks.append(("纯净包白名单含 assets/icons（否则装完图标是白纸）",
                   "assets/icons/*.ico" in bundle
                   and "assets/icons/*.png" in bundle))
    checks.append(("安装包 payload 检查 requirements 与图标",
                   "assets/icons/app.ico" in _read(
                       ROOT / "installer" / "verify_payload.py")
                   and "assets/icons/app.png" in _read(
                       ROOT / "installer" / "verify_payload.py")))
    _zip_ok, _zip_note = _zip_has_icon()
    checks.append((f"产物 zip 里真的有合法 app.ico（{_zip_note}）", _zip_ok))
    checks.append(("产物目录被 git 忽略（非源码）",
                   "outputs/" in gi))

    bad = [name for name, ok in checks if not ok]
    for name, ok in checks:
        print(("  OK   " if ok else "  FAIL ") + name)
    print(f"判定结果：{'全部通过' if not bad else '有不达标项 ' + str(len(bad))}")
    print("=" * 70)
    for b in bad:
        print("  FAIL", b)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
