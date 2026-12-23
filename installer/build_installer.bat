@echo off
chcp 65001 >nul
rem ==========================================================================
rem  一键编译 Windows 安装程序（setup.exe）
rem
rem  前置：装好 Inno Setup 6（https://jrsoftware.org/isinfo.php）
rem        winget 用户可先跑： winget install --id JRsoftware.InnoSetup -e
rem  用法：双击本文件，或命令行 build_installer.bat
rem  产物：outputs\releases\SphereMotion-0.3.5-setup.exe
rem        内嵌 Python 3.14.10 + 依赖（约 390 MB，开箱即用）
rem
rem  设计要点（与项目其它入口保持一致）：
rem   - 源码/入口不是这里复制的，来自 apps/tools/make_clean_bundle.py 的纯净包，
rem     再放进刚编译的 launcher.exe —— 单一真相，不另写一份文件清单。
rem   - 安装到用户目录（{localappdata}），不要管理员权限、不写 Program Files。
rem ==========================================================================
setlocal EnableExtensions
cd /d "%~dp0.."

where ISCC.exe >nul 2>nul
if not errorlevel 1 (
    set "ISCC=ISCC.exe"
    goto :found_iscc
)
rem winget 默认装到用户目录；老式安装可能在 Program Files。三个都试。
if exist "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" (
    set "ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
) else if exist "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" (
    set "ISCC=C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
) else if exist "C:\Program Files\Inno Setup 6\ISCC.exe" (
    set "ISCC=C:\Program Files\Inno Setup 6\ISCC.exe"
) else if exist "C:\Program Files\Inno Setup 7\ISCC.exe" (
    set "ISCC=C:\Program Files\Inno Setup 7\ISCC.exe"
) else (
    echo [失败] 没找到 Inno Setup 的编译器 ISCC.exe。
    echo        装好后重新双击本文件；或用 winget:
    echo        winget install --id JRSoftware.InnoSetup -e
    if not defined CI pause
    exit /b 1
)
:found_iscc

rem 找 Python：优先外部传入的 PY 环境变量，其次 PATH 里的 python
if not defined PY set "PY=python"
echo [1/5] 生成纯净源码包（用 %PY%）...
"%PY%" apps\tools\make_clean_bundle.py --out outputs\release_payload_src.zip
if errorlevel 1 (
    echo [失败] 生成源码包失败。若 python 不在 PATH，请先设 PY，例如：
    echo        set PY=C:\path\to\python.exe
    goto :fail
)

echo [2/5] 构建内嵌 Python 运行时（下载+依赖+精简，已有则跳过）...
"%PY%" installer\build_runtime.py
if errorlevel 1 (
    echo [失败] 内嵌运行时构建失败（网络/sha256/依赖安装）。
    goto :fail
)

echo [3/5] 展开到 staging 并放入 launcher.exe...
rem 2026-12-16：launcher.exe 是编译产物，源码更新后忘记重建会把旧启动器打进
rem 安装包（旧版不清 PYTHONHOME/TCL_LIBRARY、不认相对指针，装到中文路径直接打不开）。
rem 不存在、或 main.go / splash_windows.go 比它新时，自动尝试用本机工具链重编。
set "NEED_LAUNCHER_BUILD="
if not exist "launcher.exe" set "NEED_LAUNCHER_BUILD=1"
if defined NEED_LAUNCHER_BUILD goto :rebuild_launcher
"%PY%" -c "import os,sys; exe=os.path.getmtime('launcher.exe'); src=max(os.path.getmtime(p) for p in ('native/launcher/main.go','native/launcher/splash_windows.go')); sys.exit(1 if src > exe + 1.0 else 0)"
if not errorlevel 1 goto :launcher_ready
:rebuild_launcher
echo       检测到 launcher.exe 不存在或比 Go 源码旧，尝试自动重建 ...
where go >nul 2>nul
if errorlevel 1 (
    echo [失败] launcher.exe 过期且找不到 Go 编译器，无法重建。
    echo        请安装 Go 后运行 native\launcher\build.bat，再重新执行本脚本。
    goto :fail
)
where windres >nul 2>nul
if errorlevel 1 (
    echo [失败] launcher.exe 过期且找不到 windres，无法生成带管理员清单和图标的重建版本。
    echo        请安装 MSYS2/mingw64 并把 windres 加入 PATH 后重跑。
    goto :fail
)
call :build_launcher
if errorlevel 1 goto :fail
:launcher_ready
if not exist "launcher.exe" (
    echo [失败] 根目录没有 launcher.exe，请先编译：
    echo        cd native\launcher ^&^& build.bat
    goto :fail
)
rem 运行时是几百 MB 的产物，先挪出 staging，避免被下面的 rmdir 删掉
if exist outputs\release_stage\runtime move /y outputs\release_stage\runtime outputs\runtime_cache\staged >nul
if exist outputs\release_stage rmdir /s /q outputs\release_stage
mkdir outputs\release_stage
pushd outputs\release_stage
tar -xf ..\release_payload_src.zip
copy /y ..\..\launcher.exe launcher.exe >nul
popd
if not exist native\core_rs\target\x86_64-pc-windows-gnu\release\sphere_core.dll (
    echo [失败] Rust v5 sphere_core.dll 不存在，请先构建 release DLL。
    goto :fail
)
mkdir outputs\release_stage\native\core_rs\target\x86_64-pc-windows-gnu\release
copy /y native\core_rs\target\x86_64-pc-windows-gnu\release\sphere_core.dll outputs\release_stage\native\core_rs\target\x86_64-pc-windows-gnu\release\sphere_core.dll >nul
if exist outputs\runtime_cache\staged move /y outputs\runtime_cache\staged outputs\release_stage\runtime >nul
if not exist outputs\release_stage\runtime\python\python.exe (
    echo [失败] staging 里没有内嵌运行时。
    goto :fail
)

echo [4/5] 校验 staging（关键文件齐全 + 图标真的在）...
rem 2026-11-29：这一步以前只在文档里写"请手跑 verify_payload.py"，脚本从不调用。
rem 于是 `assets/icons/app.ico` 漏出 payload 时没人发现 —— 装完快捷方式是白纸，
rem 而构建脚本一路"成功"。现在把它变成硬门：不齐就不再往下编译。
"%PY%" installer\verify_payload.py
if errorlevel 1 (
    echo [失败] staging 校验没通过（上面列出了缺什么）。
    echo        常见原因：make_clean_bundle 的白名单漏了某个 glob。
    goto :fail
)

echo [5/5] 编译 setup.exe...
rem .iss 里的相对路径已带 ..\ 回退到仓库根（ISCC 以脚本所在目录为基准）
"%ISCC%" installer\sphere_motion.iss
if errorlevel 1 goto :fail

echo.
echo   完成： outputs\releases\SphereMotion-0.3.5-setup.exe
echo   只生成本地文件，未发布到 GitHub。
if not defined CI pause
exit /b 0

:fail
echo.
echo [失败] 安装程序未生成，请看上面的报错。
if not defined CI pause
exit /b 1

:build_launcher
rem 在子 setlocal 里设 CI=1，避免 build.bat 末尾 pause 卡住自动打包。
setlocal
set "CI=1"
call native\launcher\build.bat
set "RC=%ERRORLEVEL%"
endlocal & exit /b %RC%
