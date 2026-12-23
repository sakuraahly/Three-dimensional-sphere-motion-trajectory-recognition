@echo off
chcp 65001 >nul
rem 2026-12-16：清理宿主机 / 其它 Python 工程可能注入的环境变量，避免污染
rem 内嵌 Python 3.14 / Tk 9.0。PYTHONHOME/TCL_LIBRARY/TK_LIBRARY 必须清空，
rem 否则外部路径会把标准库或 Tk 指到不兼容版本（表现为导入 tkinter 失败）。
rem PYTHONPATH 不继承外部值，只留本项目 src 与仓库根。
set "PYTHONHOME="
set "TCL_LIBRARY="
set "TK_LIBRARY="
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH=%~dp0src;%~dp0"
rem 中文 Windows 的 ANSI 码页是 GBK：pythonw/管道里的 stdout 默认 GBK，进度行的
rem ✔/✘ 编不出会直接把相机预览打成 UnicodeEncodeError。强制 Python 用 UTF-8
rem （UTF-8 模式同时管住 stdout/stderr 与 open() 默认编码），2026-12-14。
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
rem ==========================================================================
rem  球形物体三维运动轨迹识别 —— 【唯一入口】双击本文件即可
rem
rem  它做三件事：
rem    1) 找到一台"确实装了 opencv"的 Python（不是随便一个 python.exe）
rem    2) 缺依赖就问一句，然后自动装（清华镜像，失败退回官方源）
rem    3) 启动图形界面；这台机器没有图形界面就自动换成命令行界面
rem
rem  可选参数（平时不用管，给习惯命令行的自己用）：
rem    cli        强制用命令行界面
rem    setup      直接做相机设置（左 / 右 / 无关）
rem    check      直接做相机检查
rem    precheck   直接做标定前置检查
rem    calibrate  直接做双目标定
rem    verify     直接做标定复检
rem    run        直接开始实时检测
rem    diag       相机画质 / 链路诊断（"某一路不清晰"先跑这个）
rem    doctor     相机体检（真开一遍：隐私开关/后端/能不能出图；只报告）
rem    test       跑回归测试
rem    electron   启动 Electron 实验界面原型（独立前端，不依赖 Python 探测；
rem               会自动申请管理员权限）
rem    electron-skip-uac  同上但不提权（提权被取消 / 只想看界面时用）
rem
rem  正文是 UTF-8，所以开头必须 chcp 65001 —— cmd.exe 按当前代码页解析
rem  .bat 正文，不切码页中文提示会变成乱码。行尾 CRLF。
rem ==========================================================================
setlocal EnableExtensions
cd /d "%~dp0"
title 球形物体三维运动轨迹识别 · 启动器

set "MODE=%~1"
if "%MODE%"=="" set "MODE=gui"
rem 双击 run.bat 时没有参数，提权副本会变成 `run.bat --elevated`
rem （标记是唯一一个参数）—— 那不是模式，按默认（图形界面）走。
rem 不这么处理会打一句"不认识的参数「--elevated」"，纯噪音。
if /i "%MODE%"=="--elevated" set "MODE=gui"

rem **原样记下命令行参数**。必须在脚本顶层取，不能等到子过程里再取：
rem `%*` 在 `call :sub` 内部指的是**子过程自己的参数**，不是脚本的。
rem 2026-12-02 就是踩了这个：`:ensure_elevated` 里的 `%*` 展开成空，
rem 于是 `-ArgumentList '','--elevated'` 被 PowerShell 拒绝
rem （"argument is null or empty"），提权副本**从来没被拉起过** ——
rem launcher.exe 与双击 run.bat 都表现为"打不开"。
set "SM_ORIG_ARGS=%*"

rem 环境安装器单独路由：此刻可能连 Python 都还没配好，不能走下面的探测。
rem 根目录不新增第四个脚本（AGENTS.md 规则 5）——"只做某一步"就给 bat 加参数。
if /i "%MODE%"=="install" goto :do_install
rem Electron 原型不碰 Python 环境：和 install 一样在探测之前就分流。
rem electron-skip-uac 是"提权被取消 / 确实不需要"时的逃生门（见 :do_electron）。
if /i "%MODE%"=="electron" goto :do_electron
if /i "%MODE%"=="electron-skip-uac" goto :do_electron
if /i "%MODE%"=="electron-elevated" goto :do_electron
rem 只回答"这个模式会不会申请提权"，不提权、不探测 Python、不启动任何东西。
rem 判据靠它，见 :do_elevation_plan 的说明。
if /i "%MODE%"=="elevation-plan" goto :do_elevation_plan
rem 只打印"提权时会执行的 PowerShell 命令"，不执行。判据用 `-WhatIf` 验参数。
if /i "%MODE%"=="elevation-cmd" goto :elevation-cmd

rem 打印出来的棋盘格量到多少就改成多少（毫米）
set "SQUARE=25"

rem ---------- 统一提权关口（2026-12-01 用户裁决）----------
rem
rem 用户明确：**提权是设计需要，不是缺陷** —— 它省掉"权限不足导致的意外失败"
rem 这类最难查的问题（相机打不开、写盘被拒、驱动/注册表读不到，症状都一样，
rem 但真实原因差很远）。所以不要试图论证"其实不需要管理员"。
rem
rem 之前的问题是**权限取决于入口**：
rem   launcher.exe（requireAdministrator）→ 管理员
rem   run.bat electron / 门厅按钮        → 自提权（本轮之前只这一条）
rem   run.bat gui / run / calibrate …    → **普通权限**（同一台机器！）
rem 于是"相机能不能开"取决于用户点了哪里，而报错完全不提这件事。
rem
rem 现在统一：**凡是会开相机的模式**都在探测 Python **之前**过这一关。
rem 不开相机的（install / test / standards / gate / i18n-guard / cli / legacy）
rem 一律不提权 —— 它们不该因为提权而多弹一次 UAC。
rem
rem 判据只用**完整性级别**（whoami 的 S-1-16-12288 = High）。
rem `net session` / `fltmc` 在本机普通权限下 cmd 包装也返回 0（实测），
rem 拿它们判断会把"未提权"认成"已提权" → 静默不开相机。
rem
rem 与 electron 分支的区别：那边是"提权后要重新拼参数"，这边是"同一个 mode
rem 重放一遍"，所以用 `%*` 原样转发，并追加 `--elevated` 标记防循环。
rem
rem `--no-elevate` 是逃生门：排障时想确认"某件事是不是权限导致的"，
rem 或者在没有 UAC 的自动化环境里跑，都用它。命中就不再提权，
rem 但**照常提示**当前不是管理员（见 :warn_not_elevated）。
if /i not "%SM_ELEVATED%"=="1" (
    rem ⚠ 幂等标记**不能只看 %~1**：提权副本是 `run.bat <mode> --elevated`，
    rem 标记在**最后**一位。第一版只判 `%~1`，于是提权后重新进来又判定"需要提权"
    rem —— 轻则反复弹 UAC，重则（提权失败时）永远起不来。
    rem 改成扫整个命令行，与 `--no-elevate` 的判法一致。
    set "SM_ALREADY_ELEV="
    rem ⚠ 参数必须**加引号再送管道**：没有参数时裸写成 `echo  | findstr`
    rem 会让 findstr 变成"从 stdin 读"，而空行会让它卡住等输入；
    rem 参数里带 `|` / `&` / 空格时更会直接把管道拆开。
    echo "%SM_ORIG_ARGS%" | findstr /i /c:"--elevated" >nul 2>nul
    if not errorlevel 1 set "SM_ALREADY_ELEV=1"
    if not defined SM_ALREADY_ELEV (
        rem 逃生门：参数里出现 --no-elevate 就跳过提权判定。
        rem ⚠ 不能用 `echo %* | findstr ... && set` 的写法：块内 `&&` 与
        rem errorlevel 的组合会误判（实测：没有该参数时也会置 1，
        rem 于是**所有**模式都不提权）。拆成两句，先执行再查 errorlevel。
        set "SM_SKIP_ELEV="
        echo "%SM_ORIG_ARGS%" | findstr /i /c:"--no-elevate" >nul 2>nul
        if not errorlevel 1 set "SM_SKIP_ELEV=1"
        if not defined SM_SKIP_ELEV (
            call :needs_elevation "%MODE%"
            if errorlevel 1 (
                call :ensure_elevated
                rem ---------- 三态返回码，**顺序不能换**（2026-12-03）----------
                rem   `if errorlevel N` 的语义是 **>= N**，所以必须先判 2 再判 1。
                rem
                rem   2 = 已拉起提权副本 → 父进程**正常退出**（副本接着干）。
                rem   1 = UAC 被取消/失败 → 走 :elevation_failed（exit /b 3）。
                rem   0 = **当前已经是管理员** → 绝不能退出！要继续往下探测 Python、
                rem       启动程序。这里以前无条件 `exit /b 0`，于是双击
                rem       requireAdministrator 的 launcher.exe（进来就是管理员）
                rem       会直接退出，什么都没启动 —— 这就是"打不开"的真因。
                if errorlevel 2 exit /b 0
                if errorlevel 1 goto :elevation_failed
            )
        )
    )
)

rem 有固定好的角色就用角色名（换 USB 口也不漂），否则自动挑两台。
rem 不能只看 cameras.json 是否存在：文件里 roles 被清空/没有绑定是正常状态，
rem 这时必须回落 --auto-cameras，否则会拿不存在的 left/right 去开相机。
set "CAM=--auto-cameras"
if exist "config\cameras.json" (
    findstr /C:"\"left\"" "config\cameras.json" >nul
    if not errorlevel 1 (
        findstr /C:"\"right\"" "config\cameras.json" >nul
        if not errorlevel 1 set "CAM=--left left --right right"
    )
)

echo ============================================================
echo   球形物体三维运动轨迹识别 · 启动器
echo ============================================================
echo.
echo [1/3] 检查 Python 环境 ...

rem ---------- 0) 安装器登记过的环境优先 ----------
rem config\python_env.txt 是纯文本 key=value（bat / Go / Python 三方都能读），
rem 项目内写相对路径。命中后仍要真跑一次 import 才算数：.venv 被删了、
rem 或整个仓库搬到别的机器，指针可能只剩一个空壳。
rem 先清空 PY：避免继承外部环境 / 上一次残留的无效路径。
set "PY="
if exist "config\python_env.txt" (
    for /f "usebackq tokens=1,* delims==" %%A in ("config\python_env.txt") do (
        if "%%A"=="python" set "PY=%%B"
    )
)
if defined PY set "PY=%PY:/=\%"
rem 指针可以写相对路径（如 runtime\python\python.exe）：第 36 行已 cd 到仓库根，
rem 这里统一还原成绝对路径，后面打印/传给子进程都稳定。
if defined PY for %%I in ("%PY%") do set "PY=%%~fI"
if defined PY (
    if exist "%PY%" (
        "%PY%" -c "import cv2,numpy" >nul 2>nul
        if not errorlevel 1 (
            set "PY_SOURCE=pointer"
            echo       找到：%PY%（安装器登记的环境）
            echo.
            goto :launch
        )
        rem 指针在、但那个解释器跑不起来（被删了 / 仓库搬过机器 / 依赖坏了）。
        rem 2026-12-01（B-244）：以前这里是**静默跳过**，用户只会看到"换了一个
        rem Python"却不知道为什么 —— 而"登记的环境坏了"正是最该说出来的事。
        echo       [警告] config\python_env.txt 登记的 Python 跑不起来：%PY%
        echo              可能已删除、或当前账户无权访问。下面改用自动探测。
        echo              修好之后跑：run.bat install（会重新登记）
        echo.
        set "PY="
    ) else (
        rem 关键修复（2026-12-16）：指针指向的路径不存在（乱码 / 被删 / 搬移）时
        rem 必须清空 PY，否则会带着无效路径继续走 —— :probe 因 if defined PY 直接
        rem 跳过，最终把"没有 tkinter"误报出来并在命令行界面崩溃。
        echo       [警告] config\python_env.txt 登记的 Python 不存在：%PY%
        echo              可能路径已失效，或当前账户无权访问。下面改用自动探测。
        echo              修好之后跑：run.bat install（会重新登记）
        echo.
        set "PY="
    )
)

rem ---------- 1) 找一台真的能 import cv2 的 Python ----------
rem 光看路径不算数：msys64 那个 python 在 PATH 里但没装 opencv，
rem 所以每个候选都必须真跑一次 import 才算通过。
rem
rem ⚠ 候选表是**唯一产地**（2026-12-01，B-244）。`native/launcher/main.go`
rem 以前自己有一份 `pythonCandidates()`，与这里不一致（Go 多
rem `ProgramData\anaconda3`、这里多一行重复、还试 `python3`），
rem 同机器会"exe 说没环境、bat 说找到了"。现在 exe 改成问 `run.bat env`。
rem **加候选只改这里。**
rem
rem 顺序有讲究：先用户级（装在自己目录里的，权限最省），再系统级，
rem 最后才是 PATH —— PATH 里的东西可能是 msys64 / Windows Store 的假货。
set "PY_SOURCE="
rem 优先探测安装包自带的内嵌运行时（相对安装目录，中文/空格路径都能用）。
call :probe "%~dp0runtime\python\python.exe"
call :probe "%USERPROFILE%\miniforge3\envs\myenv\python.exe"
call :probe "%LOCALAPPDATA%\miniforge3\envs\myenv\python.exe"
call :probe "%ProgramData%\miniforge3\envs\myenv\python.exe"
call :probe "%USERPROFILE%\anaconda3\envs\myenv\python.exe"
call :probe "%LOCALAPPDATA%\anaconda3\envs\myenv\python.exe"
call :probe "%ProgramData%\anaconda3\envs\myenv\python.exe"
for /f "delims=" %%I in ('where python 2^>nul') do call :probe "%%I"
for /f "delims=" %%I in ('where python3 2^>nul') do call :probe "%%I"

if not defined PY goto :need_install

echo       找到：%PY%
"%PY%" -c "import sys,cv2,numpy;print('      Python '+sys.version.split()[0]+' / opencv '+cv2.__version__+' / numpy '+numpy.__version__)"
echo.
goto :launch

rem ---------- 2) 没找到就装依赖 ----------
:need_install
echo       没有找到装好 opencv / numpy 的 Python。
echo       推荐改用一键安装器：run.bat install（建隔离环境，不污染全局 Python）
echo.
echo [2/3] 安装依赖 ...
echo.

set "BASE="
call :probe_base "%USERPROFILE%\miniforge3\envs\myenv\python.exe"
call :probe_base "%LOCALAPPDATA%\miniforge3\envs\myenv\python.exe"
call :probe_base "%USERPROFILE%\miniforge3\envs\myenv\python.exe"
call :probe_base "%ProgramData%\miniforge3\envs\myenv\python.exe"
call :probe_base "%USERPROFILE%\anaconda3\envs\myenv\python.exe"
call :probe_base "%LOCALAPPDATA%\anaconda3\envs\myenv\python.exe"
for /f "delims=" %%I in ('where python 2^>nul') do call :probe_base "%%I"

if not defined BASE (
    echo       连一个能运行的 python 都没找到，没法自动装。
    echo.
    echo       请先装 Python（推荐 Miniforge），装完重新双击本文件：
    echo         https://github.com/conda-forge/miniforge/releases
    echo.
    echo       装好后执行这三条：
    echo         conda create -n myenv python=3.12 -y
    echo         conda activate myenv
    echo         pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

echo       用这个 Python 装：%BASE%
echo       （不想装就直接关掉这个窗口）
echo.
set "ANS="
set /p "ANS=现在安装依赖吗？[Y/N] "
if /i not "%ANS%"=="Y" (
    echo.
    echo       已跳过。装好之后重新双击本文件即可。
    pause
    exit /b 1
)

echo.
echo       正在安装（清华镜像）...
"%BASE%" -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 (
    echo.
    echo       镜像源失败，改用官方源再试一次 ...
    "%BASE%" -m pip install -r requirements.txt
)

"%BASE%" -c "import cv2, numpy" >nul 2>nul
if errorlevel 1 (
    echo.
    echo       装完仍然 import 不了 cv2，请看上面的报错。
    pause
    exit /b 1
)
set "PY=%BASE%"
echo.
echo       依赖装好了。
echo.

rem ---------- 3) 启动 ----------
:launch
rem 走到这里说明提权关口已经过了（或本来就不需要 / 用户用了 --no-elevate）。
rem 如果不是管理员，就在这里**说一句** —— 不拦，但要让"相机打不开"的
rem 下一步有据可查：用户至少知道自己是在普通权限下跑的。
call :warn_not_elevated
if /i "%MODE%"=="gui"       goto :ui_gui
if /i "%MODE%"=="guiw"      goto :ui_gui
if /i "%MODE%"=="cli"       goto :ui_cli
if /i "%MODE%"=="setup"     goto :do_setup
if /i "%MODE%"=="check"     goto :do_check
if /i "%MODE%"=="precheck"  goto :do_precheck
if /i "%MODE%"=="calibrate" goto :do_calibrate
if /i "%MODE%"=="verify"    goto :do_verify
if /i "%MODE%"=="run"       goto :do_run
if /i "%MODE%"=="diag"      goto :do_diag
if /i "%MODE%"=="doctor"    goto :do_doctor
if /i "%MODE%"=="env"       goto :do_env
if /i "%MODE%"=="test"      goto :do_test
if /i "%MODE%"=="standards" goto :do_standards
if /i "%MODE%"=="i18n-guard" goto :do_i18n_guard
if /i "%MODE%"=="gate"      goto :do_gate
if /i "%MODE%"=="legacy"    goto :ui_legacy
echo       不认识的参数「%MODE%」，改用图形界面。
goto :ui_gui

:ui_gui
echo [3/3] 启动图形界面 ...
rem 日志在哪：以前只有 install 分支会提，主 GUI 路径从不提 ——
rem 用户报"出问题了"时，第一句往往是"日志呢"，而答案从没出现过（B-244）。
rem 只在 `gui`（非 guiw）下说一次：guiw 是双击入口，不该有终端输出。
if /i not "%MODE%"=="guiw" (
    echo       日志： logs\  （按来源分目录；界面异常另见 outputs\logs\gui_errors.log）
)
set "PYRUN=%PY%"
rem ---------- 进程名 + 任务栏图标（2026-11-26）----------
rem 为什么要自己造一个 SphereMotion.exe（用户第三次报"图标还是羽毛"）：
rem
rem * 窗口图标早就是对的 —— 我实测把窗口 WM_GETICON 句柄里的像素抠出来，
rem   中心是 RGB(130,139,245)，正是 app.ico 的靛蓝球。
rem * 但任务栏**不看**窗口图标就回退：设了 AppUserModelID 却找不到匹配的开始菜单
rem   快捷方式时，它退回**进程 exe 的图标**。而本机是外部 conda 环境
rem   （config/python_env.txt 的 kind=adopted），GUI 由 pythonw.exe 跑，
rem   pythonw.exe 里嵌的就是 Python 羽毛。
rem * 所以：把 pythonw.exe 复制成 SphereMotion.exe，再用 make_app_exe.py
rem   **把 app.ico 写进它的 PE 资源**。这样任务栏 / Alt-Tab / 任务管理器
rem   三处同时正确，不再依赖"系统会不会采纳窗口图标"。
rem
rem 失败不拦路：图标不好看可以忍，界面打不开不行。
rem 必须先 enable 延迟展开：`for` 块在执行前就把 %SM_DIR% 展开成空值，
rem 于是块内 set 之后再读它永远拿不到刚写的值（cmd 的经典坑）。
set "SM_DIR="
setlocal EnableDelayedExpansion
for %%I in ("%PY%") do (
    if exist "%%~dpIpythonw.exe" (
        set "SM_DIR=%%~dpI"
        if not exist "%%~dpISphereMotion.exe" (
            copy /y "%%~dpIpythonw.exe" "%%~dpISphereMotion.exe" >nul 2>nul
        )
    )
)
if defined SM_DIR if exist "!SM_DIR!SphereMotion.exe" (
    rem 只在图标还不是我们的、或 exe 比源 pythonw 旧时才跑（脚本自己会判）。
    "%PY%" "%~dp0apps\tools\make_app_exe.py" "!SM_DIR!pythonw.exe" "!SM_DIR!SphereMotion.exe" >nul 2>nul
    set "PYRUN=!SM_DIR!SphereMotion.exe"
)
if /i "%MODE%"=="guiw" (
    if not exist "!SM_DIR!SphereMotion.exe" (
        for %%I in ("%PY%") do (
            if exist "%%~dpIpythonw.exe" set "PYRUN=%%~dpIpythonw.exe"
        )
    )
)
endlocal & set "PYRUN=%PYRUN%"
if not exist "%PYRUN%" set "PYRUN=%PY%"
if not defined PYRUN set "PYRUN=%PY%"
rem 用控制台解释器 %PY% 探测 tkinter：SphereMotion.exe / pythonw.exe 没有 stderr，
rem 探测失败时会把真实异常吞掉，用户只能看到一句误导性的"没有 tkinter"。
"%PY%" -c "import tkinter, _tkinter" >nul 2>nul
if errorlevel 1 (
    rem 再跑一次不带 2>nul 的探测，把真实异常（缺 _tkinter.pyd / tcl DLL 等）打出来。
    echo       [诊断] tkinter 导入失败，原始报错如下：
    "%PY%" -c "import tkinter, _tkinter"
    echo.
    echo       这台机器没有可用的 tkinter，自动改用命令行界面。
    goto :ui_cli
)
rem 界面脚本固定在 apps/ 下（英文名）。以前靠 glob 扫根目录里"含 tkinter 的 .py"
rem 来猜哪个是 GUI —— 两个启动脚本搬进 apps/ 之后根目录没有 .py 了，那条路必然失效。
"%PYRUN%" apps\gui_main.py
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    rem 2026-12-01（B-244）：退出码 2 **不是**"启动器异常" ——
    rem `gui_main` 用它表示"已有实例在跑"（`apps/_gui_app.py` 的 run()）。
    rem 以前这里一律报"启动器异常退出"，用户完全看不出真实原因，
    rem 于是反复双击、以为是程序坏了。
    if "%RC%"=="2" (
        echo       已经有一个窗口在运行了（同一个程序只能开一个，否则两个进程抢相机）。
        echo       如果找不到它：看任务管理器里有没有 SphereMotion，或稍等它自己跳到前面。
    ) else (
        if "%RC%"=="3" (
            echo       没有拿到管理员权限，程序没有启动（这不是故障，是权限）。
            echo       想用普通权限调试：run.bat gui --no-elevate
        ) else (
            echo       启动器异常退出（返回码 %RC%）。请看上面的报错。
        )
    )
    if /i not "%MODE%"=="guiw" pause
)
exit /b %RC%

:ui_legacy
rem 经典单窗口界面已于 2026-11-20 废止（决策见 docs/决策记录.md）。
rem 保留这个参数只为给老用户一句明确解释，**不再启动任何程序**。
echo.
echo [已废止] 经典界面不再提供。
echo       新界面是唯一入口：直接运行 run.bat（它打开门厅 + 三个模式窗）。
rem 2026-12-01（B-244）：以前这里 `exit /b 0`，于是**脚本无法区分**
rem 「正常启动成功」与「你点的是已废止入口」—— 批处理里两者都是 0。
rem 用 4 表示"明确拒绝执行"，与 1（真失败）、3（提权被拒）互不混淆。
exit /b 4

:ui_cli
echo [3/3] 启动命令行界面 ...
"%PY%" apps\cli_main.py
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo       启动器异常退出（返回码 %RC%）。请看上面的报错。
    pause
)
exit /b %RC%

rem ---------- 直接执行某个步骤（命令行参数用）----------
:do_setup
set "DIRECT=apps\tools\cameras.py identify"
set "DTITLE=相机设置（逐个画面确认 左 / 右 / 无关）"
goto :direct

:do_check
set "DIRECT=apps\tools\cameras.py check"
set "DTITLE=相机检查（配置与当前设备有没有漂移）"
goto :direct

:do_precheck
set "DIRECT=apps\tools\check_stereo_setup.py %CAM% --cols 8 --rows 5 --square %SQUARE% --seconds 8"
set "DTITLE=标定前置检查（两路是否都看到棋盘）"
goto :direct

:do_calibrate
set "DIRECT=apps\calibrate_stereo.py %CAM% --cols 8 --rows 5 --square %SQUARE%"
set "DTITLE=双目标定（每个姿势停稳 1 秒）"
goto :direct

:do_verify
set "DIRECT=apps\verify_stereo.py --calib config/stereo_calibration %CAM% --cols 8 --rows 5 --square %SQUARE%"
set "DTITLE=标定复检（装置有没有被碰动）"
goto :direct

:do_run
set "DIRECT=apps\run_realtime.py --camera auto --method fusion --ball-diameter 0.22"
set "DTITLE=实时检测（窗口里按 q 或 ESC 结束）"
goto :direct

:do_diag
set "DIRECT=apps\tools\camera_quality.py %CAM% --together"
set "DTITLE=相机画质 / 链路诊断（先分清是带宽不足还是光学/曝光问题）"
goto :direct

:do_doctor
set "DIRECT=apps\tools\cameras.py doctor"
set "DTITLE=相机体检（隐私开关 / 后端 / 逐台能不能出图；只报告）"
goto :direct

:do_elevation_plan
rem 用法：run.bat elevation-plan <mode>   →  打印 `ELEVATE=yes` 或 `ELEVATE=no`
rem
rem ## 为什么要有它（2026-12-02 用户报"测试被安全策略阻挡、要手动确认"）
rem
rem 判据原本直接跑 `run.bat check` / `run.bat doctor` 来验"会不会申请提权" ——
rem 那会**真的弹 UAC**。测试的第一职责是**无人值守地失败**；需要人点一下
rem 才算过的动作不叫测试，叫手动检查清单。而这里要验的是**决策**
rem （"这个模式在名单里吗"），不是"真的把 UAC 弹到用户脸上"。
rem
rem 所以本子命令把决策单独暴露出来：不读 config、不探测 Python、不启动程序、
rem 不申请提权。判据直接读 `ELEVATE=` 一行，既快又不可能被安全策略拦。
rem
rem 它同时是**给用户看的**：有人问"为什么开相机就要管理员"，
rem `run.bat elevation-plan gui` 一眼就能回答。
set "SM_PLAN_MODE=%~2"
call :needs_elevation "%SM_PLAN_MODE%"
if errorlevel 1 (
    echo ELEVATE=yes
) else (
    echo ELEVATE=no
)
exit /b 0

:do_env
rem 只读：当前会用哪个 Python，以及它的版本/依赖。
rem
rem ## 为什么要有这个子命令（2026-12-01，B-244）
rem
rem 之前 **Python 探测有两份产地**：`run.bat` 自己的候选表，和
rem `native/launcher/main.go` 的 `pythonCandidates()`。两边候选集不一样
rem （Go 有 `ProgramData\anaconda3`、bat 没有；bat 多一行重复、还试 `python3`），
rem 于是同一台机器可能"exe 说没环境、bat 说找到了"。
rem
rem 现在 `launcher.exe` 改成**问这个子命令**，不再自己探测 —— 探测逻辑只有一份。
rem
rem 输出格式对机器友好（`KEY=VALUE` 一行一个），人也能直接看：
rem   PY=<解释器绝对路径>      找不到就不打印这一行
rem   VERSION=3.14.7           解释器版本（拿不到就 UNKNOWN）
rem   OPENCV=5.0.0  NUMPY=2.x  （同上）
rem   SOURCE=pointer|bundled|conda|path
rem
rem 找不到时打印 `PY=`（空值）并 **exit /b 1** —— 调用方靠这个区分
rem "没环境"与"有环境但版本旧"，不要只靠输出文本。
echo   [环境] 当前使用的 Python：
if defined PY (
    echo   PY=%PY%
) else (
    echo   PY=
)
echo   SOURCE=%PY_SOURCE%
if defined PY (
    "%PY%" -c "import sys;print('   VERSION='+sys.version.split()[0])" 2>nul || echo   VERSION=UNKNOWN
    "%PY%" -c "import cv2;print('   OPENCV='+cv2.__version__)" 2>nul || echo   OPENCV=UNKNOWN
    "%PY%" -c "import numpy;print('   NUMPY='+numpy.__version__)" 2>nul || echo   NUMPY=UNKNOWN
)
if not defined PY (
    echo   找不到能 import cv2+numpy 的 Python。
    echo   下一步：run.bat install（或 run.bat env --verbose 看试过哪些路径）
    exit /b 1
)
exit /b 0

:do_test
rem 回归测试统一走 apps\run_tests.py（项目里**唯一**跑全套测试的地方）。
rem   默认 fast：跳过"已知慢的"测试，只跑其余（名单来自 timings.json 的实测中位数，不写死）。
rem   当前跳过了哪些、各耗时多少：跑一次 apps\run_tests.py --list 看，别在这里写死数字。
rem   要全套：run.bat test full
rem 分层依据是 outputs\test_results\timings.json 里的**实测中位数**，不写死名单。
set "TIER=%~2"
if "%TIER%"=="" set "TIER=fast"
if /i "%TIER%"=="full" (
    set "DIRECT=apps\run_tests.py full"
    set "DTITLE=回归测试 · full（全部测试都跑，最慢的一档）"
) else if /i "%TIER%"=="unit" (
    set "DIRECT=tests\runner.py unit"
    set "DTITLE=回归测试 · unit（秒级纯单元测试层）"
) else if /i "%TIER%"=="pipeline" (
    set "DIRECT=tests\runner.py pipeline"
    set "DTITLE=回归测试 · pipeline（合成真值与标定重建管线层）"
) else if /i "%TIER%"=="gui" (
    set "DIRECT=tests\runner.py gui"
    set "DTITLE=回归测试 · gui（界面预算、布局与多语言交互层）"
) else if /i "%TIER%"=="contract" (
    set "DIRECT=tests\runner.py contract"
    set "DTITLE=回归测试 · contract（入口、权限、打包与门禁契约层）"
) else (
    set "DIRECT=apps\run_tests.py fast"
    set "DTITLE=回归测试 · fast（跳过已知慢的）"
)
goto :direct

:do_standards
rem 规范落差自查：文档引用 / 规范来源 / 派生事实计数 / 待办清单 / 文档事实 / 根目录 是否与磁盘一致。
set "DIRECT=apps\tools\check_standards.py"
set "DTITLE=规范落差自查（引用 / 来源 / 计数 / 待办 / 文档事实 / 根目录）"
goto :direct

:do_i18n_guard
rem 界面中文登记检查：新增中文没进词典/新系统就退出 1。
set "DIRECT=apps\tools\i18n_guard.py --check"
set "DTITLE=中文未纳入多语言系统检查"
goto :direct

:do_gate
rem 提交前的自动门（`.githooks/pre-push` 调它）：规范自查 + 中文登记 + 回归 fast（并行）。
rem
rem ⚠️ **这里绝不能 pause**：它是被 git 钩子**非交互**调用的，
rem    等输入就等于把 push 卡死，而且看起来像"卡住了"而不是"在等回车"。
rem 形状与 `:direct` 不同（连跑两条、不要标题横幅），所以单独写而不是 goto :direct。
echo [gate 1/3] 规范落差自查（引用 / 来源 / 计数 / 待办 / 文档事实 / 根目录）...
"%PY%" apps\tools\check_standards.py --quiet
rem 退出码 2 = 本环境没有 docs/（交付包 / 纯净包），规范自查明确跳过。
rem 它不是失败：gate 的最后一步 fast 回归仍会跑，但不能把"没有开发文档"
rem 报成"文档不一致"（2026-11-28 用户报"安装后找不到待办清单就出错"）。
if errorlevel 2 goto :gate_standards_skip
if errorlevel 1 goto :gate_fail
goto :gate_standards_done
:gate_standards_skip
echo [跳过] 本环境没有 docs/（交付包），规范自查跳过 —— 不算通过。
:gate_standards_done
echo.
echo [gate 2/3] 中文未纳入多语言系统检查（界面写入点）...
"%PY%" apps\tools\i18n_guard.py --check
if errorlevel 1 goto :gate_fail
echo.
echo [gate 3/3] 回归测试 fast（-j auto 并行；名单来自实测中位数，不写死）...
"%PY%" apps\run_tests.py fast -j auto
if errorlevel 1 goto :gate_fail
echo.
echo [gate] 通过。
exit /b 0

:gate_fail
echo.
echo [gate] 不通过 —— 已拦下。修完再推；确有急事用 `git push --no-verify`，
echo        并在提交信息里说明为什么跳过（别默认它就是"能用"）。
exit /b 1

:do_electron
echo [启动] Electron 实验界面原型 ...
rem WorkBuddy 等宿主会注入下面两个变量：不清掉的话 Electron 会
rem 退化成普通 Node 进程，或加载宿主 shim 后直接崩溃。
set "ELECTRON_RUN_AS_NODE="
set "NODE_OPTIONS="

rem 续跑标记只防止重复申请，High/System 令牌仍要通过实际检查。
set "SM_ELECTRON_CONTINUATION="
if /i "%~2"=="electron-elevated" set "SM_ELECTRON_CONTINUATION=1"
if /i "%MODE%"=="electron-elevated" set "SM_ELECTRON_CONTINUATION=1"
set "SM_WAIT_PID="
set "SM_HANDOFF_TICKET="

if not "%~3"=="" (
    if not defined SM_ELECTRON_CONTINUATION exit /b 3
    if /i not "%~3"=="--wait-electron-parent" exit /b 3
    if /i not "%~5"=="--handoff-ticket" exit /b 3
    if "%~4"=="" exit /b 3
    if "%~6"=="" exit /b 3
    if not "%~7"=="" exit /b 3
    set "SM_WAIT_PID=%~4"
    set "SM_HANDOFF_TICKET=%~6"
)
if not "%~2"=="" (
    if /i not "%~2"=="electron-elevated" if /i not "%~2"=="electron-skip-uac" exit /b 3
)
if not defined SM_ELECTRON_CONTINUATION (
    if /i "%~1"=="electron-skip-uac" goto :electron_launch
    if /i "%~2"=="electron-skip-uac" goto :electron_launch
)

set "SM_IS_HIGH="
for /f "tokens=*" %%L in ('whoami /groups ^| findstr /c:"S-1-16-12288" /c:"S-1-16-16384"') do set "SM_IS_HIGH=1"
if defined SM_ELECTRON_CONTINUATION (
    if not defined SM_IS_HIGH (
        echo   [失败] 管理员重启未拿到 High/System 令牌。
        exit /b 3
    )
    goto :electron_launch
)
if defined SM_IS_HIGH goto :electron_launch

echo   正在申请管理员权限启动 Electron...
set "SM_ELECTRON_BAT=%~f0"
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "Start-Process -FilePath $env:SM_ELECTRON_BAT -ArgumentList 'electron','electron-elevated' -Verb RunAs -WorkingDirectory (Split-Path -LiteralPath $env:SM_ELECTRON_BAT) -ErrorAction Stop"
if errorlevel 1 (
    echo   [失败] 管理员启动被取消或失败。
    echo          普通权限入口：run.bat electron-skip-uac
    exit /b 3
)
exit /b 0

:electron_launch

cd /d "%~dp0electron" || exit /b 3
set "DIST=node_modules\electron\dist"

if not exist "%DIST%\electron.exe" (
    if defined SM_HANDOFF_TICKET exit /b 3
    echo   首次运行：安装 Electron 依赖（约 200 MB），只装一次。
    where npm >nul 2>nul
    if errorlevel 1 (
        echo   [失败] 没找到 npm。先装 Node.js 20+： https://nodejs.org/
        pause
        cd /d "%~dp0"
        exit /b 1
    )
    call npm install --no-audit --no-fund
    if errorlevel 1 (
        echo   [失败] npm install 没成功，先看上面的报错。
        pause
        cd /d "%~dp0"
        exit /b 1
    )
)

rem 进程名 / 任务栏身份（2026-11-28）：Windows 用 exe 文件名当进程名。
rem 直接跑 electron.exe 时，任务管理器里是 "electron"、任务栏图标是 Electron 原子。
rem 用**硬链接**做一个 SphereMotion.exe：不额外占空间、Electron 升级后自动跟随；
rem 文件系统不支持硬链接（FAT/exFAT）时才退回一次性复制。
if not exist "%DIST%\SphereMotion.exe" (
    mklink /H "%DIST%\SphereMotion.exe" "%DIST%\electron.exe" >nul 2>nul
)
if not exist "%DIST%\SphereMotion.exe" (
    copy /y "%DIST%\electron.exe" "%DIST%\SphereMotion.exe" >nul
)

rem 两种都失败**也不拦路**：进程名会显示 electron，但界面必须能开
rem （2026-11-28：有测试在受限目录里跑这条分支，硬链接建不出来就直接退出，
rem  看起来就是"双击 run.bat electron 什么都不发生"）。能开 > 名字好看。
set "EL_EXE=%DIST%\electron.exe"
if exist "%DIST%\SphereMotion.exe" set "EL_EXE=%DIST%\SphereMotion.exe"
if not exist "%DIST%\SphereMotion.exe" (
    echo   [提示] 没能创建 SphereMotion.exe（进程名会显示 electron），仍用 electron.exe 启动。
)

if defined SM_HANDOFF_TICKET (
    if not exist "%EL_EXE%" exit /b 3
    if not exist "package.json" exit /b 3
    if not exist "src\main.js" exit /b 3
    if not exist "src\preload.js" exit /b 3
    if not exist "src\index.html" exit /b 3
    call :wait_electron_parent
    if errorlevel 1 (
        echo   [失败] 无法完成 Electron 管理员重启交接。
        exit /b 3
    )
)

rem 直接起 exe，不再经过 npm：npm 不在 PATH 时旧写法会"什么都不发生"。
rem 先尝试仓库内直接启动（主机允许时最快）；失败再走临时目录暂存回退。
"%EL_EXE%" . --no-sandbox
set "RC=%ERRORLEVEL%"
if "%RC%"=="0" goto :electron_done
rem 仓库目录带 Low Mandatory Level 时，electron.exe 会以 0x80000003 静默崩溃。
rem 不改任何 ACL：把 dist 同步到临时目录再启动（见 :electron_temp_launch）。
echo   [回退] 仓库内直接启动失败（返回码 %RC%），改用临时目录暂存副本启动 ...
call :electron_temp_launch
set "RC=%ERRORLEVEL%"

:electron_done
cd /d "%~dp0"
exit /b %RC%

:wait_electron_parent
rem 先通知旧实例启动前检查通过，再等它退出并释放单实例锁。
powershell -NoProfile -Command ^
  "$ErrorActionPreference = 'Stop'; $oldId = 0; if ($env:SM_WAIT_PID -notmatch '^[1-9][0-9]{0,9}$' -or -not [int]::TryParse($env:SM_WAIT_PID, [ref]$oldId) -or $env:SM_HANDOFF_TICKET -notmatch '^[0-9a-f]{32}$') { exit 3 }; $old = Get-Process -Id $oldId; $signal = [Threading.EventWaitHandle]::OpenExisting(('Local\SphereMotionRestart-' + $env:SM_HANDOFF_TICKET), [Security.AccessControl.EventWaitHandleRights]::Modify); try { if (-not $signal.Set()) { exit 3 } } finally { $signal.Dispose() }; Wait-Process -InputObject $old -Timeout 20 -ErrorAction Stop"
exit /b %ERRORLEVEL%

:electron_temp_launch
rem Low-IL 回退（不改主机 ACL）：把 electron\node_modules\electron\dist 同步到
rem 临时目录下的 SphereMotion-electron-dist，再以 --no-sandbox 启动暂存副本。
rem app 路径仍指向仓库 electron 目录，所以加载的还是本仓库 src/ 与 package.json。
rem 路径经环境变量传入，避免空格 / 引号问题；robocopy 退出码 0-7 都算成功。
set "SM_EL_SRC=%~dp0electron\%DIST%"
set "SM_EL_APP=%~dp0electron"
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ErrorActionPreference='Stop'; $src=$env:SM_EL_SRC; $dst=Join-Path $env:TEMP 'SphereMotion-electron-dist'; if (Get-Command robocopy -ErrorAction SilentlyContinue) { & robocopy $src $dst /E /NFL /NDL /NJH /NJS /NP /NS /NC | Out-Null; if ($LASTEXITCODE -ge 8) { throw 'robocopy failed' } } else { New-Item -ItemType Directory -Force -Path $dst | Out-Null; Copy-Item -LiteralPath (Join-Path $src '*') -Destination $dst -Recurse -Force }; $exe=Join-Path $dst 'SphereMotion.exe'; if (-not (Test-Path $exe)) { $exe=Join-Path $dst 'electron.exe' }; if (-not (Test-Path $exe)) { throw 'staged electron executable missing' }; & $exe $env:SM_EL_APP --no-sandbox; exit $LASTEXITCODE"
exit /b %ERRORLEVEL%

:direct
echo [3/3] %DTITLE%
echo.
"%PY%" %DIRECT%
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (
    echo 完成（返回码 0）。
) else (
    echo 结束（返回码 %RC%）。上面有原因。
)
pause
exit /b %RC%

rem ---------- 环境安装器（run.bat install / launcher.exe install）----------
:do_install
echo ============================================================
echo   一键环境安装器
echo ============================================================
echo.
echo   建隔离环境 / 复用现成环境，装齐依赖，并登记给所有启动入口。
echo   详细日志： logs\misc\
echo.
set "BOOT="
rem 引导解释器：已登记的 > PATH 里的 python > py launcher。
rem 它只要能跑标准库即可；真正装依赖的是它建出来的那个 .venv。
if exist "config\python_env.txt" (
    for /f "usebackq tokens=1,* delims==" %%A in ("config\python_env.txt") do (
        if "%%A"=="python" set "BOOT=%%B"
    )
)
if defined BOOT set "BOOT=%BOOT:/=\%"
if defined BOOT if not exist "%BOOT%" set "BOOT="
if not defined BOOT for /f "delims=" %%I in ('where python 2^>nul') do if not defined BOOT set "BOOT=%%I"
rem py launcher 可能指向很老的 Python（连本文件都解析不了），候选先验版本再收。
if not defined BOOT for /f "delims=" %%I in ('where py 2^>nul') do if not defined BOOT (
    "%%I" -c "import sys; assert sys.version_info>=(3,9)" >nul 2>nul
    if not errorlevel 1 set "BOOT=%%I"
)
if not defined BOOT (
    echo   [失败] 这台机器连一个能运行的 Python 都没有。
    echo          先装 Python 3.10+ ： https://www.python.org/downloads/
    echo.
    pause
    exit /b 1
)
echo   引导解释器：%BOOT%
echo.
rem install 之后的参数要**原样**转给 setup_env.py：install.bat 用 call 转来时引号还在，
rem 旧写法会把引号剥掉（带空格路径被拆成多个参数），而且只取前 4 个会静默丢参数。
rem 这里逐个 shift + 重新包引号：带空格路径不拆、参数数量不限、开关型参数也能过。
set "INSTALL_ARGS="
:collect_arg
shift
if "%~1"=="" goto :collect_done
set "INSTALL_ARGS=%INSTALL_ARGS% "%~1""
goto :collect_arg
:collect_done
"%BOOT%" apps\setup_env.py %INSTALL_ARGS%
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (
    echo   环境已就绪。双击 run.bat，或 install.bat 所在目录的启动入口即可。
) else (
    echo   安装未完成（返回码 %RC%）。请看上面的报错与 logs\misc\
)
echo.
pause
exit /b %RC%

rem ==========================================================================
rem  子过程
rem ==========================================================================
:probe
rem 这个候选存在、而且真的能 import cv2+numpy 吗？通过就定为 %PY%。
rem
rem 顺手记下**来源**（`run.bat env` 要打印它）：候选表里前 6 条是 conda 的
rem 固定位置，后面两条来自 PATH。判据用"路径里有没有 envs\myenv"区分 ——
rem 不另开一个参数，免得调用点各写一遍。
if defined PY exit /b 0
if not exist "%~1" exit /b 0
"%~1" -c "import cv2, numpy" >nul 2>nul
if errorlevel 1 exit /b 0
set "PY=%~1"
rem ⚠ 不用 `findstr ... && set A || set B`：`&&`/`||` 与块内展开的组合
rem 会误判（2026-12-01 在提权逃生门上刚踩过）。拆成两句都一样结果。
rem 管道左侧的路径务必加引号：路径含空格 / & / 括号时裸 echo 会把管道拆断。
set "PY_SOURCE=path"
echo "%~1" | findstr /i /c:"\envs\myenv\" >nul
if not errorlevel 1 set "PY_SOURCE=conda"
echo "%~1" | findstr /i /c:"\runtime\python\python.exe" >nul
if not errorlevel 1 set "PY_SOURCE=bundled"
exit /b 0

:probe_base
rem 退一步：只要这个候选能跑 python 就行（拿来 pip install）
if defined BASE exit /b 0
if not exist "%~1" exit /b 0
"%~1" -c "import sys" >nul 2>nul
if errorlevel 1 exit /b 0
set "BASE=%~1"
exit /b 0

rem ==========================================================================
rem 提权关口用的子过程（2026-12-01 用户裁决：提权是设计需要，不是缺陷）
rem
rem 为什么必须放在文件**最末**：`run.bat` 用 `goto` 分流，子过程要是不在
rem `exit /b` 之后，主流程会顺着往下"掉"进子过程里执行一遍。
rem ==========================================================================

:needs_elevation
rem 这个模式要不要管理员？要就 errorlevel=1，不要就是 0。
rem
rem 分类依据是"**会不会开相机**"，不是"重不重要"：
rem   * 要相机 → UAC 一次，换掉"相机打不开但不知道为什么"这类最难查的错；
rem   * 纯离线/纯文本（install / test / standards / gate / i18n-guard）→ 不提权。
rem     `install` 尤其不能提权：它可能往用户级 conda 里装包，
rem     提权装出来的环境归 Administrators，普通账户之后反而用不了。
rem
rem ⚠ `endlocal` 会把变量一起销毁，所以必须**先把答案抄到外面**再 endlocal。
setlocal EnableDelayedExpansion
set "M=%~1"
set "NEED="
for %%X in (gui guiw run setup check precheck calibrate verify diag doctor) do (
    if /i "!M!"=="%%X" set "NEED=1"
)
endlocal & set "SM_NEED=%NEED%"
if defined SM_NEED (exit /b 1) else (exit /b 0)

:ensure_elevated
rem 返回码契约（三态，2026-12-03 定死 —— 调用方按 `>= N` 先判 2 再判 1）：
rem   0 = 当前**已经是管理员**，调用方继续往下启动程序。
rem   2 = 不是管理员，但**已成功拉起 UAC 提权副本**，调用方直接 `exit /b 0`。
rem   1 = 不是管理员，且 UAC 被取消 / 被策略拦掉，调用方走 :elevation_failed。
rem
rem ## 为什么必须是三态（这是"打不开"的第二个根因）
rem
rem 以前"已提权"和"拉起副本成功"都返回 0，而调用点拿到 0 后**无条件退出**：
rem   * 已经是管理员（双击 launcher.exe，清单是 requireAdministrator）
rem     → 返回 0 → 退出 → 什么都没启动。
rem   * 普通权限提权成功 → 老代码返回 1 → 调用点误判成失败并 pause。
rem 两个方向都错，且症状都是"点了没反应"。
rem
rem ## 为什么 PowerShell 要包 try/catch
rem
rem `Start-Process` 失败是**非终止错误**：`$LASTEXITCODE` 仍是 0，
rem powershell.exe 的退出码也是 0（本机实测）。于是"用户点了否"会被
rem 认成"副本已拉起"，父进程安静退出、一个窗口都没有。
rem 所以显式 try/catch 后自己 `exit 1`，这是唯一可靠的判据。
rem
rem 标记用 `--elevated` 参数（而不是环境变量）：`Start-Process -Verb RunAs`
rem 会**继承**环境变量，子进程一看"已提权"就跳过检查，于是普通权限下
rem 永远进不了提权分支。参数不会被继承，所以可靠。
setlocal EnableDelayedExpansion
set "SM_HIGH="
for /f "tokens=*" %%L in ('whoami /groups ^| findstr /c:"S-1-16-12288"') do set "SM_HIGH=1"
if defined SM_HIGH (
    endlocal & exit /b 0
)
rem 构造 `-ArgumentList` 的元素。**空参数会让 PowerShell 直接报错**：
rem   -ArgumentList '','--elevated'  → "The argument is null or empty"
rem 于是提权副本一个都拉不起来（2026-12-02 用户报"launcher.exe 与 run.bat
rem 都打不开"的真因）。所以没有原始参数时只传标记本身。
set "SM_ELEV_LIST='--elevated'"
if defined SM_ORIG_ARGS set "SM_ELEV_LIST='!SM_ORIG_ARGS!','--elevated'"
endlocal & set "SM_ELEV_LIST=%SM_ELEV_LIST%"
echo.
echo   本程序需要管理员权限（相机 / 驱动 / 写盘都依赖它），正在申请...
echo   若取消，程序不会启动 —— 这不是错误，是没拿到权限。
echo   确实想用普通权限调试，运行：run.bat %MODE% --no-elevate
rem ⚠ 必须 `exit 1`（不是 `exit 0`）：Start-Process 的非终止错误不会改退出码。
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "try { Start-Process -FilePath '%~f0' -ArgumentList %SM_ELEV_LIST% -Verb RunAs -WorkingDirectory '%~dp0' -ErrorAction Stop } catch { exit 1 }"
if errorlevel 1 exit /b 1
rem 副本已经起来了（UAC 已同意）：父进程的任务到此为止。
exit /b 2

:elevation-cmd
rem 打印"提权时会执行的 PowerShell 命令"（**不执行**），供判据验参数合法性。
rem
rem 为什么要有它：`-ArgumentList '','--elevated'` 这种错误只有 PowerShell
rem 真的去绑定参数时才暴露，而"真的去绑"就意味着弹 UAC —— 判据不能这么做
rem （见 AGENTS.md §7.4）。所以把命令**原样打印**，判据拿它加 `-WhatIf`
rem 跑一遍：`-WhatIf` 会走完整的参数校验但**不启动任何进程**。
rem
rem 用法：run.bat elevation-cmd            → 模拟双击（无参数）
rem       run.bat elevation-cmd gui        → 模拟 `run.bat gui`
rem       run.bat elevation-cmd guiw       → 模拟 launcher.exe
set "SM_SIM_MODE=%~2"
set "SM_CMD_LIST='--elevated'"
if defined SM_SIM_MODE set "SM_CMD_LIST='%SM_SIM_MODE%','--elevated'"
echo PS:Start-Process -FilePath '%~f0' -ArgumentList %SM_CMD_LIST% -Verb RunAs -WorkingDirectory '%~dp0'
exit /b 0

:warn_not_elevated
rem 不是管理员就提示一句（**不拦**）。
rem
rem 为什么不拦：用户可能就是想用普通权限跑（`--no-elevate`），
rem 或者在没有 UAC 的自动化环境里。拦下来会让那些场景无法工作。
rem 但要**说出来** —— 否则相机打不开时，用户不会想到是权限。
if /i not "%SM_ELEVATED%"=="1" (
    setlocal EnableDelayedExpansion
    set "SM_HIGH="
    for /f "tokens=*" %%L in ('whoami /groups ^| findstr /c:"S-1-16-12288"') do set "SM_HIGH=1"
    if not defined SM_HIGH (
        echo   [提示] 当前是**普通权限**。相机/驱动/写盘可能需要管理员，
        echo          若出现「打不开 / 被占用 / 拒绝访问」，先用管理员重开。
    )
    endlocal
)
exit /b 0

:elevation_failed
rem 提权没成功（用户点了「否」或 UAC 被策略拦掉）。
rem
rem 用 3 而不是 1：调用方（`launcher.exe` / 门厅）要能区分
rem   「用户主动拒绝提权」与「程序本身出错」—— 前者不该报"程序坏了"。
echo.
echo   [未启动] 没有拿到管理员权限，程序没有运行。
echo             这不是错误：本程序需要管理员（相机/驱动/写盘）。
echo             想用普通权限调试：run.bat %MODE% --no-elevate
if /i not "%MODE%"=="guiw" pause
exit /b 3
