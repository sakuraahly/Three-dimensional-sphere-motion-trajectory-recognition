@echo off
chcp 65001 >nul
rem ==========================================================================
rem  编译根目录的「launcher.exe」—— 原生 Windows GUI 启动器，双击无黑框
rem
rem  源码 main.go / 图标 icon.ico + icon.rc
rem  需要 Go（go build）；有 windres（msys64/mingw64）才嵌图标，没有也能编译。
rem  产物不入库（编译产物、平台相关），源码入库，随时可重建。
rem ==========================================================================
setlocal EnableExtensions
cd /d "%~dp0"

where go >nul 2>nul
if errorlevel 1 (
    echo [失败] 没找到 Go 编译器。装好 Go 后重新双击本文件： https://go.dev/dl/
    if not defined CI pause
    exit /b 1
)

set "HAS_ICON="
if exist "icon.ico" if exist "icon.rc" (
    where windres >nul 2>nul
    if not errorlevel 1 (
        windres -i icon.rc -o icon.syso -O coff
        if errorlevel 1 (
            rem 某些 MSYS 安装的 gcc 预处理器损坏；这份 rc 无宏，可直接读取。
            windres --preprocessor "cmd.exe /c type" -i icon.rc -o icon.syso -O coff
        )
        if not errorlevel 1 (
            set "HAS_ICON=1"
        ) else (
            echo [失败] 图标和管理员清单资源编译失败，不能生成降级启动器。
            exit /b 1
        )
    ) else (
        echo [失败] 没找到 windres，不能生成带管理员清单的启动器。
        exit /b 1
    )
)

set "CGO_ENABLED=0"
go build -ldflags="-s -w -H windowsgui" -o "..\..\launcher.exe" .
if errorlevel 1 (
    echo [失败] 编译失败，请看上面的报错。
    if not defined CI pause
    exit /b 1
)

echo.
echo   已生成： ..\..\launcher.exe
if defined HAS_ICON (echo   图标：   已嵌入) else (echo   图标：   未嵌入)
echo.
echo   双击根目录的 launcher.exe 即可打开图形界面；
echo   带参数时（如 launcher.exe test）原样转给 run.bat。
echo.
if not defined CI pause
