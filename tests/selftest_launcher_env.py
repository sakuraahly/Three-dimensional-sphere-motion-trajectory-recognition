"""判据：Python 探测只有一份产地 + 启动器失败语义（B-244）。

## 为什么需要它

`run.bat` 与 `native/launcher/main.go` 曾经**各写一份** Python 候选表，
而且已经不一致了：Go 有 `ProgramData\\anaconda3`、bat 没有；
bat 多一行重复、还试 `python3`。同一台机器于是可能
「exe 说没环境、双击 run.bat 却启动成功」—— 用户无法判断该信谁。

现在唯一的产地是 `run.bat env`：它先看安装器登记的指针、再按 conda 位置、
最后看 PATH，每个候选都真跑一次 `import cv2, numpy`。
`launcher.exe` 只读它的 `PY=<路径>` 结论。

## 本判据守什么

1. `run.bat env` 真的存在，且输出 `PY=` / `SOURCE=` / `VERSION=`（机器可读）；
2. `run.bat` 的候选表**没有重复行**（以前有），且含 `ProgramData\\anaconda3`；
3. `main.go` **不再有** `pythonCandidates` / `probe`（两份产地已删）；
4. `main.go` 的 `findPython` 改成调 `run.bat env`；
5. 失败语义：`legacy` 返回 4（不是 0）、`gui` 的 rc=2 有专门说明。
"""
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

ok_all = True
checks: list[tuple[str, bool]] = []


def ck(label: str, ok: bool, detail: str = "") -> None:
    global ok_all
    checks.append((label, ok))
    ok_all = ok_all and ok
    print(f"  [{'通过' if ok else '不达标'}] {label}"
          + (f"（{detail}）" if detail else ""))


BAT = ROOT / "run.bat"
GO = ROOT / "native" / "launcher" / "main.go"

if sys.platform != "win32":
    print("[跳过] 非 Windows（跳过 ≠ 验证过）")
    print("判定结果：全部通过（本机不适用）")
    raise SystemExit(0)

# ----------------------------------------------------------------------
print("----- 1. `run.bat env` 可用且机器可读 -----")
r = subprocess.run(["cmd", "/c", str(BAT), "env"], cwd=str(ROOT),
                   capture_output=True, text=True, encoding="utf-8",
                   errors="replace", timeout=120, stdin=subprocess.DEVNULL)
out = (r.stdout or "") + (r.stderr or "")
ck("env 退出码 0", r.returncode == 0, f"rc={r.returncode}")
ck("输出含 PY=<路径>", "PY=" in out and "python.exe" in out.lower())
ck("输出含 SOURCE=（机器可辨来源）", "SOURCE=" in out)
ck("输出含 VERSION=", "VERSION=" in out)
ck("输出含 OPENCV=（依赖也报了）", "OPENCV=" in out)

# ----------------------------------------------------------------------
print("\n----- 2. 候选表唯一且无重复 -----")
src = BAT.read_text(encoding="utf-8")
cands = [ln.strip() for ln in src.splitlines()
         if ln.strip().startswith("call :probe \"")]
ck("候选表非空", len(cands) >= 5, f"{len(cands)} 条")
ck("没有重复候选（以前有一模一样的两行）",
   len(cands) == len(set(cands)),
   str([x for x in cands if cands.count(x) > 1][:2]))
ck("含 ProgramData\\anaconda3（以前只有 Go 侧有）",
   any("ProgramData" in c and "anaconda3" in c for c in cands))
ck("候选表注释标明它是唯一产地",
   "候选表是**唯一产地**" in src or "唯一产地" in src)

# ----------------------------------------------------------------------
print("\n----- 3. Go 侧不再有第二份探测 -----")
go = GO.read_text(encoding="utf-8")
ck("`pythonCandidates` 已删除（否则又是一份产地）",
   "func pythonCandidates" not in go)
ck("`probe()` 已删除（重复了 bat 的 import cv2 判定）",
   "func probe(" not in go)
ck("findPython 调 `run.bat env`",
   '"env"' in go and '"cmd", "/c", bat' in go)
ck("findPython 解析 `PY=` 行", 'HasPrefix(line, "PY=")' in go)
worker = go.split("func guiWorker(", 1)[-1].split("\nfunc ", 1)[0]
fast = worker.split("py, _ := findPython(root)", 1)[0]
ck("guiWorker 指针快路径直接启动 GUI", "pointerPython(root)" in fast
   and "exec.Command(guiPython(py), script)" in fast
   and "c.Start()" in fast and "run.bat" not in fast)
app_source = (ROOT / "apps/_gui_app.py").read_text(encoding="utf-8")
import ast
app_tree = ast.parse(app_source)
eager_stereo = [node for node in app_tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
                and ((isinstance(node, ast.ImportFrom) and
                      (node.module == "stereo" or (node.module or "").startswith("stereo.")))
                     or (isinstance(node, ast.Import) and
                         any(alias.name == "stereo" or alias.name.startswith("stereo.")
                             for alias in node.names)))]
ck("App 顶层不急切导入 stereo", not eager_stereo)

# ----------------------------------------------------------------------
print("\n----- 4. 失败语义不再被抹平 -----")
ck("legacy 返回 4（不是 0：否则分不清成功与已废止）",
   "exit /b 4" in src)
ck("gui 的 rc=2 有专门说明（单实例冲突不是'异常退出'）",
   '已经有一个窗口在运行了' in src)
ck("gui 的 rc=3 有专门说明（提权被拒不是故障）",
   "没有拿到管理员权限，程序没有启动" in src)

# ----------------------------------------------------------------------
print("\n----- 5. 登记过的环境坏了不再静默 -----")
ck("指针失效时给出警告（以前静默跳过）",
   "登记的 Python 跑不起来" in src)
ck("警告里给了可执行下一步（run.bat install）",
   "run.bat install（会重新登记）" in src)

# ----------------------------------------------------------------------
print("\n----- 6. 日志位置在主路径可见 -----")
ck("gui 分支提示日志位置", "日志： logs\\" in src or "日志： logs/" in src)
ck("guiw（双击）不打印（无终端）",
   'if /i not "%MODE%"=="guiw"' in src)

# ----------------------------------------------------------------------
print("\n----- 7. Ready 握手 helper 能触发真实命名事件 -----")
import ctypes  # noqa: E402
import re  # noqa: E402

from apps import _gui_run_mode  # noqa: E402

kernel = ctypes.windll.kernel32
ready_var = _gui_run_mode.SPLASH_EVENT_VAR
saved_ready = os.environ.get(ready_var)
ev_name = "Local\\SelftestReadyEvent_%d" % os.getpid()
h = kernel.CreateEventW(None, True, False, ev_name)
ck("创建真实命名事件成功", h != 0)
if h:
    kernel.ResetEvent(h)
    ck("事件初始未触发（wait 返回 258）",
       kernel.WaitForSingleObject(h, 0) == 258)
    os.environ[ready_var] = ev_name
    _gui_run_mode.signal_splash_ready()
    ck("helper 调用后事件变为 signaled（wait 返回 0）",
       kernel.WaitForSingleObject(h, 0) == 0)
    _gui_run_mode.signal_splash_ready()
    ck("重复调用幂等、不报错", kernel.WaitForSingleObject(h, 0) == 0)
    os.environ[ready_var] = "Local\\NoSuchEvent_%d" % os.getpid()
    _gui_run_mode.signal_splash_ready()
    ck("事件名不存在时静默忽略", True)
    os.environ.pop(ready_var, None)
    _gui_run_mode.signal_splash_ready()
    ck("无事件名时静默返回", True)
    kernel.CloseHandle(h)
if saved_ready is None:
    os.environ.pop(ready_var, None)
else:
    os.environ[ready_var] = saved_ready

# ----------------------------------------------------------------------
print("\n----- 8. 真实 launcher 启动动画 + 握手干净退出 -----")
# 静态约束：动画只在无参路径，且子进程不闪控制台。
ck("无参路径才走启动动画", "launchWithSplash(root)" in go)
ck("dry-run 在动画之前返回（不弹窗）",
   'args[0] == "--dry-run"' in go)
ck("带参数路径在动画之前返回", "if len(args) > 0" in go)
ck("cmd 子进程 CREATE_NO_WINDOW 防黑框", "0x08000000" in go)
ck("主线程 LockOSThread 保证消息投递", "runtime.LockOSThread()" in go)

# 防假通过：静态守住真正会让动画窗「不显示 / 不刷新」的两处 GDI 缺陷。
sp = (GO.parent / "splash_windows.go").read_text(encoding="utf-8")
ck("SRCCOPY 用完整 DWORD 常量 0x00CC0020（截断值会让 BitBlt 画不出内容）",
   re.search(r"srcCopy\s*=\s*0x00CC0020\b", sp) is not None
   and re.search(r"srcCopy\s*=\s*0x00CC(?![0-9A-Fa-f])", sp) is None)


def _case_block(src: str, case_name: str) -> str:
    """取 switch 里某个 case 到下一个 case 之间的正文（含 case 行）。"""
    m = re.search(r"case %s:(.*?)(?=case \w+:|\n\t\})" % case_name, src, re.S)
    return m.group(0) if m else ""


paint_block = _case_block(sp, "wmPaint")
ck("wmPaint 每次重绘先 render() 再 BitBlt（不是只拷贝静态旧帧）",
   "activeSplash.render()" in paint_block
   and "bitBlt.Call" in paint_block
   and paint_block.index("activeSplash.render()") < paint_block.index("bitBlt.Call"),
   f"块长 {len(paint_block)}")
stage_block = _case_block(sp, "wmAppStage")
ck("wmAppStage 在主 UI 线程按消息更新 stage（后台不直接写）",
   "activeSplash.stage = int(wParam)" in stage_block
   and "s.stage = id" not in sp,
   f"块长 {len(stage_block)}")

# 防纳秒/毫秒频闪回归：elapsed 是 time.Duration（纳秒），
# 周期若写成 `elapsed%1400` 会每 1.4 微秒绕回一次（714kHz），光束逐帧狂抖。
ck("splash 进度条不再用 elapsed%1400（纳秒取模=714kHz 频闪）",
   "elapsed%1400" not in sp and "elapsed % 1400" not in sp)
ck("barCycle 用 time.Millisecond 周期且 elapsed%barCycle 取模",
   re.search(r"barCycle\s*=\s*\d+\s*\*\s*time\.Millisecond", sp) is not None
   and "elapsed%barCycle" in sp)

# GDI 生命周期：位图仍被 memDC 选中时 DeleteObject 会失败（返回 0），
# 必须在 dispose 里先把 memDC 原来的位图选回去，再删位图、最后删 DC。
dispose_block = sp.split("func (s *splash) dispose()", 1)[-1].split("\nfunc ", 1)[0]
ck("dispose 先选回原始位图再删 memBmp（选中的位图删不掉）",
   "oldBmp, _, _ := selectObject.Call(memDC, memBmp)" in sp
   and "selectObject.Call(s.memDC, s.oldBmp)" in dispose_block
   and dispose_block.index("selectObject.Call(s.memDC, s.oldBmp)")
   < dispose_block.index("deleteObject.Call(s.memBmp)"))
ck("窗口 DC 与内存 DC 都被释放（ReleaseDC / DeleteDC 都在）",
   "releaseDC.Call(hwnd, dc)" in sp
   and "deleteDC.Call(s.memDC)" in dispose_block
   and "destroyWindow.Call(hwnd)" in sp)

# 真·launcher.exe 必须带管理员清单（与上面的 asInvoker 测试 exe 正好相反）。
shipped_exe = ROOT / "launcher.exe"
ck("根目录 launcher.exe 存在", shipped_exe.exists())
if shipped_exe.exists():
    ck("launcher.exe 含 requireAdministrator 清单（真机提权生效）",
       b"requireAdministrator" in shipped_exe.read_bytes())


def _splash_pixels(hwnd: int) -> tuple[int, int, int]:
    """把启动窗实时绘进兼容位图并读回三个采样点；HDC/HBITMAP 全释放。"""
    from ctypes import wintypes  # noqa: E402

    u32, g32 = ctypes.windll.user32, ctypes.windll.gdi32

    u32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    u32.GetWindowRect.restype = wintypes.BOOL
    u32.InvalidateRect.argtypes = [wintypes.HWND, ctypes.c_void_p, wintypes.BOOL]
    u32.InvalidateRect.restype = wintypes.BOOL
    u32.UpdateWindow.argtypes = [wintypes.HWND]
    u32.UpdateWindow.restype = wintypes.BOOL
    u32.GetWindowDC.argtypes = [wintypes.HWND]
    u32.GetWindowDC.restype = wintypes.HDC
    u32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    u32.ReleaseDC.restype = ctypes.c_int
    u32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    u32.PrintWindow.restype = wintypes.BOOL
    g32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    g32.CreateCompatibleDC.restype = wintypes.HDC
    g32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    g32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    g32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    g32.SelectObject.restype = wintypes.HGDIOBJ
    g32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    g32.DeleteObject.restype = wintypes.BOOL
    g32.DeleteDC.argtypes = [wintypes.HDC]
    g32.DeleteDC.restype = wintypes.BOOL
    g32.GetPixel.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    g32.GetPixel.restype = wintypes.COLORREF

    rect = wintypes.RECT()
    if not u32.GetWindowRect(hwnd, ctypes.byref(rect)):
        raise OSError("GetWindowRect 失败")
    w, h = rect.right - rect.left, rect.bottom - rect.top
    if w < 440 or h < 230:
        raise OSError(f"启动窗尺寸异常 {w}x{h}")

    # 同步触发一次 WM_PAINT：render() 产出新帧并 BitBlt 到窗口，再读回。
    u32.InvalidateRect(hwnd, None, True)
    u32.UpdateWindow(hwnd)

    hdc_win = u32.GetWindowDC(hwnd)
    if not hdc_win:
        raise OSError("GetWindowDC 失败")
    hdc_mem = hbmp = old = 0
    try:
        hdc_mem = g32.CreateCompatibleDC(hdc_win)
        hbmp = g32.CreateCompatibleBitmap(hdc_win, w, h)
        if not hdc_mem or not hbmp:
            raise OSError("兼容 DC / 位图创建失败")
        old = g32.SelectObject(hdc_mem, hbmp)
        if not u32.PrintWindow(hwnd, hdc_mem, 0):
            raise OSError("PrintWindow 失败")
        return tuple(g32.GetPixel(hdc_mem, x, y)
                     for x, y in ((12, 12), (220, 20), (220, 220)))
    finally:
        if old:
            g32.SelectObject(hdc_mem, old)
        if hbmp:
            g32.DeleteObject(hbmp)
        if hdc_mem:
            g32.DeleteDC(hdc_mem)
        u32.ReleaseDC(hwnd, hdc_win)


# 构建无 manifest 的 asInvoker 测试 exe（规避 UAC），放到根目录让 rootDir 解析。
test_exe_name = "selftest_splash.exe"
root_exe = ROOT / test_exe_name
build_dir = Path(tempfile.mkdtemp(prefix="selftest_splash_"))
launcher_proc = None
try:
    go_bin = shutil.which("go") or r"C:\Program Files\Go\bin\go.exe"
    for name in ("main.go", "splash_windows.go", "go.mod"):
        shutil.copy2(GO.parent / name, build_dir / name)
    built = subprocess.run(
        [go_bin, "build", "-ldflags=-s -w -H windowsgui",
         "-o", str(root_exe), "."],
        cwd=str(build_dir), capture_output=True, text=True,
        env={**os.environ, "CGO_ENABLED": "0"}, timeout=120)
    ck("asInvoker 测试 exe 构建成功", built.returncode == 0 and root_exe.exists(),
       built.stderr.strip()[:120])

    if root_exe.exists():
        # 确认无 requireAdministrator（否则会弹 UAC）。
        exe_bytes = root_exe.read_bytes()
        ck("测试 exe 无 requireAdministrator 清单",
           b"requireAdministrator" not in exe_bytes)

        # 清掉可能残留的 GUI（释放单实例锁）。
        subprocess.run("taskkill /IM SphereMotion.exe /F", shell=True,
                       capture_output=True)
        time.sleep(0.6)

        child_env = {k2: v2 for k2, v2 in os.environ.items()}
        child_env.pop("SM_SPLASH_READY_EVENT", None)
        child_env["SM_RUN_MODE"] = "user"
        child_env["SM_NO_ELEVATE"] = "1"

        t0 = time.perf_counter()
        launcher_proc = subprocess.Popen(
            [str(root_exe)], cwd=str(ROOT), env=child_env,
            creationflags=0x08000000)

        splash_seen_ms = None
        deadline = time.perf_counter() + 6
        while time.perf_counter() < deadline:
            if ctypes.windll.user32.FindWindowW("SphereMotionSplash", None):
                splash_seen_ms = int((time.perf_counter() - t0) * 1000)
                break
            time.sleep(0.005)
        ck("启动动画窗在短时间内显现", splash_seen_ms is not None,
            f"{splash_seen_ms}ms")

        # 真机像素：PrintWindow 把启动窗实时绘进兼容位图，实证 BitBlt + render() 真把画面画出来了。
        u32 = ctypes.windll.user32
        u32.FindWindowW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p]
        u32.FindWindowW.restype = ctypes.c_void_p
        splash_hwnd = u32.FindWindowW("SphereMotionSplash", None)
        if not splash_hwnd:
            ck("真机像素断言（PrintWindow 读回启动窗底色）", False, "启动窗已消失")
        else:
            try:
                px = _splash_pixels(splash_hwnd)
                exp_header = 17 | (23 << 8) | (37 << 16)  # rgb(17, 23, 37)
                exp_base = 13 | (17 << 8) | (28 << 16)    # rgb(13, 17, 28)
                ck("标题栏像素 = rgb(17,23,37)（真机绘制、非全黑）",
                   px[0] == exp_header and px[1] == exp_header and px[0] != 0,
                   f"got #{px[0]:06X}/#{px[1]:06X}")
                ck("底色像素 = rgb(13,17,28)（真机绘制、非全黑）",
                   px[2] == exp_base and px[2] != 0,
                   f"got #{px[2]:06X}")
            except Exception as e:
                ck("真机像素断言（PrintWindow 读回启动窗底色）", False, repr(e)[:120])

        exited = launcher_proc.wait(timeout=20)
        launcher_proc = None
        ck("launcher 握手后干净退出（退出码 0）", exited == 0, f"rc={exited}")
        residual = subprocess.run(
            "tasklist /FI \"IMAGENAME eq %s\"" % test_exe_name,
            shell=True, capture_output=True, text=True)
        ck("无残留 launcher 进程", test_exe_name not in residual.stdout)
finally:
    if launcher_proc is not None:
        launcher_proc.kill()
    subprocess.run("taskkill /IM SphereMotion.exe /F", shell=True,
                   capture_output=True)
    root_exe.unlink(missing_ok=True)
    shutil.rmtree(build_dir, ignore_errors=True)

print(f"\n共 {len(checks)} 项，不达标 {len(checks) - sum(1 for _, o in checks if o)} 项")
print(f"判定结果：{'全部通过' if ok_all else '有不达标项'}")
raise SystemExit(0 if ok_all else 1)
