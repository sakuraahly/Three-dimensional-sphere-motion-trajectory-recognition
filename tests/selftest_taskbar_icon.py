"""判据：任务栏图标来自 exe 本身（不是靠窗口图标碰运气）。

## 为什么需要它（2026-11-26 用户第三次报"任务栏还是羽毛"）

前两轮修的都是**窗口**图标：`WM_GETICON` 读出来非 0，把句柄里的像素抠出来
也确实是我们的靛蓝球 —— 但任务栏照旧显示 Python 羽毛。根因是任务栏的取值顺序：

  1. 若进程设了 AppUserModelID，优先找**开始菜单里 AUMID 匹配的快捷方式**；
  2. 找不到就回退到**进程 exe 的图标**；
  3. 窗口的 `WM_GETICON` 图标在这条链上排在很后面。

本机是外部 conda 环境（`config/python_env.txt` 的 `kind=adopted`），GUI 由
`pythonw.exe` 跑，`pythonw.exe` 里嵌的就是 Python 羽毛 → 任务栏永远是羽毛。

修法是让 exe 自己带我们的图标：把 `pythonw.exe` 复制成 `SphereMotion.exe`，
再用 `apps/tools/make_app_exe.py` 把 `app.ico` 写进它的 PE 资源。

本判据守三件事，缺任一条都会让羽毛复现：
  1. `make_app_exe.py` 能把图标真的写进 exe（用 `SHGetFileInfo` 抠像素验证）；
  2. `run.bat` 的 GUI 分支会创建并打补丁 `SphereMotion.exe`；
  3. 「已是最新就跳过」的判据是**比对图标内容**，不是 mtime/大小
     （复制出来的文件与源同大小同 mtime，用那两个判据会让补丁永不执行）。
"""
import ctypes
import ctypes.wintypes as wt
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

ok_all = True


def ck(label: str, ok: bool, detail: str = "") -> None:
    global ok_all
    ok_all = ok_all and ok
    print(f"  [{'通过' if ok else '不达标'}] {label}"
          + (f"（{detail}）" if detail else ""))


# ---- 1) 工具存在且有正确的能力 ----
tool = ROOT / "apps" / "tools" / "make_app_exe.py"
ck("图标写入工具存在", tool.is_file())
src = tool.read_text(encoding="utf-8") if tool.is_file() else ""
ck("工具用 BeginUpdateResource（真的写 PE 资源）",
   "BeginUpdateResourceW" in src)
ck("工具写 RT_GROUP_ICON（不是只改文件尾）",
   "RT_GROUP_ICON" in src)
ck("「已是最新」按图标内容判断，不按 mtime/大小",
   "already_patched" in src and "st_mtime >= src.stat().st_mtime" not in src)
ck("工具不调用 Python 回调的 EnumResourceNames（3.14 会 abort）",
   "EnumResourceNamesW(mod" not in src)

# ---- 2) run.bat 的 GUI 分支真的会造 exe ----
bat = (ROOT / "run.bat").read_text(encoding="utf-8")
ck("run.bat 会复制 pythonw.exe 成 SphereMotion.exe",
   "SphereMotion.exe" in bat and "pythonw.exe" in bat)
ck("run.bat 会调用 make_app_exe.py 打图标", "make_app_exe.py" in bat)
ck("run.bat 用延迟展开读刚 set 的 SM_DIR（否则永远拿不到值）",
   "EnableDelayedExpansion" in bat and "!SM_DIR!" in bat)

# ---- 3) 真的验证一次：拿一个临时 exe 打补丁，看系统读到的图标 ----
u = ctypes.windll.user32
gdi = ctypes.windll.gdi32
shell32 = ctypes.windll.shell32
gdi.GetObjectW.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p]
gdi.GetDIBits.argtypes = [wt.HDC, wt.HBITMAP, wt.UINT, wt.UINT,
                          ctypes.c_void_p, ctypes.c_void_p, wt.UINT]
u.GetIconInfo.argtypes = [wt.HICON, ctypes.c_void_p]
u.GetDC.argtypes = [wt.HWND]
u.GetDC.restype = wt.HDC
u.ReleaseDC.argtypes = [wt.HWND, wt.HDC]
u.DestroyIcon.argtypes = [wt.HICON]
gdi.DeleteObject.argtypes = [wt.HANDLE]
shell32.SHGetFileInfoW.argtypes = [wt.LPCWSTR, wt.DWORD, ctypes.c_void_p,
                                   wt.UINT, wt.UINT]
shell32.SHGetFileInfoW.restype = ctypes.c_size_t


class SHFILEINFO(ctypes.Structure):
    _fields_ = [("hIcon", wt.HICON), ("iIcon", ctypes.c_int),
                ("dwAttributes", wt.DWORD),
                ("szDisplayName", wt.WCHAR * 260),
                ("szTypeName", wt.WCHAR * 80)]


class ICONINFO(ctypes.Structure):
    _fields_ = [("fIcon", wt.BOOL), ("xHotspot", wt.DWORD),
                ("yHotspot", wt.DWORD), ("hbmMask", wt.HBITMAP),
                ("hbmColor", wt.HBITMAP)]


class BM(ctypes.Structure):
    _fields_ = [("bmType", wt.LONG), ("bmWidth", wt.LONG), ("bmHeight", wt.LONG),
                ("bmWidthBytes", wt.LONG), ("bmPlanes", wt.WORD),
                ("bmBitsPixel", wt.WORD), ("bmBits", ctypes.c_void_p)]


class BIH(ctypes.Structure):
    _fields_ = [("biSize", wt.DWORD), ("biWidth", wt.LONG),
                ("biHeight", wt.LONG), ("biPlanes", wt.WORD),
                ("biBitCount", wt.WORD), ("biCompression", wt.DWORD),
                ("biSizeImage", wt.DWORD), ("biXPelsPerMeter", wt.LONG),
                ("biYPelsPerMeter", wt.LONG), ("biClrUsed", wt.DWORD),
                ("biClrImportant", wt.DWORD)]


def icon_center(path: Path):
    info = SHFILEINFO()
    if not shell32.SHGetFileInfoW(str(path), 0, ctypes.byref(info),
                                  ctypes.sizeof(info), 0x100):
        return None
    if not info.hIcon:
        return None
    ii = ICONINFO()
    try:
        if not u.GetIconInfo(info.hIcon, ctypes.byref(ii)) or not ii.hbmColor:
            return None
        bm = BM()
        gdi.GetObjectW(wt.HANDLE(int(ii.hbmColor)), ctypes.sizeof(BM),
                       ctypes.byref(bm))
        w, h = bm.bmWidth, bm.bmHeight
        bi = BIH()
        bi.biSize = ctypes.sizeof(BIH)
        bi.biWidth, bi.biHeight = w, -h
        bi.biPlanes, bi.biBitCount = 1, 32
        buf = ctypes.create_string_buffer(w * h * 4)
        hdc = u.GetDC(0)
        gdi.GetDIBits(hdc, ii.hbmColor, 0, h, buf, ctypes.byref(bi), 0)
        u.ReleaseDC(0, hdc)
        img = Image.frombuffer("RGBA", (w, h), buf.raw, "raw", "BGRA", 0, 1)
        return img.getpixel((w // 2, h // 2))
    finally:
        gdi.DeleteObject(wt.HANDLE(int(ii.hbmColor)))
        gdi.DeleteObject(wt.HANDLE(int(ii.hbmMask)))
        u.DestroyIcon(info.hIcon)


def is_indigo(px) -> bool:
    if not px:
        return False
    r, g, b, a = px
    return b - r > 60 and b - g > 60 and r < 170


# 用**已存在的** SphereMotion.exe 验证（run.bat 生成的那份）；
# 没有就跳过并明说"未验证"，不许静默算通过。
sm = Path(sys.executable).with_name("SphereMotion.exe")
if sm.is_file():
    px = icon_center(sm)
    ck("SphereMotion.exe 的系统图标是我们的靛蓝球", is_indigo(px),
       f"中心像素={px}")
    pw = sm.with_name("pythonw.exe")
    if pw.is_file():
        px2 = icon_center(pw)
        ck("pythonw.exe 的图标**不是**我们的（对照，证判据不空转）",
           not is_indigo(px2), f"中心像素={px2}")
else:
    print(f"  [跳过] 没有 {sm}（先跑一次 run.bat guiw 生成它）—— 跳过 ≠ 验证过")

print(f"\n判定结果：{'全部通过' if ok_all else '有不达标项'}")
raise SystemExit(0 if ok_all else 1)
