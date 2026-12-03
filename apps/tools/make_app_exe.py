"""把一个 exe 的图标换成我们自己的（纯 stdlib，用 Win32 资源 API）。

## 为什么必须动 exe 图标（2026-11-26 用户第二次报"任务栏图标还是羽毛"）

此前的修法只保证了**窗口**图标正确 —— 我实测把窗口的 `WM_GETICON` 句柄里的
像素抠出来，中心是 `RGB(130,139,245)`，就是我们的靛蓝球。但任务栏**仍然**显示
Python 羽毛，原因是任务栏在两种情况下会回落到**进程 exe 的图标**：

1. 设了 AppUserModelID 但开始菜单里没有匹配该 AUMID 的快捷方式；
2. 某些合成/缩略图路径直接取 `GetClassLongPtr(hwnd, GCLP_HICON)` 或 exe 图标。

而 GUI 是由 `pythonw.exe` 跑的（本机是外部 conda 环境 `kind=adopted`，没有
安装包生成的 `SphereMotion.exe`），`pythonw.exe` 里嵌的就是 Python 羽毛。

所以：把 `pythonw.exe` 复制成 `SphereMotion.exe`，再**把 app.ico 写进它的
PE 资源**。这样 exe 自己就带着我们的图标，任务栏/Alt-Tab/任务管理器三处
同时正确，也不再依赖"窗口图标有没有被系统采纳"这种不确定行为。

不做的事：不改文件版本信息里的公司名等字段（那是签名与法务问题，不属于本工具）。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import struct
import sys
from pathlib import Path

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

RT_ICON = 3
RT_GROUP_ICON = 14
LOAD_LIBRARY_AS_DATAFILE = 0x00000002
MAKEINTRESOURCE = wt.LPCWSTR

kernel32.BeginUpdateResourceW.argtypes = [wt.LPCWSTR, wt.BOOL]
kernel32.BeginUpdateResourceW.restype = wt.HANDLE
kernel32.UpdateResourceW.argtypes = [wt.HANDLE, wt.LPCWSTR, wt.LPCWSTR,
                                     wt.WORD, ctypes.c_void_p, wt.DWORD]
kernel32.UpdateResourceW.restype = wt.BOOL
kernel32.EndUpdateResourceW.argtypes = [wt.HANDLE, wt.BOOL]
kernel32.EndUpdateResourceW.restype = wt.BOOL
kernel32.LoadLibraryExW.argtypes = [wt.LPCWSTR, wt.HANDLE, wt.DWORD]
kernel32.LoadLibraryExW.restype = wt.HMODULE
kernel32.FreeLibrary.argtypes = [wt.HMODULE]
kernel32.FindResourceW.argtypes = [wt.HMODULE, wt.LPCWSTR, wt.LPCWSTR]
kernel32.FindResourceW.restype = wt.HANDLE
kernel32.LoadResource.argtypes = [wt.HMODULE, wt.HANDLE]
kernel32.LoadResource.restype = wt.HANDLE
kernel32.LockResource.argtypes = [wt.HANDLE]
kernel32.LockResource.restype = ctypes.c_void_p
kernel32.SizeofResource.argtypes = [wt.HMODULE, wt.HANDLE]
kernel32.SizeofResource.restype = wt.DWORD
kernel32.EnumResourceNamesW.argtypes = [
    wt.HMODULE, wt.LPCWSTR,
    ctypes.WINFUNCTYPE(wt.BOOL, wt.HMODULE, wt.LPCWSTR, wt.LPWSTR, wt.LPARAM),
    wt.LPARAM]
kernel32.EnumResourceNamesW.restype = wt.BOOL


def _res_id(ptr) -> int:
    """MAKEINTRESOURCE 的低位整数（枚举回调给的是指针形式）。"""
    return int(ptr) if isinstance(ptr, int) else ctypes.cast(
        ptr, ctypes.c_void_p).value or 0


def read_ico(path: Path) -> tuple[list[bytes], list[dict]]:
    """解析 .ico：返回 (每帧的 PNG/BMP 数据, 每帧的目录项字段)。"""
    raw = path.read_bytes()
    if raw[:4] != b"\x00\x00\x01\x00":
        raise ValueError(f"{path} 不是 ICO 文件")
    count = struct.unpack_from("<H", raw, 4)[0]
    images: list[bytes] = []
    entries: list[dict] = []
    for i in range(count):
        off = 6 + i * 16
        w, h, colors, _r, planes, bpp, size, offset = struct.unpack_from(
            "<BBBBHHII", raw, off)
        images.append(raw[offset:offset + size])
        entries.append({"w": w or 256, "h": h or 256, "colors": colors,
                        "planes": planes, "bpp": bpp, "size": size})
    return images, entries


def build_group_icon(entries: list[dict], first_id: int = 1) -> bytes:
    """按 RT_GROUP_ICON 结构拼一份资源体（不含 ICONDIR 头）。

    尺寸字段是**单字节**：256 必须写成 0（ICO 格式的约定），
    否则 `struct.pack` 直接抛 "requires 0 <= number <= 255"。

    `first_id` 是该组第一帧对应的 RT_ICON 序号。多个图标组必须用**不同**的
    序号段，否则后写的一组会覆盖前一组引用的图标体（表现是图标错乱）。
    """
    def byte_dim(n: int) -> int:
        return 0 if n >= 256 else n

    out = struct.pack("<HHH", 0, 1, len(entries))     # reserved, type=1, count
    for i, e in enumerate(entries):
        out += struct.pack(
            "<BBBBHHIH", byte_dim(e["w"]), byte_dim(e["h"]),
            e["colors"], 0, e["planes"], e["bpp"], e["size"], first_id + i)
    return out


def find_icon_group_ids(exe: Path) -> list[int]:
    """列出 exe 里现有的 RT_GROUP_ICON 资源 id。

    ## 为什么不用 `EnumResourceNamesW` + Python 回调

    2026-11-26 实测：在 Python 3.14 下从 C 回调栈里重新进入 Python
    （`_PyThreadState_Attach`）会**直接崩溃**：
    `Fatal Python error: _PyThreadState_Attach: non-NULL old thread state`。
    这不是能靠 try/except 兜住的异常，是进程级 abort。

    所以改用不回调的路子：直接**盲写**常见的 id（1..3）。
    多写的资源不会影响系统取图标（Windows 优先用最低 id 的图标组），
    而少写会导致"改了但没生效"——所以宁可多写。
    """
    _ = exe          # 保留参数，方便将来换成 subprocess 调 dumpbin
    return [1, 2, 3]


def already_patched(exe: Path, ico: Path) -> bool:
    """exe 里现有的图标组是否就是我们这张图（按第一帧的字节比对）。

    ## 为什么不能按 mtime/大小判断

    `run.bat` 的做法是"复制 pythonw.exe 成 SphereMotion.exe，再打补丁"。
    复制出来的文件 mtime 与大小都和源一样 —— 用这两个判据会**永远认为**
    "已是最新"，于是补丁从不执行（第一次实测就是这样：跳过、图标还是羽毛）。

    所以必须看内容：读 exe 的 RT_GROUP_ICON 第一组，把它的条目数与每帧大小
    和我们 ico 的目录项比。一致就认为打过。
    """
    try:
        images, entries = read_ico(ico)
    except (OSError, ValueError):
        return False
    mod = kernel32.LoadLibraryExW(str(exe), None, LOAD_LIBRARY_AS_DATAFILE)
    if not mod:
        return False
    try:
        h = kernel32.FindResourceW(mod, MAKEINTRESOURCE(RT_GROUP_ICON),
                                   MAKEINTRESOURCE(1))
        if not h:
            return False
        size = kernel32.SizeofResource(mod, h)
        if not size:
            return False
        data = ctypes.string_at(kernel32.LockResource(
            kernel32.LoadResource(mod, h)), size)
    finally:
        kernel32.FreeLibrary(mod)
    if len(data) < 6:
        return False
    _r, _t, count = struct.unpack_from("<HHH", data)
    if count != len(entries):
        return False
    for i in range(count):
        off = 6 + i * 14
        if off + 14 > len(data):
            return False
        fw, fh, _c, _res, planes, bpp, nbytes = struct.unpack_from(
            "<BBBBHHI", data, off)
        e = entries[i]
        want_w = 0 if e["w"] >= 256 else e["w"]
        want_h = 0 if e["h"] >= 256 else e["h"]
        if (fw, fh, planes, bpp, nbytes) != (want_w, want_h,
                                            e["planes"], e["bpp"], e["size"]):
            return False
    return True


def embed_icon(exe: Path, ico: Path) -> tuple[bool, str]:
    """把 ico 写进 exe 的图标资源。返回 (是否改动, 说明)。"""
    images, entries = read_ico(ico)
    ids = find_icon_group_ids(exe)

    hupd = kernel32.BeginUpdateResourceW(str(exe), False)
    if not hupd:
        return False, f"BeginUpdateResource 失败（错误码 {ctypes.get_last_error()}）"
    try:
        lang = _lang_id()
        # 每个图标组用独立的 RT_ICON 序号段（1..N、11..10+N、21..）
        for gi, gid in enumerate(ids):
            first = 1 + gi * 10
            for k, data in enumerate(images):
                body = ctypes.create_string_buffer(data, len(data))
                ok = kernel32.UpdateResourceW(
                    hupd, MAKEINTRESOURCE(RT_ICON), MAKEINTRESOURCE(first + k),
                    lang, body, len(data))
                if not ok:
                    raise OSError(
                        f"写 RT_ICON {first + k} 失败"
                        f"（错误码 {ctypes.get_last_error()}）")
            group = build_group_icon(entries, first_id=first)
            gbody = ctypes.create_string_buffer(group, len(group))
            ok = kernel32.UpdateResourceW(
                hupd, MAKEINTRESOURCE(RT_GROUP_ICON), MAKEINTRESOURCE(gid),
                lang, gbody, len(group))
            if not ok:
                raise OSError(
                    f"写 RT_GROUP_ICON {gid} 失败"
                    f"（错误码 {ctypes.get_last_error()}）")
        if not kernel32.EndUpdateResourceW(hupd, False):
            raise OSError(f"EndUpdateResource 失败（错误码 {ctypes.get_last_error()}）")
    except BaseException:
        kernel32.EndUpdateResourceW(hupd, True)          # 放弃更改
        raise
    return True, f"已写入 {len(images)} 帧图标到图标组 {ids}"


def _lang_id() -> int:
    """资源语言 id：跟随系统默认（与源 exe 里其它资源一致才不会被忽略）。"""
    try:
        return int(kernel32.GetUserDefaultUILanguage())
    except Exception:                                     # noqa: BLE001
        return 0x0409


def main(argv: list[str] | None = None) -> int:
    ap_args = argv if argv is not None else sys.argv[1:]
    if len(ap_args) < 2:
        print("用法: make_app_exe.py <源 exe> <输出 exe> [--icon app.ico]")
        print("     把源 exe 复制成输出 exe，并把图标换成 app.ico")
        return 2
    src = Path(ap_args[0]).resolve()
    dst = Path(ap_args[1]).resolve()
    ico = Path("assets/icons/app.ico")
    if "--icon" in ap_args:
        ico = Path(ap_args[ap_args.index("--icon") + 1])

    root = next(p for p in Path(__file__).resolve().parents
                if (p / "src" / "sphere_tracker").is_dir())
    if not ico.is_absolute():
        ico = root / ico
    if not src.is_file():
        print(f"[失败] 源 exe 不存在：{src}")
        return 1
    if not ico.is_file():
        print(f"[失败] 图标不存在：{ico}")
        return 1

    import shutil
    if dst.is_file() and already_patched(dst, ico):
        print(f"图标已是最新，跳过：{dst}")
        return 0

    shutil.copy2(src, dst)
    changed, msg = embed_icon(dst, ico)
    print(f"[{'完成' if changed else '跳过'}] {dst}")
    print(f"  {msg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
