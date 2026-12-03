"""应用身份：窗口图标 + Windows 任务栏 AppUserModelID（一处实现，两个界面共用）。

为什么需要它（2026-11-28 用户报"任务栏图标没有改"）：Tk 主界面和 Electron
原型此前都没设过图标，任务栏显示的是 Python 的羽毛 / Electron 的原子图标，
用户根本认不出这是哪个程序。

这里只做两件事：

* ``apply_tk_icon(window)`` —— 给 Tk 根窗设置 ``assets/icons/app.ico``
  （``default=`` 让之后所有 Toplevel 继承）。取不到图标就静默跳过，
  绝不让"换个图标"把启动搞崩。
* ``set_windows_app_id()`` —— 调 ``SetCurrentProcessExplicitAppUserModelID``，
  让 Windows 把窗口归到本项目名下（否则任务栏按 python.exe / electron.exe
  分组，右键菜单和固定到任务栏都会指向解释器）。

本模块**不持有任何界面文案**，因此不在 ``i18n_extract`` 的扫描名单里。
图标是二进制资源，生成脚本见 ``apps/tools/make_app_icon.py``。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "src" / "sphere_tracker").is_dir())
ICON_ICO = ROOT / "assets" / "icons" / "app.ico"
ICON_PNG = ROOT / "assets" / "icons" / "app.png"

#: 任务栏分组标识。Electron 侧（main.js）用同一个值，两边才会归成一组。
APP_ID = "SphereMotion.Main"

_aumid_done = False
_resolved: tuple[Path, Path] | None = None

#: 没有资源文件时现场生成几档。7 档 1.9 s、这 4 档 0.27 s（实测），
#: 启动路径上只等得起后者；128/256 只影响"大图标视图"，任务栏用 32。
_FALLBACK_SIZES = (16, 32, 48, 64)


def _cache_dir() -> Path:
    """可写缓存放 ``logs/misc/icons/``（``outputs/`` 在安装包里可能是只读）。"""
    try:
        from sphere_tracker.paths import log_dir
        return log_dir("misc") / "icons"
    except Exception:                                     # noqa: BLE001
        return ROOT / "outputs" / "cache" / "icons"


def icon_paths() -> tuple[Path, Path]:
    """(ico, png) 的真实路径 —— 资源不在时**现场生成**，不让图标退化成羽毛。

    2026-11-28 用户报"安装后图标还是没改"：纯净包白名单漏了 ``assets/icons/``，
    安装出来的目录里根本没有 ``app.ico``，``iconbitmap`` 静默失败 → Tk 羽毛。
    现在两条腿走路：白名单补上（正常分发带资源），这里再兜一层（老包/裁剪包
    也能自己画出来）。生成结果按目录缓存，只算一次。
    """
    global _resolved
    if _resolved is not None and _resolved[0].is_file():
        return _resolved
    if ICON_ICO.is_file() and ICON_PNG.is_file():
        _resolved = (ICON_ICO, ICON_PNG)
        return _resolved
    cache = _cache_dir()
    ico, png = cache / "app.ico", cache / "app.png"
    if not (ico.is_file() and png.is_file()):
        try:
            from apps.tools import make_app_icon
            ico, png = make_app_icon.build_into(cache, sizes=_FALLBACK_SIZES)
        except Exception:                                 # noqa: BLE001
            _resolved = (ICON_ICO, ICON_PNG)              # 都没有 → 调用方跳过
            return _resolved
    _resolved = (ico, png)
    return _resolved


def set_windows_app_id(app_id: str = APP_ID) -> bool:
    """把当前进程登记为独立应用（Windows 专用；其他平台返回 False）。"""
    global _aumid_done
    if _aumid_done:
        return True
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(  # type: ignore[attr-defined]
            str(app_id))
        _aumid_done = True
        return True
    except Exception:                                     # noqa: BLE001
        return False


def _apply_one(window) -> bool:
    """给**一个**窗口设图标。只用无参形式 —— ``default=`` 是另一回事。

    ## §0：为什么这里不再吞异常

    2026-11-26 用户第二次报"图标还是没改"。上一轮的三处 ``except: pass``
    让"没设上"和"设上了"在日志里完全一样 —— 排查只能靠猜。现在每次失败
    都记进 ``_failures``（内存里累计）与日志，``apply_all()`` 会汇总一行。
    """
    ico, png = icon_paths()
    tried: list[str] = []
    if ico.is_file():
        try:
            window.iconbitmap(str(ico))
            return True
        except Exception as exc:                          # noqa: BLE001
            tried.append(f"iconbitmap({ico.name}): {type(exc).__name__}: {exc}")
    else:
        tried.append(f"iconbitmap: 缺 {ico}")
    try:
        import tkinter as tk
        if png.is_file():
            image = tk.PhotoImage(file=str(png))
            window.iconphoto(True, image)
            # PhotoImage 被回收后图标会变回默认；挂在窗口上保住引用。
            window._app_icon_ref = image                  # type: ignore[attr-defined]
            return True
        tried.append(f"iconphoto: 缺 {png}")
    except Exception as exc:                              # noqa: BLE001
        tried.append(f"iconphoto({png.name}): {type(exc).__name__}: {exc}")
    _note_failure(window, "; ".join(tried))
    return False


#: 最近一次 ``apply_all`` 里失败窗口的说明（供日志/判据读取）。
_failures: list[str] = []


def _note_failure(window, why: str) -> None:
    """记下"这个窗口没设上图标"，并尽力写一行日志（不抛）。"""
    try:
        name = window.winfo_class()
    except Exception:                                     # noqa: BLE001
        name = "?"
    line = f"{name}: {why}"
    _failures.append(line)
    try:
        import logging
        logging.getLogger(__name__).warning("窗口图标设置失败 —— %s", line)
    except Exception:                                     # noqa: BLE001
        pass


def failures() -> list[str]:
    """自上次 ``reset_failures()`` 以来的图标失败清单（空 = 都设上了）。"""
    return list(_failures)


def reset_failures() -> None:
    _failures.clear()


def apply_tk_icon(window) -> bool:
    """给单个窗口设图标（无参形式，**不是** ``default=``）。

    2026-11-28 实测（这是关键，别再写回 ``default``）：

    * ``iconbitmap(default=...)`` 只登记"默认图标"，当前窗口的
      ``WM_GETICON`` 仍是 0 —— 任务栏显示 Tk 内置羽毛。
    * 它**也不会**被 Toplevel 继承：根窗有图标、新建 Toplevel 仍为 0。
    * 先 ``default`` 再设当前窗口能把根窗设上，但子窗照样是 0。

    所以：**每个窗口各设一次**。批量设置见 ``apply_all()``。
    """
    return _apply_one(window)


def apply_all(root) -> None:
    """根窗 + 所有已存在的 Toplevel + 之后新建的 Toplevel 全部设上图标。

    新建窗口靠 ``bind_class("Toplevel", "<Map>", ...)`` 兜住：不这么做的话，
    每加一个对话框就漏一次图标（本项目有 10+ 个 Toplevel，靠人记必漏）。

    ## 2026-11-26：主窗是在本函数**之后**才建的

    ``_gui_app.py:567`` 调 ``apply()``，``:602`` 才 ``HubWindow(self)`` ——
    那时 ``winfo_children()`` 快照里没有门厅，只能靠 ``<Map>`` 兜底；
    而 ``<Map>`` 只对**之后**才 map 的窗口生效，门厅若先 map 就漏。

    所以加一个显式入口：主窗建好后自己调 ``apply_tk_icon(win)``，
    并且这里把 ``_apply_all_known()`` 留成可重复调用的"补扫"。
    """
    set_windows_app_id()
    _apply_one(root)
    try:
        children = list(root.winfo_children())
    except Exception:                                     # noqa: BLE001
        children = []
    for child in children:
        try:
            if child.winfo_class() == "Toplevel":
                _apply_one(child)
        except Exception:                                 # noqa: BLE001
            continue
    if not getattr(root, "_sm_icon_bound", False):
        try:
            root.bind_class(
                "Toplevel", "<Map>",
                lambda event: _apply_one(event.widget), add="+")
            root._sm_icon_bound = True                    # type: ignore[attr-defined]
        except Exception as exc:                          # noqa: BLE001
            _note_failure(root, f"bind_class(Toplevel,<Map>): "
                                f"{type(exc).__name__}: {exc}")


def apply_everywhere() -> int:
    """把**当前进程里所有** Tk 根窗与 Toplevel 都设上图标，返回成功数。

    为什么需要"扫全部"而不是只扫一个 root：本项目有多个独立 Tk root
    （启动模式窗、3D 查看器、数据管理），它们**不在同一个 Tk 实例树**下 ——
    `root.winfo_children()` 从其中一个 root 出发永远看不到另外两个。
    用 `tkinter._default_root` 加 `tkinter.NoDefaultRoot` 之外的办法拿不到
    别的 root，所以这里改成"给每个 root 显式调用"的入口，见 `apply_root()`。
    """
    ok = 0
    try:
        import tkinter as tk
        root = getattr(tk, "_default_root", None)
    except Exception:                                     # noqa: BLE001
        root = None
    if root is None:
        return 0
    if _apply_one(root):
        ok += 1
    for child in _walk(root):
        if _apply_one(child):
            ok += 1
    return ok


def _walk(widget):
    """递归遍历一个 Tk 部件的全部子部件（只产出 Toplevel）。"""
    try:
        children = list(widget.winfo_children())
    except Exception:                                     # noqa: BLE001
        return
    for child in children:
        try:
            if child.winfo_class() == "Toplevel":
                yield child
        except Exception:                                 # noqa: BLE001
            continue
        yield from _walk(child)


def apply_root(root, *, title: str = "") -> bool:
    """给**任意一个独立 Tk root** 设身份 + 图标（含它下面已有的 Toplevel）。

    ``title`` 只用于失败日志，是一个**纯 ASCII 的诊断标签**（如 ``"view-3d"``），
    不是用户可见文案 —— 所以它不该进 i18n 词典，调用点也别传中文。

    用法（三个独立 root 各加一行）：

    ```python
    root = tk.Tk()
    app_identity.apply_root(root, title="run-mode")
    ```
    """
    set_windows_app_id()
    ok = _apply_one(root)
    if not ok and title:
        _failures.append(f"{title}: 根窗图标未设上")
    for child in _walk(root):
        _apply_one(child)
    return ok


def apply(window=None) -> None:
    """一次性设置进程身份；给了窗口就顺带把该窗口及其子窗换图标。"""
    set_windows_app_id()
    if window is not None:
        apply_all(window)


__all__ = ["APP_ID", "ICON_ICO", "ICON_PNG", "apply", "apply_all",
           "apply_everywhere", "apply_root", "apply_tk_icon", "failures",
           "icon_paths", "reset_failures", "set_windows_app_id"]
