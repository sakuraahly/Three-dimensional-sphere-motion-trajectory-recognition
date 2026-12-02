"""测试用 Tk 隔离：窗口**必须已映射**（否则量不到布局），但**绝不能出现在屏幕上**。

## 为什么需要这个模块（2026-12-02 用户反馈）

用户原话：「有很多测试打开了窗口不会自动关闭」，「还有一些是被安全策略阻挡了，
需要手动确认」。

这不是"窗口没 destroy"那么简单 —— 前面几轮为了验证"标准标题栏三按钮"、
"首屏不被裁"、"分区可拖动"，判据必须让 Tk **真的做完布局**，
而 `withdraw()` 之后 `winfo_width()/winfo_height()` 会退化成 1，
那些判据立刻变成空转。于是有人（我）就把窗口 `deiconify(); lift()` 了。

结果：跑一次 fast 档，屏幕上会接连冒出十几个窗口、抢焦点，用户得手动关。
**外部实测**（`watch2.py` 的窗口枚举）：`selftest_window_mode.py` 一次运行期间
有 10 个窗口真的可见。

## 这个模块解决什么

**映射但不显示**，两者都要：

* 不 `withdraw()` —— 布局才是真的，判据才有意义；
* `-alpha 0.0` —— 像素级透明，即使落在屏幕可见区域也看不见；
* `geometry("+30000+30000")` —— 挪到任何显示器之外，连一帧白闪都不会有。

## 为什么要在**构造时**下手，而不是等 `<Map>` 事件

第一版只绑了 `bind_class("Toplevel", "<Map>")`，在窗口**已经映射之后**才设 alpha。
外部枚举当场抓到 10 个可见窗口 —— 那是"映射 → 事件回调"之间的那一帧。
Tk 的 Toplevel 在事件循环跑起来之前不会真正映射，所以**构造完立刻设**就足够，
而且不留那一帧。

`<Map>` 绑定仍然保留，作为第二道网：有些窗口会在 `__init__` 之后自己
`geometry(...)` 改位置，Map 时再压一次更稳。

⚠ `add="+"` 不能省：`apps/app_identity.py` 已经在 `Toplevel` 的 `<Map>` 上
绑了"设窗口图标"，覆盖掉会让那条判据失去前提。

## 测试到底是为了什么

一个测试的职责是 **在行为退化时失败，并且全程不需要人**。
需要人点一下才能继续的东西不叫测试，叫手动检查清单 ——
那种情况应当打印 `[跳过]` 并说明"这一层没验证"，而不是弹个窗口等用户。

所以本模块的定位是**脚手架**：窗口在测试里只是让 Tk 把几何算出来的工具，
不是被测对象本身。
"""
from __future__ import annotations

import tkinter as tk

#: 任何真实显示器都到不了的位置（多屏拼接也够）。
OFFSCREEN = "+30000+30000"

#: 构造钩子只装一次（install 可能在同一个进程里被调多次）。
_hooked = False


def ghost(win: tk.Misc) -> None:
    """把一个已存在的窗口变成"映射但不可见"。失败不抛（窗口可能已销毁）。"""
    try:
        win.attributes("-alpha", 0.0)
    except tk.TclError:
        pass
    try:
        win.geometry(OFFSCREEN)
    except tk.TclError:
        pass


def _hook_construction() -> None:
    """让**之后构造的每个** Tk/Toplevel 在 `__init__` 返回时就已经隐身。

    为什么打基类的 `__init__` 而不是替换 `tk.Toplevel`：本项目所有窗口都是
    **继承** `tk.Toplevel` / `tk.Tk` 的（StereoWindow / CamerasDialog / …），
    它们不会走 `tk.Toplevel(...)` 这个调用，但都会走基类的 `__init__`。
    换类名会把它们漏掉。
    """
    global _hooked
    if _hooked:
        return
    _hooked = True

    for cls in (tk.Toplevel, tk.Tk):
        original = cls.__init__

        def patched(self, *args, __original=original, **kwargs):
            __original(self, *args, **kwargs)
            ghost(self)

        cls.__init__ = patched


def install(root: tk.Misc) -> tk.Misc:
    """把 root 变隐身，并让**之后**新建的每个窗口自动隐身。返回 root。"""
    ghost(root)
    _hook_construction()

    def _on_map(event: "tk.Event") -> None:
        widget = event.widget
        if isinstance(widget, (tk.Toplevel, tk.Tk)):
            ghost(widget)

    try:
        root.bind_class("Toplevel", "<Map>", _on_map, add="+")
    except tk.TclError:
        pass
    return root


def dispose(*wins: tk.Misc) -> None:
    """销毁窗口，逐个吞掉 TclError —— 收尾路径不该因为"已经没了"而报错。"""
    for win in wins:
        if win is None:
            continue
        try:
            win.destroy()
        except Exception:                                    # noqa: BLE001
            pass


# 导入即装钩子。**必须在 `App()` 构造之前生效**：`App` 的 hub 窗口在自己的
# `__init__` 里就 `update_idletasks()`（要量高度），那一刻窗口已经映射 ——
# 等构造完再 `install()` 已经晚了一帧。外部枚举实测：晚一帧就会看到 1 个窗口。
_hook_construction()
