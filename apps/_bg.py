"""把界面里的长活挪到后台线程、结果回主线程（唯一产地，2026-11-28）。

## 为什么要有这个模块

tkinter **不是线程安全的**：任何 Tk 调用（包括 ``after``）都必须发生在主线程。
后台线程直接 ``widget.after(...)`` 在 CPython 里靠 ``_tkinter`` 的跨线程
marshal 侥幸能跑，但两个后台线程同时回投时会争同一把内部锁，偶发整窗无响应。

同时，界面里凡是在主线程做 IO 的按钮（删文件、移动目录、扫盘、读视频）
都会把主线程按住：用户看到的就是"点了按钮卡死"。本机实测
``clean_junk`` 删几十个会话缓存要十几秒，``move_to_trash`` 搬几 GB 更久。

判定标准：**主线程单次阻塞不得超过 150 ms**。超过就属于本模块的职责。

## 与既有三套手写实现的关系

项目里已有三处同样的模式：``_task_runner`` 的 ``_log_queue/_done_queue``、
``cameras_dialog`` 的 ``_events``、``data_manager`` 的 ``_ui_queue``。
它们各自绑定自己的轮询节奏与关闭清理，**不强行合并**（那三个模块正在被
别的改动碰，合并只会制造冲突）。本模块只服务"跑一次、回来一次"的简单场景，
把轮询 + 关闭保护 + 防重入收成二十行。

## 用法

::

    job = Background(self)                  # widget 只用来 after / after_cancel
    job.start(work, on_done=done, on_error=fail)
    job.busy                                # True = 还在跑（用于防重入）
    job.close()                             # 窗口销毁前调用（可选，见下）

``start()`` 返回 False 表示上一次还没结束 —— 调用方据此提示"正在处理中"，
而不是再起一个线程。窗口先被销毁时不用显式 ``close()``：``<Destroy>``
绑定会先取消排队的 ``after`` 并标记关闭（否则销毁后定时器仍会触发，
stderr 冒出 ``invalid command name "..._poll"``）；轮询发现
``winfo_exists()`` 为假也会自行停下，绝不再碰已销毁的控件。
"""
from __future__ import annotations

import queue
import sys
import threading
import tkinter as tk
import traceback
from collections.abc import Callable
from typing import Any

#: 轮询间隔。60 ms 对"人眼可感的即时反馈"足够快，又不至于空转吃 CPU。
POLL_MS = 60

QueueItem = tuple[bool, Any, "Callable[[Any], None] | None",
                  "Callable[[BaseException], None] | None"]


class Background:
    """一次一个后台任务；结果只在主线程交给回调。"""

    def __init__(self, widget: tk.Misc, *, poll_ms: int = POLL_MS) -> None:
        self._w = widget
        #: 语义化别名（与任务约定一致；`_w` 保留给既有静态判据）。
        self._host = widget
        self._poll_ms = poll_ms
        self._q: queue.Queue[QueueItem] = queue.Queue()
        self._after_id: str | None = None
        self._closed = False
        self.busy = False
        # 控件销毁时**必须先取消已排队的 after**：``after`` 注册的 Tcl 命令
        # 归这个控件所有，destroy() 会把它删掉，但事件队列里那次回调仍会触发，
        # 于是 stderr 冒出 `invalid command name "..._poll"`（窗口已经没了）。
        # ``<Destroy>`` 在命令被删之前触发，此时 ``after_cancel`` 仍然有效。
        try:
            widget.bind("<Destroy>", self._on_widget_destroy, add="+")
        except (tk.TclError, AttributeError):
            pass                    # 替身 / 无 Tk 环境：没有 after 可泄漏

    def _on_widget_destroy(self, event: tk.Event) -> None:
        # 子控件销毁也会把事件送到这里（绑定在 Toplevel 时）；只有本对象绑定
        # 的控件真没了才收工，否则关一个字卡片就把外层轮询一起停了。
        if getattr(event, "widget", self._host) is self._host:
            self.close()

    # ---------- 对外 ----------
    def start(self, work: Callable[[], Any], *,
              on_done: Callable[[Any], None] | None = None,
              on_error: Callable[[BaseException], None] | None = None,
              name: str = "sm-bg") -> bool:
        """起一次后台任务。返回 False = 上一次还在跑（本次没起）。"""
        if self._closed or self.busy:
            return False
        self.busy = True

        def runner() -> None:
            try:
                value = work()
            except BaseException as exc:        # noqa: BLE001
                # 后台线程不能让异常逃逸：解释器会打印到 stderr（GUI 里根本看不见），
                # 而界面会永远停在"正在…"。交给主线程的 on_error 处理。
                self._q.put((False, exc, on_done, on_error))
            else:
                self._q.put((True, value, on_done, on_error))

        threading.Thread(target=runner, name=name, daemon=True).start()
        self._arm()
        return True

    def close(self) -> None:
        """窗口销毁前调用：停轮询、丢弃未处理结果。幂等。"""
        self._closed = True
        self.busy = False
        self._cancel()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

    # ---------- 内部 ----------
    def _alive(self) -> bool:
        if self._closed:
            return False
        try:
            return bool(self._w.winfo_exists())
        except (tk.TclError, AttributeError):
            return False

    def _cancel(self) -> None:
        if self._after_id is None:
            return
        try:
            self._w.after_cancel(self._after_id)
        except (tk.TclError, AttributeError):
            pass
        self._after_id = None

    def _arm(self) -> None:
        if self._after_id is not None or self._closed:
            return
        try:
            self._after_id = self._w.after(self._poll_ms, self._poll)
        except (tk.TclError, AttributeError):
            self._after_id = None      # 窗口已经没了：结果无人接收，静默丢弃

    def _poll(self) -> None:
        self._after_id = None
        if not self._alive():
            return
        while True:
            try:
                ok, payload, on_done, on_error = self._q.get_nowait()
            except queue.Empty:
                break
            self.busy = False
            callback = on_done if ok else on_error
            if callback is None:
                continue
            try:
                callback(payload)
            except tk.TclError:
                pass
            except Exception:              # noqa: BLE001
                # 回调自己出错不该让轮询停摆 —— 否则后续任务的结果永远收不到，
                # 但绝不静默吞掉非 TclError 异常，照实打到 stderr 便于排查。
                traceback.print_exc(file=sys.stderr)
        if self.busy:
            self._arm()
