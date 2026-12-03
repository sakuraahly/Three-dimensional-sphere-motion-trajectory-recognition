"""权限的唯一产地：完整性级别查询、是否管理员、提权重启。

## 为什么单独一个模块

2026-12-01 用户裁决「提权是设计需要」之后，判断"当前进程是不是管理员"
散落在三处：`run.bat` 的 `:ensure_elevated`、`apps/_gui_app.py` 的
`_process_integrity_rank`、以及各处的 `whoami` 文本解析。三份产地必然漂移，
而漂移的后果是**静默**的 —— 判错的唯一症状是"相机打不开"或"UAC 反复弹"。

这里只做四件事，全部**不弹窗、不启动进程**（除了显式调 `relaunch_as_admin`）：

1. 读完整性级别 RID（`GetTokenInformation(TokenIntegrityLevel)`）；
2. 把它翻译成 `PrivilegeStatus`（是否管理员 / 标签 / 入口 / 能否提权）；
3. 用**同一个** `integrity_rid >= RID_HIGH` 判定管理员 —— 绝不用
   `net session` / `fltmc`：本机实测它们在**普通权限**下也会返回 0，
   拿它们判断会把"未提权"认成"已提权"→ 静默不开相机；
4. 构造指向 `run.bat` 的提权命令（带 `--elevated` 防循环），`dry_run=True`
   时只返回字符串，供判据验收而**不触发 UAC**。

## 完整性级别 SID（别记错）

::

    S-1-16-4096   Low      0x1000
    S-1-16-8192   Medium   0x2000   ← 普通用户
    S-1-16-12288  High     0x3000   ← 管理员令牌
    S-1-16-16384  System   0x4000

第一版曾写成 `rid >= 0x2000`，于是 Medium 被判成 High —— 自己也是 2，
`owner_is_lower` 永远 False，整个修复静默失效。判据见
`tests/selftest_single_instance.py`（拿真实 `whoami /groups` 对拍）。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "RID_LOW", "RID_MEDIUM", "RID_HIGH", "RID_SYSTEM",
    "PrivilegeStatus", "process_integrity_rank", "current_status",
    "is_admin", "relaunch_as_admin", "PROJECT_ROOT",
]

#: 完整性级别 SID 的最后一个子权威（RID）。
RID_LOW = 0x1000
RID_MEDIUM = 0x2000
RID_HIGH = 0x3000
RID_SYSTEM = 0x4000

#: 仓库根目录（本文件在 `apps/` 下）。提权命令要指向它下面的 `run.bat`。
PROJECT_ROOT = Path(__file__).resolve().parent.parent

_LABELS = {
    RID_LOW: "Low",
    RID_MEDIUM: "Medium",
    RID_HIGH: "High",
    RID_SYSTEM: "System",
}


def process_integrity_rank(pid: int | None = None) -> int:
    """进程的完整性级别 RID：`0x1000/0x2000/0x3000/0x4000`；查不到返回 `-1`。

    ``pid=None`` 查当前进程（不必先 `os.getpid()`）。

    用 `GetTokenInformation(TokenIntegrityLevel)`，不解析 `whoami` 文本：
    后者要起子进程（约 0.5 s）、还受系统语言影响。

    迁移自 `apps/_gui_app.py` 的同名实现（2026-12-03 收归唯一产地）。
    """
    if sys.platform != "win32":
        return -1
    target = os.getpid() if pid is None else int(pid)
    if target <= 0:
        return -1
    try:
        import ctypes
        from ctypes import wintypes

        # SID 结构：rev / count / 6 字节 authority / count 个 DWORD 子权威。
        # 完整性级别的 SID 形如 S-1-16-8192，最后一个子权威就是 8192。
        class _SID(ctypes.Structure):
            _fields_ = [("Revision", ctypes.c_ubyte),
                        ("SubAuthorityCount", ctypes.c_ubyte),
                        ("IdentifierAuthority", ctypes.c_ubyte * 6),
                        ("SubAuthority", ctypes.c_ulong * 1)]

        k32 = ctypes.windll.kernel32
        adv = ctypes.windll.advapi32
        # PROCESS_QUERY_LIMITED_INFORMATION：权限受限也能查，不必完全访问
        handle = k32.OpenProcess(0x1000, False, target)
        if not handle:
            return -1
        try:
            TOKEN_QUERY = 0x0008
            tok = wintypes.HANDLE()
            if not adv.OpenProcessToken(handle, TOKEN_QUERY, ctypes.byref(tok)):
                return -1
            try:
                info_class = 25                     # TokenIntegrityLevel
                size = wintypes.DWORD(0)
                adv.GetTokenInformation(tok, info_class, None, 0,
                                        ctypes.byref(size))
                if size.value <= 0:
                    return -1
                buf = ctypes.create_string_buffer(size.value)
                if not adv.GetTokenInformation(tok, info_class, buf, size,
                                               ctypes.byref(size)):
                    return -1
                # TOKEN_MANDATORY_LABEL { SID_AND_ATTRIBUTES { PSID Sid; ...} }
                sid_ptr = ctypes.cast(
                    buf, ctypes.POINTER(ctypes.c_void_p)).contents.value
                if not sid_ptr:
                    return -1
                sid = ctypes.cast(ctypes.c_void_p(sid_ptr),
                                  ctypes.POINTER(_SID)).contents
                count = int(sid.SubAuthorityCount)
                if count <= 0:
                    return -1
                return int(sid.SubAuthority[count - 1])
            finally:
                k32.CloseHandle(tok)
        finally:
            k32.CloseHandle(handle)
    except Exception:                                     # noqa: BLE001
        return -1


@dataclass(frozen=True)
class PrivilegeStatus:
    """一份权限快照。**纯数据**，可安全跨线程传递、可直接断言。"""

    is_admin: bool
    #: 完整性级别 RID；非 Windows 或查询失败为 `-1`。
    integrity_rid: int
    #: `"System"` / `"High"` / `"Medium"` / `"Low"` / `"Unknown"`。
    integrity_label: str
    #: 从哪个入口起来的（`SPHERE_LAUNCHED_BY` 或 `"direct"`）。
    entry: str
    #: 能不能申请提权重启（只有 Windows 可以）。
    can_elevate: bool

    def to_dict(self) -> dict:
        return {
            "is_admin": self.is_admin,
            "integrity_rid": self.integrity_rid,
            "integrity_label": self.integrity_label,
            "entry": self.entry,
            "can_elevate": self.can_elevate,
        }

    def summary(self) -> str:
        """一句话说清"现在是什么权限、从哪进来的"（命令行与诊断用）。"""
        level = "管理员" if self.is_admin else "普通权限"
        rid = (f"0x{self.integrity_rid:X}"
               if self.integrity_rid >= 0 else "未知")
        return (f"{level}（{self.integrity_label}，RID {rid}）；"
                f"入口 {self.entry}；"
                + ("可以提权重启" if self.can_elevate else "本平台不支持提权"))


def current_status() -> PrivilegeStatus:
    """读一次当前进程的权限快照。

    **管理员判定的唯一判据**是 `integrity_rid >= RID_HIGH` —— 不用
    `net session` / `fltmc`（实测在普通权限下也返回 0，会静默误判）。
    """
    rid = process_integrity_rank()
    return PrivilegeStatus(
        is_admin=rid >= RID_HIGH,
        integrity_rid=rid,
        integrity_label=_LABELS.get(rid, "Unknown"),
        entry=os.environ.get("SPHERE_LAUNCHED_BY") or "direct",
        can_elevate=(sys.platform == "win32"),
    )


def is_admin() -> bool:
    """当前进程是不是管理员。等价的简写，口径与 ``current_status()`` 同一份。"""
    return current_status().is_admin


def relaunch_as_admin(mode: str = "gui", *,
                      extra_args: tuple[str, ...] = (),
                      dry_run: bool = False) -> tuple[bool, str]:
    """用管理员权限重新拉起 ``run.bat``。返回 ``(是否成功, 说明)``。

    ## 为什么走 run.bat 而不是直接起程序

    `run.bat` 已经承载了"找 Python / 装依赖 / 统一提权关口 / 启动模式"这一整
    条链路，`launcher.exe` 与 `run.bat electron` 也都走它。单独拼一条
    ``pythonw apps/_gui_app.py`` 会绕过统一关口，下一轮又会出现"权限取决于
    入口"（2026-12-01 刚统一过的那件事）。

    ## `--elevated` 防循环

    提权副本带着 ``--elevated`` 重新进 `run.bat`，关口看到标记就不再次申请
    —— 否则每次启动都多弹一次 UAC。

    ## ``dry_run=True``

    只返回要执行的命令、**不弹 UAC、不启动进程**。判据靠它验收
    （`tests/selftest_elevation.py`），因为真弹 UAC 的判据不是判据，
    是把人拖进来点按钮。
    """
    bat = PROJECT_ROOT / "run.bat"
    # `cmd /c` 是 run.bat 的正确父进程（双击时也是这样），`start` 不需要：
    # ShellExecuteW 本身就会把新进程放到独立会话里。
    arg_list = [mode, "--elevated", *extra_args]
    shown = "cmd /c " + " ".join([f'"{bat}"', *arg_list])

    if dry_run:
        return True, shown

    if sys.platform != "win32":
        return False, "本平台不支持提权重启（只有 Windows 有 UAC）"
    if not bat.is_file():
        return False, f"找不到启动脚本：{bat}"

    try:
        import ctypes

        # ShellExecuteW 的 lpParameters 是**一整串**参数，不带 exe 路径。
        params = subprocess.list2cmdline(arg_list)
        # 返回值 > 32 才算成功（0..32 都是错误码，SE_ERR_*）。
        rc = ctypes.windll.shell32.ShellExecuteW(
            None, "runas", "cmd.exe", f"/c \"{bat}\" {params}",
            str(PROJECT_ROOT), 1)
        if rc > 32:
            return True, f"已用管理员权限重新启动（ShellExecuteW={rc}）"
        return False, (f"提权被取消或失败（ShellExecuteW={rc}）："
                       "UAC 被点了「否」，或系统策略不允许提权")
    except Exception as exc:                               # noqa: BLE001
        return False, f"提权启动失败：{type(exc).__name__}: {exc}"


def _main(argv: list[str] | None = None) -> int:
    """``python apps/privilege.py [--json]`` —— 打印当前权限状态。"""
    args = sys.argv[1:] if argv is None else argv
    status = current_status()
    if "--json" in args:
        print(json.dumps(status.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(f"是否管理员：{'是' if status.is_admin else '否'}")
        print(f"完整性级别：{status.integrity_label}"
              f"（RID {status.integrity_rid}）")
        print(f"启动入口：{status.entry}")
        print(f"可以提权重启：{'是' if status.can_elevate else '否'}")
        print(f"摘要：{status.summary()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
