"""权限的唯一产地：完整性级别查询、是否管理员、提权重启。

## 为什么单独一个模块

2026-12-01 用户裁决「提权是设计需要」之后，判断"当前进程是不是管理员"
散落在三处：`run.bat` 的 `:ensure_elevated`、`apps/_gui_app.py` 的
`_process_integrity_rank`、以及各处的 `whoami` 文本解析。三份产地必然漂移，
而漂移的后果是**静默**的 —— 判错的唯一症状是"相机打不开"或"UAC 反复弹"。

这里只做五件事，全部**不弹窗、不启动进程**（除了显式调 `relaunch_as_admin`
/ `relaunch_electron`）：

1. 读完整性级别 RID（`GetTokenInformation(TokenIntegrityLevel)`），
   可以指定 PID（`current_status(pid)` / `electron_status(pid)`）；
2. 把它翻译成 `PrivilegeStatus`（是否管理员 / 标签 / 入口 / 能否提权）；
   RID 查不到时 `known=False`，**不许**把 `is_admin=False` 当成"普通权限"；
3. 用**同一个** `integrity_rid >= RID_HIGH` 判定管理员 —— 绝不用
   `net session` / `fltmc`：本机实测它们在**普通权限**下也会返回 0，
   拿它们判断会把"未提权"认成"已提权"→ 静默不开相机；
4. 构造指向 `run.bat` 的提权命令（带 `--elevated` 防循环），`dry_run=True`
   时只返回字符串，供判据验收而**不触发 UAC**；
5. Electron 管理员重启走**固定**的 `run.bat electron electron-elevated
   --wait-electron-parent <PID> --handoff-ticket <ticket>`，由 ShellExecuteW(runas)
   提交请求，等待提权副本复核令牌及启动文件。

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
import uuid
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "RID_LOW", "RID_MEDIUM", "RID_HIGH", "RID_SYSTEM",
    "PrivilegeStatus", "process_integrity_rank", "current_status",
    "is_admin", "electron_status", "relaunch_as_admin",
    "relaunch_electron", "PROJECT_ROOT",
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


def _win32_integrity_rid(pid: int) -> int:
    """Win32 实现：查指定进程的完整性级别 RID；失败抛异常。

    显式声明 Win32 签名，让句柄和指针保留平台原生宽度。
    """
    import ctypes
    from ctypes import wintypes

    # SID 结构：rev / count / 6 字节 authority / count 个 DWORD 子权威。
    class _SID(ctypes.Structure):
        _fields_ = [("Revision", ctypes.c_ubyte),
                    ("SubAuthorityCount", ctypes.c_ubyte),
                    ("IdentifierAuthority", ctypes.c_ubyte * 6),
                    ("SubAuthority", ctypes.c_uint32 * 1)]

    class _SID_AND_ATTRIBUTES(ctypes.Structure):
        _fields_ = [("Sid", ctypes.c_void_p),
                    ("Attributes", wintypes.DWORD)]

    class _TOKEN_MANDATORY_LABEL(ctypes.Structure):
        _fields_ = [("Label", _SID_AND_ATTRIBUTES)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    adv = ctypes.WinDLL("advapi32", use_last_error=True)
    k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL,
                                wintypes.DWORD)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    k32.CloseHandle.restype = wintypes.BOOL
    adv.OpenProcessToken.argtypes = (wintypes.HANDLE, wintypes.DWORD,
                                     ctypes.POINTER(wintypes.HANDLE))
    adv.OpenProcessToken.restype = wintypes.BOOL
    adv.GetTokenInformation.argtypes = (
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
        wintypes.DWORD, ctypes.POINTER(wintypes.DWORD))
    adv.GetTokenInformation.restype = wintypes.BOOL

    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    TOKEN_QUERY = 0x0008
    TokenIntegrityLevel = 25

    # PROCESS_QUERY_LIMITED_INFORMATION：权限受限也能查，不必完全访问
    handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        raise OSError(ctypes.get_last_error(), "OpenProcess failed")
    try:
        tok = wintypes.HANDLE()
        if not adv.OpenProcessToken(handle, TOKEN_QUERY, ctypes.byref(tok)):
            raise OSError(ctypes.get_last_error(), "OpenProcessToken failed")
        try:
            size = wintypes.DWORD(0)
            adv.GetTokenInformation(tok, TokenIntegrityLevel, None, 0,
                                    ctypes.byref(size))
            if size.value <= 0:
                raise OSError("GetTokenInformation returned no size")
            buf = ctypes.create_string_buffer(size.value)
            if not adv.GetTokenInformation(tok, TokenIntegrityLevel, buf,
                                           size, ctypes.byref(size)):
                raise OSError(ctypes.get_last_error(),
                              "GetTokenInformation failed")
            # TOKEN_MANDATORY_LABEL { SID_AND_ATTRIBUTES { PSID Sid; ... } }
            label = ctypes.cast(
                buf, ctypes.POINTER(_TOKEN_MANDATORY_LABEL)).contents
            sid_ptr = label.Label.Sid
            if not sid_ptr:
                raise OSError("token has no integrity SID")
            sid = ctypes.cast(ctypes.c_void_p(sid_ptr),
                              ctypes.POINTER(_SID)).contents
            count = int(sid.SubAuthorityCount)
            if count <= 0:
                raise OSError("integrity SID has no sub-authority")
            # SID 头 8 字节之后是 DWORD 子权威数组；最后一个就是 RID。
            words = ctypes.cast(ctypes.c_void_p(sid_ptr),
                                ctypes.POINTER(ctypes.c_uint32))
            return int(words[2 + count - 1])
        finally:
            k32.CloseHandle(tok)
    finally:
        k32.CloseHandle(handle)


def process_integrity_rank(pid: int | None = None) -> int:
    """进程的完整性级别 RID：`0x1000/0x2000/0x3000/0x4000`；查不到返回 `-1`。

    ``pid=None`` 查当前进程（不必先 `os.getpid()`）。查不到（进程已退出、
    权限不足、非 Windows）一律返回 `-1` —— 调用方必须用
    `PrivilegeStatus.known` 区分"查不到"与"普通权限"。
    """
    if sys.platform != "win32":
        return -1
    try:
        target = os.getpid() if pid is None else int(pid)
    except (TypeError, ValueError):
        return -1
    if not 0 < target <= 0xFFFFFFFF:
        return -1
    try:
        return _win32_integrity_rid(target)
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
            "known": self.known,
        }

    @property
    def known(self) -> bool:
        """RID 是否真的查到了。False 时 `is_admin=False` **不是结论**。"""
        return self.integrity_rid >= 0

    def summary(self) -> str:
        """一句话说清"现在是什么权限、从哪进来的"（命令行与诊断用）。"""
        level = ("管理员" if self.is_admin
                 else "未知" if not self.known else "普通权限")
        rid = (f"0x{self.integrity_rid:X}"
               if self.integrity_rid >= 0 else "未知")
        return (f"{level}（{self.integrity_label}，RID {rid}）；"
                f"入口 {self.entry}；"
                + ("可以提权重启" if self.can_elevate else "本平台不支持提权"))


def current_status(pid: int | None = None) -> PrivilegeStatus:
    """读一次指定进程（``None`` = 当前进程）的权限快照。

    **管理员判定的唯一判据**是 `integrity_rid >= RID_HIGH` —— 不用
    `net session` / `fltmc`（实测在普通权限下也返回 0，会静默误判）。
    `known=False` 表示 RID 查不到，此时 `is_admin=False` 不能当结论。
    """
    rid = process_integrity_rank(pid)
    return PrivilegeStatus(
        is_admin=rid >= RID_HIGH,
        integrity_rid=rid,
        integrity_label=_LABELS.get(rid, "Unknown"),
        entry=os.environ.get("SPHERE_LAUNCHED_BY") or "direct",
        can_elevate=(sys.platform == "win32"),
    )


def is_admin(pid: int | None = None) -> bool:
    """进程是不是管理员（``None`` = 当前进程）；口径与 ``current_status()`` 同一份。"""
    return current_status(pid).is_admin


def file_integrity(path: Path) -> dict:
    """Read a Windows file mandatory label. A successful empty label is null."""
    unknown = {"known": False, "integrity_rid": None, "inherited": False}
    if sys.platform != "win32":
        return unknown
    import ctypes
    from ctypes import wintypes

    class AclSize(ctypes.Structure):
        _fields_ = [("ace_count", wintypes.DWORD),
                    ("bytes_in_use", wintypes.DWORD),
                    ("bytes_free", wintypes.DWORD)]

    class MandatoryAce(ctypes.Structure):
        _fields_ = [("ace_type", ctypes.c_ubyte), ("flags", ctypes.c_ubyte),
                    ("size", wintypes.WORD), ("mask", wintypes.DWORD),
                    ("sid_start", wintypes.DWORD)]

    adv = ctypes.WinDLL("advapi32")
    kernel = ctypes.WinDLL("kernel32")
    pointer = ctypes.c_void_p
    out_pointer = ctypes.POINTER(pointer)
    adv.GetNamedSecurityInfoW.argtypes = (
        wintypes.LPCWSTR, ctypes.c_int, wintypes.DWORD, out_pointer,
        out_pointer, out_pointer, out_pointer, out_pointer)
    adv.GetNamedSecurityInfoW.restype = wintypes.DWORD
    adv.GetAclInformation.argtypes = (pointer, pointer, wintypes.DWORD, ctypes.c_int)
    adv.GetAclInformation.restype = wintypes.BOOL
    adv.GetAce.argtypes = (pointer, wintypes.DWORD, out_pointer)
    adv.GetAce.restype = wintypes.BOOL
    adv.IsValidSid.argtypes = (pointer,)
    adv.IsValidSid.restype = wintypes.BOOL
    adv.GetSidSubAuthorityCount.argtypes = (pointer,)
    adv.GetSidSubAuthorityCount.restype = ctypes.POINTER(ctypes.c_ubyte)
    adv.GetSidSubAuthority.argtypes = (pointer, wintypes.DWORD)
    adv.GetSidSubAuthority.restype = ctypes.POINTER(wintypes.DWORD)
    kernel.LocalFree.argtypes = (wintypes.HLOCAL,)
    kernel.LocalFree.restype = wintypes.HLOCAL

    acl, descriptor = pointer(), pointer()
    # SE_FILE_OBJECT + LABEL_SECURITY_INFORMATION, with no full-SACL access.
    rc = adv.GetNamedSecurityInfoW(str(path), 1, 0x10, None, None, None,
                                  ctypes.byref(acl), ctypes.byref(descriptor))
    if rc:
        return unknown
    try:
        if acl:
            size = AclSize()
            # AclSizeInformation provides the ACE count.
            if not adv.GetAclInformation(acl, ctypes.byref(size), ctypes.sizeof(size), 2):
                return unknown
            for index in range(size.ace_count):
                ace = pointer()
                if not adv.GetAce(acl, index, ctypes.byref(ace)):
                    return unknown
                entry = ctypes.cast(ace, ctypes.POINTER(MandatoryAce)).contents
                if entry.ace_type != 0x11:  # SYSTEM_MANDATORY_LABEL_ACE_TYPE
                    continue
                sid = ace.value + MandatoryAce.sid_start.offset
                if not adv.IsValidSid(sid):
                    return unknown
                count = adv.GetSidSubAuthorityCount(sid).contents.value
                if not count:
                    return unknown
                rid = adv.GetSidSubAuthority(sid, count - 1).contents.value
                return {"known": True, "integrity_rid": rid,
                        "inherited": bool(entry.flags & 0x10)}
        return {"known": True, "integrity_rid": None, "inherited": False}
    finally:
        if descriptor:
            kernel.LocalFree(descriptor)


def _restart_target_is_low() -> bool:
    dist = PROJECT_ROOT / "electron" / "node_modules" / "electron" / "dist"
    # run.bat prefers an existing SphereMotion.exe once the runtime is installed.
    # When it still needs to create the alias, the destination label is unverified.
    preferred = dist / "SphereMotion.exe"
    try:
        installed = (dist / "electron.exe").is_file() and preferred.is_file()
    except OSError:
        return False
    if not installed:
        return False
    image = file_integrity(preferred)
    rid = image["integrity_rid"]
    return image["known"] and isinstance(rid, int) and 0 <= rid < RID_MEDIUM


def electron_status(pid: int, image_path: Path | None = None) -> dict:
    """Electron 主进程 + 诊断 worker 的权限快照（纯读取，不弹 UAC）。

    返回 ``{"ok": True, "main": ..., "worker": ...}``：
      * ``main``   = 调用方给的 Electron 主进程 PID；
      * ``worker`` = 本进程（由 Electron 拉起的只读诊断子进程）。

    任一 RID < 0 时对应快照的 ``known=False`` / ``integrity_label="Unknown"``
    —— 明确表示**查不到**，界面不能把它显示成"普通权限"。
    """
    target = int(pid)
    if not 0 < target <= 0xFFFFFFFF:
        raise ValueError(f"PID 必须是正整数：{pid!r}")
    return {
        "ok": True,
        "main": current_status(target).to_dict(),
        "worker": current_status().to_dict(),
        "image": file_integrity(image_path) if image_path is not None else None,
        "restart_blocked": _restart_target_is_low(),
    }


def _shell_execute_runas(arg_list: list[str]) -> int:
    """用 ShellExecuteW(..., "runas") 提交一次提权请求；返回值 >32 表示已接受。

    判据通过替换本函数验收
    "同意 / 取消"两条路径（见 `tests/selftest_elevation.py`），
    绝不真的弹 UAC。

    `ShellExecuteW` 返回 `HINSTANCE`（指针宽度），默认 `c_int` 会截断，
    所以这里显式声明 `restype` / `argtypes`。
    """
    import ctypes
    from ctypes import wintypes

    bat = PROJECT_ROOT / "run.bat"
    params = subprocess.list2cmdline(arg_list)
    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    shell32.ShellExecuteW.argtypes = (
        wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR,
        wintypes.LPCWSTR, wintypes.LPCWSTR, ctypes.c_int)
    shell32.ShellExecuteW.restype = wintypes.HANDLE
    cmd = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "cmd.exe"
    rc = shell32.ShellExecuteW(
        None, "runas", str(cmd),
        f'/d /s /c ""{bat}" {params}"', str(PROJECT_ROOT), 1)
    return int(rc) if rc is not None else 0


def _start_elevated_electron(arg_list: list[str]) -> tuple[int, bool]:
    """保留一个仅供本次交接使用的 Windows 事件，等待启动器检查完成。"""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateEventW.argtypes = (ctypes.c_void_p, wintypes.BOOL,
                                   wintypes.BOOL, wintypes.LPCWSTR)
    kernel.CreateEventW.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.CloseHandle.restype = wintypes.BOOL
    ticket = uuid.uuid4().hex
    event = kernel.CreateEventW(None, True, False, "Local\\SphereMotionRestart-" + ticket)
    if not event:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        rc = _shell_execute_runas([*arg_list, "--handoff-ticket", ticket])
        return rc, rc > 32 and kernel.WaitForSingleObject(event, 12000) == 0
    finally:
        kernel.CloseHandle(event)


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
        # 返回值 > 32 才算成功（0..32 都是错误码，SE_ERR_*）。
        rc = _shell_execute_runas(arg_list)
        if rc > 32:
            return True, f"已用管理员权限重新启动（ShellExecuteW={rc}）"
        return False, (f"提权被取消或失败（ShellExecuteW={rc}）："
                       "UAC 被点了「否」，或系统策略不允许提权")
    except Exception as exc:                               # noqa: BLE001
        return False, f"提权启动失败：{type(exc).__name__}: {exc}"


def relaunch_electron(pid: int, *, dry_run: bool = False) -> tuple[bool, str]:
    """请求用管理员权限重启 Electron，并等待旧主进程退出。

    固定走 ``run.bat electron electron-elevated --wait-electron-parent <PID>``：

    * ``electron-elevated`` 只是**请求标记**，`run.bat` 会重新验证
      真实 High/System 令牌，不能凭它跳过检查；
    * ``--wait-electron-parent`` 让提权副本**先等旧 PID 退出**再开窗口，
      避开单实例锁竞态（旧窗口还没退，新窗口已经起来）。

    ``dry_run=True`` 只返回命令字符串，不弹 UAC、不启动进程 —— 判据靠它。
    旧窗口等到启动器完成令牌与文件检查的信号后再退出。Windows
    拒绝请求或启动器未回执时，调用方保留窗口。
    """
    try:
        target = int(pid)
    except (TypeError, ValueError):
        return False, f"无效的 Electron 主进程 PID：{pid!r}"
    if not 0 < target <= 0xFFFFFFFF:
        return False, f"无效的 Electron 主进程 PID：{pid!r}"

    bat = PROJECT_ROOT / "run.bat"
    arg_list = ["electron", "electron-elevated",
                "--wait-electron-parent", str(target)]
    shown = "cmd /c " + " ".join([f'"{bat}"', *arg_list, "--handoff-ticket", "<ticket>"])

    if dry_run:
        return True, shown
    if sys.platform != "win32":
        return False, "本平台不支持提权重启（只有 Windows 有 UAC）"
    if not bat.is_file():
        return False, f"找不到启动脚本：{bat}"
    try:
        if _restart_target_is_low():
            return False, "Electron 重启目标带有低完整性标签，管理员启动仍会受限。"
        rc, ready = _start_elevated_electron(arg_list)
        if ready:
            return True, "管理员启动器已通过启动前检查"
        if rc > 32:
            return False, "管理员启动器未确认就绪，当前窗口已保留"
        return False, (f"提权请求被取消或失败（ShellExecuteW={rc}）："
                       "UAC 被点了「否」，或系统策略不允许提权")
    except Exception as exc:                               # noqa: BLE001
        return False, f"提权启动失败：{type(exc).__name__}: {exc}"


def _pid_arg(args: list[str], flag: str) -> tuple[int | None, str | None]:
    """从命令行取一个正整数 PID；非法返回 ``(None, 原因)``。"""
    try:
        i = args.index(flag)
    except ValueError:
        return None, f"缺少 {flag}"
    if i + 1 >= len(args):
        return None, f"{flag} 缺少 PID"
    raw = args[i + 1]
    if not (raw.isascii() and raw.isdigit() and len(raw) <= 10
            and 0 < int(raw) <= 0xFFFFFFFF):
        return None, f"{flag} 需要正整数 PID，拿到的是 {raw!r}"
    return int(raw), None


def _main(argv: list[str] | None = None) -> int:
    """``python apps/privilege.py`` 的三种查询（都不弹 UAC，除显式重启）。

    ``--json`` / 不带参数：当前进程的权限快照（保持旧输出兼容）；
    ``--electron-status PID [--image-path PATH]``：进程令牌与程序文件标签；
    ``--restart-electron PID [--dry-run]``：提交管理员重启请求。
    """
    args = sys.argv[1:] if argv is None else argv

    if "--electron-status" in args:
        pid, err = _pid_arg(args, "--electron-status")
        if err:
            print(json.dumps({"ok": False, "error": err},
                             ensure_ascii=False))
            return 2
        image = None
        if "--image-path" in args:
            image_index = args.index("--image-path") + 1
            if image_index < len(args):
                image = Path(args[image_index])
        print(json.dumps(electron_status(pid, image), ensure_ascii=False))
        return 0

    if "--restart-electron" in args:
        pid, err = _pid_arg(args, "--restart-electron")
        if err:
            print(json.dumps({"ok": False, "error": err},
                             ensure_ascii=False))
            return 2
        dry = "--dry-run" in args
        ok, detail = relaunch_electron(pid, dry_run=dry)
        payload: dict = {"ok": ok}
        if not ok:
            payload["error"] = detail
        elif dry:
            payload["dry_run"] = True
            payload["command"] = detail
        print(json.dumps(payload, ensure_ascii=False))
        return 0 if ok else 1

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
