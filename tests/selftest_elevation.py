"""判据：统一提权关口（2026-12-01 用户裁决「提权是设计需要」）。

## 为什么需要它

用户在 2026-12-01 明确裁决：**提权是设计需要，不是缺陷** ——
"便于我们软件开发，以及防止权限不足导致的意外失败"。

而之前的问题是**权限取决于入口**：

| 入口 | 提权？ |
| --- | --- |
| `launcher.exe`（requireAdministrator） | 是 |
| `run.bat electron` / 门厅按钮 | 是（2026-11-26 加） |
| `run.bat gui` / `run` / `calibrate` / … | **否** ← 同一台机器！ |

于是"相机能不能开"取决于用户点了哪里，而报错完全不提这件事。
现在 `run.bat` 在探测 Python **之前**有一个唯一关口，按「会不会开相机」分类。

## 本判据**不做什么**（2026-12-02 用户报"测试被安全策略阻挡、要手动确认"）

第一版直接跑 `run.bat check` / `run.bat doctor` 来验"会不会申请提权" ——
**那会真的弹 UAC**。我这边非交互 shell 自动拒绝了，所以"过了"；
用户那边就是必须手动点确认的弹窗。这是判据设计错误，不是环境问题。

**测试的职责是无人值守地失败**，不是把用户拖进来点按钮。
所以现在只验**决策**：`run.bat elevation-plan <mode>` 打印 `ELEVATE=yes|no`，
不读 config、不探测 Python、不启动程序、不申请提权。

另外加一条**结构性护栏**：`tests/` 里不许出现"跑会提权的 `run.bat` 模式"
——否则下一个人（包括我）又会不小心把 UAC 带回测试里。
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "sphere_tracker").is_dir())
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


if sys.platform != "win32":
    print("[跳过] 非 Windows —— 提权是 Windows 专用（跳过 ≠ 验证过）")
    print("判定结果：全部通过（本机不适用）")
    raise SystemExit(0)

BAT = ROOT / "run.bat"
src = BAT.read_text(encoding="utf-8")

ELEVATING = ("gui", "guiw", "run", "setup", "check", "precheck",
             "calibrate", "verify", "diag", "doctor")
PLAIN = ("install", "test", "standards", "gate", "i18n-guard", "cli", "legacy",
         "env", "elevation-plan", "elevation-cmd")

# ----------------------------------------------------------------------
print("----- 1. 关口位置与结构 -----")
gate_i = src.find('if /i not "%SM_ELEVATED%"=="1"')
probe_i = src.find(":probe")
ck("关口存在", gate_i > 0)
ck("关口在 Python 探测块之前（否则提权后要重探一遍环境）",
   0 < gate_i < probe_i if probe_i > 0 else gate_i > 0,
   f"gate={gate_i} probe={probe_i}")
ck("有 --elevated 幂等标记",
   '"%~1"=="--elevated"' in src or "'--elevated'" in src)
ck("有 --no-elevate 逃生门", "--no-elevate" in src)
ck("判据用完整性级别 S-1-16-12288", "S-1-16-12288" in src)
code_lines = [ln for ln in src.splitlines()
              if not ln.lstrip().lower().startswith("rem")]
code = "\n".join(code_lines)
ck("代码里没有 net session / fltmc（实测会误判）",
   "net session" not in code and "fltmc" not in code)

print("\n----- 2. electron 分支与新关口不重叠 -----")
ck("electron 在关口之前就分流（不会被二次提权）",
   src.find("goto :do_electron") < gate_i)
ck("两个幂等标记不同名（各认各的）",
   "electron-elevated" in src and "--elevated" in src)

print("\n----- 2b. Electron 管理员重启续跑：真实令牌 + 有界等待 -----")
_el_start = src.find("\n:do_electron\n")
_el_end = src.find("\n:direct\n")
_el_src = src[_el_start:_el_end] if 0 <= _el_start < _el_end else ""
_el_code = "\n".join(ln for ln in _el_src.splitlines()
                     if not ln.lstrip().lower().startswith("rem"))
ck("找到 :do_electron 分支", bool(_el_src))
ck("解析 --wait-electron-parent（canonical 续跑参数）",
   '"%~3"=="--wait-electron-parent"' in _el_code
   and '"%~5"=="--handoff-ticket"' in _el_code)
ck("续跑 PID 只接受正整数并通过环境变量传递",
   "$env:SM_WAIT_PID -notmatch" in _el_code
   and "[int]::TryParse" in _el_code)
ck("旧实例未按时退出会终止管理员续跑",
   "Wait-Process -InputObject $old -Timeout 20 -ErrorAction Stop" in _el_code
   and "call :wait_electron_parent\n    if errorlevel 1" in _el_code)
ck("提权副本通过启动文件检查后才通知旧实例",
   _el_code.find('if not exist "src\\main.js" exit /b 3')
   < _el_code.find("call :wait_electron_parent")
   and 0 <= _el_code.find("$signal.Set()") < _el_code.find("Wait-Process -InputObject"))
ck("续跑前重新验证真实 High/System 令牌（不凭 electron-elevated 标记）",
   "S-1-16-12288" in _el_code and "S-1-16-16384" in _el_code
   and 'if /i "%~2"=="electron-elevated" set "SM_NO_ELEVATE=1"' not in _el_code)
_token_i = _el_code.find("S-1-16-12288")
_wait_i = _el_code.find("call :wait_electron_parent")
ck("令牌检查发生在等待旧 PID 之前",
   0 <= _token_i < _wait_i, f"token={_token_i} wait={_wait_i}")
ck("打开 Electron 前有有界等待（Wait-Process -Timeout 20）",
   "Wait-Process" in _el_code and "-Timeout 20" in _el_code)
ck("缺权限 / UAC 取消返回 3",
   _el_code.count("exit /b 3") >= 2,
   f"count={_el_code.count('exit /b 3')}")
ck("electron-skip-uac 仍是显式逃生门",
   '"%~1"=="electron-skip-uac"' in _el_code)

# ----------------------------------------------------------------------
print("\n----- 3. 决策：`elevation-plan` 逐模式核对（不提权）-----")
plan_i = src.find("goto :do_elevation_plan")
ck("elevation-plan 在关口/探测之前就分流",
   plan_i > 0 and plan_i < gate_i, f"plan={plan_i} gate={gate_i}")


def plan(mode: str) -> tuple[str | None, int]:
    """问 run.bat「这个模式会不会提权」。**不会弹 UAC**。"""
    r = subprocess.run(["cmd", "/c", str(BAT), "elevation-plan", mode],
                       cwd=str(ROOT), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=60,
                       stdin=subprocess.DEVNULL)
    out = (r.stdout or "") + (r.stderr or "")
    m = re.search(r"ELEVATE=(\w+)", out)
    return (m.group(1) if m else None), r.returncode


for mode in ELEVATING:
    verdict, rc = plan(mode)
    ck(f"`{mode}` 会申请提权", verdict == "yes" and rc == 0,
       f"{verdict} rc={rc}")

for mode in PLAIN:
    verdict, rc = plan(mode)
    ck(f"`{mode}` **不**申请提权", verdict == "no" and rc == 0,
       f"{verdict} rc={rc}")

verdict, rc = plan("不存在的模式")
ck("未知模式不提权（回落图形界面那条路）", verdict == "no" and rc == 0,
   f"{verdict} rc={rc}")

# ----------------------------------------------------------------------
print("\n----- 4. 不拦：--no-elevate 仍然执行 -----")
# 这一步跑真程序，但用**不提权**的模式 + 逃生门，所以不会有 UAC、不会有 pause。
r = subprocess.run(["cmd", "/c", str(BAT), "standards", "--no-elevate"],
                   cwd=str(ROOT), capture_output=True, text=True,
                   encoding="utf-8", errors="replace", timeout=300,
                   stdin=subprocess.DEVNULL)
out = (r.stdout or "") + (r.stderr or "")
ck("standards --no-elevate 正常跑完（没有被关口拦下）",
   r.returncode == 0 and "六类检查全部通过" in out,
   f"rc={r.returncode}")
ck("普通权限下明确说了出来（用户才知道下一步查什么）",
   "普通权限" in out or "本程序需要管理员权限" in out,
   "（若本机是管理员跑就只说结论）")

# ----------------------------------------------------------------------
print("\n----- 4b. 提权命令**真的能绑定参数**（不弹 UAC）-----")
# 2026-12-02 用户报「launcher.exe 和 run.bat 都打不开」。真因：
# `:ensure_elevated` 里用了 `%*` —— 在 `call :sub` 内部它是**子过程的**参数（空），
# 于是拼出 `-ArgumentList '','--elevated'`，PowerShell 直接拒绝：
#   "Cannot validate argument on parameter 'ArgumentList'. The argument is null or empty."
# 提权副本从来没被拉起过，而判据与手工验证都把这条错误看成了"UAC 被取消"。
#
# 这段的验法：`run.bat elevation-cmd <mode>` 把**真要执行的** PowerShell 命令
# 原样打印出来，判据取其中的 `-ArgumentList` 片段，交给真实的 `Start-Process`
# 去绑定 —— 但目标换成 `cmd.exe`（立刻退出）且**不带 `-Verb RunAs`**，
# 所以既能触发同一个参数校验，又不会弹 UAC、不会启动本项目。


def elev_cmd(mode: str) -> str:
    """拿 `run.bat elevation-cmd <mode>` 打印的那条命令。"""
    r = subprocess.run(["cmd", "/c", str(BAT), "elevation-cmd", mode],
                       cwd=str(ROOT), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=60,
                       stdin=subprocess.DEVNULL)
    line = (r.stdout or "") + (r.stderr or "")
    return line.strip().removeprefix("PS:")


def arg_list_of(cmd: str) -> str | None:
    m = re.search(r"-ArgumentList (.+?) -Verb ", cmd)
    return m.group(1).strip() if m else None


def ps_binds(arg_list: str) -> tuple[bool, str]:
    """校验这个 ArgumentList 能不能被 Start-Process 绑定（**不启动任何进程**）。

    做法：给一个**不存在的** FilePath，且**不带** `-Verb RunAs`。
    PowerShell 先做参数绑定、再解析文件路径，所以：
      * 列表里有空元素 → 报 `ArgumentList` 相关错误（正是要抓的）；
      * 列表合法        → 报"找不到文件"，说明绑定通过了。
    不弹 UAC、不起进程 —— 比拿 cmd.exe 去 `-Wait` 安全得多
    （第一版用 `-Wait` 跑真程序，cmd 不退出，判据自己挂了 120 s）。
    """
    ps = ("$ErrorActionPreference='Stop'; "
          "Start-Process -FilePath "
          "'C:\\__sm_no_such_program__\\nope.exe' "
          f"-ArgumentList {arg_list}")
    r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                        "-Command", ps],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=60,
                       stdin=subprocess.DEVNULL)
    detail = ((r.stdout or "") + (r.stderr or "")).strip()
    return ("ArgumentList" not in detail), detail


for mode in ("", "gui", "guiw"):
    cmd = elev_cmd(mode)
    label = mode or "(无参数，等于双击)"
    args = arg_list_of(cmd)
    ck(f"{label}：命令里能提取到 -ArgumentList", args is not None, cmd[:100])
    if args is None:
        continue
    ck(f"{label}：列表里没有空参数（'' 会被 PowerShell 拒绝）",
       "''" not in args.replace('"', "'"), args)
    ok, detail = ps_binds(args)
    ck(f"{label}：Start-Process 真的能绑定这个参数表", ok,
       "" if ok else detail.splitlines()[0][:120] if detail else "")

# 反向自证：把当初那种写法喂进同一条通道，**必须**报"null or empty"。
ok_bad, detail_bad = ps_binds("'','--elevated'")
ck("反证：空参数列表会被同一条通道判红（判据不空转）", not ok_bad)
ck("反证：报的正是 ArgumentList 为空", "ArgumentList" in detail_bad
   or "null or empty" in detail_bad, detail_bad.splitlines()[0][:100]
   if detail_bad else "")

# 源码不变量：这类 bug 的形态只有两种，都钉住。
# ⚠ 必须切**标签定义**（行首 `:ensure_elevated`），不能切 `call :ensure_elevated`：
# 第一版用裸字符串切，第一个命中是顶部的 `call`，于是把整个脚本（含顶层
# `set "SM_ORIG_ARGS=%*"`）都算进了子过程范围，假红一条。
_label = "\n:ensure_elevated\n"
ck("找到 :ensure_elevated 标签定义", _label in src)
elev_src = (src.split(_label, 1)[1].split("\n:elevation-cmd", 1)[0]
            if _label in src else "")
code_elev = "\n".join(ln for ln in elev_src.splitlines()
                      if not ln.lstrip().lower().startswith("rem"))
ck(":ensure_elevated 里**不许**用 %*（子过程里它是空的）",
   "%*" not in code_elev, code_elev[:80])
ck("参数在脚本顶层被捕获（SM_ORIG_ARGS）", 'set "SM_ORIG_ARGS=%*"' in src)
ck("幂等标记扫整串，而不是只判 %~1", "--elevated" in src
   and 'if /i not "%~1"=="--elevated"' not in src)

# ----------------------------------------------------------------------
print("\n----- 4c. 三态提权返回码契约（2026-12-03「打不开」的两处真因）-----")
# ## 两个致命缺陷（都已实测复现，见本节末尾的**真实跑一遍**）
#
# ① 调用点无条件 `exit /b 0`：`call :ensure_elevated` 之后不管返回值都退出。
#    `:ensure_elevated` 在"**已经是管理员**"时返回 0（双击 launcher.exe 走的
#    就是这条路 —— 它的清单是 requireAdministrator），于是进程直接退出，
#    Python 没探测、GUI 没启动、也没有任何报错。用户看到的就是"打不开"。
# ② `:ensure_elevated` 尾行写死 `exit /b 1`：普通权限下提权副本**成功**拉起，
#    调用点却把它当成失败 → 跳 :elevation_failed → pause 报"未启动"。
#
# 两个方向都错，所以返回码必须是**三态**（0 已提权继续 / 2 已拉起副本 /
# 1 失败），且调用点必须按 `>= N` 先判 2 再判 1。
ck(":ensure_elevated 的三个返回码都在（0 / 1 / 2）",
   "endlocal & exit /b 0" in code_elev
   and "exit /b 1" in code_elev
   and "exit /b 2" in code_elev,
   " ".join(ln.strip() for ln in code_elev.splitlines()
            if ln.strip().startswith("exit /b"))[:120])
ck(":ensure_elevated 不再写死 `exit /b 1` 表示成功（旧 bug ②）",
   code_elev.rstrip().splitlines()[-1].strip() == "exit /b 2",
   code_elev.rstrip().splitlines()[-1].strip() if code_elev else "")

# 调用点：从 `call :needs_elevation "%MODE%"` 往后取到匹配的 `)`。
_gate = src.split('call :needs_elevation "%MODE%"', 1)
call_block = _gate[1] if len(_gate) == 2 else ""
_depth, _end = 0, len(call_block)
for _i, _ch in enumerate(call_block):
    if _ch == "(":
        _depth += 1
    elif _ch == ")":
        _depth -= 1
        if _depth == 0:
            _end = _i
            break
call_code = "\n".join(ln for ln in call_block[:_end].splitlines()
                      if not ln.lstrip().lower().startswith("rem"))
ck("调用点找到了", "call :ensure_elevated" in call_code, call_code[:80])
_i2 = call_code.find("if errorlevel 2 exit /b 0")
_i1 = call_code.find("if errorlevel 1 goto :elevation_failed")
ck("调用点先判 2 再判 1（`if errorlevel N` 是 >=N，顺序错了会把成功当失败）",
   0 <= _i2 < _i1, f"two={_i2} one={_i1}")
ck("调用点不再无条件 `exit /b 0`（旧 bug ①：不看返回值就退出）",
   not re.search(r"^\s*exit /b 0\s*$", call_code, re.M),
   " | ".join(ln.strip() for ln in call_code.splitlines()
              if "exit /b" in ln)[:140])

# PowerShell 失败必须能被 cmd 看见：Start-Process 的失败是**非终止错误**，
# 不带 try/catch 时 powershell.exe 仍以 0 退出（本机实测）→ "用户点了否"
# 会被当成"副本已拉起"，父进程安静退出、一个窗口都没有。
ck("Start-Process 外面有 try/catch 并 exit 1（非终止错误不改退出码）",
   "catch { exit 1 }" in code_elev and "-ErrorAction Stop" in code_elev,
   code_elev[-160:].replace("\n", " "))

# 参数进管道前必须加引号：没有参数时裸 `echo  | findstr` 会让 findstr
# 从 stdin 读、卡住等输入；参数带 `|` / `&` 会拆开管道。
ck("findstr 之前的 echo 加了引号（空参数/特殊字符不破坏管道）",
   'echo "%SM_ORIG_ARGS%" | findstr' in src
   and "echo %SM_ORIG_ARGS% | findstr" not in src)

# ----------------------------------------------------------------------
print("\n----- 4d. 三态**真实跑一遍**（替身掉 whoami / PowerShell，不弹 UAC）-----")
# 静态断言只能证明"代码长得对"。这里把两条外部依赖换成替身：
#   * whoami 判定 → 直接 set SM_HIGH=1（模拟"已经是管理员"）
#   * powershell  → cmd /c exit 0|1（模拟"UAC 同意 / 取消"）
# 然后真跑 cmd，看控制流与退出码。写在仓库根目录（.gitignore 的 `/*` 覆盖），
# 用完立刻删 —— 判据不许在仓库里留垃圾。
import subprocess as _sp
import tempfile

_WHOAMI = ('for /f "tokens=*" %%L in (\'whoami /groups ^| findstr '
           '/c:"S-1-16-12288"\') do set "SM_HIGH=1"')
_PS = ('powershell -NoProfile -ExecutionPolicy Bypass -Command ^\n'
       '  "try { Start-Process -FilePath \'%~f0\' -ArgumentList %SM_ELEV_LIST% '
       '-Verb RunAs -WorkingDirectory \'%~dp0\' -ErrorAction Stop } '
       'catch { exit 1 }"\n'
       'if errorlevel 1 exit /b 1\n'
       'rem 副本已经起来了（UAC 已同意）：父进程的任务到此为止。\n'
       'exit /b 2\n')
_MARK = "\n:ui_gui\necho REACHED_LAUNCH=1\nexit /b 0\n"
_flat = src.replace("\r\n", "\n")
_anchor_ok = (_WHOAMI in _flat and _PS in _flat and _flat.count("\n:ui_gui\n") == 1
              and 'call :needs_elevation "%MODE%"' in _flat)
ck("三态探针的锚点都在（改了 run.bat 就要同步改这里）", _anchor_ok)


def _run_case(text: str) -> tuple[int, bool]:
    """跑一份探针，返回 (退出码, 是否走到了启动分支)。"""
    with tempfile.NamedTemporaryFile("wb", suffix=".bat", prefix="_sm_elev_",
                                     dir=str(ROOT), delete=False) as fh:
        path = Path(fh.name)
        fh.write(text.replace("\n", "\r\n").encode("utf-8"))
    try:
        r = _sp.run(["cmd", "/c", str(path), "guiw"], cwd=str(ROOT),
                    capture_output=True, text=True, encoding="utf-8",
                    errors="replace", timeout=120, stdin=_sp.DEVNULL)
        out = (r.stdout or "") + (r.stderr or "")
        return r.returncode, "REACHED_LAUNCH=1" in out
    finally:
        path.unlink(missing_ok=True)


if _anchor_ok:
    # A：已是管理员 → :ensure_elevated 返回 0 → **必须继续**启动（旧 bug ①）
    rc, reached = _run_case(
        _flat.replace(_WHOAMI, 'set "SM_HIGH=1"')
             .replace("\n:ui_gui\n", _MARK, 1))
    ck("已是管理员时**继续启动**（旧 bug ①：无条件 exit /b 0 → 静默退出）",
       rc == 0 and reached, f"rc={rc} reached={reached}")

    # B：提权副本拉起成功 → 父进程退出 0，且不该自己再启动一遍
    rc, reached = _run_case(
        _flat.replace(_PS, 'cmd /c exit 0\nexit /b 2\n')
             .replace("\n:ui_gui\n", _MARK, 1))
    ck("拉起提权副本后父进程 exit 0（旧 bug ②：写死 exit /b 1 → 误报失败）",
       rc == 0 and not reached, f"rc={rc} reached={reached}")

    # C：UAC 被取消 → :elevation_failed → exit /b 3，且不启动
    rc, reached = _run_case(
        _flat.replace(_PS, 'cmd /c exit 1\nexit /b 1\n')
             .replace("\n:ui_gui\n", _MARK, 1))
    ck("UAC 取消时 exit 3 并说「未启动」",
       rc == 3 and not reached, f"rc={rc} reached={reached}")


# ----------------------------------------------------------------------
print("\n----- 5. 护栏：tests/ 里不许真的触发 UAC -----")
# 判据跑提权模式 = 弹 UAC = 需要人点。这是"测试为了什么"的问题，不是风格。
#
# ⚠ `electron` 必须在这张禁止表里：它有**自己的一套**提权（在统一关口之前
# 就 `goto :do_electron`），所以不走 `needs_elevation` 的名单。2026-12-02
# 实测：i18n 判据点门厅的「Electron 工作台」按钮 → 三个 `Start-Process -Verb
# RunAs` 挂在那里等用户点确认，而判据全绿。
tests_dir = ROOT / "tests"
forbidden = ELEVATING + ("electron",)
offenders: list[str] = []
invoke = re.compile(
    r"""run_bat\(\s*["'](?:""" + "|".join(forbidden) + r""")["']""")
invoke_bat = re.compile(
    r"""["']run\.bat["']\s*,\s*["'](?:""" + "|".join(forbidden) + r""")["']""")
for p in sorted(tests_dir.glob("*.py")):
    if p.name == Path(__file__).name:
        continue                       # 本文件用 elevation-plan，写在这里说明
    text = p.read_text(encoding="utf-8", errors="replace")
    code_only = "\n".join(ln for ln in text.splitlines()
                          if not ln.lstrip().startswith("#"))
    for pat in (invoke, invoke_bat):
        for m in pat.finditer(code_only):
            offenders.append(f"{p.name}: {m.group(0)}")
ck("没有判据直接跑会提权的 run.bat 模式（否则必然弹 UAC）",
   not offenders, "; ".join(offenders[:3]))

# ----------------------------------------------------------------------
print("\n----- 6. 统一权限模块 apps/privilege.py 与 GUI 接线 -----")
import json as _json
import os as _os
from unittest.mock import patch
from apps import privilege as _priv
from apps import _gui_app as _gui_app

_st = _priv.current_status()
ck("current_status() 返回 PrivilegeStatus 且 is_admin 口径一致",
   isinstance(_st, _priv.PrivilegeStatus)
   and _st.is_admin == (_st.integrity_rid >= _priv.RID_HIGH),
   f"{_st}")

_whoami = _sp.run(["whoami", "/groups"], capture_output=True, text=True,
                  encoding="utf-8", errors="replace", timeout=30)
_whoami_high = "S-1-16-12288" in (_whoami.stdout or "")
ck("privilege.is_admin() 与真实 whoami /groups S-1-16-12288 一致",
   _priv.is_admin() == _whoami_high and _st.is_admin == _whoami_high,
   f"priv={_priv.is_admin()} whoami={_whoami_high} rid={_st.integrity_rid}")

_rank_gui = _gui_app._process_integrity_rank(_os.getpid())
_expected_rank = 2 if _st.integrity_rid >= _priv.RID_HIGH else 1
ck("_gui_app._process_integrity_rank() 委托 privilege 且换算 1/2 正确",
   _rank_gui == _expected_rank,
   f"gui={_rank_gui} expected={_expected_rank}")

_ok_dry, _cmd_dry = _priv.relaunch_as_admin("guiw", dry_run=True)
ck("relaunch_as_admin(dry_run=True) 含 run.bat / guiw / --elevated 且不弹 UAC",
   _ok_dry and "run.bat" in _cmd_dry and "guiw" in _cmd_dry
   and "--elevated" in _cmd_dry,
   _cmd_dry)

_cli = _sp.run([sys.executable, "-B", str(ROOT / "apps" / "privilege.py"), "--json"],
               cwd=str(ROOT), capture_output=True, text=True,
               encoding="utf-8", errors="replace", timeout=30)
_cli_data = _json.loads(_cli.stdout) if _cli.returncode == 0 and _cli.stdout.strip() else {}
ck("apps/privilege.py --json 退出 0 且输出与 current_status() 一致",
   _cli.returncode == 0 and _cli_data == _st.to_dict(),
   f"rc={_cli.returncode} data={_cli_data}")


def _priv_cli(*args: str) -> tuple[int, dict]:
    _p = _sp.run([sys.executable, "-B", str(ROOT / "apps" / "privilege.py"),
                  *args],
                 cwd=str(ROOT), capture_output=True, text=True,
                 encoding="utf-8", errors="replace", timeout=30,
                 stdin=_sp.DEVNULL)
    try:
        _payload = _json.loads((_p.stdout or "").strip() or "{}")
    except _json.JSONDecodeError:
        _payload = {}
    return _p.returncode, _payload


print("\n----- 6a. --electron-status：真实 PID / 未知 / 非法 -----")
# main 用**真实存在的进程**（本判据自己）；worker 是 CLI 子进程它自己。
_rc, _es = _priv_cli("--electron-status", str(_os.getpid()))
_main = _es.get("main") if isinstance(_es, dict) else None
_worker = _es.get("worker") if isinstance(_es, dict) else None
ck("--electron-status <真实 PID> 退出 0 且 ok=true",
   _rc == 0 and isinstance(_es, dict) and _es.get("ok") is True,
   f"rc={_rc} {str(_es)[:100]}")
ck("main 是真实主进程令牌（与 whoami/current_status 一致，不冒充普通权限）",
   _main == _st.to_dict() and bool(_main and _main.get("known")),
   f"main={_main} st={_st.to_dict()}")
ck("worker 是诊断进程自己的令牌（与 current_status() 一致）",
   _worker == _st.to_dict(), f"worker={_worker}")

_rc, _unk = _priv_cli("--electron-status", "99999999")
_um = _unk.get("main") if isinstance(_unk, dict) else None
ck("不存在的 PID → ok=true，但 main 明确 Unknown（RID<0，known=false）",
   _rc == 0 and _unk.get("ok") is True
   and bool(_um) and _um.get("known") is False
   and _um.get("integrity_rid") == -1
   and _um.get("integrity_label") == "Unknown",
   f"rc={_rc} main={_um}")

for _bad_pid in ("0", "abc", "-1", "4294967296"):
    _rc, _bad = _priv_cli("--electron-status", _bad_pid)
    ck(f"--electron-status {_bad_pid!r} 被拒绝（ok=false，退出非 0）",
       _rc != 0 and isinstance(_bad, dict) and _bad.get("ok") is False,
       f"rc={_rc} {_bad}")

_rc, _image = _priv_cli("--electron-status", str(_os.getpid()),
                        "--image-path", str(ROOT / "missing-electron-probe.exe"))
ck("无法查询程序文件时保留令牌结果，文件标签明确未知",
   _rc == 0 and _image.get("main", {}).get("known") is True
   and _image.get("image", {}).get("known") is False
   and _image.get("image", {}).get("integrity_rid") is None)

print("\n----- 6b. --restart-electron：dry / 模拟 UAC 同意与取消（不弹 UAC）-----")
_ok, _shown = _priv.relaunch_electron(_os.getpid(), dry_run=True)
ck("dry_run 用固定 run.bat + canonical 参数，且不弹 UAC",
   _ok and "run.bat" in _shown
   and "electron electron-elevated --wait-electron-parent" in _shown
   and str(_os.getpid()) in _shown, _shown)

_orig_start = _priv._start_elevated_electron
_seen: list[list[str]] = []
try:
    def _fake_accept(arg_list):
        _seen.append(list(arg_list))
        return 42, True

    _priv._start_elevated_electron = _fake_accept
    _ok_acc, _msg_acc = _priv.relaunch_electron(4321)
    ck("模拟 UAC 同意：ok=true，参数是 canonical 续跑形式",
       _ok_acc and _seen and _seen[-1] == ["electron", "electron-elevated",
                                           "--wait-electron-parent", "4321"],
       f"{_seen[-1] if _seen else None} {_msg_acc}")

    _priv._start_elevated_electron = lambda _arg_list: (5, False)
    _ok_deny, _msg_deny = _priv.relaunch_electron(4321)
    ck("模拟 UAC 取消：ok=false 且说明是取消/权限问题（不抛异常）",
       not _ok_deny and ("取消" in _msg_deny or "失败" in _msg_deny),
       _msg_deny)
    _priv._start_elevated_electron = lambda _arg_list: (42, False)
    _ok_wait, _msg_wait = _priv.relaunch_electron(4321)
    ck("Windows 接受但启动器未回执：保留当前窗口",
       not _ok_wait and "保留" in _msg_wait, _msg_wait)
finally:
    _priv._start_elevated_electron = _orig_start

with tempfile.TemporaryDirectory() as _runtime_fixture:
    _base = Path(_runtime_fixture)
    _dist = _base / "electron" / "node_modules" / "electron" / "dist"
    _dist.mkdir(parents=True)
    (_base / "run.bat").touch()
    (_dist / "electron.exe").touch()
    with patch.object(_priv, "PROJECT_ROOT", _base), \
            patch.object(_priv, "file_integrity") as _probe, \
            patch.object(_priv, "_start_elevated_electron", return_value=(42, True)) as _submit:
        _low_label = {"known": True, "integrity_rid": _priv.RID_LOW, "inherited": True}
        _probe.return_value = _low_label
        ck("别名还未创建时，不能用源文件猜重启目标的标签",
           not _priv._restart_target_is_low() and not _probe.called)
        _target = _dist / "SphereMotion.exe"
        _target.touch()
        _blocked, _why = _priv.relaunch_electron(4321)
        ck("已确定的低完整性重启目标在提交 UAC 前被拒绝",
           not _blocked and "低完整性" in _why and not _submit.called
           and _probe.call_args.args == (_target,), _why)
        _probe.return_value = {"known": False, "integrity_rid": None, "inherited": False}
        ck("标签查询失败仍走原 UAC 流程", _priv.relaunch_electron(4321)[0] and _submit.call_count == 1)
        _probe.return_value = {"known": True, "integrity_rid": None, "inherited": False}
        ck("没有文件标签仍走原 UAC 流程", _priv.relaunch_electron(4321)[0] and _submit.call_count == 2)

_rc, _rd = _priv_cli("--restart-electron", "4321", "--dry-run")
ck("--restart-electron --dry-run 输出 ok=true + canonical 命令（不弹 UAC）",
   _rc == 0 and isinstance(_rd, dict) and _rd.get("ok") is True
   and "electron electron-elevated --wait-electron-parent 4321"
   in str(_rd.get("command", "")),
   f"rc={_rc} {_rd}")

ck("App 与 HubWindow 均提供 restart_as_admin 入口",
   callable(getattr(_gui_app.App, "restart_as_admin", None))
   and callable(getattr(_gui_app.HubWindow, "restart_as_admin", None)))

# ----------------------------------------------------------------------
print("\n----- 7. 全链路权限状态（query_app_state / doctor / Electron 桥）-----")
_q = _sp.run([sys.executable, "-B", str(ROOT / "apps" / "tools" / "query_app_state.py"), "status"],
             cwd=str(ROOT), capture_output=True, text=True,
             encoding="utf-8", errors="replace", timeout=30)
_q_doc = _json.loads(_q.stdout) if _q.returncode == 0 and _q.stdout.strip() else {}
_q_data = _q_doc.get("data") if isinstance(_q_doc, dict) else {}
ck("query_app_state status 返回 ok=true 且含与 apps/privilege.py 一致的 privilege 快照",
   _q.returncode == 0 and _q_doc.get("ok") is True
   and isinstance(_q_data, dict) and _q_data.get("privilege") == _st.to_dict(),
   f"rc={_q.returncode} priv={_q_data.get('privilege') if isinstance(_q_data, dict) else None}")
ck("query_app_state status 含 profile_mode 与 calibration.stereo.intrinsics_only",
   isinstance(_q_data, dict) and "profile_mode" in _q_data
   and isinstance(_q_data.get("calibration", {}).get("stereo", {}).get("intrinsics_only"), bool))

_cam_src = (ROOT / "apps" / "tools" / "cameras.py").read_text(encoding="utf-8", errors="replace")
_doc_pos = _cam_src.find("def cmd_doctor(")
_doc_body = _cam_src[_doc_pos:_doc_pos + 3500] if _doc_pos >= 0 else ""
ck("cameras.py cmd_doctor() 接入 privilege.current_status() 报告权限状态",
   "privilege" in _doc_body and "current_status()" in _doc_body)

_e_main = (ROOT / "electron" / "src" / "main.js").read_text(encoding="utf-8", errors="replace")
_e_pre = (ROOT / "electron" / "src" / "preload.js").read_text(encoding="utf-8", errors="replace")
_e_html = (ROOT / "electron" / "src" / "index.html").read_text(encoding="utf-8", errors="replace")
_e_app = (ROOT / "electron" / "src" / "app.js").read_text(encoding="utf-8", errors="replace")
ck("Electron 主进程 / preload / 顶栏均已接好 relaunchAsAdmin 与 priv-chip",
   "shell:relaunchAsAdmin" in _e_main
   and "relaunchAsAdmin" in _e_pre
   and 'id="priv-chip"' in _e_html
   and "renderPrivilege" in _e_app
   and "relaunchAsAdmin" in _e_app)

print(f"\n共 {len(checks)} 项，不达标 {len(checks) - sum(1 for _, o in checks if o)} 项")
print(f"判定结果：{'全部通过' if ok_all else '有不达标项'}")
raise SystemExit(0 if ok_all else 1)
