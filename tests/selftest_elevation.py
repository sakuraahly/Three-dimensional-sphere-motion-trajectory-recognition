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

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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

print(f"\n共 {len(checks)} 项，不达标 {len(checks) - sum(1 for _, o in checks if o)} 项")
print(f"判定结果：{'全部通过' if ok_all else '有不达标项'}")
raise SystemExit(0 if ok_all else 1)
