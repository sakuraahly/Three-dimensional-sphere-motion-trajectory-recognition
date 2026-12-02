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
         "env", "elevation-plan")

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
   r.returncode == 0 and "五类检查全部通过" in out,
   f"rc={r.returncode}")
ck("普通权限下明确说了出来（用户才知道下一步查什么）",
   "普通权限" in out or "本程序需要管理员权限" in out,
   "（若本机是管理员跑就只说结论）")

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
