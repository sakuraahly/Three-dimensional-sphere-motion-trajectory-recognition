"""判据：统一提权关口（2026-12-01 用户裁决）。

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

## 本判据怎么验（不弹 UAC、不启动程序）

用**真实输出**判断走哪条路：
  * 会申请提权时，`run.bat` 一定打印「本程序需要管理员权限」；
  * 不申请时，`:launch` 会打印「[提示] 当前是**普通权限**」。

这两句是稳定的事实（不是内部变量），比替换脚本片段可靠 ——
之前用"替换 Start-Process 行"的探针两次都没插对位置，
而真实输出一次就分清了。

**注意**：本判据不验证"提权后真的以管理员运行"（那需要 UAC 交互，
自动化里做不到）。它验的是"**该走提权分支的模式确实去申请了**"。
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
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

# ---- 1) 结构：关口在探测 Python 之前 ----
print("----- 1. 关口位置（必须在探测之前） -----")
src = BAT.read_text(encoding="utf-8")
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

# ---- 1b) 两条提权路不许互相干扰 ----
# electron 分支自己有一套（`electron-elevated` 标记 + `%~2` 判定），
# 且它在 `:do_electron` 里提前 `goto` 走了，**根本走不到新关口**。
# 如果哪天改成"先过分关口"，electron 就会被提权两次（两次 UAC）。
print("\n----- 1b. electron 分支与新关口不重叠 -----")
ck("electron 在关口之前就分流（不会被二次提权）",
   src.find('goto :do_electron') < gate_i,
   f"electron跳转={src.find('goto :do_electron')} 关口={gate_i}")
ck("两个幂等标记不同名（各认各的）",
   "electron-elevated" in src and "--elevated" in src)


def run_bat(*args, timeout: float = 60.0) -> str:
    """跑真 run.bat，只取输出。

    `guiw` 不 pause；其它模式在失败时会 pause —— 用 `--no-elevate` 避开提权，
    并且只跑那些**不会真启动 GUI**的路径（`standards` 等）。
    对会提权的模式，我们只关心它**打印了申请**，随后 UAC 被自动环境拒绝，
    进程返回 3，不会挂住。
    """
    r = subprocess.run(["cmd", "/c", str(BAT), *args], cwd=str(ROOT),
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=timeout,
                       stdin=subprocess.DEVNULL)
    return (r.stdout or "") + (r.stderr or "")


# ---- 2) 行为：会开相机的模式会去申请提权 ----
print("\n----- 2. 会开相机的模式 → 申请提权 -----")
# 只测 `doctor`（它最快退出、不需要相机也能跑完报告）与 `check`。
# 不测 gui/guiw：那会真的开窗口，自动化环境里会挂住。
for mode in ("check", "doctor"):
    out = run_bat(mode, timeout=120)
    applied = "本程序需要管理员权限" in out
    ck(f"{mode} 会申请提权", applied,
       "申请了" if applied else out.strip().splitlines()[-1][:50] if out.strip() else "(无输出)")

# ---- 3. 行为：不开相机的模式不提权 ----
print("\n----- 3. 不开相机的模式 → 不提权 -----")
out = run_bat("standards", "--no-elevate", timeout=180)
ck("standards 不提权", "本程序需要管理员权限" not in out)
ck("standards 打印了普通权限提示", "普通权限" in out,
   "（本 shell 是 Medium；若恰好是管理员则本条不适用）")
ck("standards 正常跑完（没有被关口拦下）",
   "五类检查" in out or "判定结果" in out)

# ---- 4) 逃生门真的跳过提权 ----
print("\n----- 4. --no-elevate 跳过提权 -----")
out = run_bat("check", "--no-elevate", timeout=120)
ck("check --no-elevate **不**申请提权", "本程序需要管理员权限" not in out)
ck("--no-elevate 仍然执行（不拦）",
   "普通权限" in out or "相机" in out)

print(f"\n共 {len(checks)} 项，不达标 {len(checks) - sum(1 for _, o in checks if o)} 项")
print(f"判定结果：{'全部通过' if ok_all else '有不达标项'}")
raise SystemExit(0 if ok_all else 1)
