"""判据：Python 探测只有一份产地 + 启动器失败语义（B-244）。

## 为什么需要它

`run.bat` 与 `native/launcher/main.go` 曾经**各写一份** Python 候选表，
而且已经不一致了：Go 有 `ProgramData\\anaconda3`、bat 没有；
bat 多一行重复、还试 `python3`。同一台机器于是可能
「exe 说没环境、双击 run.bat 却启动成功」—— 用户无法判断该信谁。

现在唯一的产地是 `run.bat env`：它先看安装器登记的指针、再按 conda 位置、
最后看 PATH，每个候选都真跑一次 `import cv2, numpy`。
`launcher.exe` 只读它的 `PY=<路径>` 结论。

## 本判据守什么

1. `run.bat env` 真的存在，且输出 `PY=` / `SOURCE=` / `VERSION=`（机器可读）；
2. `run.bat` 的候选表**没有重复行**（以前有），且含 `ProgramData\\anaconda3`；
3. `main.go` **不再有** `pythonCandidates` / `probe`（两份产地已删）；
4. `main.go` 的 `findPython` 改成调 `run.bat env`；
5. 失败语义：`legacy` 返回 4（不是 0）、`gui` 的 rc=2 有专门说明。
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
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


BAT = ROOT / "run.bat"
GO = ROOT / "native" / "launcher" / "main.go"

if sys.platform != "win32":
    print("[跳过] 非 Windows（跳过 ≠ 验证过）")
    print("判定结果：全部通过（本机不适用）")
    raise SystemExit(0)

# ----------------------------------------------------------------------
print("----- 1. `run.bat env` 可用且机器可读 -----")
r = subprocess.run(["cmd", "/c", str(BAT), "env"], cwd=str(ROOT),
                   capture_output=True, text=True, encoding="utf-8",
                   errors="replace", timeout=120, stdin=subprocess.DEVNULL)
out = (r.stdout or "") + (r.stderr or "")
ck("env 退出码 0", r.returncode == 0, f"rc={r.returncode}")
ck("输出含 PY=<路径>", "PY=" in out and "python.exe" in out.lower())
ck("输出含 SOURCE=（机器可辨来源）", "SOURCE=" in out)
ck("输出含 VERSION=", "VERSION=" in out)
ck("输出含 OPENCV=（依赖也报了）", "OPENCV=" in out)

# ----------------------------------------------------------------------
print("\n----- 2. 候选表唯一且无重复 -----")
src = BAT.read_text(encoding="utf-8")
cands = [ln.strip() for ln in src.splitlines()
         if ln.strip().startswith("call :probe \"")]
ck("候选表非空", len(cands) >= 5, f"{len(cands)} 条")
ck("没有重复候选（以前有一模一样的两行）",
   len(cands) == len(set(cands)),
   str([x for x in cands if cands.count(x) > 1][:2]))
ck("含 ProgramData\\anaconda3（以前只有 Go 侧有）",
   any("ProgramData" in c and "anaconda3" in c for c in cands))
ck("候选表注释标明它是唯一产地",
   "候选表是**唯一产地**" in src or "唯一产地" in src)

# ----------------------------------------------------------------------
print("\n----- 3. Go 侧不再有第二份探测 -----")
go = GO.read_text(encoding="utf-8")
ck("`pythonCandidates` 已删除（否则又是一份产地）",
   "func pythonCandidates" not in go)
ck("`probe()` 已删除（重复了 bat 的 import cv2 判定）",
   "func probe(" not in go)
ck("findPython 调 `run.bat env`",
   '"env"' in go and '"cmd", "/c", bat' in go)
ck("findPython 解析 `PY=` 行", 'HasPrefix(line, "PY=")' in go)

# ----------------------------------------------------------------------
print("\n----- 4. 失败语义不再被抹平 -----")
ck("legacy 返回 4（不是 0：否则分不清成功与已废止）",
   "exit /b 4" in src)
ck("gui 的 rc=2 有专门说明（单实例冲突不是'异常退出'）",
   '已经有一个窗口在运行了' in src)
ck("gui 的 rc=3 有专门说明（提权被拒不是故障）",
   "没有拿到管理员权限，程序没有启动" in src)

# ----------------------------------------------------------------------
print("\n----- 5. 登记过的环境坏了不再静默 -----")
ck("指针失效时给出警告（以前静默跳过）",
   "登记的 Python 跑不起来" in src)
ck("警告里给了可执行下一步（run.bat install）",
   "run.bat install（会重新登记）" in src)

# ----------------------------------------------------------------------
print("\n----- 6. 日志位置在主路径可见 -----")
ck("gui 分支提示日志位置", "日志： logs\\" in src or "日志： logs/" in src)
ck("guiw（双击）不打印（无终端）",
   'if /i not "%MODE%"=="guiw"' in src)

print(f"\n共 {len(checks)} 项，不达标 {len(checks) - sum(1 for _, o in checks if o)} 项")
print(f"判定结果：{'全部通过' if ok_all else '有不达标项'}")
raise SystemExit(0 if ok_all else 1)
