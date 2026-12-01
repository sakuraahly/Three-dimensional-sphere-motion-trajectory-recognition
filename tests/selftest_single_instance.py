"""判据：GUI 单实例锁真的能挡住第二个进程（B-147）。

## 为什么需要它

`docs/待办清单.md` 的 B-147 写着"全仓无 Mutex" —— 但那是**过时描述**：
`apps/_gui_app.py` 早已用 `msvcrt.locking` 做了文件锁（2026-11-08 从"绑端口"
换过来的，因为端口会出现"绑不上但不是我们的实例"的假阳性）。

过时的待办比没有待办更危险：下一个人会照它去"实现单实例"，而实现已经有了，
于是要么重复造一遍（两套锁互相不认），要么把现有的删掉重写。

所以本判据守两件事：
1. **行为**：真的起三个进程验证"首个拿到 / 第二个被挡 / 前一个退出后能重拿"；
2. **事实**：锁是文件锁而不是端口锁（端口那套的假阳性理由写在实现注释里）。

## 为什么不启动 GUI

起真窗口会占屏幕、还要等 Tk 初始化，而这里要验的只是锁本身。
`_claim_single_instance()` 是纯函数式的（不碰界面），可以直接在子进程里调。
"""
import subprocess
import sys
import tempfile
import time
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
    print("[跳过] 非 Windows —— 单实例锁是 Windows 专用（跳过 ≠ 验证过）")
    print("判定结果：全部通过（本机不适用）")
    raise SystemExit(0)

# 子进程脚本：拿锁、报结果、按要求持有一会儿。
# 用临时文件而不是 -c：参数里的引号在 Windows 上很容易被 cmd 吃掉。
with tempfile.TemporaryDirectory(prefix="lock_probe_") as td:
    script = Path(td) / "holder.py"
    script.write_text(
        "import sys, time\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from apps import _gui_app\n"
        "ok = _gui_app._claim_single_instance()\n"
        "print('CLAIMED' if ok else 'BLOCKED', flush=True)\n"
        "if ok:\n"
        "    time.sleep(float(sys.argv[1]) if len(sys.argv) > 1 else 0.0)\n",
        encoding="utf-8")

    def claim(hold: str = "0") -> str:
        r = subprocess.run([sys.executable, str(script), hold],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=60)
        out = (r.stdout or "").strip().splitlines()
        return out[0] if out else f"(空, rc={r.returncode})"

    # ---- 1) 首个实例 ----
    print("----- 1. 首个实例拿锁 -----")
    first = claim()
    ck("首个实例拿到锁", first == "CLAIMED", first)

    # ---- 2) 持锁期间第二个必须被挡 ----
    print("\n----- 2. 持锁期间第二个实例被挡 -----")
    holder = subprocess.Popen([sys.executable, str(script), "8"],
                              stdout=subprocess.PIPE, text=True,
                              encoding="utf-8", errors="replace")
    line = (holder.stdout.readline() or "").strip()
    print(f"  持锁进程: {line}")
    second = claim()
    ck("第二个实例被挡（这就是 B-147 要的效果）", second == "BLOCKED", second)

    # ---- 3) 前一个退出后锁必须释放 ----
    print("\n----- 3. 前一个退出后锁释放 -----")
    holder.kill()
    try:
        holder.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    time.sleep(1.0)
    third = claim()
    ck("前一个退出后能重新拿到（锁随进程释放，不会留死锁）",
       third == "CLAIMED", third)

# ---- 4) 实现事实：是文件锁、不是端口锁 ----
print("\n----- 4. 实现事实（防有人照过时待办重写一套） -----")
from apps import _gui_app  # noqa: E402

src = (ROOT / "apps" / "_gui_app.py").read_text(encoding="utf-8")
ck("用的是 msvcrt.locking（内核文件锁）", "msvcrt.locking" in src)
# ⚠ 必须**剥掉注释**再查：那段注释本身在解释"为什么不用 bind"，
# 里面就有 `bind` 这个词。全文匹配会把正确的代码判成错的（本轮第一版踩了）。
lock_fn = src.split("def _claim_single_instance")[1].split("\ndef ")[0]
lock_code = "\n".join(
    ln for ln in lock_fn.splitlines() if not ln.lstrip().startswith("#"))
ck("锁的实现里没有 bind / socket（端口那套已彻底删除）",
   "bind(" not in lock_code and "socket" not in lock_code,
   "有的话说明端口锁又回来了")
ck("没有 import socket（整文件）",
   "\nimport socket" not in src and "\n    import socket" not in src)
ck("PID 另存一个文件（被锁住的文件读不了）",
   _gui_app._pid_path().name.endswith(".pid"), _gui_app._pid_path().name)
ck("锁目录会自动创建（首次运行 outputs/ 还不存在）",
   "mkdir(parents=True" in src.split("def _lock_dir")[1].split("\ndef ")[0])
# 被挡时返回 2 而不是 0：返回 0 会让 run.bat 以为"启动成功"直接收工，
# 用户看到的是"打不开、自动退出"，而真实原因一个字都不露（2026-11-08 修过）。
run_src = src.split("def run()")[1].split("\ndef ")[0]
ck("被挡住时 run() 返回 2（不是 0）", "return 2" in run_src)
ck("被挡住时会解释原因（不是静默退出）",
   "_explain_already_running" in run_src)

print(f"\n共 {len(checks)} 项，不达标 {len(checks) - sum(1 for _, o in checks if o)} 项")
print(f"判定结果：{'全部通过' if ok_all else '有不达标项'}")
raise SystemExit(0 if ok_all else 1)
