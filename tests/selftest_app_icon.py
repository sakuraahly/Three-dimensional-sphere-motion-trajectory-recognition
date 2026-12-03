"""判据：Tk 图标必须真的设上（WM_GETICON 顶层 HWND 实测）。

为什么需要它而不是"检查资源存在"
--------------------------------
2026-11-26 用户第二次报"图标没有改"。当时的判据（`selftest_ci_gate`）只检查
`assets/icons/app.ico` 存在、能解析 —— 而**资源存在、但没有任何窗口调用身份
函数**时，那套判据照样全绿，任务栏照旧是 Tk 羽毛。

所以这里测的是**窗口上的真实句柄**：
`WM_GETICON` 读**顶层** HWND（`winfo_id()` 是 Tk 内部子窗口，对它发永远是 0）。
对照组不设图标时三种句柄全 0 → 证明判据不是空转；设置后全非 0 → 证明真的设上了。

还钉死一条**反直觉事实**：Toplevel **不继承**根窗图标 —— 这正是以前
"根窗设了、对话框还是羽毛"的原因。
"""
import ctypes
import sys
import tkinter as tk
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from apps import app_identity

user32 = ctypes.windll.user32
WM_GETICON = 0x007F
ok_all = True


def ck(label, ok, detail=""):
    global ok_all
    ok_all = ok_all and ok
    print(f"  [{'通过' if ok else '不达标'}] {label}" + (f"（{detail}）" if detail else ""))


def icons(title):
    hwnd = user32.FindWindowW(None, title)
    if not hwnd:
        return None
    return [user32.SendMessageW(hwnd, WM_GETICON, i, 0) for i in (0, 1, 2)]


# 隐身但保持映射：`FindWindowW` 与 `WM_GETICON` 都要求窗口真实存在，而
# 用户不该看到测试窗口（2026-12-02 反馈）。见 `tests/_tksafe.py`。
from _tksafe import install  # noqa: E402

root = install(tk.Tk())
root.title("SM_ICON_PROBE")
root.update()
before = icons("SM_ICON_PROBE")
ck("对照组：不设图标时 WM_GETICON 全 0（证明判据不是空转）",
   before == [0, 0, 0], str(before))

app_identity.reset_failures()
app_identity.apply_root(root, title="probe")
root.update()
after = icons("SM_ICON_PROBE")
ck("apply_root 后三种图标句柄都非 0",
   after is not None and all(v != 0 for v in after), str(after))
ck("apply_root 无失败记录", app_identity.failures() == [], str(app_identity.failures()))

top = tk.Toplevel(root)
top.title("SM_ICON_TOP")
top.update()
inherit = icons("SM_ICON_TOP")
ck("Toplevel **不继承**根窗图标（这正是以前漏的原因）",
   inherit == [0, 0, 0], str(inherit))
app_identity.apply_tk_icon(top)
top.update()
solo = icons("SM_ICON_TOP")
ck("Toplevel 单独设后非 0", solo is not None and all(v != 0 for v in solo), str(solo))

print("\n=== 静态：三个独立 root 都调了身份函数 ===")
for rel, needle in (
    ("apps/_gui_run_mode.py", "app_identity.apply_root"),
    ("apps/view_3d.py", "app_identity.apply_root"),
    ("apps/data_manager.py", "app_identity.apply_root"),
    ("apps/_gui_app.py", "apply_tk_icon(self.hub)"),
):
    text = (ROOT / rel).read_text(encoding="utf-8")
    ck(f"{rel} 含 `{needle}`", needle in text)

print("\n=== 静态：不再有静默吞异常 ===")
ident = (ROOT / "apps" / "app_identity.py").read_text(
    encoding="utf-8")
ck("app_identity 里 `except ...: pass` 不再出现在图标设置路径",
   ident.count("_note_failure") >= 2,
   f"_note_failure 出现 {ident.count('_note_failure')} 次")

for w in (top, root):
    try:
        w.destroy()
    except Exception:
        pass
print(f"\n判定结果：{'全部通过' if ok_all else '有不达标项'}")
raise SystemExit(0 if ok_all else 1)
