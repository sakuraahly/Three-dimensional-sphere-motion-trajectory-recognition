"""**操作级**多语言判据（2026-11-25）：真点按钮、拦弹窗、切下拉、语言来回切。

和 `selftest_i18n_windows.py` 的分工：
  * windows 那个只扫"建好窗口那一刻"的静态控件文本；
  * 本判据触发**操作后才出现**的文案——子窗口、异步填入的树值、运行期
    configure 的状态句、消息框/simpledialog/filedialog 参数。
    2026-11-25 实测：静态全绿时，57 次安全操作后仍冒出 10+ 条中文。

安全边界：
  * 只点 command 名落在白名单（_open_/_jump/toggle/_load/_refresh/...）的按钮；
    _do_/_start_/_run_/_export/_delete 等有副作用的一律不碰；
  * messagebox / simpledialog / filedialog 全部换成记录器，非交互不阻塞；
  * 不写任何产品文件、不联网、不真开相机。

判据：
  1. en-US 下，每次操作后新出现的控件文本骨架无中文；
  2. 捕获的弹窗 title/message 无中文；
  3. zh → en → zh 来回切后，中文骨架恢复、英文骨架不残留；
  4. 反向自证：注入中文探针必须被抓到（判据不空转）。
"""
from __future__ import annotations

import json
import re
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog

ROOT = Path(__file__).resolve()
while not (ROOT / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CN = re.compile(r"[\u4e00-\u9fff]")
SAFE = ("_open_", "_jump", "_reload", "open_", "toggle", "_load",
        "_refresh", "_pick", "pick", "_help", "help", "_view", "_select",
        "_probe", "_measure", "_import", "_reread",
        # 双目窗的纯检查类按钮：会弹消息框/改状态，但不启动任务、不删文件。
        "_check_setup", "_verify_calibration", "_check_chain_inputs",
        "_force_calibrate", "_use_actual_mode", "_on_toggle")
BLOCK = ("_do_", "_start_", "_run_", "_train", "_export", "_delete",
         "_clear", "_capture", "_stop", "_save", "_write", "destroy",
         "quit", "remove", "make_board", "world")


def _install_dialog_capture(rec: list) -> None:
    """拦弹窗并记录**翻译后**的文案。

    注意：本函数会覆盖 i18n 给 messagebox/filedialog 打的补丁。拦到的参数
    是调用方传进来的原文，必须先过一遍 i18n.dynamic()（真实补丁的行为），
    否则会把"本来会被翻掉"的中文误报成残留（审计工具自身的假阳性）。
    """
    from apps import i18n

    def shown(x):
        if isinstance(x, str):
            rec.append(i18n.dynamic(x))
        return x

    for name in ("showinfo", "showerror", "showwarning", "askyesno",
                 "askokcancel", "askretrycancel", "askquestion",
                 "askyesnocancel"):
        if hasattr(messagebox, name):
            def make(n):
                def call(*a, **k):
                    for x in a:
                        shown(x)
                    return True
                return call
            setattr(messagebox, name, make(name))
    for name in ("askstring", "askinteger", "askfloat"):
        if hasattr(simpledialog, name):
            def make(n):
                def call(*a, **k):
                    for x in a:
                        shown(x)
                    return "" if n == "askstring" else 0
                return call
            setattr(simpledialog, name, make(name))
    for name in ("askopenfilename", "asksaveasfilename", "askdirectory"):
        if hasattr(filedialog, name):
            def make(n):
                def call(*a, **k):
                    for v in k.values():
                        shown(v)
                    return ""
                return call
            setattr(filedialog, name, make(name))


def _texts(widget, out: set[str], depth: int = 0) -> None:
    if depth > 30:
        return
    try:
        v = widget.cget("text")
        if isinstance(v, str) and v.strip():
            out.add(v)
    except Exception:                                   # noqa: BLE001
        pass
    if isinstance(widget, (tk.Tk, tk.Toplevel)):
        try:
            out.add(widget.title())
        except Exception:                               # noqa: BLE001
            pass
    try:
        for iid in widget.get_children(""):
            for cell in (widget.item(iid, "values") or ()):
                if isinstance(cell, str) and cell.strip():
                    out.add(cell)
            v = widget.item(iid, "text")
            if isinstance(v, str) and v.strip():
                out.add(v)
    except Exception:                                   # noqa: BLE001
        pass
    try:
        for c in widget.winfo_children():
            _texts(c, out, depth + 1)
    except Exception:                                   # noqa: BLE001
        pass


def _user_names() -> set[str]:
    try:
        data = json.loads((ROOT / "config" / "profiles.json").read_text(
            encoding="utf-8"))
        names = {v.get("name", "") for v in (data.get("profiles") or {}).values()}
        if isinstance(data.get("active"), str):
            names.add(data["active"])
        return {n for n in names if n}
    except (OSError, ValueError, AttributeError):
        return set()


def _residue(texts, names: set[str]) -> list[str]:
    """剔掉用户数据后仍含中文才算残留（句子里嵌了装置名不能整体豁免）。"""
    out = []
    for text in texts:
        stripped = text
        for name in sorted(names, key=len, reverse=True):
            stripped = stripped.replace(name, "")
        if CN.search(stripped):
            out.append(text)
    return out


def _safe_buttons(widget, found: list, depth: int = 0) -> None:
    if depth > 30:
        return
    try:
        cmd = str(widget.cget("command") or "")
        txt = str(widget.cget("text") or "")
    except Exception:                                   # noqa: BLE001
        cmd = txt = ""
    if cmd and txt and type(widget).__name__ in ("Button", "Checkbutton",
                                                 "Radiobutton"):
        low = cmd.lower()
        if not any(b in low for b in BLOCK) and any(s in low for s in SAFE):
            found.append((widget, txt))
    try:
        for c in widget.winfo_children():
            _safe_buttons(c, found, depth + 1)
    except Exception:                                   # noqa: BLE001
        pass


def main() -> int:
    checks: list[tuple[str, bool]] = []
    dialog_rec: list[str] = []
    _install_dialog_capture(dialog_rec)
    try:
        from apps import i18n
        from apps._gui_app import App
        from apps.cameras_dialog import CamerasDialog
        from apps.profile_dialog import ProfileDialog
        from apps.tools_dialog import ToolsDialog
        from apps.help_window import HelpWindow
        from apps.junk_dialog import JunkDialog
        from apps.fov_dialog import FovDialog
    except Exception as exc:                            # noqa: BLE001
        print(f"  FAIL 无法导入 GUI 模块：{exc}")
        print("判定结果：有不达标项")
        return 1

    old_lang = i18n.language()
    app = None
    names = _user_names()
    try:
        i18n._current = "en-US"
        app = App()
        app.withdraw()
        app.update()
        targets = [
            ("门厅", app.hub), ("单目窗", app.open_mono()),
            ("平行双目窗", app.open_stereo("parallel")),
            ("大角度双目窗", app.open_stereo("angled")),
            ("会话工作台", app.open_bench()), ("控制台", app.open_console()),
            ("相机管理", CamerasDialog(app)), ("装置档案", ProfileDialog(app)),
            ("工具台", ToolsDialog(app.hub, app)), ("操作说明", HelpWindow(app)),
            ("垃圾管理器", JunkDialog(app)), ("FOV 管理器", FovDialog(app.hub, app)),
        ]
        app.update()

        all_residue: list[str] = []
        clicked = 0

        def all_windows_texts() -> set[str]:
            """扫**所有现存 Toplevel**：操作弹出的子窗也要查，不能只看原窗口。"""
            out: set[str] = set()
            for top in [app, *app.winfo_children()]:
                if isinstance(top, (tk.Tk, tk.Toplevel)):
                    try:
                        _texts(top, out)
                    except Exception:                   # noqa: BLE001
                        pass
            return out

        for _name, win in targets:
            before: set[str] = set()
            _texts(win, before)
            buttons: list = []
            _safe_buttons(win, buttons)
            for btn, _txt in buttons:
                try:
                    if btn.winfo_exists():
                        btn.invoke()
                        clicked += 1
                        app.update()
                except Exception:                       # noqa: BLE001
                    pass
            after: set[str] = set()
            _texts(win, after)
            all_residue.extend(_residue(after - before, names))
            # 子窗整体是"新增"的：扫所有现存窗口，抓那些不在原窗口里的文案。
            all_residue.extend(_residue(all_windows_texts() - before, names))
        checks.append((f"{clicked} 次安全操作后骨架无中文残留"
                       f"（残留 {len(all_residue)} 条）", not all_residue))
        for text in all_residue[:10]:
            print(f"    残留: {text[:100]}")
        checks.append((f"弹窗文案无中文（捕获 {len(dialog_rec)} 条）",
                       not any(CN.search(x) for x in dialog_rec)))

        # 语言来回切：英文骨架不残留、中文骨架能恢复
        i18n.set_language("zh-CN")
        app.update()
        zh_root = app.hub
        zh_texts: set[str] = set()
        _texts(zh_root, zh_texts)
        checks.append(("切回中文后门厅骨架恢复中文",
                       any(CN.search(t) for t in zh_texts)))
        i18n.set_language("en-US")
        app.update()
        en_texts: set[str] = set()
        _texts(app.hub, en_texts)
        checks.append(("再切英文后门厅骨架无中文残留",
                       not _residue(en_texts, names)))

        # 反向自证
        probe = tk.Label(app, text="操作级中文探针")
        pt: set[str] = set()
        _texts(probe, pt)
        checks.append(("反向自证：能抓到中文（判据不空转）",
                       bool(_residue(pt, names))))
        probe.destroy()
    except Exception as exc:                            # noqa: BLE001
        checks.append((f"交互式审计本身不抛异常（{exc}）", False))
    finally:
        if app is not None:
            try:
                app.destroy()
            except Exception:                           # noqa: BLE001
                pass
        i18n._current = old_lang

    bad = [name for name, ok in checks if not ok]
    for name, ok in checks:
        print(("  OK   " if ok else "  FAIL ") + name)
    print(f"判定结果：{'全部通过' if not bad else '有不达标项 ' + str(len(bad))}")
    print("=" * 70)
    for name in bad:
        print("  FAIL", name)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
