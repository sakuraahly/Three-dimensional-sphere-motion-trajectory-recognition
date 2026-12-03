"""全窗口**渲染级**多语言判据（2026-11-25）：12 个窗口在 en-US 下逐个真建、扫控件文本。

为什么单独要这一层：
  * `i18n_extract --check` 用同一个有盲区的提取器自证，源码自洽 ≠ 界面正确；
    2026-11-25 审计时它报"1088 条全译"，真实界面却有 33 条中文残留。
  * 这一层只认**实际渲染出来的控件文本**，且覆盖全部窗口（不只相机/双目），
    把"词典有译文但机制没生效"和"新文案没登记"两类一起抓。

覆盖：
  1. 12 个窗口在 en-US 下，界面骨架无中文残留；
  2. 用户数据（装置档案里的名字）保留中文是**预期**，不算残留；
  3. 反向自证：注入一句中文假文案，判据必须变红（防止空判据）。

无 GUI 也能跑：Tk 用 withdraw() 隐藏，不 map、不看屏幕。
"""
from __future__ import annotations

import json
import re
import sys
import tkinter as tk
from pathlib import Path

ROOT = Path(__file__).resolve()
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

CN = re.compile(r"[\u4e00-\u9fff]")


def _widget_texts(widget, out: list[str], depth: int = 0) -> None:
    if depth > 30:
        return
    try:
        v = widget.cget("text")
        if isinstance(v, str) and v.strip():
            out.append(v)
    except Exception:                                  # noqa: BLE001
        pass
    if isinstance(widget, (tk.Tk, tk.Toplevel)):
        try:
            out.append(widget.title())
        except Exception:                              # noqa: BLE001
            pass
    try:
        cols = widget.cget("columns")
        for col in ("#0", *[str(c) for c in cols]):
            try:
                v = widget.heading(col, "text")
                if isinstance(v, str) and v.strip():
                    out.append(v)
            except Exception:                          # noqa: BLE001
                pass
        for iid in widget.get_children(""):
            for getter in (lambda: widget.item(iid, "text"),):
                try:
                    v = getter()
                    if isinstance(v, str) and v.strip():
                        out.append(v)
                except Exception:                      # noqa: BLE001
                    pass
            try:
                for cell in (widget.item(iid, "values") or ()):
                    if isinstance(cell, str) and cell.strip():
                        out.append(cell)
            except Exception:                          # noqa: BLE001
                pass
    except Exception:                                  # noqa: BLE001
        pass
    try:
        if widget.cget("class") == "TCombobox":
            for v in (widget.cget("values") or ()):
                if isinstance(v, str) and v.strip():
                    out.append(v)
    except Exception:                                  # noqa: BLE001
        pass
    for child in widget.winfo_children():
        _widget_texts(child, out, depth + 1)


def _user_data_names() -> set[str]:
    """装置档案里的名字是用户数据，保留中文属预期（不是漏翻）。"""
    names: set[str] = set()
    try:
        data = json.loads((ROOT / "config" / "profiles.json").read_text(
            encoding="utf-8"))
        for profile in (data.get("profiles") or {}).values():
            name = profile.get("name") if isinstance(profile, dict) else None
            if isinstance(name, str) and name:
                names.add(name)
        active = data.get("active")
        if isinstance(active, str) and active:
            names.add(active)
    except (OSError, ValueError, AttributeError):
        pass
    return names


def main() -> int:
    checks: list[tuple[str, bool]] = []
    try:
        from apps import i18n
        from apps._gui_app import App
        from apps.cameras_dialog import CamerasDialog
        from apps.profile_dialog import ProfileDialog
        from apps.tools_dialog import ToolsDialog
        from apps.help_window import HelpWindow
        from apps.junk_dialog import JunkDialog
        from apps.fov_dialog import FovDialog
        from apps._gui_stereo import StereoWindow
    except Exception as exc:                           # noqa: BLE001
        print(f"  FAIL 无法导入 GUI 模块：{exc}")
        print("判定结果：有不达标项")
        return 1

    old_lang = i18n.language()
    app = None
    user_names = _user_data_names()
    try:
        i18n._current = "en-US"
        #  import 即装"构造就隐身"的钩子（见 tests/_tksafe.py）：本判据只扫控件
        #  文本，不需要窗口可见；而对话框会在自己的 `__init__` 里 update 并映射，
        #  先 withdraw 根窗挡不住它们。
        import _tksafe  # noqa: F401

        app = App()
        app.withdraw()
        app.update()
        targets = [
            ("门厅", app.hub),
            ("单目窗", app.open_mono()),
            # 双目模式窗互斥：直接构造两套做渲染扫描，不经过 open_stereo。
            ("平行双目窗", StereoWindow(app, mode="parallel")),
            ("大角度双目窗", StereoWindow(app, mode="angled")),
            ("会话工作台", app.open_bench()),
            ("控制台", app.open_console()),
            ("相机管理", CamerasDialog(app)),
            ("装置档案", ProfileDialog(app)),
            ("工具台", ToolsDialog(app.hub, app)),
            ("操作说明", HelpWindow(app)),
            ("垃圾管理器", JunkDialog(app)),
            ("FOV 管理器", FovDialog(app.hub, app)),
        ]
        app.update()
        app.update_idletasks()

        all_residue: list[tuple[str, str]] = []
        for name, win in targets:
            texts: list[str] = []
            _widget_texts(win, texts)
            for text in texts:
                if not CN.search(text):
                    continue
                # 剔除纯用户数据：整句只是装置名，或句子里嵌了装置名。
                stripped = text
                # 长的名字先删：否则 "平行装置" 会先把 "有FOV 平行装置" 的
                # 子串吃掉，剩下 "有FOV " 不再匹配完整名字，误报残留。
                for user in sorted(user_names, key=len, reverse=True):
                    stripped = stripped.replace(user, "")
                if not CN.search(stripped):
                    continue
                all_residue.append((name, text))
        checks.append((f"12 个窗口英文模式骨架无中文残留（残留 {len(all_residue)} 条）",
                       not all_residue))
        for name, text in all_residue[:10]:
            print(f"    残留 [{name}]: {text[:90]}")
        checks.append(("装置档案名属用户数据，不进残留账", bool(user_names)))

        # 反向自证：把一句中文假文案塞进词典，判据必须能识别机制问题
        # （这里验的是审计函数本身：它能从控件文本里抓到中文）。
        probe = tk.Label(app, text="反向自证中文探针")
        probe_texts: list[str] = []
        _widget_texts(probe, probe_texts)
        checks.append(("反向自证：审计函数能抓到中文（判据不空转）",
                       any("反向自证中文探针" in t for t in probe_texts)))
        probe.destroy()
    except Exception as exc:                           # noqa: BLE001
        checks.append((f"渲染审计本身不抛异常（{exc}）", False))
    finally:
        if app is not None:
            try:
                app.destroy()
            except Exception:                          # noqa: BLE001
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
