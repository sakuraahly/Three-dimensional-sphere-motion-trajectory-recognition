"""球形物体三维运动轨迹识别 —— 图形界面入口壳。

本文件只做两件事：

1. 不带参数运行 → 启动新界面（``apps/_gui_app.py`` 的门厅 + 单目 /
   平行双目 / 大角度双目窗口）；
2. ``--legacy`` → 打印废止说明并返回 **2**，不启动任何窗口。

经典单窗口界面的旧实现已**封存**到 ``legacy/gui_main_classic.py``
（2026-12-04 用户裁决），只作历史存档，任何入口 / 界面 / 运行期代码
都不 import 它。要恢复必须先改 `docs/决策记录.md` 的 2026-11-20 决策
并补独立 Critic 判据，而不是在这里补一行 import。

运行：
    %USERPROFILE%\\miniforge3\\envs\\myenv\\python.exe apps/gui_main.py
    （或直接双击 run.bat）
"""

from __future__ import annotations

import sys
from pathlib import Path

# 直接 `python apps/gui_main.py` 时 sys.path[0] 是 apps/ 而不是仓库根，
# `from apps._gui_app import run` 会失败 —— 先把仓库根与 src/ 放进去。
ROOT = Path(__file__).resolve().parent
while not (ROOT / "apps").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def main(argv: list[str] | None = None) -> int:
    """启动新界面；``--legacy`` 已废止，只打印说明并返回 2。"""
    # 中文 Windows 上 pythonw 无控制台，stdout 落 GBK；进度行里的 ✔/✘ 会直接把
    # 相机预览打成 UnicodeEncodeError。最早处先把 stdio 变安全（2026-12-14）。
    from apps._common import ensure_utf8_stdio
    ensure_utf8_stdio()
    # 最早的可执行点就装好兜底 hook：界面里任何第三方库 import 触发的
    # 子进程（实测 harvesters 的 git rev-parse）都不该闪黑色终端。
    from sphere_tracker.camera_registry import install_no_window_subprocess_default
    install_no_window_subprocess_default()
    args = list(sys.argv[1:] if argv is None else argv)
    if "--legacy" in args:
        print(
            "[已废止] 经典界面自 2026-11-20 起不再提供，旧实现只存档在 "
            "legacy/gui_main_classic.py。\n"
            "         新界面是唯一入口：直接运行 apps/gui_main.py（或双击 run.bat），\n"
            "         它就是门厅 + 单目 / 平行双目 / 大角度双目窗口。",
            file=sys.stderr)
        return 2
    from apps._gui_app import run as _run_new_gui
    return _run_new_gui()


if __name__ == "__main__":
    raise SystemExit(main())