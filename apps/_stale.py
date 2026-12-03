"""判断"进程里跑的是不是旧代码"，并给一句人话。

## 为什么需要它（2026-12-02 用户第五次报"还是没修好"）

Python 把模块读进内存后，**磁盘上的 .py 改了也不会重载**。于是：

1. 开发者改代码；
2. 用户开着的 GUI 还是启动时加载的那份；
3. 用户点按钮 → 跑的是旧逻辑 → "还是不行"；
4. 开发者以为没修好，继续改，继续不生效。

本项目在 2026-11-07/08 已经为这件事在 `cameras_dialog.py` 里做过一次
（`_MODULE_LOADED_AT` + 比对 mtime），但**只限那一个对话框**。
2026-12-02 同一个坑在「拍标定图」上又踩了一次：日志里那条
`unrecognized arguments` 是 16:32 启动的进程跑出来的，而修复是 16:37 写入磁盘的
—— 用户看了三次"没修好"，其实代码早就是对的。

所以判断收到这里一份，界面层都能问：

    from apps import _stale
    note = _stale.staleness_note()      # 空串 = 没有更新的代码
    if note:
        self.status.set_status(note, "warn")

## 为什么用"本模块被 import 的时刻"而不是进程启动时刻

`_stale` 自己也是在进程启动时被 import 的，两者只差几毫秒 —— 而前者不需要
任何平台 API（`psutil` / `os.getpid` 的创建时间查询），也不受时钟精度影响。
差的那几毫秒落在"启动瞬间就有人改代码"这个不可能的场景里，可忽略。
"""
from __future__ import annotations

import time
from pathlib import Path

from apps import i18n

ROOT = Path(__file__).resolve().parent.parent

#: 本模块被读进内存的时刻 —— 进程里"代码有多旧"的下界。
LOADED_AT: float = time.time()

#: 用户点了按钮会走到、且改动频繁的文件。
#:
#: 不列全部（几百个 stat 没必要）：这几个覆盖了"界面 + argv 生成 + 相机/采集"
#: 三条最容易在调试期间被改的路径。宁可少列几个，也别每条任务都 stat 整个仓库。
WATCHED = (
    "apps/_actions.py",          # 所有命令行参数的唯一产地
    "apps/_gui_mono.py",
    "apps/_gui_stereo.py",
    "apps/_gui_app.py",
    "apps/_task_runner.py",
    "apps/_common.py",
    "apps/cameras_dialog.py",
    "apps/tools/capture_board.py",
    "apps/tools/app_command.py",
    "src/sphere_tracker/sources.py",
    "src/sphere_tracker/harvester_camera.py",
    "src/stereo/pair_source.py",
    "src/calib/board.py",
    "src/calib/capture.py",
)


def newer_files() -> list[str]:
    """磁盘上比本进程加载时刻更新、且已存在的受监视文件。"""
    out: list[str] = []
    for rel in WATCHED:
        path = ROOT / rel
        try:
            if path.stat().st_mtime > LOADED_AT:
                out.append(rel)
        except OSError:
            continue
    return out


def staleness_note() -> str:
    """一句可执行的提示；空串 = 代码没更新过（不必提示）。

    用 ``i18n.tf`` 而不是 f-string：提取器按项目口径**不收 f-string 碎片**
    （见 `apps/tools/i18n_extract.py` 的扫描口径），写成 f-string 的界面文字
    永远不会进资源，英文模式下就是一句中文。
    """
    newer = newer_files()
    if not newer:
        return ""
    try:
        stamp = time.strftime(
            "%H:%M", time.localtime(max((ROOT / r).stat().st_mtime for r in newer)))
    except OSError:
        stamp = "?"
    return i18n.tf(
        "⚠ 代码在 {stamp} 更新过（{n} 个文件），"
        "本窗口跑的还是旧的 —— 关掉程序重开才会生效",
        stamp=stamp, n=len(newer))
