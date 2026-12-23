"""收标定板照片 —— 给"单板链式标定"的 4 段引导流程用。

为什么单独做一个工具
--------------------
链式标定要按固定顺序拍 4 组图（左内参 / 右内参 / 左参考 / 右参考），
每组都得**当场确认**"整块板进画面了、手停了、没糊"再按空格。GUI 需要一个
可被 subprocess 调用、能用退出码表达结果的收图器，而不是复制一份标定窗口。

判据沿用 ``calib.board`` 与 ``calib.capture`` 的口径，不另起一套：
  * 整块棋盘检出 —— ``calib.board.detect_board``（SB，绝不混用经典检测器）；
  * 静止 —— 相对上一帧角点的**最大**位移 ≤ ``--stationary-px``；
  * 清晰度 —— **尺度无关的 focus**，判据用 ``calib.capture.focus_gate``
    （与 calibrate_stereo 同一条规则，不是照抄一份）：
    ``focus = 棋盘 ROI 的 Laplacian 方差 × 格子像素数``；只拒**明显比本组中位数糊**
    的帧（默认低于中位数 40%）与低于绝对地板的帧。旧口径（裸 Laplacian 方差）
    会随棋盘占的像素数漂移，板一大就被误判成"糊"，已弃用。

逐帧做的是**粗检**（降分辨率、不开 EXHAUSTIVE，约几十毫秒）；
真正要落盘的那一帧再全分辨率精确复核 —— 和标定窗口的做法一致，
否则 2560x1440 上每帧 300+ ms，窗口会卡到没法对准。

三种用法
--------
1. 单路按键（原来那条路，GUI 的 4 段引导用它）::

    python apps/tools/capture_board.py --out data/calib/L/intr --side left

2. 单路自动（板举着不用按键；判据连稳 N 帧才存，存完冷却一段时间）::

    python apps/tools/capture_board.py --out data/calib/L/intr --side left --auto

3. 双路成对（左右各存一张，同一时间戳；两路都检出整块板才存）::

    python apps/tools/capture_board.py --both --out-left data/L --out-right data/R

自测（视频代替相机，不建窗口）::

    python apps/tools/capture_board.py --out /tmp/x --side left \\
        --source video:tmp/board.mp4 --no-show --target 3
    python apps/tools/capture_board.py --both --out-left /tmp/l --out-right /tmp/r \\
        --source-left video:tmp/board.mp4 --source-right video:tmp/board.mp4 --no-show

退出码：0=收够 target；3=用户提前退出 / 视频放完没到 target；1=打不开设备或目录；2=参数错。
"""

from __future__ import annotations

import argparse
import datetime
import inspect
import json
import logging
import math
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "apps") not in sys.path:
    sys.path.insert(0, str(ROOT / "apps"))
# **本地 src 必须占 sys.path[0]**（最后插入）：myenv 里 editable 安装的旧工作区
# 同样提供 calib / sphere_tracker；不把本地源码顶到最前，改了代码仍会跑到旧包。
_src = str(ROOT / "src")
if _src in sys.path:
    sys.path.remove(_src)
sys.path.insert(0, _src)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from _common import log_environment, setup_logging  # noqa: E402
from apps._window import DEFAULT_WINDOW_SIZE, WindowManager  # noqa: E402
from calib.board import (  # noqa: E402
    BoardObservation, BoardSpec, detect_board, detect_two_boards)
from calib.board_coverage import (  # noqa: E402
    MIN_PER_REGION, REF_STILL_PX, REGIONS_TOTAL, coverage_level,
    coverage_ok, coverage_ok_counts, green_regions, reference_shift, region_of)
from calib.capture import (  # noqa: E402
    CaptureConfig, focus_gate, still_px_limit, stillness_gate)
from sphere_tracker import camera_registry as cr  # noqa: E402
from sphere_tracker.sources import open_camera_source, open_source  # noqa: E402
from sphere_tracker.video_profiles import fps_type  # noqa: E402
from stereo.pair_source import (  # noqa: E402
    HIGH_SPEED_EXPOSURE_US, HIGH_SPEED_FPS, HIGH_SPEED_HEIGHT, HIGH_SPEED_WIDTH)

log = logging.getLogger("capture_board")

# 清晰度判据的默认参数**取自 CaptureConfig**，不在这里另写一份数字 ——
# 否则标定窗口与这个收图器会慢慢漂成两套阈值。
_FOCUS_DEFAULTS = CaptureConfig()

# 粗检用的宽度：960 宽在 1440p 上约 30~50 ms，够实时对准；精确复核仍用全分辨率。
GATE_WORK_WIDTH = 960
#: 单板 HUD 的**检测**节流周期（秒）。显示仍每帧刷新，只有棋盘检测按这个频率跑。
#:
#: 为什么需要（2026-12-02 用户报「拍标定图十分卡顿」）：每帧都检测的话，
#: 37×30 的板在 640 宽下要 55 ms（8×5 只要 17 ms），37×30 全宽要 142 ms ——
#: 卡的是这一步，不是 Python。而"板停稳了没有"是秒级判断，5 Hz 完全够。
GATE_EVERY_S = 0.2

# 实时取景窗的**预览节流**（2026-12-07）：HUD 画到 30 Hz 就够人眼跟手；
# 但相机（工业相机可达 500 fps）的 read/检测仍全速跑。把 `_compose` +
# `imshow` + `waitKey(1)` 限到 30 Hz，避免 GDI/HighGUI 把采集循环拖到 30 fps。
PREVIEW_EVERY_S = 1.0 / 30.0
# 实时预览后台粗检的投帧节流：单槽 worker 已会丢弃旧帧，再加一层最低间隔
# 防止 100+ fps 相机把后台检测线程烧满 CPU（检测结果只用于 HUD/停稳判定）。
LIVE_GATE_EVERY_S = 0.06
# 异步停稳结果的最大可接受年龄：超过它说明后台检测没跟上，自动存必须等新结果。
ASYNC_STILL_MAX_AGE_S = 0.5
#: 实时相机连续取不到帧的最大容忍时长（秒）：超过就报错退出，避免无限空转。
LIVE_EMPTY_TIMEOUT_S = 5.0
# 实时 HUD 的快速粗检宽度 / 局部降级检测上限宽度（都只在 `show=True` 的预览里用）。
# 实测 1920 宽图：整板检测 960 宽 27.5 ms → 640 宽约 7 ms；满屏无白边时
# 全分辨率 `_detect_partial_board` 209 ms，降到 800 宽后约 30 ms —— 主线程不再被卡住。
# **落盘时的精确复核仍用全分辨率**（`exhaustive=True` + 默认 `max_width=0`），
# 这两条路径绝不共用参数。
FAST_GATE_WORK_WIDTH = 640
FAST_PARTIAL_MAX_WIDTH = 800

# 同框图（`--pair`）取景窗的实时双板 HUD：缩到这个宽度跑 `detect_two_boards`
# （与 `detect_two_boards` 在 960 宽 5/5 BOTH 的实测口径一致），每 0.4 s 一次。
# HUD **只显示**，不参与保存判定 —— 能不能用由 `check_chain_inputs.check_pairs`
# （全分辨率）说了算。
PAIR_HUD_WIDTH = 960
PAIR_HUD_EVERY_S = 0.4

# 采集边车文件名。**每个保存目录各写一份自包含的**（双路模式 out_left /
# out_right 两个目录各一份，不写父目录单文件）—— 目录被单独复制/移动后，
# 元数据必须仍然跟着自己的那批图。
SIDECAR_NAME = "_capture.json"
SIDECAR_SCHEMA = "capture-board/1"


def _tool_version() -> str:
    """工具版本：git 短哈希；取不到写 "unknown"（纯 Python 读 .git/HEAD，不 spawn git）。

    旧实现每次调用都 spawn ``git rev-parse --short HEAD``：Windows 上 ~1 s/次。
    ``capture_board --headless`` 500 帧循环因此 96% 时间在等子进程，500 FPS 门槛
    被测成 490 FPS。改走 ``stereo.sessions.git_short_head``（同值，读取几十微秒）。
    """
    try:
        from stereo.sessions import git_short_head
        return git_short_head(ROOT)
    except Exception as exc:                                 # noqa: BLE001
        log.debug("取 git 版本失败（边车写 unknown）：%s", exc)
    return "unknown"


def _opened_index(want: str | None) -> int | None:
    """这次采集**实际用**的采集编号（解析不出就 None，不猜）。"""
    try:
        return cr.resolve_camera_arg(want, interactive=False)
    except Exception:                                        # noqa: BLE001
        return None


def _camera_identity(want: str | None, index: int | None = None) -> dict:
    """这次采集**实际打开**的那台设备的四件套（2026-11-11 修，含 Critic 复核）。

    原实现只认「角色绑定」（`cr.describe_identity(camera)`）：用户手动选的那路
    会被记成角色绑定的另一台（实测把 aoni 记成 "Integrated IR Camera"）。
    现在优先按**实际采集编号**回查 PnP 表：`#N` 来自 PnP 枚举，MSMF 下实测与
    PnP 位次一致（AGENTS.md §9，**实测口径**）。

    ⚠ 给了编号却查不到时**留空**，绝不回退角色绑定（2026-11-11 Critic 实测：
    `_camera_identity("left", 99)` 曾返回 aoni left + camera_index=0 —— 把一台
    无关设备的身份贴在 99 号上，比没有元数据更危险）。编号也只在命中时写。
    """
    if index is not None:
        try:
            for d in cr.list_devices():
                if int(getattr(d, "order", -1)) == int(index):
                    return {"camera_name": str(getattr(d, "name", "") or ""),
                            "camera_identity": str(getattr(d, "identity", "") or ""),
                            "camera_port": str(getattr(d, "port", "") or ""),
                            "camera_index": int(index)}
        except Exception:                                    # noqa: BLE001
            pass
        return {"camera_name": "", "camera_identity": "",
                "camera_port": "", "camera_index": None}
    # 没有编号（调用方没给 / 解析不出来）才退回角色绑定那套；这是"没信息"
    # 不是"有错编号"，两者必须分开处理。
    return cr.describe_identity(want)


def write_capture_sidecar(out_dir: Path, spec: BoardSpec, *, camera: str,
                          width: int, height: int, fps: float,
                          backend: str, count: int,
                          camera_index: int | None = None,
                          shots: list[dict] | None = None) -> Path:
    """把采集元数据写成 ``<out_dir>/_capture.json``，返回边车路径。

    为什么必须有（2026-10-27 计划书 §3.1 ②）：此前采集只写日志不落盘，
    收完图再改面板的 cols/rows 拿旧图去标定，检测静默报"0 张检出"且不解释。
    有了边车，这批图能**自证**"用什么板、哪路相机、什么分辨率拍的"。

    纯函数：不开相机、不建窗口 —— 自测与 GUI 都能直接调。
    失败抛 OSError，由调用方转成错误输出（写不进元数据与写不进图同一待遇，
    不许静默吞掉）。
    """
    payload = {
        "schema": SIDECAR_SCHEMA,
        "board": {"cols": spec.cols, "rows": spec.rows,
                  "square_mm": spec.square_mm},
        "camera": camera,
        # 角色名之外再记**设备身份**（四件套）。原有的 "camera" 键保留不动：
        # 已经有边车文件与读它的代码按它走，改名等于制造第二份真相。
        **_camera_identity(camera, camera_index),
        "width": int(width),
        "height": int(height),
        "fps": float(fps),
        "backend": backend,
        "captured_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "count": int(count),
        "tool_version": _tool_version(),
    }
    # 逐张溯源（2026-12-06）：只在新调用方传入时追加，**原有字段一个不动** ——
    # 已有边车文件与读它的代码按 schema capture-board/1 走，加键不改键。
    if shots is not None:
        payload["shots"] = [
            {"file": str(s.get("file", "")),
             "detector": str(s.get("detector", "")),
             "n_corners": int(s.get("n_corners", 0)),
             "focus": float(s.get("focus", 0.0))}
            for s in shots
        ]
        summary = {"sb": 0, "partial_subgrid": 0, "manual_raw": 0}
        for s in shots:
            det = str(s.get("detector", ""))
            # ""（SB 的老写法）与 "classic" 都归进 sb：本工具从不主动用经典检测器，
            # 这里只是让老边车与本地降级三态落在同一张表里。
            key = "sb" if det in ("", "classic", "sb") else det
            summary[key] = int(summary.get(key, 0)) + 1
        payload["detector_summary"] = summary
    path = out_dir / SIDECAR_NAME
    # 原子写：`_capture.json` 被半截写坏时，`calibrate_mono` 会以“[参数错误]
    # 采集边车的板规格不可读”拒绝整批图，而图本身是好的。临时文件 + os.replace
    # 保证边车“要么是旧的、要么是完整的”。
    from apps._common import atomic_write_json

    atomic_write_json(path, payload, newline=False)
    return path

# 版式常量见下方 `GUIDE_MARGIN` / `GUIDE_AREA_RANGE` / `CANVAS_MIN`。
# 原来这里有个 `BOTH_VIEW_HEIGHT = 720`：它把两路各缩到 720 高再 hstack →
# 一张固定的 2560x720 拼图，配 AUTOSIZE 窗口 —— 拖不动、全屏无效、字缩没了。
# 2026-10-27 起改成"画布跟着窗口尺寸走"，这个常量随之删掉。


def judge_capture(found: bool, still_px: float, focus: float,
                  stationary_px: float, min_sharpness: float | None,
                  median_focus: float = float("nan"), n_samples: int = 0,
                  min_ratio: float | None = None, floor: float | None = None,
                  min_samples: int | None = None) -> tuple[bool, str]:
    """这一帧能不能存？返回 (可存, 不可存的原因)。

    纯函数：不碰相机、不建窗口、不读文件 —— GUI 与自测都直接调它。
    阈值必须由入参给（``--stationary-px`` / ``--min-sharpness``），这里不写死，
    否则命令行改了参数而判据没跟着变，是最难查的一类不一致。

    清晰度**不是**这里自己判的：直接调 ``calib.capture.focus_gate``，
    与标定窗口**同一条规则**（绝对地板 + 相对中位数）。两处各写一套，
    早晚会分叉成"采集放行、标定拒收"。

    ``focus`` 是**尺度无关**的清晰度（``BoardObservation.focus`` =
    Laplacian 方差 × 格子像素数）。别塞 ``sharpness`` 进来 ——
    那个量随棋盘在画面里的大小变化，板一大就会被误判成"糊"。

    顺序有意：**先报"没检出"再报"在动"再报"糊"**。
    板都没看见时说"太糊"会把人引去擦镜头，实际只是板不在画面里。
    """
    if not found:
        return False, "没检出整块棋盘"
    if still_px > stationary_px:
        return False, f"还在动 {still_px:.1f} px"
    return focus_gate(
        focus, median_focus=median_focus, n_samples=n_samples,
        min_ratio=_FOCUS_DEFAULTS.min_focus_ratio if min_ratio is None else min_ratio,
        floor=_FOCUS_DEFAULTS.focus_floor if floor is None else floor,
        min_samples=(_FOCUS_DEFAULTS.focus_min_samples if min_samples is None
                     else min_samples),
        abs_min=min_sharpness,
    )


def should_autosave(stable_frames: int, auto_hold: int, since_last_s: float,
                    auto_gap: float) -> tuple[bool, str]:
    """自动模式：这一帧该自动存吗？返回 (该存, 不该存的原因)。

    纯函数，阈值全来自入参 —— ``--auto-hold`` / ``--auto-gap`` 改了要能被测出来。

    两道闸门各有各的用处，缺一不可：
      * ``auto_hold``：判据"连续"满足多少帧。单帧判据会被**手在等的时候的
        微小抖动**骗过去（板端部抖 2 px 但瞬时停在门限内），连稳 N 帧才是真停稳；
      * ``auto_gap``：两张之间的最小间隔。没有它，同一个姿势连稳 100 帧就存 100 张 ——
        用户看着"存够了"，但全是同一视角，标定退化。

    等于阈值算通过（``>=``）：用户说 6 帧就是"第 6 帧起可以存"。
    """
    need = max(1, int(auto_hold))
    if stable_frames < need:
        return False, f"稳定 {stable_frames}/{need} 帧"
    gap = max(0.0, float(auto_gap))
    if since_last_s < gap:
        return False, f"冷却中 {gap - since_last_s:.1f} s"
    return True, ""


def corner_shift_px(prev: np.ndarray | None, cur: np.ndarray | None) -> float:
    """两张图的同名角点最大位移（像素）。任一缺失返回 ``inf``（视为"没法判静止"）。

    用**最大**而不是均值：均值会被 40 个几乎不动的角点稀释，
    板一端翘起来（手在转）也照样能过门限 —— 那正是最该拦下的帧。

    局部格网（``partial_subgrid``）的边缘点会在相邻帧增减 1~2 个，形状不等时
    直接 ``inf`` 会把局部自动拍永久卡死。此时退到「质心位移 + 双向最近邻
    位移的 90 分位」：板真在动时这个值一样大，不会把运动误判成静止。
    """
    if prev is None or cur is None:
        return float("inf")
    a = np.asarray(prev, np.float32).reshape(-1, 2)
    b = np.asarray(cur, np.float32).reshape(-1, 2)
    if len(a) == 0 or len(b) == 0:
        return float("inf")
    if a.shape == b.shape:
        return float(np.max(np.linalg.norm(a - b, axis=1)))
    try:
        from scipy.spatial import cKDTree        # 与 subgrid_axial 同一份依赖
    except ImportError:                          # noqa: BLE001
        return float("inf")                      # 没它就不猜，维持"不可判"
    centroid = float(np.linalg.norm(a.mean(axis=0) - b.mean(axis=0)))
    da, _ = cKDTree(a).query(b)
    db, _ = cKDTree(b).query(a)
    nn = float(max(np.percentile(da, 90), np.percentile(db, 90)))
    return float(max(centroid, nn))


def _grid_step_px(pts: np.ndarray) -> float:
    """格网相邻点间距的中位数（像素）—— 给 `sharpness = focus / step` 用。"""
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    if len(p) < 2:
        return 0.0
    d = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    return float(np.median(d.min(axis=1)))


def _detect_partial_board(gray: np.ndarray, spec: BoardSpec,
                          max_width: int = 0) -> BoardObservation:
    """整板 SB 拒检时，用**鞍点格网**做局部/遮挡降级检测。

    边界裁剪（去掉最外一圈被 NMS 截断的点）、行列 ≥5、角点 ≥25、步长连续性、
    覆盖面积门限全部复用 `calib.mono_calib._partial_board_from_lattice` ——
    它的底层正是 `calib.subgrid_axial.detect_saddle_lattice`，这里不重造轮子。

    `gray` 默认是**全分辨率**灰度图：缩到 960 宽会让鞍点响应变弱、小格网直接
    检不出。成功返回 `detector="partial_subgrid"` 的观测（`focus` 与 board 同口径）；
    失败返回 `found=False` 的观测，调用方据此保留整板失败原因。

    `max_width>0` 是**实时 HUD 专用**的快路径：先把 gray 降到这么宽再跑鞍点格网，
    角点按 `1/scale` 换算回全分辨率（与 `detect_board(work_width=...)` 同一口径），
    focus 按 `1/scale**3` 估回全分辨率（Laplacian 方差 ∝ s²、格距 ∝ s）。
    `area_ratio` 是面积比，天然尺度无关，不用换算。默认 `max_width=0` 时
    **逐位保持旧行为**（落盘精确复核仍走这条路）。
    """
    from calib.mono_calib import _partial_board_from_lattice  # 惰性：它拉 scipy

    h, w = gray.shape[:2]
    scale = 1.0
    work = gray
    if max_width > 0 and w > max_width:
        scale = max_width / float(w)
        work = cv2.resize(gray, (max_width, max(1, int(round(h * scale)))),
                          interpolation=cv2.INTER_AREA)
    wh = work.shape[1], work.shape[0]
    try:
        obj3, uv, meta = _partial_board_from_lattice(work, spec, wh)
    except (ValueError, cv2.error) as exc:
        obs = BoardObservation()
        obs.note = f"局部格网不可用（{exc}）"
        return obs

    pts = np.asarray(uv, np.float64).reshape(-1, 2)
    if scale != 1.0:
        pts = pts / scale                       # 换算回全分辨率坐标
        meta = dict(meta)
        meta["focus"] = float(meta["focus"]) / (scale ** 3)
    obs = BoardObservation()
    obs.found = True
    obs.detector = "partial_subgrid"
    obs.precise = (scale == 1.0)
    obs.corners = pts.astype(np.float32).reshape(-1, 1, 2)
    obs.area_ratio = float(meta["area_ratio"])
    obs.focus = float(meta["focus"])
    obj_xy = np.asarray(obj3, np.float32)[:, :2]
    H, _ = cv2.findHomography(obj_xy, pts.astype(np.float32), 0)
    obs.homography = H
    obs.square_px = _grid_step_px(pts)
    obs.sharpness = obs.focus / obs.square_px if obs.square_px > 0 else 0.0
    obs.margin_px = float(min(pts[:, 0].min(), pts[:, 1].min(),
                              w - 1 - pts[:, 0].max(), h - 1 - pts[:, 1].max()))
    # 亮度从**全分辨率**原图取（pts 已换算回去），避免快路径索引越界 / 口径漂移。
    xi = np.clip(pts[:, 0].astype(np.int32), 0, w - 1)
    yi = np.clip(pts[:, 1].astype(np.int32), 0, h - 1)
    obs.brightness = float(gray[yi, xi].mean())
    return obs


def gate_frame(gray: np.ndarray, spec: BoardSpec, prev_corners: np.ndarray | None,
               stationary_px: float, min_sharpness: float | None,
               focus_hist: list[float] | None = None,
               *, work_width: int = GATE_WORK_WIDTH,
               partial_max_width: int = 0,
               allow_enhance: bool = False,
               ) -> tuple[BoardObservation, float, bool, str, np.ndarray | None]:
    """粗检一帧并给出判据：返回 (观测, 位移, 可存, 原因, 新基准帧)。

    只有检出时才更新基准帧：板短暂丢失（手挡了一下）不该把下一帧判成"还在动"，
    否则用户会莫名其妙地被卡住。

    整板拒检（铺满画幅 / 裁切无白边 / 局部遮挡）时用鞍点格网降级，不再让
    `judge_capture` 在整板失败时直接锁死。降级失败就保留原整板 `obs`。

    ``focus_hist`` 是**已存下**各帧的 focus（相对判据的基准）。只看已存下的帧：
    被拒的帧不该把中位数拉低，否则"越来越糊"的一组会互相掩护着全进来。

    ``work_width`` / ``partial_max_width`` 只影响这条**粗检**路径：默认
    （960 / 0）与旧行为逐位相同。实时预览传 640 / 800 把粗检从 ~245 ms 压到
    ~30 ms；**落盘的精确复核不走这里**（`exhaustive=True` + 全分辨率），
    所以快路径不会牺牲存下来的图的质量。

    ``allow_enhance`` 默认 **False**（预览快速模式）：不在无板帧上跑
    pct/gamma/CLAHE 四级增强回退；落盘前的全分辨率精确复核仍保留完整增强。
    """
    hist = focus_hist if focus_hist is not None else []
    obs = detect_board(gray, spec, work_width=work_width, exhaustive=False,
                       allow_enhance=allow_enhance)
    if not obs.found:
        partial = _detect_partial_board(gray, spec, max_width=partial_max_width)
        if partial.found:
            obs = partial
    still = corner_shift_px(prev_corners, obs.corners if obs.found else None)
    can, reason = judge_capture(
        obs.found, still, obs.focus, stationary_px, min_sharpness,
        median_focus=float(np.median(hist)) if hist else float("nan"),
        n_samples=len(hist))
    if obs.found:
        prev_corners = obs.corners.copy()
    return obs, still, can, reason, prev_corners


class _AsyncGateWorker:
    """非阻塞单槽检测执行器：主循环只投帧 / 取最新结果，绝不被检测卡住。

    为什么需要（2026-12-07 用户报「拍标定图十分卡顿」）：粗检在 1080p 满屏板上
    要 245 ms。哪怕降到 800 宽也要 ~30 ms —— 只要它跑在 `imshow` 的主线程上，
    相机画面就会跟着停一下。放到后台线程后主线程照常以相机帧率读图/刷 HUD。

    - **单槽**：`submit()` 只留最新一帧的 payload，还没开跑的旧帧被直接覆盖 ——
      零队列堆积、零帧滞后（不是"排队然后全做一遍"）。
    - **非阻塞**：`submit()` / `latest()` 只抢一把极短的锁，不等检测完成。
    - **后台线程绝不碰 GUI / 文件**：只调 `gate_fn`；`imshow` / `waitKey` /
      `WindowManager` / `imwrite` 全留在主线程。调用方必须在 `finally` 里 `stop()`。
    """

    def __init__(self, gate_fn) -> None:
        self._gate_fn = gate_fn
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._pending: tuple[int, tuple] | None = None
        self._result: tuple[int, tuple] | None = None
        self._seq = 0
        self._thread = threading.Thread(
            target=self._loop, name="capture-gate", daemon=True)
        self._thread.start()

    def submit(self, payload: tuple) -> int:
        """把最新一帧放进唯一槽位（旧帧未开跑就被覆盖），返回序号。"""
        with self._lock:
            self._seq += 1
            self._pending = (self._seq, payload)
            seq = self._seq
        self._wake.set()
        return seq

    def latest(self, since: int = -1) -> tuple[tuple | None, int]:
        """返回最新完成的 `(result, seq)`；没有比 `since` 更新的结果给 `(None, seq)`。"""
        with self._lock:
            if self._result is None:
                return None, -1
            seq, result = self._result
            return (result, seq) if seq > since else (None, seq)

    def stop(self) -> None:
        """唤醒并等待后台线程退出（daemon，最多 2 s）。"""
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._wake.wait()
            self._wake.clear()
            if self._stop.is_set():
                break
            with self._lock:
                item = self._pending
                self._pending = None
            if item is None:
                continue
            seq, payload = item
            try:
                result = self._gate_fn(*payload)
            except Exception as exc:                         # noqa: BLE001
                log.debug("后台 gate 失败：%s", exc)
                result = None
            with self._lock:
                self._result = (seq, result)


def _pair_run(pool: ThreadPoolExecutor, fn, left_arg, right_arg):
    """在复用的 2 工位线程池里并发跑左右两路，按 (左, 右) 返回结果。

    OpenCV 的棋盘检测在 C++ 侧释放 GIL，左右两幅帧互不依赖；同步路径顺序跑
    两路会把整对耗时变成 2×。异常仍由 ``future.result()`` 原样抛出（与串行
    一样不吞）。线程池由调用方创建并在 ``finally`` 里 ``shutdown``（见
    ``_run_both``）；这里不自己建池，避免每帧付线程创建开销。
    """
    fut_l = pool.submit(fn, left_arg)
    fut_r = pool.submit(fn, right_arg)
    return fut_l.result(), fut_r.result()


def _exact_board_review(gray: np.ndarray, spec: BoardSpec):
    """落盘前的全分辨率整板复核；整板失败再退局部格网。返回 (obs, detector)。"""
    acc = detect_board(gray, spec, exhaustive=True)
    det = (acc.detector or "sb") if acc.found else ""
    if not acc.found:
        partial = _detect_partial_board(gray, spec)
        if partial.found:
            return partial, "partial_subgrid"
    return acc, det


def _backend_const(name: str):
    """CLI 的后端名 -> cv2 常量；``auto`` 交给 CameraSource 自己成对挑。"""
    if not name or name == "auto":
        return None
    return {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}.get(name.lower())


def _calibration_image_size() -> tuple[int, int] | None:
    """当前装置档案那份标定的图像尺寸 ``(宽, 高)``；没有/读不到返回 ``None``。

    为什么不猜：拍图档与标定档必须一致（否则内参对不上，深度按比例偏）。
    没有标定时返回 ``None``，让 `gentl_modes.resolve_request()` 回落到
    "命令行显式 → 档案档 → 相机最大档"，而不是拿一个假数字去开相机。
    """
    try:
        from apps._common import current_calibration
        from calib.params import StereoRig
        base, why = current_calibration(need_existing=True)
        if why:
            return None                        # 还没有可用标定 → 不参与决策
        cal = getattr(StereoRig.load(base), "image_size", None)
        cw, ch = int(cal[0]), int(cal[1])
    except Exception:                                       # noqa: BLE001
        return None                            # 读不到标定就别瞎猜
    return (cw, ch) if cw > 0 and ch > 0 else None


def _warn_size_vs_calibration(w: int, h: int) -> None:
    """拍图前提醒：这次要拍的档位和现有标定不是同一档（只提醒，不拦）。

    为什么要提醒（2026-11-29 全流程审计）：GenTL 相机可以开任意档位，而拍标定图
    用的是**装置档案**的采集尺寸、标定本体用的是**相机最大档**（历史行为）、
    录制又用**标定记录的 capture_size** —— 三处互不知情。档位一变，内参就废，
    而画面看起来完全正常（深度按比例缩放，没有报错）。

    刻意只说事实、不替用户决定：按新档重标是完全合法的流程。
    """
    if w <= 0 or h <= 0:
        return
    cal = _calibration_image_size()
    if cal is None:
        return
    cw, ch = cal
    if (cw, ch) != (w, h):
        print(f"[提醒] 这次按 {w}×{h} 拍图，但现有标定是 {cw}×{ch} —— "
              f"拍完之后要么按 {w}×{h} 重新标定，要么把采集尺寸改回 {cw}×{ch}。"
              f"（两档混用会让深度整体按比例偏，且看不出异常）", flush=True)


class _PrefetchedSource:
    """包装已经产出首帧的相机源：首帧交给采集循环，不重复读、不丢帧。

    ``MFCameraSource`` 的首次 ``read()`` 才真正打开设备；``_open_source`` 在
    后台打开线程里做一次有界首帧读取来尽早暴露失效设备。成功时把这一帧缓存在
    这里，主循环第一次 ``read()`` 直接拿到它，之后透传给底层源。
    """

    def __init__(self, source, frame: np.ndarray, ts: float) -> None:
        self._source = source
        self._frame: np.ndarray | None = frame
        self._ts = float(ts)

    def read(self):
        if self._frame is not None:
            frame, ts = self._frame, self._ts
            self._frame = None
            return True, frame, ts
        return self._source.read()

    def release(self) -> None:
        self._frame = None
        rel = getattr(self._source, "release", None)
        if callable(rel):
            rel()

    @property
    def is_live(self) -> bool:
        return bool(getattr(self._source, "is_live", False))

    def __getattr__(self, name):
        return getattr(self._source, name)


class _EmptyReadGuard:
    """实时相机连续空读计时：``consec_empty`` 超过上限就应报错退出。"""

    def __init__(self) -> None:
        self.consec_empty = 0.0

    def reset(self) -> None:
        self.consec_empty = 0.0

    def stalled(self, src) -> bool:
        if not bool(getattr(src, "is_live", False)):
            return False
        now = time.perf_counter()
        if self.consec_empty <= 0.0:
            self.consec_empty = now
        return (now - self.consec_empty) >= float(LIVE_EMPTY_TIMEOUT_S)


def _safe_release(src) -> None:
    """Best-effort release for a source opened by a cancelled/failed open."""
    if src is None:
        return
    rel = getattr(src, "release", None)
    if callable(rel):
        try:
            rel()
        except Exception as exc:                             # noqa: BLE001
            log.debug("释放采集源失败：%s", exc)


def _accepts_open_kwargs(fn, names: tuple[str, ...]) -> bool:
    """Whether ``fn`` accepts all keyword names (or ``**kwargs``)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    return all(name in params for name in names)


def _open_source(source: str | None, camera: str | None, args,
                 side: str | None = None):
    """按 ``video:``/``--source*`` / ``--camera*`` / 角色打开一路输入。

    类型判定与装配**全部委托** `sphere_tracker.sources.open_source`：
    收图器以前自己抄了一份"video: 前缀 = 视频、否则 = 相机"，于是它只认 2 种源，
    而 `run_video` 认 3 种（图片文件夹在这里会当成相机去开）。现在两边同一份实现。

    ``video:`` 前缀保留原意（**强制**按视频文件打开）；不带前缀时让 `open_source`
    按路径推断 —— 也就是说图片目录/单张图片现在也能直接喂进来。

    失败抛 RuntimeError/FileNotFoundError，由调用方统一转成退出码 1。
    """
    if source:
        raw = str(source)
        forced_video = raw.lower().startswith("video:")
        path = raw[len("video:"):] if forced_video else raw
        return open_source(path, kind="file" if forced_video else None)

    want = camera or side
    try:
        _spec = cr.load_registry().roles.get(str(want))
    except Exception:                                       # noqa: BLE001
        _spec = None
    if _spec is not None and getattr(_spec, "backend", "") == "gentl":
        from sphere_tracker import gentl_modes
        from sphere_tracker.harvester_camera import HarvesterSource
        if not str(_spec.serial or "").strip():
            raise RuntimeError(f"{want!r} 的 gentl 角色缺少 serial")

        # **`_check_args()` 填的 2560×1440/30 是 UVC 默认值，不是用户要的档。**
        # 未显式传参时为 None（见 `_check_args` 顶部的 `_explicit_*`）。
        # 不区分的话，MV-CS004-10UC（最大 720×540）每次拍图都会被 2560×1440
        # 顶到 rejected["Width"/"Height"]，相机被钳到最大档而档案还写着 1920×1080。
        _hs = bool(getattr(args, "high_speed", False))
        _ex_w = getattr(args, "_explicit_width", None)
        _ex_h = getattr(args, "_explicit_height", None)
        _ex_fps = getattr(args, "_explicit_fps", None)
        _ex_exp = getattr(args, "_explicit_exposure_us", None)
        if _ex_w and _ex_h:
            # 显式给的宽高/帧率/曝光优先（与 --high-speed 的帮助文本一致）
            req = gentl_modes.resolve_request(
                cli_width=int(_ex_w), cli_height=int(_ex_h),
                cli_fps=float(_ex_fps or 0.0),
                cli_exposure_us=float(_ex_exp or 0.0))
        elif _hs:
            # 高速预设是一整套（720×300 + 100 us + 526 fps）
            req = gentl_modes.resolve_request(
                high_speed=True, cli_exposure_us=float(_ex_exp or 0.0))
        else:
            # 没显式给档 → 命令行 → 标定档 → 相机自身最大档；
            # **不把 UVC 的 1920×1080 安全档/2560×1440 默认当成用户要的档。**
            req = gentl_modes.resolve_request(
                cli_fps=float(_ex_fps or 0.0),
                cli_exposure_us=float(_ex_exp or 0.0),
                calibration_size=_calibration_image_size())

        _src_txt = {
            gentl_modes.SOURCE_HIGH_SPEED: "高速预设",
            gentl_modes.SOURCE_CLI: "显式指定",
            gentl_modes.SOURCE_PROFILE: "标定档",
            gentl_modes.SOURCE_NATIVE: "相机最高档",
        }.get(req.source, req.source)
        print(f"[GenTL] {want}: {req.describe()}（来源：{_src_txt}）", flush=True)
        # 2026-11-29：拍图档必须和**已有标定**的档位一致，否则标出来的内参
        # 喂给另一档的画面 = 深度按比例错，而且完全看不出。
        # 这里只**告警**不拦：用户可能就是要按新档重标（那是合法流程）。
        _warn_size_vs_calibration(req.width, req.height)
        src = HarvesterSource(
            _spec.serial, width=int(req.width), height=int(req.height),
            fps=float(req.fps), exposure_us=float(req.exposure_us))
        # 采图边车/画布要写真帧尺寸，不能继续用 2560x1440 的名义默认。
        args.width, args.height = int(src.info.width), int(src.info.height)
        args.fps = float(src.info.fps or args.fps)
        # 相机**没按请求的档位开**时说清楚（GenTL 不支持该档很常见）：
        # 不说的话，用户会以为拍的是 720×300，实际是全幅，标定档位悄悄变了。
        # 统一走 `apps/_gentl_report`（与录制/实时同一份措辞）。
        from apps._gentl_report import report_rejected
        report_rejected(src, tag=str(want))
        return src
    index = cr.resolve_camera_arg(want, interactive=False)
    if index is None:
        raise RuntimeError(f"没能把 {want!r} 解析成相机索引；"
                           f"先跑 python apps/tools/cameras.py list --probe")
    # UVC 入口去盲高默认：`_check_args` 填的 2560×1440/30 只是哨兵，不是用户要的档。
    # 没显式给宽高、也不是高速档时，先只读问硬件能力，一次选最优原生档。
    has_explicit_wh = bool(getattr(args, "_explicit_width", None)
                           and getattr(args, "_explicit_height", None))
    high_speed = bool(getattr(args, "high_speed", False))
    uvc_fps = float(getattr(args, "_explicit_fps", None) or 0.0)
    uvc_width, uvc_height = int(args.width), int(args.height)
    if not has_explicit_wh and not high_speed:
        from sphere_tracker import camera_capabilities

        caps = camera_capabilities.query_usb_capabilities(index=index)
        if caps is not None and caps.modes:
            # width/height=0：让 CameraSource 的能力直读一次挑出最优原生档。
            uvc_width, uvc_height = 0, 0
        else:
            # 查不到能力表：回落安全档，不再盲开 2560×1440。
            uvc_width, uvc_height = 1920, 1080
            uvc_fps = uvc_fps or float(args.fps)
    # 只有显式给的曝光（或高速预设填的曝光）才往前传；0 = 不动相机曝光。
    uvc_exposure = float(getattr(args, "_explicit_exposure_us", None) or 0.0) \
        or float(getattr(args, "exposure_us", 0.0) or 0.0)
    backend_arg = str(getattr(args, "backend", "auto") or "auto").strip().lower()
    real_open_source = getattr(open_source, "__module__", "") == "sphere_tracker.sources"
    identity = str(getattr(_spec, "identity", "") or "") if _spec is not None else ""
    port = str(getattr(_spec, "port", "") or "") if _spec is not None else ""
    src = None
    # UVC 角色（有设备身份、auto 后端、无显式曝光）走 MF 优先：它按 symlink
    # 打开设备，且首帧读取有界（8.0s）。先在后台打开线程里读一次首帧：
    # 失效设备（-2147483638 / ReadSample 超时）当场抛出，绝不掉进 10 秒 OpenCV
    # 回退再拖 60 秒搜索。
    if (real_open_source and (identity or port)
            and backend_arg in ("", "auto") and uvc_exposure <= 0):
        src = open_camera_source(
            index=index, identity=identity, port=port,
            width=int(uvc_width or 1920), height=int(uvc_height or 1080),
            fps=float(uvc_fps or 30.0),
            backend=_backend_const(getattr(args, "backend", "auto")),
            optimize=False, first_frame_timeout_s=8.0, capture_api="auto")
        info = getattr(src, "info", None)
        if info is not None and getattr(info, "backend", "") == "MF":
            try:
                ok, first_frame, first_ts = src.read()
            except Exception:
                _safe_release(src)
                raise
            if ok and first_frame is not None:
                src = _PrefetchedSource(src, first_frame, first_ts)
            else:
                err = str(getattr(src, "last_error", "") or "")
                _safe_release(src)
                src = None
                if any(tok in err for tok in ("超时", "-2147483638",
                                              "INVALIDATED", "ReadSample")):
                    raise RuntimeError(err or "相机首帧读取失败")
                if err:
                    print(f"[采集] MF 首帧不可用（{err}），回退 OpenCV 打开",
                          flush=True)
    if src is None:
        open_kwargs = dict(camera=index, width=uvc_width, height=uvc_height,
                           fps=uvc_fps,
                           backend=_backend_const(getattr(args, "backend", "auto")),
                           exposure_us=uvc_exposure)
        extras = ("optimize", "search_budget_s", "first_frame_timeout_s")
        if _accepts_open_kwargs(open_source, extras):
            open_kwargs.update(optimize=False, search_budget_s=15.0,
                               first_frame_timeout_s=5.0)
        src = open_source(**open_kwargs)
    # 采图边车/画布写真帧尺寸；控制报告是新接口，有就打印（不破坏替身）。
    args.width = int(src.info.width)
    args.height = int(src.info.height)
    args.fps = float(src.info.fps or args.fps)
    report = getattr(src, "control_report", None)
    if callable(report):
        rpt = report()
        print(f"[采集] {want}: {rpt['width']}x{rpt['height']}@{rpt['fps']:.1f}fps "
              f"(backend={rpt['backend']}, source={rpt['capability_source']})",
              flush=True)
    return src


CANVAS_MIN = (640, 360)            # 兜底下限：窗口被拖到极小时也不至于除零
GUIDE_MARGIN = 0.06                # 引导框距边 6%：整块板要落在框内
GUIDE_AREA_RANGE = (8.0, 35.0)     # 板占画面面积的建议区间（%）
TARGET_BOX = 0.52                  # 内框占画面宽高的比例（面积≈27%，落在上面区间里）
VIEW_SINGLE = "capture_board"
VIEW_BOTH = "capture_board (both)"


def _canvas_size(name: str) -> tuple[int, int]:
    """按**当前窗口**尺寸给画布尺寸；窗口还没建好就用 1280x720 起步。

    这是"同时适配全屏和窗口模式"的关键：全屏时 `getWindowImageRect` 给的是
    屏幕图像区，于是画布 = 屏幕，imshow 是 1:1（字不糊）；窗口模式下给的是
    窗口客户区，画布 = 窗口，也是 1:1。两种模式共用同一条路径，不需要两套版式。

    首帧的回退值刻意取 `DEFAULT_WINDOW_SIZE`（1280x720）而不是"屏幕的 86%"：
    `WindowManager.ensure()` 会把初始窗口设成"图片的 1.5 倍、屏幕上限定 90%"，
    首帧给一张接近屏幕的画布 → 窗口直接开到 90% 屏，很吓人。给 720p 就刚好。
    """
    try:
        rect = cv2.getWindowImageRect(name)
        if rect and rect[2] > 0 and rect[3] > 0:
            return int(rect[2]), int(rect[3])
    except Exception:                                    # noqa: BLE001
        pass
    return DEFAULT_WINDOW_SIZE


def _fit_into(img: np.ndarray, w: int, h: int):
    """等比缩放到 (w, h) 以内，返回 (图, 左上角偏移 x, y, 缩放比)。"""
    ih, iw = img.shape[:2]
    scale = min(w / max(iw, 1), h / max(ih, 1))
    nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return (cv2.resize(img, (nw, nh), interpolation=interp),
            (w - nw) // 2, (h - nh) // 2, scale)


def _board_metrics(obs: BoardObservation, shape) -> tuple[float, float]:
    """(板占画面面积 %, 最靠近边缘的角点距边 px)；没检出就 (nan, nan)。"""
    if not obs.found or obs.corners is None or not len(obs.corners):
        return float("nan"), float("nan")
    h, w = shape[:2]
    pts = obs.corners.reshape(-1, 2).astype(np.float32)
    area = float(cv2.contourArea(cv2.convexHull(pts))) / max(1.0, float(w * h)) * 100.0
    edge = float(min(pts[:, 0].min(), pts[:, 1].min(),
                     w - pts[:, 0].max(), h - pts[:, 1].max()))
    return area, edge


def capture_stage(objective: str | None, out_dir: Path | None) -> str:
    """这一段是内参段（``intr``）还是参考段（``ref``）？

    为什么需要分：两段的"进度"是**两个不同的问题** —— 内参段要问"板摆到过
    画面的哪些角"，参考段要问"板是不是还一动没动"。混成一个数字会互相误导
    （参考段板不动，覆盖永远是 1/5，看起来像没拍）。

    默认 ``auto`` 从保存目录名推断（链式标定的目录就是 ``ref_left`` /
    ``ref_right`` 与 ``left`` / ``right``），这样 GUI 那条调用链**不用改**就能
    得到正确提示；``--stage`` 可显式覆盖，避免有人把参考图存进别的名字。
    """
    if objective in ("intr", "ref"):
        return str(objective)
    name = (out_dir.name if out_dir is not None else "").lower()
    return "ref" if "ref" in name else "intr"


def lane_progress(stage: str, counts: dict[int, int] | set[int],
                  obs: BoardObservation,
                  ref_base: np.ndarray | None,
                  per_region: int = MIN_PER_REGION) -> dict:
    """一路的 HUD 进度：内参段给覆盖集合，参考段给与第一张的位移。纯函数。

    参考段的位移要**用当前帧**算（不是用已存下的上一张）：提示的意义是
    "你现在手别动"，等保存完再说就已经晚了。基准固定为**第一张已保存的**图 ——
    相邻两张比会漏掉缓慢单向漂移（每张挪 4 px，四张就漂了 12 px）。

    没检出 / 还没有基准张时返回 ``None`` 值：调用方据此显示占位，
    而不是把"没法判"画成"0 px，很稳"。
    """
    if stage == "ref":
        if ref_base is None or not obs.found or obs.corners is None:
            return {"ref_shift": None}
        cur = obs.corners.reshape(-1, 2)
        if np.asarray(ref_base).reshape(-1, 2).shape != cur.shape:
            # 局部格网边缘点会增减 1~2 个；reference_shift 的逐点相减会抛 ValueError。
            return {"ref_shift": corner_shift_px(ref_base, cur)}
        shift, _pair = reference_shift([ref_base, cur])
        return {"ref_shift": shift}
    # 兼容旧调用方（传 set）：set 里的区域视为"拍过 1 张"。
    if isinstance(counts, set):
        counts = {int(i): 1 for i in counts}
    return {"coverage": (dict(counts), REGIONS_TOTAL, int(per_region))}


def _paint_progress(canvas: np.ndarray, x0: int, y0: int, w: int, h: int,
                    fs: float, coverage, ref_shift) -> None:
    """在指标行**上方**再画一行进度：``覆盖 2/5 ▮▮▯▯▯`` 或 ``参考段位移 148 px``。

    为什么单独一行、单独配色：用户拍的时候眼睛只扫两三处。把"这一张合不合格"
    （绿/橙的原因行）和"整段还差什么"（覆盖/位移）混在一句里，前者会淹没后者 ——
    今天那次事故就是 15 张全部"合格"，整段却废了。

    颜色语义有意区分：覆盖不够是**橙色**（继续拍还能补，别慌），
    参考段板在动是**红色 + 明确指令**（这一张已经废了，手必须停下）。
    """
    if coverage is None and ref_shift is None:
        return
    pad = int(10 * fs)
    lh = int(24 * fs)
    top = y0 + h - int(42 * fs) - lh
    if top < y0:
        return                                   # 格子太矮（缩到极小的窗口），宁可不画
    text = ""
    color = (232, 232, 232)
    if coverage is not None:
        # coverage = (每区域张数 dict, 区域总数, 每区域需几张)
        counts, total, per_region = coverage
        green = green_regions(counts, per_region)
        # 文字报"几个角达标"，达标才绿；没达标时橙色提示"继续还能补"
        color = (80, 220, 120) if len(green) >= total else (60, 180, 255)
        text = f"角绿 {len(green)}/{total}"
    else:
        if ref_shift is None:
            text = "参考段：等第一张存下来"
            color = (200, 200, 200)
        elif ref_shift > REF_STILL_PX:
            text = f"参考段位移 {ref_shift:.0f} px  板在动，别挪"
            color = (70, 70, 245)                # BGR 红：与"合格绿"拉开最大距离
        else:
            text = f"参考段位移 {ref_shift:.0f} px  稳"
            color = (80, 220, 120)

    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs * 0.78, 1)
    gap = int(6 * fs)
    side = int(13 * fs)
    # 方块宽度先算进来再画底：否则方块落在深色底之外，压在画面亮部就看不见
    n_box = (coverage[1] if coverage is not None else 0)
    box_w = n_box * (side + gap) + int(12 * fs) if n_box else 0
    cv2.rectangle(canvas, (x0, top),
                  (x0 + tw + int(22 * fs) + box_w, top + lh + pad // 2),
                  (26, 26, 26), -1)
    cv2.putText(canvas, text, (x0 + int(10 * fs), top + th + int(4 * fs)),
                cv2.FONT_HERSHEY_SIMPLEX, fs * 0.78, color, 1, cv2.LINE_AA)

    # 内参段再补 5 个小方块：只给 "2/5" 用户不知道缺哪个角，画出格子才指得动。
    if coverage is None:
        return
    # 四色档位（用户定的顺序 红 → 黄 → 蓝 → 绿）：每个方块的颜色 = 这个角
    # 已经拍了几张。红=没拍，黄=1 张，蓝=2 张，绿=达标（默认 3 张）。
    _LEVEL_BGR = {0: (60, 60, 230),        # 红
                  1: (60, 200, 230),       # 黄
                  2: (230, 140, 60),       # 蓝
                  3: (80, 220, 120)}       # 绿
    counts, _total, per_region = coverage
    bx = x0 + tw + int(22 * fs)
    for idx in range(n_box):
        cx = bx + idx * (side + gap)
        if cx + side > x0 + w - int(8 * fs):
            break
        lv = coverage_level(counts.get(idx, 0), per_region)
        fill = _LEVEL_BGR.get(lv, (60, 60, 230))
        cv2.rectangle(canvas, (cx, top + lh // 2 - side // 2),
                      (cx + side, top + lh // 2 + side // 2), fill, -1)


def _paint_lane(canvas: np.ndarray, x0: int, y0: int, w: int, h: int,
                frame: np.ndarray, spec: BoardSpec, obs: BoardObservation,
                *, ok: bool, reason: str, title: str,
                coverage=None, ref_shift=None) -> None:
    """一路画面 + 引导框 + 角点 + 指标，画进画布的 (x0, y0, w, h) 格子里。

    **角点与文字都画在画布坐标系里**（先算缩放比再映射）。反过来做（在原图上画、
    再整体缩放）会让提示文字跟着分辨率一起缩 —— 2560 宽的拼图缩到窗口里，
    0.55 号字只剩几个像素，那正是"看起来没有提示"的原因。
    """
    img, ox, oy, scale = _fit_into(frame, w, h)
    canvas[y0 + oy:y0 + oy + img.shape[0], x0 + ox:x0 + ox + img.shape[1]] = img

    # 1) 双层引导框：
    #    外框（距边 6%）= **不许出界**（贴边会被"图棋盘贴边"门限拒）；
    #    内框（居中 52%×52%，面积≈27%）= **建议至少填满**，落在 GUIDE_AREA_RANGE 里。
    #    只画外框等于"框住整个画面"，用户看不出该把板放多大 —— 这是第一版的实际问题。
    gx, gy = int(w * GUIDE_MARGIN), int(h * GUIDE_MARGIN)
    cv2.rectangle(canvas, (x0 + gx, y0 + gy), (x0 + w - gx, y0 + h - gy),
                  (96, 96, 96), 1, cv2.LINE_AA)
    tw, th = int(w * TARGET_BOX), int(h * TARGET_BOX)
    tx0, ty0 = x0 + (w - tw) // 2, y0 + (h - th) // 2
    guide = (70, 210, 90) if ok else (120, 170, 210)
    cv2.rectangle(canvas, (tx0, ty0), (tx0 + tw, ty0 + th), guide, 1, cv2.LINE_AA)
    fs = max(0.5, h / 780.0)
    cv2.putText(canvas, "目标区", (tx0 + int(8 * fs), ty0 + int(20 * fs)),
                cv2.FONT_HERSHEY_SIMPLEX, fs * 0.6, guide, 1, cv2.LINE_AA)

    # 2) 角点：映射到画布坐标再画
    n_corners = 0
    if obs.found and obs.corners is not None and len(obs.corners):
        pts = obs.corners.reshape(-1, 2).astype(np.float32) * scale
        pts[:, 0] += x0 + ox
        pts[:, 1] += y0 + oy
        n_corners = len(pts)
        is_partial = (getattr(obs, "detector", "") == "partial_subgrid"
                      or (spec is not None and n_corners != spec.n_points))
        if is_partial:
            # 局部格网点数 != cols*rows，drawChessboardCorners 会直接 Assertion 崩溃。
            # 逐点高亮圆点 + 质心十字：既不崩，也一眼看出走的是降级路径。
            col = ((0, 210, 255) if getattr(obs, "detector", "") == "partial_subgrid"
                   else (60, 180, 255))
            r = max(2, int(round(3 * fs)))
            for (px, py) in pts:
                cv2.circle(canvas, (int(round(px)), int(round(py))),
                           r, col, -1, cv2.LINE_AA)
            c = pts.mean(axis=0)
            cv2.drawMarker(canvas, (int(round(c[0])), int(round(c[1]))),
                           (30, 30, 235), cv2.MARKER_CROSS, r * 3, 2, cv2.LINE_AA)
        elif spec is not None:
            cv2.drawChessboardCorners(canvas, spec.pattern_size,
                                      pts.reshape(-1, 1, 2), True)

    # 3) 文字：字号随格子高度走，全屏下也不会小；**垫一条深色底**，
    #    否则压在画面亮部就看不见（第一版直接写在图上，遇到白背景等于消失）。
    fs = max(0.5, h / 780.0)
    thick = max(1, int(round(fs * 2)))
    color = (80, 220, 120) if ok else (60, 180, 255)
    if getattr(obs, "detector", "") == "partial_subgrid" and n_corners:
        # 明确告诉用户当前是局部/遮挡降级路径（允许保存，但外参要整板锚定）。
        head = (f"{title}  局部棋盘（{n_corners} 角点，降级）"
                + ("  OK" if ok else f"  {reason or '—'}"))
    else:
        head = f"{title}  " + ("OK" if ok else (reason or "—"))
    # 原因可能很长（"棋盘还在移动（12px）"之类），超出格宽就截断 —— 宁可少几个字，
    # 也不要让文字横穿到隔壁那一路去（看起来像标错了路）。
    while len(head) > 4 and cv2.getTextSize(
            head, cv2.FONT_HERSHEY_SIMPLEX, fs, thick)[0][0] > w - int(24 * fs):
        head = head[:-2] + "…"
    (hw, hh), _ = cv2.getTextSize(head, cv2.FONT_HERSHEY_SIMPLEX, fs, thick)
    cv2.rectangle(canvas, (x0, y0), (x0 + hw + int(22 * fs), y0 + hh + int(18 * fs)),
                  (26, 26, 26), -1)
    cv2.putText(canvas, head, (x0 + int(10 * fs), y0 + int(30 * fs)),
                cv2.FONT_HERSHEY_SIMPLEX, fs, color, thick, cv2.LINE_AA)

    # 3.5) 整段进度（覆盖度 / 参考段位移）：画在指标行上方，压在深色底上，
    #      与"这一帧合不合格"分开 —— 两件事混一句，后者会被前者淹没。
    _paint_progress(canvas, x0, y0, w, h, fs, coverage, ref_shift)

    area, edge = _board_metrics(obs, frame.shape)
    if np.isfinite(area):
        lo, hi = GUIDE_AREA_RANGE
        warn = "  ← 偏小" if area < lo else ("  ← 偏大" if area > hi else "")
        detail = (f"板 {area:.1f}%{warn}  清晰度 {obs.focus:.0f}  "
                  f"距边 {edge:.0f}px")
    else:
        detail = "未检出整板或有效局部格网（空格仍可手动存原图）"
    dy = y0 + h - int(12 * fs)
    (dw, dh), _ = cv2.getTextSize(detail, cv2.FONT_HERSHEY_SIMPLEX, fs * 0.78, 1)
    cv2.rectangle(canvas, (x0, dy - dh - int(8 * fs)), (x0 + dw + int(22 * fs), y0 + h),
                  (26, 26, 26), -1)
    cv2.putText(canvas, detail, (x0 + int(10 * fs), dy),
                cv2.FONT_HERSHEY_SIMPLEX, fs * 0.78, (232, 232, 232), 1, cv2.LINE_AA)


def _compose(lanes: list[dict], size: tuple[int, int], footer: str,
             ok_all: bool) -> np.ndarray:
    """把 N 路 lane 拼成一张画布。`lanes` 里每项：
    `{title, frame, obs, ok, reason, spec}`。
    """
    W, H = int(size[0]), int(size[1])
    n = max(1, len(lanes))
    fh = int(np.clip(H // 10, 56, 104))              # 底部状态栏高度
    body = max(1, H - fh)
    cw = max(1, W // n)
    # 底色用深灰而不是纯黑：letterbox 的黑边看起来像"画面坏了"，深灰是有意的底色
    canvas = np.full((H, W, 3), 45, np.uint8)
    for i, lane in enumerate(lanes):
        x0 = i * cw
        w = cw if i < n - 1 else (W - x0)            # 最后一格吃掉余数，右边缘不留黑缝
        _paint_lane(canvas, x0, 0, w, body, lane["frame"], lane["spec"],
                    lane["obs"], ok=lane["ok"], reason=lane["reason"],
                    title=lane["title"], coverage=lane.get("coverage"),
                    ref_shift=lane.get("ref_shift"))
        if i:                                        # 格间分隔线：高对比画面下否则会糊成一片
            cv2.line(canvas, (x0, 0), (x0, body), (90, 90, 90), 1, cv2.LINE_AA)
    # 底部状态栏：进度 + 两路是否"同时"满足 + 按键
    cv2.rectangle(canvas, (0, body), (W, H), (26, 26, 26), -1)
    fs = max(0.6, H / 900.0)
    cv2.putText(canvas, footer, (int(14 * fs), body + int(fh * 0.66)),
                cv2.FONT_HERSHEY_SIMPLEX, fs,
                (80, 220, 120) if ok_all else (60, 180, 255), 2, cv2.LINE_AA)
    return canvas



def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="收标定板照片（单板链式标定的 4 段引导流程用）")
    ap.add_argument("--out", default=None, help="保存目录（不存在则创建）；--both 时改用 --out-left/--out-right")
    ap.add_argument("--side", default=None, choices=["left", "right"],
                    help="用哪一路相机（left/right 查 config/cameras.json 的角色）；--both 时忽略")
    ap.add_argument("--camera", default=None,
                    help="显式相机：索引 / 角色名 / name:...；默认取 --side 的角色")
    ap.add_argument("--backend", choices=["auto", "dshow", "msmf"], default="auto",
                    help="相机后端（默认 auto，由 CameraSource 成对挑）")
    ap.add_argument("--width", type=int, default=None,
                    help="采集宽度（默认 2560；--high-speed 下默认 720）")
    ap.add_argument("--height", type=int, default=None,
                    help="采集高度（默认 1440；--high-speed 下默认 300）")
    ap.add_argument("--fps", type=fps_type, default=None,
                    help="采集帧率（默认 30，可填小数，如 29.97；--high-speed 下 526）")
    ap.add_argument("--exposure-us", type=float, default=None,
                    help="GenTL/Harvester 曝光微秒（0=不改相机当前值；"
                         "高速档必须压到 100us，光改 ROI 不压曝光仍上不去帧率）")
    ap.add_argument("--high-speed", action="store_true",
                    help="高速预设：曝光 100us + 720x300 居中 ROI + 526fps；"
                         "显式给的 --width/--height/--fps/--exposure-us 优先。"
                         "改变尺寸后必须用同一档重新标定")
    ap.add_argument("--cols", type=int, default=8, help="标定板内角点列数（默认 8）")
    ap.add_argument("--rows", type=int, default=5, help="标定板内角点行数（默认 5）")
    ap.add_argument("--square", type=float, default=25.0, help="方格边长 mm（默认 25）")
    ap.add_argument("--target", type=int, default=15,
                    help="存够这么多张就退出（--both 下按对数算，默认 15）")
    ap.add_argument("--min-cover", type=int, default=0,
                    help="内参段**首选目标**：覆盖满这么多区域就结束（0=不启用覆盖判据）。"
                         "给 5 = 五个角全绿，这是最理想的结果，任何时候达标都立即结束。"
                         "**这是目标不是上限** —— 达不到时靠 --relax-after 放宽，"
                         "不会因为'覆盖了 4 个'就停止要求第 5 个")
    ap.add_argument("--relax-after", type=int, default=0,
                    help="**分化线**：拍到这么多张后，覆盖标准从 --min-cover 放宽到 "
                         "--relax-cover。0=不放宽（一直要求 --min-cover）。"
                         "用户界面上填的『目标对数』传到这个参数")
    ap.add_argument("--per-region", type=int, default=MIN_PER_REGION,
                    help=f"每个区域至少拍几张才算这个角达标（默认 {MIN_PER_REGION}）。"
                         "1=拍过就算（旧行为）；3=每个角三张，用多数一致压掉单张的"
                         "角点抖动/轻微糊")
    ap.add_argument("--relax-cover", type=int, default=4,
                    help="过了分化线后的放宽标准（默认 4 = 四角+中央里覆盖 4 个即可）。"
                         "只有拍够 --relax-after 张之后才生效")
    ap.add_argument("--stationary-px", type=float, default=None,
                    help="连续两帧角点最大位移上限（px；默认 3.0，--relaxed 下 10.0）")
    ap.add_argument("--min-sharpness", type=float, default=None,
                    help="额外的**绝对**清晰度下限，比的是尺度无关的 focus"
                         "（=Laplacian 方差 × 格子像素数；默认 800.0，--relaxed 下 400.0）。"
                         "绝对阈值没有刻度，真正起作用的是相对判据：focus 低于"
                         "已存帧中位数 40%% 才判糊（阈值取自 CaptureConfig）；越小越宽松")
    ap.add_argument("--relaxed", action="store_true",
                    help="手持放宽模式：未显式指定时把 --stationary-px 放宽到 10.0、"
                         "--min-sharpness 放宽到 400.0（显式参数始终优先）")
    ap.add_argument("--pair", action="store_true",
                    help="同框图模式（双板链式的 T_AB 用）：单相机、**不做单板检测**，"
                         "按空格存一帧就落盘（或 --auto 定时存），存够 --target 退。"
                         "同一画面有两块板，单板检测器必然失败，所以必须跳过检测")
    ap.add_argument("--auto", action="store_true",
                    help="停稳自动存（不用按空格）")
    ap.add_argument("--auto-hold", type=int, default=6,
                    help="判据连续满足这么多帧才自动存（默认 6）")
    ap.add_argument("--auto-gap", type=float, default=1.2,
                    help="两次自动存的最小间隔秒数（默认 1.2）")
    ap.add_argument("--both", action="store_true",
                    help="双路同时采集：两路都检出整块板才成对保存（需 --out-left/--out-right）")
    ap.add_argument("--out-left", default=None, help="--both：左路保存目录")
    ap.add_argument("--out-right", default=None, help="--both：右路保存目录")
    ap.add_argument("--camera-left", default=None, help="--both：左路相机（默认取 left 角色）")
    ap.add_argument("--camera-right", default=None, help="--both：右路相机（默认取 right 角色）")
    ap.add_argument("--source", default=None,
                    help="输入源：路径（视频文件/图片文件夹/单张图片，按后缀与目录自动判）；"
                         "video:<路径> 强制当视频；只读文件（--both 时用 --source-left/--source-right）")
    ap.add_argument("--source-left", default=None, help="--both 自测：左路视频源")
    ap.add_argument("--source-right", default=None, help="--both 自测：右路视频源")
    ap.add_argument("--timeout", type=float, default=0.0,
                    help="最多跑多少秒（0=不限；视频源下按秒计时）")
    ap.add_argument("--stage", choices=["auto", "intr", "ref"], default="auto",
                    help="这一段拍的是什么：intr=内参（HUD 显示覆盖几个区域）、"
                         "ref=参考（HUD 显示与第一张的位移）、auto=按保存目录名推断"
                         "（含 ref 的是参考段，默认）")
    ap.add_argument("--no-show", action="store_true", help="不建窗口（自测/后台）")
    return ap


def _check_args(ap: argparse.ArgumentParser, args) -> None:
    """参数组合的合法性 —— 全部走 ``ap.error``（退出码 2）。"""
    # **先记下"用户/调用方到底显式给了什么"**（未给 = None），再去补默认值。
    #
    # 为什么必须分开（2026-12-02）：下面填的 2560×1440/30 是 **UVC 的默认档**，
    # 不是用户要的档。GenTL 工业相机（MV-CS004-10UC 最大 720×540）照这个默认
    # 开，每次拍图都会 rejected["Width"/"Height"]，相机被钳到最大档。
    # `_open_source` 的 gentl 分支靠这四项区分"真的要这个档"与"只是没给"。
    args._explicit_width = args.width
    args._explicit_height = args.height
    args._explicit_fps = args.fps
    args._explicit_exposure_us = getattr(args, "exposure_us", None)

    # 高速档必须在补默认值**之前**应用：默认 2560x1440/30 是"没给"的哨兵，
    # 不是用户显式选的档；先填默认会把 --high-speed 的 ROI 吃掉。
    if getattr(args, "high_speed", False):
        if not args.width:
            args.width = HIGH_SPEED_WIDTH
        if not args.height:
            args.height = HIGH_SPEED_HEIGHT
        if not args.fps:
            args.fps = HIGH_SPEED_FPS
        if not args.exposure_us:
            args.exposure_us = HIGH_SPEED_EXPOSURE_US
        print(f"[高速预设] 曝光 {args.exposure_us:g} us，"
              f"{args.width}x{args.height}，请求 {args.fps:g} fps；"
              "改变尺寸后必须用同一档重新标定", flush=True)
    if args.width is None:
        args.width = 2560
    if args.height is None:
        args.height = 1440
    if args.fps is None:
        args.fps = 30
    if args.exposure_us is None:
        args.exposure_us = 0.0
    if getattr(args, "stationary_px", None) is None:
        args.stationary_px = 10.0 if getattr(args, "relaxed", False) else 3.0
    if getattr(args, "min_sharpness", None) is None:
        args.min_sharpness = 400.0 if getattr(args, "relaxed", False) else 800.0
    if args.both:
        if args.out:
            ap.error("--both 用 --out-left/--out-right 两条目录，不能再给 --out")
        if args.source:
            ap.error("--both 与 --source 互斥；双路自测请用 --source-left/--source-right")
        if not (args.out_left and args.out_right):
            ap.error("--both 需要 --out-left 和 --out-right")
        if (args.source_left is None) != (args.source_right is None):
            ap.error("--source-left 与 --source-right 要一起给（两路都读视频）")
        return
    if args.out_left or args.out_right:
        ap.error("--out-left/--out-right 只用于 --both")
    if args.source_left or args.source_right:
        ap.error("--source-left/--source-right 只用于 --both 自测")
    if not args.out:
        ap.error("缺 --out（单路）；双路请用 --both --out-left … --out-right …")
    # `--side` 在单路里**不是必需的**：它只用来给窗口标题和会话记一个"这是哪一路"，
    # 真正的相机由 `--camera`（角色名/索引）决定，都不给就自动挑。
    # 原来这里强制要求 side，导致单目标定（只有一路）根本调不起来
    # （2026-10-28 用户报 "capture_board.py: error: 缺 --side"）。
    # 双路的 `--both` 分支仍然要求 left/right，那是另一段校验。


def _auto_settings(args) -> tuple[int, float]:
    return max(1, int(args.auto_hold)), max(0.0, float(args.auto_gap))


def _make_dir(path: str | None) -> Path | None:
    if not path:
        return None
    p = Path(path).expanduser().resolve()
    try:
        p.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"[错误] 保存目录不可用：{p}（{exc}）")
        return None
    return p


def _pair_box(corners) -> tuple[int, int, int, int]:          # noqa: ANN001
    """四个角点的外接矩形 (x0, y0, x1, y1)，整数像素。"""
    pts = np.asarray(corners, np.float32).reshape(-1, 2)
    return (int(pts[:, 0].min()), int(pts[:, 1].min()),
            int(pts[:, 0].max()), int(pts[:, 1].max()))


def _pair_hud_state(frame, spec: BoardSpec):                 # noqa: ANN001
    """同框图取景窗的**检测状态**：两块 / 一块 / 没有。

    纯函数（不碰相机、不写文件），便于用已保存的真图验证。返回
    ``(status, color_bgr, boxes)``，``boxes`` 是**原图坐标**的
    ``(x0, y0, x1, y1)`` 列表（960 宽下检测完再按比例换算回去）。

    为什么只当 HUD 用、不当门禁：同框图能不能用，最终由
    `check_chain_inputs.check_pairs`（全分辨率）说了算；UI 只负责把
    "现在检出了几块"实时摆到用户眼前（此前 `--pair` 窗口**完全不检测**，
    用户看不出对面那两块板到底检没检出）。
    """
    h, w = frame.shape[:2]
    scale = (PAIR_HUD_WIDTH / float(w)) if w > PAIR_HUD_WIDTH else 1.0
    small = frame
    if scale != 1.0:
        small = cv2.resize(
            frame, (PAIR_HUD_WIDTH, max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    inv = 1.0 / scale

    def _full(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = box
        return (max(0, min(w - 1, int(round(x0 * inv)))),
                max(0, min(h - 1, int(round(y0 * inv)))),
                max(0, min(w - 1, int(round(x1 * inv)))),
                max(0, min(h - 1, int(round(y1 * inv)))))

    both = detect_two_boards(gray, spec, allow_enhance=False)
    if both is not None:
        return ("✅ 两块板都检出", (80, 220, 120),
                [_full(_pair_box(o.corners)) for o in both])
    one = detect_board(gray, spec, exhaustive=True, allow_enhance=False)
    if one.found and one.corners is not None:
        return ("⚠️ 只检出 1 块（另一块可能被裁边/太斜）", (60, 180, 255),
                [_full(_pair_box(one.corners))])
    return ("❌ 未检出（把两块板都放进画面）", (60, 60, 220), [])


def _show_opening_window(win_mgr: WindowManager, name: str,
                         elapsed_s: float | None = None) -> None:
    """Present a responsive placeholder before the asynchronous device open."""
    canvas = np.full((360, 640, 3), (29, 32, 38), dtype=np.uint8)
    if elapsed_s is None:
        cv2.putText(canvas, "Opening camera...", (105, 185),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (235, 235, 235), 2, cv2.LINE_AA)
    else:
        text = (f"Opening camera... ({max(0.0, float(elapsed_s)):.1f}s)"
                "  [q / ESC to cancel]")
        scale, thick = 0.8, 2
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        while tw > 600 and scale > 0.35:
            scale -= 0.05
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        org = (max(10, (640 - tw) // 2), 185 + th // 2)
        cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (235, 235, 235), thick, cv2.LINE_AA)
    win_mgr.show(name, canvas)
    cv2.waitKey(1)
    if elapsed_s is None:
        print("[采集] 正在打开相机…", flush=True)


def _window_closed(wins, title: str) -> bool:
    """Return True when the HighGUI window was closed by the user.

    Only meaningful after the opening window was actually shown; callers guard
    with a ``shown`` flag and failures (headless/no HighGUI) count as open.
    """
    try:
        return float(cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE)) < 1.0
    except Exception:                                        # noqa: BLE001
        return False


def _run_pair(args, out_dir: Path, show: bool, auto: bool,
              gap: float, spec: BoardSpec) -> int:
    """双板链式的**同框图**采集：单相机、按空格/定时存一帧，**带实时双板 HUD**。

    为什么单独立一个函数而不是塞进 `_run_single`：同框图里**两块板同时入画**，
    单板检测器（`detect_board`）必然失败，`gate_frame` 那套"检板→判稳→判糊"
    完全用不上。硬塞进去只会让"pair 特例"污染正常的标定图采集循环。

    存图只靠人按空格（或 --auto 定时）：同框图的正确性由**人当场判断**
    （两块板都完整、清晰、不糊）。2026-11-11 起取景窗会实时跑
    `detect_two_boards`（缩到 960 宽、每 0.4 s 一次），把"检出了几块"画在画面
    和 footer 上 —— 但 **HUD 只显示、不拦保存**：最终由
    `check_chain_inputs.check_pairs` 的全分辨率自检说了算。
    """
    # 窗口助手在第一次用之前建好（`selftest_window_mode` 的"先建后用"约定）
    wins = WindowManager()
    open_failed: Exception | None = None
    opened = None
    try:
        opened = _open_sources_responsive(
            wins, VIEW_SINGLE,
            [lambda: _open_source(args.source, args.camera, args, side=args.side)],
            show=show)
        if opened is None:
            print("[提示] 已取消打开相机")
            return 3
        src = opened[0]
    except Exception as exc:                                     # noqa: BLE001
        open_failed = exc
        opened = None
    finally:
        if show and opened is None:
            cv2.destroyAllWindows()
    if open_failed is not None:
        print(f"[错误] 打不开相机/视频：{(str(open_failed).splitlines() or [type(open_failed).__name__])[0]}")
        return 1
    # 双板 HUD 探测（`detect_two_boards` + `detect_board(exhaustive=True)`）放到
    # 后台线程：主线程只取最新结果画框，绝不被探测卡住。后台不碰 GUI / 文件。
    hud_worker = _AsyncGateWorker(lambda fr: _pair_hud_state(fr, spec)) if show else None
    hud_seq = -1
    log.info("同框图（pair）模式：单相机 %s %dx%d fps=%.0f，不做单板检测",
             src.info.kind, src.info.width, src.info.height, src.info.fps)

    saved = 0
    last_save_ts: float | None = None
    # HUD 状态：只影响**显示与日志**，不改保存/自检语义
    hud_status, hud_color, hud_boxes = ("❌ 未检出（把两块板都放进画面）",
                                        (60, 60, 220), [])
    last_hud = 0.0
    last_show = 0.0
    empty_guard = _EmptyReadGuard()
    t0 = time.perf_counter()
    try:
        while True:
            if args.timeout > 0 and time.perf_counter() - t0 >= args.timeout:
                log.info("到 --timeout %.1f s，停止", args.timeout)
                break
            ok, frame, ts = src.read()
            if not ok or frame is None:
                if getattr(src, "is_live", False):
                    if empty_guard.stalled(src):
                        err = str(getattr(src, "last_error", "") or "")
                        msg = err or f"连续 {LIVE_EMPTY_TIMEOUT_S:g} 秒没有新帧"
                        print(f"[错误] 相机取帧中断：{msg}", flush=True)
                        log.error("相机取帧中断：%s", msg)
                        return 1
                    time.sleep(0.01)
                    continue
                log.info("输入结束")
                break
            empty_guard.reset()

            pressed = -1
            now = time.perf_counter()
            if show:
                # 实时双板 HUD（每 0.4 s 投一次）：只显示"现在检出了几块"，
                # **不参与保存判定** —— 同框图能不能用由 `check_chain_inputs`
                # 的全分辨率自检说了算。探测在后台线程跑，主线程不阻塞。
                if now - last_hud >= PAIR_HUD_EVERY_S:
                    hud_worker.submit((frame,))
                    last_hud = now
                res, seq = hud_worker.latest(hud_seq)
                if res is not None:
                    hud_status, hud_color, hud_boxes = res
                    hud_seq = seq
                # 预览（含 imshow / waitKey）限到 30 Hz：相机 500 fps 时
                # 采集循环仍能全速读图，只有画面按人眼需要的频率刷新。
                if now - last_show >= PREVIEW_EVERY_S:
                    # 标注只画在**副本**上：保存走的仍是原始 `frame`（HUD 不进文件）。
                    view = frame.copy()
                    for (bx0, by0, bx1, by1) in hud_boxes:
                        cv2.rectangle(view, (bx0, by0), (bx1, by1), hud_color, 3,
                                      cv2.LINE_AA)
                    fs_hud = max(0.6, view.shape[0] / 900.0)
                    (tw, th), _ = cv2.getTextSize(hud_status,
                                                  cv2.FONT_HERSHEY_SIMPLEX, fs_hud, 2)
                    tx = max(12, (view.shape[1] - tw) // 2)
                    ty = int(40 * fs_hud)
                    pad = int(10 * fs_hud)
                    cv2.rectangle(view, (tx - pad, ty - th - pad), (tx + tw + pad, ty + pad),
                                  (26, 26, 26), -1)
                    cv2.putText(view, hud_status, (tx, ty),
                                cv2.FONT_HERSHEY_SIMPLEX, fs_hud, hud_color, 2,
                                cv2.LINE_AA)
                    footer = (f"{saved}/{args.target} 张   {hud_status}   "
                              f"HUD 只报检出，存完仍要自检   "
                              f"空格 保存   q 退出   {wins.fullscreen_hint()}")
                    # obs 用空观测（found=False）而不是 None：`_paint_lane` 会读
                    # obs.found，传 None 直接 AttributeError。同框图不走单板检测，
                    # 引导框/角点都不该出现，只画（已标注的）画面 + 底部提示。
                    canvas = _compose(
                        [{"title": f"{args.side or '相机'}", "frame": view,
                          "obs": BoardObservation(), "ok": True, "reason": "",
                          "spec": None}],
                        _canvas_size(VIEW_SINGLE), footer, True)
                    wins.show(VIEW_SINGLE, canvas)
                    pressed = cv2.waitKey(1) & 0xFF
                    if wins.handle_key(VIEW_SINGLE, pressed, canvas):
                        last_show = now
                        continue
                    if pressed == ord("q") or pressed == 27:
                        log.info("用户退出（q/ESC）")
                        break
                    last_show = now

            manual = show and pressed == 32
            since = float("inf") if last_save_ts is None else ts - last_save_ts
            auto_fire = auto and last_save_ts is not None and since >= gap
            # 第一张不自动存：让用户先摆好、按空格确认，之后 --auto 才定时续存
            if not (manual or auto_fire):
                continue

            # HUD 不是门禁：不拦保存，只把"这一张检出了几块"写进日志，
            # 谁对谁错留给全分辨率自检（check_chain_inputs）判。
            if show and not hud_status.startswith("✅"):
                log.info("保存时只检出 %d 块（HUD：%s）；能否标定以 check_chain_inputs 为准",
                         len(hud_boxes), hud_status)
            name = f"pair_{saved + 1:02d}_{int(time.time() * 1000)}.png"
            path = out_dir / name
            if not cv2.imwrite(str(path), frame):
                print(f"[错误] 写不进文件：{path}")
                return 1
            saved += 1
            last_save_ts = ts
            print(f"已存 {saved}/{args.target}  {name}")
            log.info("保存同框图 %s", path)
            if saved >= args.target:
                break
    finally:
        if hud_worker is not None:
            hud_worker.stop()
        src.release()
        if show:
            cv2.destroyAllWindows()

    print(f"共保存 {saved} 张同框图 → {out_dir}")
    if saved == 0:
        print("[提示] 一张都没存：同框图是双板链式求 T_AB 的必需输入，"
              "没有它「开始标定」会缺 --pair-frame")
    return 0 if saved >= args.target else 3


def _open_sources_responsive(wins, win_title: str, openers, *, show: bool):
    """在后台线程打开一个或多个采集源，同时保持「正在打开…」窗口可响应。

    ``openers`` 是一组 0 参可调用对象。无窗口（``show=False``）时按原顺序
    同步执行，行为与旧实现逐字一致；``show=True`` 时每个 opener 各起一个
    daemon 线程并发执行，主线程每 ~50 ms 泵一次 ``cv2.waitKey`` 刷新占位画面
    与耗时，因此 Windows 不会把窗口标成「未响应」。

    返回按 ``openers`` 顺序排列的源列表；用户按 ``q``/``ESC`` 或关窗时返回
    ``None``。任一 opener 失败时抛出该异常；已打开成功的源与取消后晚到的源
    都会被 ``release()``，不留泄漏的相机句柄。
    """
    openers = list(openers)
    if not openers:
        return []
    if not show:
        opened: list = []
        try:
            for fn in openers:
                opened.append(fn())
            return opened
        except BaseException:
            for source in opened:
                _safe_release(source)
            raise

    print("[采集] 正在打开相机…", flush=True)
    t0 = time.perf_counter()
    _show_opening_window(wins, win_title, elapsed_s=0.0)
    last_paint = time.perf_counter()

    lock = threading.Lock()
    cancelled = threading.Event()
    results: list = [None] * len(openers)
    errors: list[BaseException | None] = [None] * len(openers)
    done = [False] * len(openers)
    threads: list[threading.Thread] = []

    def _worker(i: int, fn) -> None:
        src = None
        err: BaseException | None = None
        try:
            src = fn()
        except BaseException as exc:                         # noqa: BLE001
            err = exc
        drop = False
        with lock:
            if cancelled.is_set():
                drop = True
            else:
                results[i] = src
                errors[i] = err
                done[i] = True
        if drop and src is not None:
            _safe_release(src)

    for i, fn in enumerate(openers):
        th = threading.Thread(target=_worker, args=(i, fn),
                              name=f"capture-open-{i}", daemon=True)
        th.start()
        threads.append(th)

    # 让快速完成的 opener（包括测试替身）先获得一次调度机会，避免无 GUI
    # 测试里 cv2.getWindowProperty 对未创建窗口返回 0 被误判成"用户关窗"。
    time.sleep(0.005)

    def _steal_results() -> list:
        stolen: list = []
        with lock:
            cancelled.set()
            for i, src in enumerate(results):
                if src is not None:
                    stolen.append(src)
                    results[i] = None
        return stolen

    def _join_briefly(timeout_s: float) -> None:
        deadline = time.perf_counter() + timeout_s
        for th in threads:
            remain = deadline - time.perf_counter()
            if remain <= 0.0:
                break
            th.join(timeout=remain)

    def _fail(err: BaseException) -> None:
        stolen = _steal_results()
        _join_briefly(0.1)
        for src in stolen:
            _safe_release(src)
        raise err

    shown = True
    while True:
        with lock:
            all_done = all(done)
            first_error = next((e for e in errors if e is not None), None)
            snapshot = list(results) if all_done and first_error is None else None
        if all_done:
            if first_error is not None:
                _fail(first_error)
            return snapshot
        if first_error is not None:
            _fail(first_error)

        elapsed = time.perf_counter() - t0
        if elapsed - last_paint >= 0.5:
            _show_opening_window(wins, win_title, elapsed_s=elapsed)
            last_paint = elapsed
        t_pump = time.perf_counter()
        pressed = cv2.waitKey(50) & 0xFF
        if time.perf_counter() - t_pump < 0.001:
            time.sleep(0.005)        # 无 GUI / 测试替身立即返回时让出 GIL

        with lock:
            all_done = all(done)
            first_error = next((e for e in errors if e is not None), None)
            snapshot = list(results) if all_done and first_error is None else None
        if all_done:
            if first_error is not None:
                _fail(first_error)
            return snapshot
        if first_error is not None:
            _fail(first_error)
        if pressed in (ord("q"), 27) or (shown and _window_closed(wins, win_title)):
            stolen = _steal_results()
            _join_briefly(0.1)
            for src in stolen:
                _safe_release(src)
            return None


def _reason_tag(text: str) -> str:
    return (str(text or "").split() or [""])[0]


def _run_single(args, spec: BoardSpec, out_dir: Path) -> int:
    # 有 --source 一律不建窗口；无窗口时**只能自动存**，否则没有任何保存途径。
    show = not (args.no_show or args.source)
    auto = bool(args.auto) or not show
    hold, gap = _auto_settings(args)
    # 窗口助手必须在**第一次调用它之前**建好（静态看没毛病，跑起来才炸
    # UnboundLocalError —— `run_realtime` 踩过这个，见 `selftest_window_mode` §3）。
    wins = WindowManager()

    if args.pair:
        return _run_pair(args, out_dir, show, auto, gap, spec)

    open_failed: Exception | None = None
    opened = None
    try:
        opened = _open_sources_responsive(
            wins, VIEW_SINGLE,
            [lambda: _open_source(args.source, args.camera, args, side=args.side)],
            show=show)
        if opened is None:
            print("[提示] 已取消打开相机")
            return 3
        src = opened[0]
    except Exception as exc:                                     # noqa: BLE001
        open_failed = exc
        opened = None
    finally:
        if show and opened is None:
            cv2.destroyAllWindows()
    if open_failed is not None:
        print(f"[错误] 打不开相机/视频：{(str(open_failed).splitlines() or [type(open_failed).__name__])[0]}")
        return 1
    log.info("输入 %s %dx%d fps=%.0f %s %s", src.info.kind, src.info.width,
             src.info.height, src.info.fps, src.info.backend, src.info.path)
    if auto:
        log.info("自动保存：连稳 %d 帧、间隔 %.1f s（空格仍可随时存）", hold, gap)

    # 实时取景窗：检测放后台线程，HUD 只取最新结果；无头/`--source` 仍同步节流。
    gate_worker: _AsyncGateWorker | None = None
    gate_seq = -1
    gate_prev: np.ndarray | None = None

    def _live_gate(bgr: np.ndarray, hist: list[float]):
        nonlocal gate_prev
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        obs, still, can, reason, gate_prev = gate_frame(
            gray, spec, gate_prev, args.stationary_px, args.min_sharpness, hist,
            work_width=FAST_GATE_WORK_WIDTH,
            partial_max_width=FAST_PARTIAL_MAX_WIDTH)
        return obs, still, can, reason

    if show:
        gate_worker = _AsyncGateWorker(_live_gate)

    saved: list[Path] = []
    shots: list[dict] = []            # 逐张溯源：file / detector / n_corners / focus
    prev_corners: np.ndarray | None = None
    focus_hist: list[float] = []      # 已存帧的 focus（相对判据的基准）
    # 整段进度（判据来自 calib.board_coverage，这里只攒状态）：
    #   intr —— 已保存的图覆盖了哪几个区域；
    #   ref  —— 第一张已保存的角点当基准，之后每帧与它比位移。
    stage = capture_stage(args.stage, out_dir)
    # 每区域各拍了几张（2026-11-05）：set 只能表达"拍过没有"，
    # 而"每个角落只拍一张有风险"要的是"这个角还差几张"。
    counts: dict[int, int] = {}
    ref_base: np.ndarray | None = None
    stable = 0
    last_save_ts: float | None = None
    last_cat = ""
    last_print = 0.0
    # 检测节流状态（2026-12-02）：见主循环里 `must_recompute` 的说明。
    last_gate_ts = 0.0
    last_obs = None
    last_can = False
    last_reason = "检测初始化中…"
    still = float("inf")
    last_show = 0.0
    last_submit_ts = 0.0
    last_gate_update = 0.0
    pressed_prev = -1
    empty_guard = _EmptyReadGuard()
    t0 = time.perf_counter()

    try:
        while True:
            if args.timeout > 0 and time.perf_counter() - t0 >= args.timeout:
                log.info("到 --timeout %.1f s，停止", args.timeout)
                break
            ok, frame, ts = src.read()
            if not ok or frame is None:
                if getattr(src, "is_live", False):
                    if empty_guard.stalled(src):
                        err = str(getattr(src, "last_error", "") or "")
                        msg = err or f"连续 {LIVE_EMPTY_TIMEOUT_S:g} 秒没有新帧"
                        print(f"[错误] 相机取帧中断：{msg}", flush=True)
                        log.error("相机取帧中断：%s", msg)
                        return 1
                    time.sleep(0.01)
                    continue
                log.info("输入结束（视频放完或相机断流）")
                break
            empty_guard.reset()

            now_gate = time.perf_counter()
            gray: np.ndarray | None = None
            fresh_gate = False
            if gate_worker is not None:
                # 后台粗检：主线程只投**最新帧**并取最新完成结果，从不等待。
                # gray 不在主线程算 —— 只有真要落盘时才按需转换（见下方）。
                # 投帧按 LIVE_GATE_EVERY_S 节流，避免高帧率相机把后台线程跑满。
                if now_gate - last_submit_ts >= LIVE_GATE_EVERY_S:
                    gate_worker.submit((frame, list(focus_hist)))
                    last_submit_ts = now_gate
                res, seq = gate_worker.latest(gate_seq)
                if res is not None:
                    gate_seq = seq
                    obs, still, can, reason = res
                    last_obs, last_can, last_reason = obs, can, reason
                    fresh_gate = True
                    last_gate_update = now_gate
                else:
                    # 首帧结果还没回来：画空观测，不阻塞取帧。
                    obs = last_obs if last_obs is not None else BoardObservation()
                    can, reason = last_can, last_reason
            else:
                # 同步路径（无头 / video 源）：检测**节流**（2026-12-02 用户报
                # "拍标定图十分卡顿"）。实测 1920 宽合成图：37×30 全分辨率 142 ms、
                # 640 宽 55 ms —— 每帧都检最多 18 fps，卡的是这一步。判据本身
                # 不需要 60 Hz（人摆板是秒级动作），按 `GATE_EVERY_S` 节流，但
                # **保住三处必须立刻重算**：① 有按键；② 刚检出（不能漏掉可存
                # 窗口）；③ 已连稳、正要自动存。
                #
                # 关键：`cvtColor` **只在这里做** —— 跳过的帧连灰度转换都省掉。
                # 500 帧合成视频因此能跑满采集速度（~250 ms），而不是每帧白转
                # 一遍 1080p 灰度图。落盘时也只在候选帧按需转一次。
                must_recompute = (
                    pressed_prev == 32                     # 上一次是空格
                    or now_gate - last_gate_ts >= GATE_EVERY_S
                    or last_obs is None
                    or stable > 0                          # 正在连稳：需要连续观测
                )
                if must_recompute:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    obs, still, can, reason, prev_corners = gate_frame(
                        gray, spec, prev_corners, args.stationary_px,
                        args.min_sharpness, focus_hist,
                        # 离线视频/图片保留完整增强回退；实时相机走快速门控。
                        allow_enhance=not bool(getattr(src, "is_live", False)))
                    last_gate_ts = now_gate
                    last_obs, last_can, last_reason = obs, can, reason
                else:
                    # 沿用上一次的判定（角点来源可能来自换掉的前一帧）。
                    obs, can, reason = last_obs, last_can, last_reason
            # 后台模式下只在**新结果**到达时推进连稳计数：旧结果在
            # 多个相机帧上重复使用会把 hold=6 变成 6 帧画面（几十毫秒）。
            if gate_worker is None or fresh_gate:
                stable = stable + 1 if can else 0

            since = float("inf") if last_save_ts is None else ts - last_save_ts
            go, auto_reason = (should_autosave(stable, hold, since, gap)
                               if (auto and can) else (False, reason))
            if gate_worker is not None and go and not fresh_gate:
                # 自动存只在新检测结果到达这一轮触发；落盘前还会用当前帧
                # 全分辨率复核并与该结果对比停稳（见下方）。
                go = False
                auto_reason = "等待新的后台检测结果"

            pressed = -1
            if show and now_gate - last_show >= PREVIEW_EVERY_S:
                # 预览限到 30 Hz：采集/检测照常全速跑，只有 HUD 与
                # `waitKey(1)`（按键轮询）按人眼需要的频率做，避免 HighGUI
                # 把 500 fps 的采集循环拖到 30 fps。
                last_show = now_gate
                hint = (f"自动：连稳 {hold} 帧 / 间隔 {gap:.1f} s   空格 立即存   "
                        f"q 退出   {wins.fullscreen_hint()}"
                        if auto else
                        f"空格 保存   q 退出   {wins.fullscreen_hint()}")
                # 覆盖进度进 footer。**目标是 --min-cover（通常 5=全绿），4 只是分化线
                # 之后的兜底**——2026-11-05 用户指出上一版把 4 当上限是错的。
                if args.min_cover > 0 and stage == "intr":
                    goal = args.min_cover
                    per = max(1, int(args.per_region))
                    green = green_regions(counts, per)
                    missing = goal - len(green)
                    # 每个角要 per 张；缺的角还要补几张，这里只说"还差几个角"
                    cover_txt = (f"  已拍 {len(saved)} 张   角绿 {len(green)}/{goal}"
                                 f"（每角需 {per} 张）"
                                 + (f"，还差 {missing} 个角" if missing > 0
                                    else "，全绿！"))
                    # 分化线提示：让用户知道"还能拍多久""什么时候能降标准"
                    if missing > 0 and args.relax_after > 0:
                        left = args.relax_after - len(saved)
                        if left > 0:
                            cover_txt += (f"（再拍 {left} 张后 "
                                          f"{args.relax_cover}/{goal} 即可）")
                        else:
                            cover_txt += (f"（已过分化线，{args.relax_cover}/{goal} 即可）")
                    footer = (f"{cover_txt}   "
                              f"{'可保存' if can else (reason or '—')}   "
                              f"{src.info.width}x{src.info.height}   {hint}")
                else:
                    footer = (f"{len(saved)}/{args.target} 张   "
                              f"{'可保存' if can else (reason or '—')}   "
                              f"{src.info.width}x{src.info.height}   {hint}")
                canvas = _compose(
                    [{"title": f"{args.side or '相机'}", "frame": frame,
                      "obs": obs, "ok": can, "reason": reason, "spec": spec,
                      **lane_progress(stage, counts, obs, ref_base,
                                      per_region=int(args.per_region))}],
                    _canvas_size(VIEW_SINGLE), footer, can)
                wins.show(VIEW_SINGLE, canvas)
                pressed = cv2.waitKey(1) & 0xFF
                # 全屏键先处理：Esc 在全屏时只退全屏，不该把收图退掉
                if wins.handle_key(VIEW_SINGLE, pressed, canvas):
                    continue
                if pressed == ord("q") or (pressed == 27):
                    log.info("用户退出（q/ESC）")
                    break

            # **空格必须先于 `if not can`**：原实现把它排在后面，手动直接拍
            # 被整板/遮挡检测硬锁，用户按空格毫无反应（2026-12-06 用户截图）。
            manual = show and pressed == 32
            if not can and not manual:
                # 不刷屏：原因类别变了、或距上次打印超过 0.5 s 才输出一行
                now = time.perf_counter()
                cat = _reason_tag(reason)
                if cat != last_cat or now - last_print > 0.5:
                    log.info("跳过：%s", reason)
                    last_cat = cat
                    last_print = now
                continue

            if not (go or manual):
                now = time.perf_counter()
                # 「冷却中 x.x s」必须打出来：用户看到"板停住了却没存"，
                # 唯一的解释就在这一行里。
                cat = _reason_tag(auto_reason)
                if cat != last_cat or now - last_print > 0.5:
                    log.info("不存：%s", auto_reason)
                    last_cat = cat
                    last_print = now
                continue

            # 真要落盘：全分辨率精确复核（这一步才贵，所以只在候选帧上做）。
            # 预览走后台线程时主线程没转过灰度，这里才按需转一次；同步路径
            # 若本帧刚好重算过则直接复用。精确复核/局部降级都用**全分辨率**，
            # 不共享 fast_preview 的 640/800 快路径参数。
            if gray is None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            acc = detect_board(gray, spec, exhaustive=True)
            det = (acc.detector or "sb") if acc.found else ""
            if not acc.found:
                # 整板失败不再是终点：精确复核也用全分辨率鞍点格网试一次。
                # 自动存与手动存都走这条，只有"两级都没检出"才分道扬镳。
                partial = _detect_partial_board(gray, spec)
                if partial.found:
                    acc = partial
                    det = "partial_subgrid"
            if not acc.found:
                if not manual:
                    log.info("跳过：精确复核没检出整块棋盘")
                    continue
                # 第三态：重度遮挡/无板，用户仍坚持按空格 → 直接存当前原始帧。
                det = "manual_raw"
                n_corners = 0
                focus = 0.0
                print("[手动存原图] 未检出完整/局部棋盘，已直接保存原图")
            else:
                # 后台结果可能是上一帧的：落盘前必须把**当前帧**的全分辨率
                # 精确复核结果与最近一次后台观测对比，确认当前帧确实停稳且
                # 结果足够新；否则自动存跳过，绝不错存正在动的当前帧。
                if gate_worker is not None:
                    prev_obs_corners = (
                        last_obs.corners
                        if (last_obs is not None and last_obs.found
                            and last_obs.corners is not None) else None)
                    if manual:
                        if prev_obs_corners is not None and acc.corners is not None:
                            still = corner_shift_px(prev_obs_corners, acc.corners)
                    else:
                        if (prev_obs_corners is None or acc.corners is None
                                or now_gate - last_gate_update > ASYNC_STILL_MAX_AGE_S):
                            log.info("跳过：后台检测结果缺失或过旧，无法确认当前帧停稳")
                            stable = 0
                            continue
                        still = corner_shift_px(prev_obs_corners, acc.corners)
                        if (not math.isfinite(still)
                                or still > float(args.stationary_px)):
                            log.info("跳过：当前帧仍在移动（与后台观测差 %.1f px > %.1f px）",
                                     still, args.stationary_px)
                            stable = 0
                            continue
                can_acc, reason_acc = judge_capture(
                    True, still, acc.focus, args.stationary_px, args.min_sharpness,
                    median_focus=float(np.median(focus_hist)) if focus_hist else float("nan"),
                    n_samples=len(focus_hist))
                if not can_acc and not manual:
                    log.info("跳过：精确复核 %s", reason_acc)
                    continue
                if not can_acc:
                    log.info("手动保存：精确复核 %s（用户按空格，仍存）", reason_acc)
                n_corners = (int(len(acc.corners.reshape(-1, 2)))
                             if acc.corners is not None else 0)
                focus = float(acc.focus)

            name = f"shot_{len(saved) + 1:02d}_{int(time.time() * 1000)}.png"
            path = out_dir / name
            if not cv2.imwrite(str(path), frame):
                print(f"[错误] 写不进文件：{path}")
                return 1
            saved.append(path)
            shots.append({"file": name, "detector": det,
                          "n_corners": n_corners, "focus": focus})
            if det != "manual_raw":          # 原图没有可比 focus，不进相对判据基准
                focus_hist.append(focus)
            # 整段进度只在**真正落盘**时更新：被拒的帧没进这批图，不该算"拍到了"。
            if stage == "ref":
                if ref_base is None and acc.corners is not None:
                    ref_base = acc.corners.reshape(-1, 2).copy()   # 第一张当基准
            elif acc.corners is not None:
                idx = region_of(acc.corners, gray.shape[:2])
                if idx >= 0:
                    counts[idx] = counts.get(idx, 0) + 1
            verb = "自动保存" if not manual else "已保存"
            # 达标判定（2026-11-05，用户澄清后的正确语义）：
            #   ① 覆盖满 --min-cover（通常 5 = 五个角全绿）——**最理想，随时结束**；
            #   ② 拍够 --relax-after 张（用户填的分化线）后，放宽到 --relax-cover（通常 4）。
            # 关键：**4 不是上限**，是"拍够了还没全绿"时的兜底；5 才是首选目标。
            # 上一版把 4 当上限（覆盖 4 个就停），用户当场指出是错的。
            goal = args.min_cover
            per = max(1, int(args.per_region))
            green = green_regions(counts, per)
            cover_reached = False
            cover_note = ""
            if goal > 0:
                if len(green) >= goal:
                    cover_reached = True
                    cover_note = f"  角绿 {len(green)}/{goal} 全绿，收工"
                elif (args.relax_after > 0 and len(saved) >= args.relax_after
                      and len(green) >= args.relax_cover):
                    cover_reached = True
                    cover_note = (f"  已过分化线（{args.relax_after} 张），"
                                  f"角绿 {len(green)}/{goal} 按 {args.relax_cover}/{goal} 收工")
            print(f"{verb} {name}  （已拍 {len(saved)} 张，detector {det}，"
                  f"focus {focus:.0f}，原始清晰度 {acc.sharpness:.0f}，位移 {still:.1f} px）"
                  + cover_note)
            log.info("保存 %s（detector %s，focus %.0f，原始清晰度 %.0f，"
                     "格子 %.1fpx，位移 %.1f px）",
                     path, det, focus, acc.sharpness, acc.square_px, still)
            stable = 0
            last_save_ts = ts
            if cover_reached:
                break
    finally:
        if gate_worker is not None:
            gate_worker.stop()
        src.release()
        if show:
            cv2.destroyAllWindows()

    _green = green_regions(counts, max(1, int(args.per_region)))
    print(f"共保存 {len(saved)} 张 → {out_dir}"
          f"（角绿 {len(_green)}/{REGIONS_TOTAL}，每角需 {args.per_region} 张；"
          f"各角张数 {dict(sorted(counts.items()))}）")
    if 0 < len(saved) < 3:
        print("至少需要 3 张才能标定")
    # 边车最后写：count 必须是**实际落盘**的张数（含提前退出/没到 target 的情况）
    try:
        sidecar = write_capture_sidecar(
            out_dir, spec, camera=args.camera or args.side or "",
            width=src.info.width, height=src.info.height, fps=src.info.fps,
            backend=src.info.backend, count=len(saved),
            camera_index=_opened_index(args.camera or args.side or ""),
            shots=shots)
    except OSError as exc:
        print(f"[错误] 元数据边车写不进：{out_dir / SIDECAR_NAME}（{exc}）")
        return 1
    log.info("元数据边车 %s（count=%d）", sidecar, len(saved))
    # 退出码：--min-cover 启用时按**与循环同一套**达标判据（5/5 优先，过分化线后 4/5）；
    # 否则按张数判（旧行为，供参考段/同框图用）。
    if args.min_cover > 0:
        ok = len(_green) >= args.min_cover or (
            args.relax_after > 0 and len(saved) >= args.relax_after
            and len(_green) >= args.relax_cover)
        return 0 if ok else 3
    return 0 if len(saved) >= args.target else 3


def _run_both(args, spec: BoardSpec, out_left: Path, out_right: Path) -> int:
    """双路成对采集：两路都满足判据才存，文件名共用同一毫秒时间戳。

    为什么要"同时"：外参只在**同一时刻**的一对图之间成立。
    分别拍两段再对，只要中间把板/相机碰了一下，标定就会悄悄错 —— 而且看不出来。
    """
    show = not args.no_show
    hold, gap = _auto_settings(args)
    # 同上：先建后用一个字都不能省（`selftest_window_mode` §3 会扫顺序）。
    wins = WindowManager()
    open_failed: Exception | None = None
    opened = None
    try:
        opened = _open_sources_responsive(
            wins, VIEW_BOTH,
            [lambda: _open_source(args.source_left, args.camera_left, args, side="left"),
             lambda: _open_source(args.source_right, args.camera_right, args, side="right")],
            show=show)
        if opened is None:
            print("[提示] 已取消打开相机")
            return 3
        src_l, src_r = opened
    except Exception as exc:                                     # noqa: BLE001
        open_failed = exc
        opened = None
    finally:
        if show and opened is None:
            cv2.destroyAllWindows()
    if open_failed is not None:
        print(f"[错误] 打不开相机/视频：{(str(open_failed).splitlines() or [type(open_failed).__name__])[0]}")
        return 1
    log.info("左路 %s %dx%d；右路 %s %dx%d", src_l.info.kind, src_l.info.width,
             src_l.info.height, src_r.info.kind, src_r.info.width, src_r.info.height)
    if (src_l.info.width, src_l.info.height) != (src_r.info.width, src_r.info.height):
        log.warning("两路分辨率不一致（%dx%d vs %dx%d）—— 标定要求一致",
                    src_l.info.width, src_l.info.height,
                    src_r.info.width, src_r.info.height)
    log.info("双路自动保存：连稳 %d 帧、间隔 %.1f s，目标 %d 对", hold, gap, args.target)

    # 实时窗口：两路各一个后台单槽 worker（各自维护 prev_corners / focus_hist）。
    # 原来每帧 2× gate_frame（满屏板时 ~490 ms）直接把预览冻住；现在主线程
    # 只投帧 + 取最新结果，检测全在后台。无头/video 源仍走同步节流。
    worker_l: _AsyncGateWorker | None = None
    worker_r: _AsyncGateWorker | None = None
    seq_l = seq_r = -1

    def _make_live_gate(prev_holder: dict, key: str):
        def _gate(bgr: np.ndarray, hist: list[float]):
            g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
            obs, still, can, why, prev_holder[key] = gate_frame(
                g, spec, prev_holder[key], args.stationary_px,
                args.min_sharpness, hist,
                work_width=FAST_GATE_WORK_WIDTH,
                partial_max_width=FAST_PARTIAL_MAX_WIDTH,
                allow_enhance=False)
            return obs, still, can, why
        return _gate

    _prev: dict[str, np.ndarray | None] = {"l": None, "r": None}
    if show:
        worker_l = _AsyncGateWorker(_make_live_gate(_prev, "l"))
        worker_r = _AsyncGateWorker(_make_live_gate(_prev, "r"))

    saved = 0
    shots_l: list[dict] = []            # 两路各自的逐张溯源（文件名成对一致）
    shots_r: list[dict] = []
    prev_l: np.ndarray | None = None
    prev_r: np.ndarray | None = None
    focus_hist_l: list[float] = []      # 两路各记各的（两路画质可以差很多）
    focus_hist_r: list[float] = []
    # 整段进度**两路各算各的**：两路的视野与摆位本来就不同，
    # 把覆盖度合成一个数会掩盖"右路只有 3/5"这种单边短板（今天的实况）。
    stage = capture_stage(args.stage, out_left)
    covered_l: set[int] = set()
    covered_r: set[int] = set()
    ref_base_l: np.ndarray | None = None
    ref_base_r: np.ndarray | None = None
    stable = 0
    last_save_ts: float | None = None
    last_cat = ""
    last_print = 0.0
    # 同步节流状态（无头/video 源）：只在必须重算的帧上做两路 cvtColor。
    last_gate_ts = 0.0
    last_obs_l = last_obs_r = None
    last_can_l = last_can_r = False
    last_why_l = last_why_r = "检测初始化中…"
    still_l = still_r = float("inf")
    last_show = 0.0
    last_submit_ts = 0.0
    last_gate_update_l = last_gate_update_r = 0.0
    empty_guard_l = _EmptyReadGuard()
    empty_guard_r = _EmptyReadGuard()
    t0 = time.perf_counter()
    # 同步路径（无头 / video 源）与落盘前精确复核共用这一个 2 工位线程池：
    # 左右两路 detect_board/gate_frame 并发（cv2 释放 GIL），整对耗时接近单路；
    # finally 里 shutdown，不留下线程。
    pair_pool: ThreadPoolExecutor | None = None

    try:
        pair_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="capture-pair")
        while True:
            if args.timeout > 0 and time.perf_counter() - t0 >= args.timeout:
                log.info("到 --timeout %.1f s，停止", args.timeout)
                break
            ok_l, fl, ts_l = src_l.read()
            ok_r, fr, ts_r = src_r.read()
            left_ok = bool(ok_l and fl is not None)
            right_ok = bool(ok_r and fr is not None)
            if not left_ok:
                if not getattr(src_l, "is_live", False):
                    log.info("输入结束（有一路放完或断流）")
                    break
                if empty_guard_l.stalled(src_l):
                    err = str(getattr(src_l, "last_error", "") or "")
                    msg = err or f"连续 {LIVE_EMPTY_TIMEOUT_S:g} 秒没有新帧"
                    print(f"[错误] 相机取帧中断：左路 {msg}", flush=True)
                    log.error("相机取帧中断（左路）：%s", msg)
                    return 1
            else:
                empty_guard_l.reset()
            if not right_ok:
                if not getattr(src_r, "is_live", False):
                    log.info("输入结束（有一路放完或断流）")
                    break
                if empty_guard_r.stalled(src_r):
                    err = str(getattr(src_r, "last_error", "") or "")
                    msg = err or f"连续 {LIVE_EMPTY_TIMEOUT_S:g} 秒没有新帧"
                    print(f"[错误] 相机取帧中断：右路 {msg}", flush=True)
                    log.error("相机取帧中断（右路）：%s", msg)
                    return 1
            else:
                empty_guard_r.reset()
            if not (left_ok and right_ok):
                time.sleep(0.01)
                continue

            now_gate = time.perf_counter()
            gl = gr = None
            fresh_gate = False
            if worker_l is not None and worker_r is not None:
                # 两路后台检测：主线程不转灰度、不等待。投帧按固定间隔节流，
                # 单槽 worker 再自动只保留最新帧。
                if now_gate - last_submit_ts >= LIVE_GATE_EVERY_S:
                    worker_l.submit((fl, list(focus_hist_l)))
                    worker_r.submit((fr, list(focus_hist_r)))
                    last_submit_ts = now_gate
                res, seq = worker_l.latest(seq_l)
                if res is not None:
                    seq_l = seq
                    obs_l, still_l, can_l, why_l = res
                    last_obs_l, last_can_l, last_why_l = obs_l, can_l, why_l
                    last_gate_update_l = now_gate
                    fresh_gate = True
                else:
                    obs_l = last_obs_l if last_obs_l is not None else BoardObservation()
                    can_l, why_l = last_can_l, last_why_l
                res, seq = worker_r.latest(seq_r)
                if res is not None:
                    seq_r = seq
                    obs_r, still_r, can_r, why_r = res
                    last_obs_r, last_can_r, last_why_r = obs_r, can_r, why_r
                    last_gate_update_r = now_gate
                    fresh_gate = True
                else:
                    obs_r = last_obs_r if last_obs_r is not None else BoardObservation()
                    can_r, why_r = last_can_r, last_why_r
            else:
                # 同步路径：两路检测共用 GATE_EVERY_S 节流；跳过的帧连
                # cvtColor 都不做，500 帧双路视频才能跑满采集速度。
                must_recompute = (
                    now_gate - last_gate_ts >= GATE_EVERY_S
                    or last_obs_l is None or last_obs_r is None
                    or stable > 0
                )
                if must_recompute:
                    gl = cv2.cvtColor(fl, cv2.COLOR_BGR2GRAY)
                    gr = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
                    (obs_l, still_l, can_l, why_l, prev_l), \
                        (obs_r, still_r, can_r, why_r, prev_r) = _pair_run(
                            pair_pool,
                            lambda t: gate_frame(
                                t[0], spec, t[1], args.stationary_px,
                                args.min_sharpness, t[2],
                                allow_enhance=not bool(getattr(src_l, "is_live", False))),
                            (gl, prev_l, focus_hist_l),
                            (gr, prev_r, focus_hist_r))
                    last_gate_ts = now_gate
                    last_obs_l, last_can_l, last_why_l = obs_l, can_l, why_l
                    last_obs_r, last_can_r, last_why_r = obs_r, can_r, why_r
                else:
                    obs_l, can_l, why_l = last_obs_l, last_can_l, last_why_l
                    obs_r, can_r, why_r = last_obs_r, last_can_r, last_why_r
            both_ok = can_l and can_r
            if worker_l is None or fresh_gate:
                stable = stable + 1 if both_ok else 0
            ts = max(ts_l, ts_r)
            since = float("inf") if last_save_ts is None else ts - last_save_ts
            go, auto_reason = (should_autosave(stable, hold, since, gap)
                               if both_ok else (False, why_l or why_r))
            if worker_l is not None and go and not fresh_gate:
                go = False
                auto_reason = "等待新的后台检测结果"

            pressed = -1
            if show and now_gate - last_show >= PREVIEW_EVERY_S:
                # 预览限到 30 Hz：两路采集/检测全速跑，HUD 与 waitKey 按
                # 人眼需要的频率做（见 `_run_single` 同一条注释）。
                last_show = now_gate
                # 两路各自的原因 + **共同可见**状态：单板参考图的核心就是
                # "同一块板同一位置，两路同时看到" —— 所以这一条必须一眼可见，
                # 不能只显示"左 OK / 右：还在动"就完事。
                if both_ok:
                    seen = "两路同时可见 ✓ 可以存"
                elif can_l:
                    seen = f"右路未满足：{why_r}"
                elif can_r:
                    seen = f"左路未满足：{why_l}"
                else:
                    seen = f"两路都未满足｜左 {why_l or 'OK'}｜右 {why_r or 'OK'}"
                if ("partial_subgrid" in (getattr(obs_l, "detector", ""),
                                           getattr(obs_r, "detector", ""))):
                    # 只提醒、不阻塞：局部降级帧可以采集，但双目外参要把整板
                    # 物理原点作为锚定，否则局部坐标系之间无从对齐。
                    seen += "  ⚠含局部降级观测（外参需整板物理原点锚定，不阻塞）"
                footer = (f"{saved}/{args.target} 对   {seen}   "
                          f"空格 立即存   q 退出   {wins.fullscreen_hint()}")
                canvas = _compose(
                    [{"title": "左", "frame": fl, "obs": obs_l, "ok": can_l,
                      "reason": why_l, "spec": spec,
                      **lane_progress(stage, covered_l, obs_l, ref_base_l)},
                     {"title": "右", "frame": fr, "obs": obs_r, "ok": can_r,
                      "reason": why_r, "spec": spec,
                      **lane_progress(stage, covered_r, obs_r, ref_base_r)}],
                    _canvas_size(VIEW_BOTH), footer, both_ok)
                wins.show(VIEW_BOTH, canvas)
                pressed = cv2.waitKey(1) & 0xFF
                if wins.handle_key(VIEW_BOTH, pressed, canvas):
                    continue
                if pressed == ord("q") or pressed == 27:
                    log.info("用户退出（q/ESC）")
                    break

            # 空格必须先于 `if not both_ok`：局部/遮挡下手动也要能成对存。
            manual = show and pressed == 32
            if not both_ok and not manual:
                now = time.perf_counter()
                cat = _reason_tag(why_l or why_r)
                if cat != last_cat or now - last_print > 0.5:
                    log.info("跳过：左 %s｜右 %s", why_l or "OK", why_r or "OK")
                    last_cat = cat
                    last_print = now
                continue

            if not (go or manual):
                now = time.perf_counter()
                cat = _reason_tag(auto_reason)
                if cat != last_cat or now - last_print > 0.5:
                    log.info("不存：%s", auto_reason)
                    last_cat = cat
                    last_print = now
                continue

            # 两路都精确复核：整板失败再用局部格网；两级都失败才分自动/手动。
            # 预览走后台线程时主线程没转过灰度，这里才按需转一次；精确复核
            # 与局部降级都保持全分辨率，不共享 fast_preview 的快路径参数。
            if gl is None:
                gl = cv2.cvtColor(fl, cv2.COLOR_BGR2GRAY)
            if gr is None:
                gr = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            (acc_l, det_l), (acc_r, det_r) = _pair_run(
                pair_pool, lambda g: _exact_board_review(g, spec), gl, gr)
            raw_pair = not (acc_l.found and acc_r.found)
            if raw_pair and not manual:
                log.info("跳过：精确复核 左 %s｜右 %s",
                         "整板/局部都没检出" if not acc_l.found else "OK",
                         "整板/局部都没检出" if not acc_r.found else "OK")
                continue
            if raw_pair:
                det_l = det_r = "manual_raw"
                n_l = n_r = 0
                focus_l = focus_r = 0.0
                print("[手动存原图] 未检出完整/局部棋盘，已直接保存原图")
            else:
                # 后台结果可能滞后：落盘前拿**当前帧**全分辨率精确复核角点
                # 与最近一次后台观测对比，确认双路当前帧都停稳且结果够新。
                if worker_l is not None:
                    prev_l_corners = (
                        last_obs_l.corners
                        if (last_obs_l is not None and last_obs_l.found
                            and last_obs_l.corners is not None) else None)
                    prev_r_corners = (
                        last_obs_r.corners
                        if (last_obs_r is not None and last_obs_r.found
                            and last_obs_r.corners is not None) else None)
                    if manual:
                        if prev_l_corners is not None and acc_l.corners is not None:
                            still_l = corner_shift_px(prev_l_corners, acc_l.corners)
                        if prev_r_corners is not None and acc_r.corners is not None:
                            still_r = corner_shift_px(prev_r_corners, acc_r.corners)
                    else:
                        if (prev_l_corners is None or prev_r_corners is None
                                or acc_l.corners is None or acc_r.corners is None
                                or now_gate - last_gate_update_l > ASYNC_STILL_MAX_AGE_S
                                or now_gate - last_gate_update_r > ASYNC_STILL_MAX_AGE_S):
                            log.info("跳过：后台检测结果缺失或过旧，无法确认当前帧停稳")
                            stable = 0
                            continue
                        still_l = corner_shift_px(prev_l_corners, acc_l.corners)
                        still_r = corner_shift_px(prev_r_corners, acc_r.corners)
                        if (not math.isfinite(still_l) or not math.isfinite(still_r)
                                or still_l > float(args.stationary_px)
                                or still_r > float(args.stationary_px)):
                            log.info("跳过：当前帧仍在移动（左 %.1f px / 右 %.1f px，上限 %.1f）",
                                     still_l, still_r, args.stationary_px)
                            stable = 0
                            continue
                ok_l2, why_l2 = judge_capture(
                    True, still_l, acc_l.focus, args.stationary_px, args.min_sharpness,
                    median_focus=float(np.median(focus_hist_l)) if focus_hist_l else float("nan"),
                    n_samples=len(focus_hist_l))
                ok_r2, why_r2 = judge_capture(
                    True, still_r, acc_r.focus, args.stationary_px, args.min_sharpness,
                    median_focus=float(np.median(focus_hist_r)) if focus_hist_r else float("nan"),
                    n_samples=len(focus_hist_r))
                if not (ok_l2 and ok_r2) and not manual:
                    log.info("跳过：精确复核 左 %s｜右 %s", why_l2 or "OK", why_r2 or "OK")
                    continue
                if not (ok_l2 and ok_r2):
                    log.info("手动保存：精确复核 左 %s｜右 %s（用户按空格，仍存）",
                             why_l2 or "OK", why_r2 or "OK")
                n_l = (int(len(acc_l.corners.reshape(-1, 2)))
                       if acc_l.corners is not None else 0)
                n_r = (int(len(acc_r.corners.reshape(-1, 2)))
                       if acc_r.corners is not None else 0)
                focus_l, focus_r = float(acc_l.focus), float(acc_r.focus)

            n = saved + 1
            ms = int(time.time() * 1000)
            name = f"pair_{n:02d}_{ms}.png"
            pl, pr = out_left / name, out_right / name
            if not (cv2.imwrite(str(pl), fl) and cv2.imwrite(str(pr), fr)):
                print(f"[错误] 写不进文件：{pl} 或 {pr}")
                return 1
            saved = n
            shots_l.append({"file": name, "detector": det_l,
                            "n_corners": n_l, "focus": focus_l})
            shots_r.append({"file": name, "detector": det_r,
                            "n_corners": n_r, "focus": focus_r})
            if det_l != "manual_raw":
                focus_hist_l.append(focus_l)
            if det_r != "manual_raw":
                focus_hist_r.append(focus_r)
            # 两路进度各自更新（与单路同一套口径，见 capture_stage / lane_progress）
            if stage == "ref":
                if ref_base_l is None and acc_l.corners is not None:
                    ref_base_l = acc_l.corners.reshape(-1, 2).copy()
                if ref_base_r is None and acc_r.corners is not None:
                    ref_base_r = acc_r.corners.reshape(-1, 2).copy()
            else:
                if acc_l.corners is not None:
                    idx_l = region_of(acc_l.corners, gl.shape[:2])
                    if idx_l >= 0:
                        covered_l.add(idx_l)
                if acc_r.corners is not None:
                    idx_r = region_of(acc_r.corners, gr.shape[:2])
                    if idx_r >= 0:
                        covered_r.add(idx_r)
            print(f"已存第 {n} 对（左 {n} / 右 {n}）  {name}  "
                  f"（左 {det_l} / 右 {det_r}；focus 左 {focus_l:.0f} / 右 {focus_r:.0f}；"
                  f"原始清晰度 {acc_l.sharpness:.0f} / {acc_r.sharpness:.0f}）")
            log.info("保存一对 %s（左 %s / 右 %s）", name, det_l, det_r)
            stable = 0
            last_save_ts = ts
            if saved >= args.target:
                break
    finally:
        if worker_l is not None:
            worker_l.stop()
        if worker_r is not None:
            worker_r.stop()
        if pair_pool is not None:
            pair_pool.shutdown(wait=True)
        src_l.release()
        src_r.release()
        if show:
            cv2.destroyAllWindows()

    print(f"共保存 {saved} 对 → {out_left} ; {out_right}")
    # 每个目录各写一份**自包含**的边车：count 按"该目录里的图数"算（= 对数，
    # 每对在两个目录各落一张、文件名 pair_* 前后一致）。
    for out_dir, camera, info, shots in (
            (out_left, args.camera_left or "left", src_l.info, shots_l),
            (out_right, args.camera_right or "right", src_r.info, shots_r)):
        try:
            sidecar = write_capture_sidecar(
                out_dir, spec, camera=camera, width=info.width,
                height=info.height, fps=info.fps, backend=info.backend,
                count=saved, camera_index=_opened_index(camera),
                shots=shots)
        except OSError as exc:
            print(f"[错误] 元数据边车写不进：{out_dir / SIDECAR_NAME}（{exc}）")
            return 1
        log.info("元数据边车 %s（count=%d）", sidecar, saved)
    return 0 if saved >= args.target else 3


def main() -> int:
    ap = _build_parser()
    args = ap.parse_args()
    _check_args(ap, args)

    try:
        spec = BoardSpec(cols=args.cols, rows=args.rows, square_mm=args.square)
    except ValueError as exc:
        print(f"[参数错误] {exc}")
        return 2

    if args.both:
        out_left = _make_dir(args.out_left)
        out_right = _make_dir(args.out_right)
        if out_left is None or out_right is None:
            return 1
        setup_logging("capture_board")
        log_environment(log)
        log.info("左目录 %s；右目录 %s；板 %s；target=%d 对",
                 out_left, out_right, spec.describe(), args.target)
        return _run_both(args, spec, out_left, out_right)

    out_dir = _make_dir(args.out)
    if out_dir is None:
        return 1
    setup_logging("capture_board")
    log_environment(log)
    log.info("输出目录 %s；板 %s；target=%d", out_dir, spec.describe(), args.target)
    return _run_single(args, spec, out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
