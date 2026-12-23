"""单目内参标定自测：合成棋盘回收内参 + **判定真的会红**。

为什么这个测试必须存在（2026-10-27 计划书 §3.5）
------------------------------------------------
单目内参是"看起来对但可能错"的典型：RMS 0.3 px 的结果也可能因为图不够、
板没摆开而把畸变系数估歪，而那时**界面上没有任何征兆**。所以判据不能只测
"能标出来"，还要测：

1. **回收精度**：已知 ``K`` 的合成图 → 标定 → ``fx`` 相对误差 ≤ 0.5%，
   且留一法 fx 极差在警告档内（正常多姿态数据必须自己就稳）；
2. **不够就报错**：3 个姿态必须抛 ``MonoCalibError``，不许给"勉强能用"的结果；
3. **畸形输入**：``BoardSpec(cols=2)`` 必须 ``ValueError``（P0a 的守卫）；
4. **判定真的在跑**：把 ``min_regions`` 抬到不可能满足的值 → 必须抛错。
   这一条是**反向自证** —— 没有它，前三条的"通过"可能只是判定被短路了。
5. **焦距判据**（2026-10-29 加）：同一姿态纯平移的 12 个视角 → 必须报
   "焦距不稳定"；把 ``fx_spread_max`` 调到 99 后同一组必须**通过**（证明拒它的
   只有这一条）；再查门限本身自洽。这一组数据的特点很刺眼：RMS 0.177 px、
   覆盖 5/5、视角 12 个，**旧判据会放行**，而 fx 错 93 倍。
6. **多会话守卫**（2026-10-29 加）：目录里混了 3 次采集（时间戳相差 10 min）
   → 必须拒；``--session last`` / ``--session <时间>`` 必须精确选出一组；
   单会话目录不许要人指定；把阈值调到 1e9（关掉守卫）后不许再切分。
7. **ROI 内参裁剪**（2026-12-02 加）：``crop_intrinsics_roi`` 只平移主点
   （``fx/fy/D`` 一字不动），越界必须报错 —— 这一步错了画面完全正常，
   只是所有射线整体偏一个固定量。
8. **满屏无白边棋盘 + ΔZ 轴向内参**（2026-12-02 加）：``findChessboardCornersSB``
   对没有白边的板必然拒检，判据走 ``detect_saddle_lattice`` 的鞍点格网；
   再由"推进已知 ΔZ"解 ``fx/fy/cx/cy/k1`` 并与合成真值逐项比对。

合成方式：先画一张正面棋盘，再用已知 ``K`` 把它的四个外角投影到目标姿态，
``warpPerspective`` 贴到空白画布上。这样得到的图**带有真实的透视与畸变**，
检测器（SB）能按正常流程检出 40 个内角点 —— 实测确认过，不是假设。
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent                      # 按标记上溯（不写死 parents[N]）
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from calib import mono_calib as mc                      # noqa: E402
from calib.board import BoardSpec                       # noqa: E402
from calib.mono_calib import (MonoCalibError, QUALITY,  # noqa: E402
                              calibrate_mono, load_mono, save_mono, session_id)
from calib.subgrid_axial import (crop_intrinsics_roi,   # noqa: E402
                                 detect_saddle_lattice, solve_axial_pairs)

COLS, ROWS = 8, 5
SQ_MM = 25.0
SQ_PX = 60
W, H = 1920, 1080
#: 合成用的"真值"内参：fx=fy=1663、主点在正中心、无畸变。
K_TRUE = np.array([[1663.0, 0.0, W / 2], [0.0, 1663.0, H / 2], [0.0, 0.0, 1.0]])
D_TRUE = np.zeros(5, np.float64)
SPEC = BoardSpec(cols=COLS, rows=ROWS, square_mm=SQ_MM)


def _board_image() -> np.ndarray:
    """正面棋盘：内角点 (COLS, ROWS) → 图案是 (COLS+1)×(ROWS+1) 个格子。"""
    w, h = (COLS + 1) * SQ_PX, (ROWS + 1) * SQ_PX
    img = np.full((h, w), 255, np.uint8)
    for r in range(ROWS + 1):
        for c in range(COLS + 1):
            if (r + c) % 2 == 0:
                img[r * SQ_PX:(r + 1) * SQ_PX,
                    c * SQ_PX:(c + 1) * SQ_PX] = 0
    return img


def test_capture_argv_video(tmp: Path) -> list[tuple[str, bool]]:
    """MonoWindow action argv through the real capture_board CLI and saved PNG."""
    import subprocess
    from apps import _actions
    from apps.tools import capture_board as cb
    video = tmp / "mono_capture.avi"
    board = _board_image()
    canvas = np.full((720, 960), 255, np.uint8)
    h, w = board.shape
    canvas[120:120+h, 130:130+w] = board
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 20, (960, 720))
    for _ in range(180):
        writer.write(cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR))
    writer.release()
    out = tmp / "mono_action_capture"
    cmd = _actions.capture_board(out=out, cols=str(COLS), rows=str(ROWS),
                                 square=str(SQ_MM), target="1",
                                 extra=["--source", str(video), "--auto-hold", "1",
                                        "--auto-gap", "0", "--stationary-px", "999",
                                        "--min-sharpness", "0"])
    parsed = cb._build_parser().parse_args(cmd[2:])
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          timeout=45, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if proc.returncode:
        print("  capture_board CLI:", (proc.stdout + proc.stderr)[-1500:])
    files = list(out.glob("shot_*.png"))
    return [("单目动作 argv 可被采集 CLI 解析", parsed.out == str(out)),
            ("单目动作真实视频采集退出码 0", proc.returncode == 0),
            ("单目动作真实保存可读原图", bool(files and cv2.imread(str(files[0])) is not None))]


def test_live_first_frame_pending(tmp: Path) -> list[tuple[str, bool]]:
    """The show=True worker may have no result for the first frames."""
    from types import SimpleNamespace
    from unittest.mock import patch
    from apps.tools import capture_board as cb

    class Source:
        info = SimpleNamespace(kind="camera", width=64, height=48, fps=30,
                               backend="mock", path="mock", index=0)
        def __init__(self):
            self.count = 0
        def read(self):
            self.count += 1
            if self.count > 2:
                return False, None, 0.0
            return True, np.zeros((48, 64, 3), np.uint8), float(self.count)
        def release(self):
            pass

    class PendingWorker:
        def __init__(self, *_):
            pass
        def submit(self, *_):
            pass
        def latest(self, *_):
            return None, -1
        def stop(self):
            pass

    class Window:
        def fullscreen_hint(self):
            return ""
        def show(self, *_):
            pass
        def handle_key(self, *_):
            return False
        def close_all(self):
            pass

    args = cb._build_parser().parse_args(["--out", str(tmp / "live_pending"),
                                           "--camera", "0", "--timeout", "2"])
    (tmp / "live_pending").mkdir()
    with patch.object(cb, "_open_source", return_value=Source()), \
         patch.object(cb, "_AsyncGateWorker", PendingWorker), \
         patch.object(cb, "WindowManager", Window), \
         patch.object(cb, "_compose", return_value=np.zeros((48, 64, 3), np.uint8)), \
         patch.object(cb.cv2, "waitKey", return_value=-1):
        rc = cb._run_single(args, cb.BoardSpec(cols=8, rows=5, square_mm=25),
                            tmp / "live_pending")
    return [("空原因标签安全", cb._reason_tag("") == ""),
            ("show=True 首帧异步检测未完成仍能退出", rc == 3
             and (tmp / "live_pending" / "_capture.json").exists())]


def test_physical_camera_smoke(tmp: Path) -> list[tuple[str, bool]]:
    """Opt-in hardware check; a blank scene legitimately saves no calibration images."""
    import subprocess
    from apps.tools import capture_board as cb
    out = tmp / "physical_camera"
    proc = subprocess.run(
        [sys.executable, str(Path(cb.__file__)), "--camera", "0", "--timeout", "2.0",
         "--no-show", "--out", str(out)], capture_output=True, text=True,
        timeout=45, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    output = proc.stdout + proc.stderr
    return [("物理相机 #0 已打开并进入采集循环",
             "输入 camera" in output and "Traceback" not in output
             and (out / "_capture.json").exists())]


def _outer_3d() -> np.ndarray:
    """棋盘图案四个外角的 3D 坐标，单位毫米。

    ⚠ **尺寸是 (cols+1)×(rows+1) 格，不是 (cols-1)×(rows-1)**。
    内角点从第一个格子的右下角开始编号（0,0），所以第一个格子的左上角在
    ``(-sq, -sq)``，第 (cols+1) 格的右下角在 ``(cols·sq, rows·sq)``。
    一开始按"内角点范围 ± 半格"算成 200×125 mm，比真实图案小一整格，
    于是所有内角点整体错位半格 —— 主点被拉偏 86/147 px、畸变系数去补偿它，
    **而 RMS 只有 0.58 px 看不出来**。合成测试里这类几何错比算法错更隐蔽。
    """
    return np.array([[-SQ_MM, -SQ_MM, 0],
                     [COLS * SQ_MM, -SQ_MM, 0],
                     [COLS * SQ_MM, ROWS * SQ_MM, 0],
                     [-SQ_MM, ROWS * SQ_MM, 0]], np.float32)


def _poses() -> list[tuple[np.ndarray, np.ndarray]]:
    """12 个姿态：板中心铺满 5 个区域（四角 + 中央），z 有变化，带小幅倾斜。

    为什么按"目标像素"反算平移：要保证每个区域都真的被覆盖 —— 随机撒点
    很容易全落在中央，那样畸变系数就不可辨（正是本模块要挡的情况）。
    """
    targets = [(x * W, y * H) for x, y in (
        (0.30, 0.30), (0.70, 0.30), (0.30, 0.70), (0.70, 0.70),   # 四角
        (0.50, 0.50), (0.50, 0.30), (0.50, 0.70),                 # 中央 + 上下
        (0.30, 0.50), (0.70, 0.50),                               # 左中、右中
        (0.42, 0.42), (0.58, 0.58), (0.50, 0.38),                 # 补充
    )]
    rng = np.random.default_rng(20261028)
    out = []
    obj = _outer_3d()
    margin = 24                               # 角点离画面边缘至少这么多像素
    for i, (u, v) in enumerate(targets):
        # 平面内旋转用**固定小角度序列**而不是随机 ±180°：板 470×295，转 45°
        # 会把对角对准垂直方向，外接框涨到 1.4 倍，四角姿态立刻出画
        # （实测随机旋转时 5/12 出画 —— 那是测姿问题，检测器背锅）。
        # ⚠ **倾斜必须够大，这是本测试最容易写错的地方**。
        # 一开始只给 ±8° 倾斜，结果 fx=9518（真值 1663，误差 472%）而 RMS 只有
        # 0.53 px —— 所有姿态都近乎正对相机时，板放大两倍与相机靠近一半的投影
        # 无法区分（焦距-距离歧义），`calibrateCamera` 会把 f 和 z 一起推到错处，
        # 而重投影残差照样很小。**这正是"RMS 好看 ≠ 标定正确"的现场演示。**
        # 真实标定同样要求板倾斜 30–45°，否则内参不可辨。
        tilt = ((30, 0), (-30, 0), (0, 30), (0, -30), (0, 0),
                (25, 25), (-25, -25), (25, -25), (-25, 25),
                (30, 10), (-20, 25), (15, -30))[i % 12]
        rz_deg = (0, 15, -15, 25, -25, 0, 20, -20, 10, -10, 22, -22)[i % 12]
        rvec = np.array([np.deg2rad(tilt[0]), np.deg2rad(tilt[1]),
                         np.deg2rad(rz_deg)])
        # **自动退让**：手算位置永远差一点（透视会把靠近的一边放大），
        # 所以出画就按步长往后挪，直到四角全部落在画面内。
        # ⚠ 板原点在**左下角**（object_points 从 0 开始编号），板中心在
        # ((cols-1)/2·sq, (rows-1)/2·sq)。不补这个偏移，板中心会比目标像素
        # 偏出约 200 px（实测 +213/+105），四角姿态全部掉进中央区域。
        R, _ = cv2.Rodrigues(rvec)
        center_mm = np.array([(COLS - 1) * SQ_MM / 2.0,
                              (ROWS - 1) * SQ_MM / 2.0, 0.0])
        tvec = None
        for z in (700.0, 780.0, 860.0, 950.0, 1050.0, 1160.0):
            cand = np.array([(u - K_TRUE[0, 2]) * z / K_TRUE[0, 0],
                             (v - K_TRUE[1, 2]) * z / K_TRUE[1, 1], z]) \
                   - R @ center_mm
            pts = cv2.projectPoints(obj, rvec, cand, K_TRUE, D_TRUE)[0].reshape(4, 2)
            if (pts[:, 0].min() >= margin and pts[:, 1].min() >= margin
                    and pts[:, 0].max() <= W - margin
                    and pts[:, 1].max() <= H - margin):
                tvec = cand
                break
        if tvec is None:                      # 理论上到不了；到了就说明参数要重新算
            tvec = np.array([(u - K_TRUE[0, 2]) * 1160.0 / K_TRUE[0, 0],
                             (v - K_TRUE[1, 2]) * 1160.0 / K_TRUE[1, 1], 1160.0])
        out.append((rvec, tvec))
    return out


def _planar_translation_poses() -> list[tuple[np.ndarray, np.ndarray]]:
    """12 个**同一姿态、只平移**的视角：这是"焦距定不出来"的现场。

    板始终正对相机（``rvec = 0``）、距离也固定，只改它在画面里的位置。于是
    "板放大两倍"与"相机靠近一半"在投影上**完全无法区分**（焦距-距离歧义），
    无数个 ``(f, z)`` 解给出同样的重投影。

    实测（2026-10-29，真值 fx=1663）：标出来 **fx=155732**（错 93 倍），
    **而 RMS 只有 0.177 px、姿态覆盖 5/5、视角 12 个** —— 旧判据（RMS ≤ 0.5）
    会**放行**它，然后所有深度都错 93 倍。这就是"RMS 好看 ≠ 内参可用"的实证，
    也是留一法 fx 极差这条判据存在的全部理由。
    """
    targets = [(x * W, y * H) for x, y in (
        (0.30, 0.30), (0.70, 0.30), (0.30, 0.70), (0.70, 0.70),
        (0.50, 0.50), (0.50, 0.30), (0.50, 0.70), (0.30, 0.50),
        (0.70, 0.50), (0.42, 0.42), (0.58, 0.58), (0.50, 0.38),
    )]
    center_mm = np.array([(COLS - 1) * SQ_MM / 2.0,
                          (ROWS - 1) * SQ_MM / 2.0, 0.0])
    z = 900.0
    out = []
    for u, v in targets:
        rvec = np.zeros(3)                     # 正对：不给任何倾斜
        tvec = np.array([(u - K_TRUE[0, 2]) * z / K_TRUE[0, 0],
                         (v - K_TRUE[1, 2]) * z / K_TRUE[1, 1], z]) - center_mm
        out.append((rvec, tvec))
    return out


def _render(out_dir: Path, count: int,
            poses: list[tuple[np.ndarray, np.ndarray]] | None = None) -> list[Path]:
    """把 ``count`` 个姿态渲染成 PNG，返回路径列表。

    ``poses`` 缺省用 :func:`_poses`（正常多姿态）；传 :func:`_planar_translation_poses`
    就得到"同一姿态平移"的退化组。
    """
    board = _board_image()
    obj = _outer_3d()
    src = np.array([[0, 0], [board.shape[1], 0],
                    [board.shape[1], board.shape[0]], [0, board.shape[0]]],
                   np.float32)
    paths: list[Path] = []
    for i, (rvec, tvec) in enumerate((poses or _poses())[:count]):

        img_pts, _ = cv2.projectPoints(obj, rvec, tvec, K_TRUE, D_TRUE)
        m = cv2.getPerspectiveTransform(src, img_pts.reshape(4, 2).astype(np.float32))
        canvas = np.full((H, W), 210, np.uint8)
        out = cv2.warpPerspective(board, m, (W, H), dst=canvas,
                                 borderMode=cv2.BORDER_TRANSPARENT)
        p = out_dir / f"view_{i:02d}.png"
        cv2.imwrite(str(p), out)
        paths.append(p)
    return paths


# --------------------------------------------------------------------------- #
def test_recover(tmp: Path) -> list[tuple[str, bool]]:
    """12 个姿态 → 回收内参，fx 相对误差 ≤ 0.5%。"""
    print("----- 1. 合成 12 姿态回收内参 -----")
    paths = _render(tmp, 12)
    checks: list[tuple[str, bool]] = []
    try:
        calib = calibrate_mono(paths, SPEC)
    except MonoCalibError as exc:
        print(f"  [不达标] 标定报错：{exc}")
        return [("12 姿态能标出来", False)]

    rel = abs(calib.fx - K_TRUE[0, 0]) / K_TRUE[0, 0]
    print(f"  fx = {calib.fx:.1f}（真值 {K_TRUE[0, 0]:.1f}，相对误差 {rel:.3%}）")
    print(f"  fy = {calib.fy:.1f}  RMS = {calib.rms_px:.3f} px  视角 {calib.views}")
    print(f"  覆盖 {calib.pose_coverage.get('count')}/5 个区域")
    checks.append(("fx 相对误差 ≤ 0.5%", rel <= 0.005))
    checks.append(("有效视角 ≥ 8", calib.views >= QUALITY["min_views"]))
    checks.append(("覆盖 ≥ 4/5 区域",
                   calib.pose_coverage.get("count", 0) >= QUALITY["min_regions"]))
    checks.append(("RMS 在『干净』档（≤ warn）", calib.rms_px <= QUALITY["rms_px_warn"]))
    # 这条是新判据的**正向**面：正常多姿态数据必须自己就稳（否则判据太严，
    # 会把好数据也挡掉 —— 一个只会拒的判据和不存在的判据一样没用）。
    print(f"  留一法 fx 极差 {calib.fx_spread:.2%}（{calib.fx_spread_mode}）")
    checks.append(("留一法 fx 极差 ≤ 3%（warn 档内）",
                   0.0 <= calib.fx_spread <= QUALITY["fx_spread_warn"]))

    # 存 / 读往返
    f = tmp / "mono.json"
    save_mono(calib, f)
    back = load_mono(f)
    checks.append(("存读往返不丢 fx",
                   back is not None and abs(back.fx - calib.fx) < 1e-9))
    return checks


def test_too_few(tmp: Path) -> list[tuple[str, bool]]:
    """3 个姿态必须报错（不是"给个凑合的结果"）。"""
    print("----- 2. 姿态不够必须报错 -----")
    paths = _render(tmp / "few", 3)          # 目录由 main() 建好
    try:
        calibrate_mono(paths, SPEC)
        print("  [不达标] 3 个姿态竟然标定成功了 —— 判定被短路")
        return [("3 姿态必须抛 MonoCalibError", False)]
    except MonoCalibError as exc:
        print(f"  按预期报错：{exc}")
        return [("3 姿态必须抛 MonoCalibError", True)]


def test_bad_spec() -> list[tuple[str, bool]]:
    """畸形 BoardSpec 必须在构造时就被拦住（P0a 的守卫）。"""
    print("----- 3. 畸形板参数 -----")
    try:
        BoardSpec(cols=2, rows=5, square_mm=25.0)
        print("  [不达标] cols=2 竟然构造成功")
        return [("BoardSpec(cols=2) 抛 ValueError", False)]
    except ValueError as exc:
        print(f"  按预期报错：{exc}")
        return [("BoardSpec(cols=2) 抛 ValueError", True)]


def test_guard_is_live(tmp: Path) -> list[tuple[str, bool]]:
    """反向自证：把覆盖要求抬到不可能满足 → 必须抛错。

    没有这一条，前面"12 姿态标定成功"可能只是判定被短路了（比如 min_regions
    被写死成 0）。抬高门限后仍然成功，就说明判定根本没在跑。
    """
    print("----- 4. 反向自证：判定真的在跑 -----")
    paths = _render(tmp / "live", 12)        # 目录由 main() 建好
    try:
        calibrate_mono(paths, SPEC, min_regions=QUALITY["regions_total"] + 1)
        print("  [不达标] 门限抬到 6 个区域仍然通过 —— 判定没在跑")
        return [("抬高覆盖门限必须失败", False)]
    except MonoCalibError as exc:
        print(f"  按预期失败：{str(exc)[:70]}")
        adopted = calibrate_mono(
            paths, SPEC, min_regions=QUALITY["regions_total"] + 1,
            allow_unusable=True)
        data = adopted.to_dict()
        quality = data["quality"]
        return [
            ("抬高覆盖门限必须失败", True),
            ("用户采用的单目结果保留原始告警且可用",
             data["usable"] is True and quality["user_adopted"] is True
             and quality["forced_unusable"] is False
             and bool(quality["original_verdict"]) and bool(quality["warnings"])),
        ]


def test_fx_gate(tmp: Path) -> list[tuple[str, bool]]:
    """焦距判据：**同一姿态平移**必须被拒，且拒它的只能是这一条。

    三重断言，缺一条这个判据就是"看起来在跑"：
    ① 退化数据默认必须抛 ``MonoCalibError``，且消息里出现"焦距不稳定"
       （错误信息必须点真实原因 —— 旧文案说"图糊、板太小或角点检错"，
       而这三条在实测里**都不成立**）；
    ② 把 ``fx_spread_max`` 调到 99（等于关掉这条判据）后，同一组数据必须
       **通过**：这证明拒它的既不是 RMS、也不是覆盖、也不是视角数 —— 是这一条；
    ③ 门限本身自洽（警告 < 否决、单位量纲不写错）。②③ 是**反向自证**：
       没有它们，①的"通过/拒绝"可能只是判定被短路了。
    """
    print("----- 5. 焦距判据：同一姿态平移必须被拒 -----")
    paths = _render(tmp / "flat", 12, poses=_planar_translation_poses())
    checks: list[tuple[str, bool]] = []

    # ① 必须拒，且说得出真实原因
    try:
        bad = calibrate_mono(paths, SPEC)
        print(f"  [不达标] 同一姿态平移竟然通过：fx={bad.fx:.0f}"
              f"（真值 {K_TRUE[0, 0]:.0f}），RMS {bad.rms_px:.3f}")
        checks.append(("同一姿态平移必须报「焦距不稳定」", False))
    except MonoCalibError as exc:
        msg = str(exc)
        print("  按预期报错：" + msg.splitlines()[0])
        checks.append(("同一姿态平移必须报「焦距不稳定」", "焦距不稳定" in msg))

    # ② 关掉这条判据后必须通过（否则①的拒绝可能来自别的原因）
    try:
        loose = calibrate_mono(paths, SPEC, fx_spread_max=99.0)
        print(f"  关掉判据后：通过 fx={loose.fx:.0f} RMS={loose.rms_px:.3f} "
              f"spread={loose.fx_spread:.1%} 覆盖={loose.pose_coverage.get('count')}/5")
        sole = (loose.rms_px <= QUALITY["rms_px_max"]
                and loose.pose_coverage.get("count", 0) >= QUALITY["min_regions"]
                and loose.views >= QUALITY["min_views"]
                and loose.fx_spread > QUALITY["fx_spread_max"])
        checks.append(("关掉 fx 判据后同一组通过（拒它的只有这一条）", sole))
    except MonoCalibError as exc:
        print(f"  [不达标] 关掉 fx 判据仍被拒：{str(exc).splitlines()[0]}")
        checks.append(("关掉 fx 判据后同一组通过（拒它的只有这一条）", False))

    # ③ 门限自洽。**不能写 fx_spread_max > rms_px_max**：两者量纲不同
    #    （0.08 是"8% 的比例"，0.8 是"0.8 像素"），8% > 0.8 px 没有意义。
    #    真正会写错的是"把 8% 写成 8（而不是 0.08）"，所以查量纲与档位顺序。
    fx_warn = float(QUALITY["fx_spread_warn"])
    fx_max = float(QUALITY["fx_spread_max"])
    rms_warn = float(QUALITY["rms_px_warn"])
    rms_max = float(QUALITY["rms_px_max"])
    order_ok = 0 < rms_warn < rms_max and 0 < fx_warn < fx_max
    unit_ok = (0.0 < fx_max < 1.0) and (0.1 < rms_max < 5.0)
    print(f"  门限：RMS 警告 {rms_warn} < 否决 {rms_max} px；"
          f"fx 警告 {fx_warn:.0%} < 否决 {fx_max:.0%}；fx 用小数、RMS 用像素")
    checks.append(("门限档位有序（警告 < 否决，两条各自）", order_ok))
    checks.append(("门限量纲正确（fx 是 0~1 小数，RMS 是 px）", unit_ok))
    return checks


def _copy_session(d: Path, srcs: list[Path], start_ms: int, count: int) -> list[Path]:
    """把 ``srcs`` 前 ``count`` 张复制成"另一次采集"的文件名（时间戳每张 +2 s）。

    只碰文件名、不重新渲染：会话切分只依赖 **文件名里的毫秒时间戳**，这条测试
    要验的正是那个解析，而不是再跑一遍 15 张全分辨率的检测（那要 5 s/次）。
    """
    out: list[Path] = []
    for i in range(count):
        p = d / f"shot_{i + 1:02d}_{start_ms + i * 2000}.png"
        shutil.copyfile(srcs[i], p)
        out.append(p)
    return out


def test_session_guard(tmp: Path) -> list[tuple[str, bool]]:
    """多会话守卫：混了多次采集的目录必须拒，``--session`` 能挑出一次。

    为什么必须有（2026-10-29 实测）：``outputs/mono_calib_frames`` 里实际躺着
    4 次采集、跨两天。60 张混标 → fx=1369、留一法只飘 **1.8%**（"看起来很稳"），
    而分批真实值是 1268/1268/1380/1388，**同一台机器上差 15%**。混标的"稳"是把
    4 组不同位姿平均出来的假象 —— 用户下次点"开始标定"就会踩到它。

    用例设计：3 组时间戳相隔 10 min（> 阈值 60 s），各 12/10/9 张，图**内容**复用
    同一批合成棋盘（会话判定只看时间戳）。第 ⑤ 条是反向自证：把阈值调到 1e9
    （等于关掉守卫）后同一目录不该再被切分 —— 否则前面"被拒"可能来自别的原因。
    """
    print("----- 6. 多会话守卫 -----")
    src_dir = tmp / "sess_src"
    src_dir.mkdir(exist_ok=True)             # _render 不建目录（调用方负责）
    src = _render(src_dir, 12)
    d = tmp / "sess_mix"
    d.mkdir(exist_ok=True)
    t0 = 1793272790000                      # 任取一个 13 位毫秒时间戳作基准
    a = _copy_session(d, src, t0, 12)
    b = _copy_session(d, src, t0 + 600_000, 10)          # +10 min
    c = _copy_session(d, src, t0 + 1_200_000, 9)         # +20 min
    everything = a + b + c
    checks: list[tuple[str, bool]] = []

    def _pick(want):
        """选一次采集；选不出来返回 None（**不抛** —— 守卫被关掉时这条要能红，
        而不是把整个自测炸成 traceback）。"""
        try:
            return mc._pick_session(everything, want)
        except MonoCalibError as exc:
            print(f"    选会话失败：{str(exc).splitlines()[0]}")
            return None

    # ① 默认必须拒，且消息里说清"3 次采集"
    try:
        calibrate_mono(everything, SPEC)
        print("  [不达标] 3 次采集混在一起竟然标定成功")
        checks.append(("3 次采集必须被拒", False))
    except MonoCalibError as exc:
        msg = str(exc)
        print("  按预期报错：" + msg.splitlines()[0])
        for line in msg.splitlines()[1:3]:
            print("    " + line)
        checks.append(("3 次采集必须被拒（消息含『3 次采集』）", "3 次采集" in msg))

    # ② --session last：选出最后一组的 9 张（先查选了哪些，再查真标出来的视角数）
    picked = _pick("last")
    same = picked is not None and [p.name for p in picked] == [p.name for p in c]
    try:
        last = calibrate_mono(everything, SPEC, session="last")
        print(f"  --session last：选中 {len(picked or [])} 张，标出 {last.views} 个视角")
        checks.append(("--session last 只算最后一次采集", same and last.views == 9))
    except MonoCalibError as exc:
        print(f"  [不达标] --session last 被拒：{str(exc).splitlines()[0]}")
        checks.append(("--session last 只算最后一次采集", False))

    # ③ 按起始时间选**中间**那组（10 张）——用路径比对，比只看 views 更硬
    sid = session_id(t0 + 600_000)
    picked_mid = _pick(sid)
    mid_ok = picked_mid is not None and [p.name for p in picked_mid] == \
        [p.name for p in b]
    print(f"  --session {sid}：选中 {len(picked_mid or [])} 张（中间那组 10 张）")
    checks.append((f"--session {sid} 选中中间那次采集", mid_ok))

    # ④ 单会话目录（10 张、跨度 18 s）不该要人指定
    try:
        one = calibrate_mono(b, SPEC)
        print(f"  单会话目录：{one.views} 个视角，直接标定成功")
        checks.append(("单会话目录自动通过（不用 --session）", one.views == 10))
    except MonoCalibError as exc:
        print(f"  [不达标] 单会话目录被拒：{str(exc).splitlines()[0]}")
        checks.append(("单会话目录自动通过（不用 --session）", False))

    # ⑤ 反向自证：阈值调到 1e9（= 关掉守卫）后，同一目录不该再被切分
    old = mc.SESSION_GAP_S
    mc.SESSION_GAP_S = 1e9
    try:
        loose = mc._pick_session(everything, None)
        print(f"  关掉守卫（阈值 1e9）：一次选中 {len(loose)} 张（= 3 组全混）")
        checks.append(("关掉守卫后不再切分（拒它的是守卫）", len(loose) == len(everything)))
    finally:
        mc.SESSION_GAP_S = old
    return checks


# --------------------------------------------------------------------------- #
# 7. ROI 内参裁剪：主点精确平移（calib/subgrid_axial.crop_intrinsics_roi）
# --------------------------------------------------------------------------- #
def test_crop_intrinsics_roi() -> list[tuple[str, bool]]:
    """ROI 裁剪后内参的精确变换：``fx/fy/D`` 一字不动，``cx/cy`` 精确减去偏移。

    为什么这条值得单独测：``dist`` 定义在**归一化**坐标上（``x_d = x_u·(1+k1r²…)``），
    像素坐标只是 ``K·[x_d, y_d, 1]``，所以裁剪只能平移主点。而这一步错的时候
    **画面完全正常** —— 只是所有射线整体偏了 ``(ox, oy)`` 像素，三角测量会稳定
    地偏一个固定量。所以判据必须对"精确值"而不是近似值，并且越界必须报错。
    """
    print("----- 7. ROI 内参裁剪：主点精确平移 -----")
    K = np.array([[610.0, 0.0, 360.0], [0.0, 612.0, 270.0], [0.0, 0.0, 1.0]])
    D = np.array([-0.10, 0.02, 0.001, -0.002, 0.0])
    checks: list[tuple[str, bool]] = []

    # ① 720x540 -> 720x300 居中裁剪：oy = (540-300)//2 = 120
    K_new, D_new, (ox, oy) = crop_intrinsics_roi(K, D, (720, 540), (720, 300))
    print(f"  居中裁剪 720x540 -> 720x300：offset=({ox}, {oy})，"
          f"cy {K[1, 2]:.1f} -> {K_new[1, 2]:.1f}")
    checks.append(("居中裁剪 offset == (0, 120)", (ox, oy) == (0, 120)))
    checks.append(("cy 精确减 120", K_new[1, 2] == K[1, 2] - 120.0))
    checks.append(("fx / fy / cx 不变（只动 cy）",
                   K_new[0, 0] == K[0, 0] and K_new[1, 1] == K[1, 1]
                   and K_new[0, 2] == K[0, 2]))
    checks.append(("D 一字不动", np.array_equal(D_new, D)))
    checks.append(("返回的是副本（改它不影响入参）",
                   D_new is not D and not np.shares_memory(D_new, D)))

    # ② 显式偏移：offset_x=10, offset_y=20 必须精确平移 cx/cy
    K_off, _D_off, (ox2, oy2) = crop_intrinsics_roi(
        K, D, (720, 540), (700, 500), offset_x=10, offset_y=20)
    print(f"  显式 offset=({ox2}, {oy2})：cx {K[0, 2]:.1f} -> {K_off[0, 2]:.1f}，"
          f"cy {K[1, 2]:.1f} -> {K_off[1, 2]:.1f}")
    checks.append(("显式 offset 精确平移 cx / cy",
                   (ox2, oy2) == (10, 20)
                   and K_off[0, 2] == K[0, 2] - 10.0
                   and K_off[1, 2] == K[1, 2] - 20.0))

    # ③ 越界必须报错（两类各一），且报错信息要带具体数字
    bad = [
        ("dst_w > src_w", lambda: crop_intrinsics_roi(K, D, (720, 540), (800, 540))),
        ("offset_y + dst_h > src_h",
         lambda: crop_intrinsics_roi(K, D, (720, 540), (720, 400), offset_y=200)),
    ]
    for label, fn in bad:
        try:
            fn()
            print(f"  [不达标] 越界 ROI（{label}）竟然没报错")
            checks.append((f"越界 ROI 抛 ValueError（{label}）", False))
        except ValueError as exc:
            print(f"  越界按预期报错（{label}）：{str(exc)[:60]}")
            checks.append((f"越界 ROI 抛 ValueError（{label}）", "720" in str(exc)))
    return checks


# --------------------------------------------------------------------------- #
# 8. 满屏无白边棋盘 + ΔZ 轴向内参（calib/subgrid_axial）
# --------------------------------------------------------------------------- #
SUB_W, SUB_H = 720, 540
SUB_F = 610.0
SUB_CX, SUB_CY = 360.0, 270.0
SUB_K1 = -0.10
SUB_L_MM = 15.0
SUB_ZN_MM, SUB_ZF_MM = 300.0, 400.0


def _render_edge_to_edge(z_mm: float, ss: int = 3) -> np.ndarray:
    """渲染一张**棋盘铺满整个画幅、四边没有白边**的合成图（已知 K/D）。

    做法与"贴一张板"相反：对每个超采样像素先 ``undistortPoints`` 得到归一化
    坐标，乘 ``Z`` 落到物平面上，再按 ``floor(X/L)+floor(Y/L)`` 的奇偶上色。
    于是画面里**每个格子都完整**、没有任何留白 —— 这正是
    ``findChessboardCornersSB`` 必然拒检的形态（它靠外圈背景定位角点序列）。

    超采样后 ``INTER_AREA`` 缩小是必需的：不抗锯齿的硬边会让 ``cornerSubPix``
    的亚像素精度退化（实测 ss=2 时 RMS 0.21 px，ss=3 时 0.16 px）。
    """
    K = np.array([[SUB_F, 0.0, SUB_CX], [0.0, SUB_F, SUB_CY], [0.0, 0.0, 1.0]])
    D = np.array([SUB_K1, 0.0, 0.0, 0.0, 0.0])
    ys, xs = np.mgrid[0:SUB_H * ss, 0:SUB_W * ss]
    pts = np.empty((xs.size, 1, 2), np.float32)
    pts[:, 0, 0] = ((xs + 0.5) / ss - 0.5).ravel()
    pts[:, 0, 1] = ((ys + 0.5) / ss - 0.5).ravel()
    und = cv2.undistortPoints(pts, K, D).reshape(-1, 2)
    idx = (np.floor(und[:, 0] * z_mm / SUB_L_MM).astype(np.int64)
           + np.floor(und[:, 1] * z_mm / SUB_L_MM).astype(np.int64))
    board = ((idx & 1).astype(np.uint8) * 255).reshape(SUB_H * ss, SUB_W * ss)
    return cv2.resize(board, (SUB_W, SUB_H), interpolation=cv2.INTER_AREA)


def _raises_value_error(fn) -> tuple[bool, str]:
    """跑 ``fn``，返回 (是否抛 ValueError, 错误文本)。"""
    try:
        fn()
    except ValueError as exc:
        return True, str(exc)
    return False, ""


def test_subgrid_axial() -> list[tuple[str, bool]]:
    """满屏无白边棋盘：亚像素格网 + ΔZ 轴向双图**合成真值回收**。

    真值 ``fx=fy=610, cx=360, cy=270, k1=-0.10, L=15 mm, Z=300→400 mm``。
    判据全是"离真值有多远"，不是"能不能跑完" —— 这个模块的算法在真机上
    已实测 RMS 0.097–0.100 px / ΔZ 误差 0.15 mm（见模块文档），合成图上
    要求 RMS < 0.35 px 是很宽松的上界。

    另测 4 条输入校验（``pairs`` 空 / ``square_mm<=0`` / ``delta_z_mm<=0`` /
    尺寸不一致）：这四项都是**物理量不成立**，必须明确报错，不许硬算一个数。
    """
    print("----- 8. 满屏无白边棋盘 + ΔZ 轴向内参（合成真值）-----")
    checks: list[tuple[str, bool]] = []

    near = _render_edge_to_edge(SUB_ZN_MM)
    far = _render_edge_to_edge(SUB_ZF_MM)

    ij, uv = detect_saddle_lattice(near)
    # Stage 11：v4 融合鞍点峰值 + v3 格网 BFS 必须与"同时禁用两条原生路径"
    # 的纯 Python/OpenCV 兜底一致；无 DLL 的机器走透明回退，本项跳过但
    # 不影响其余判据。
    from sphere_tracker import _native_core as _nc
    if _nc.available():
        checks.append(("_native_core.version() >= 5（v5 混合分流 + v3 格网 BFS 已加载）",
                       _nc.version() >= 5))
        _orig_peaks = _nc.saddle_hessian_peaks
        _orig_nms = _nc.saddle_nms_peaks
        _orig_bfs = _nc.lattice_bfs_grow
        try:
            _nc.saddle_hessian_peaks = lambda *_a, **_k: None
            _nc.saddle_nms_peaks = lambda *_a, **_k: None
            _nc.lattice_bfs_grow = lambda *_a, **_k: None
            ij_fb, uv_fb = detect_saddle_lattice(near)
        finally:
            _nc.saddle_hessian_peaks = _orig_peaks
            _nc.saddle_nms_peaks = _orig_nms
            _nc.lattice_bfs_grow = _orig_bfs
        checks.append(("v5 原生峰值（融合/NMS）+ v3 BFS 与全 Python/OpenCV 兜底："
                       "角点与格网逐位一致",
                       bool(np.array_equal(ij, ij_fb) and np.array_equal(uv, uv_fb))))

        # v4 单算子本身：正响应全无（纯平图）必须返回 -3 而不是崩溃或乱报。
        flat = np.full((64, 64), 128, dtype=np.uint8)
        rc_flat = _nc.saddle_hessian_peaks(flat, 2.0, 8, 3)
        checks.append(("v4 saddle_hessian_peaks 对全平图返回 None（-3）", rc_flat is None))

        # ---- Stage 12：v5 saddle_nms_peaks 与纯 OpenCV NMS 逐位一致 ----------
        def _saddle_response(gray_img: np.ndarray, sigma: float) -> np.ndarray:
            gf = gray_img.astype(np.float64)
            gf = (gf - gf.mean()) / (gf.std() + 1e-6)
            sm = cv2.GaussianBlur(gf, (0, 0), sigma)
            ixx = cv2.Sobel(sm, cv2.CV_64F, 2, 0, ksize=3)
            iyy = cv2.Sobel(sm, cv2.CV_64F, 0, 2, ksize=3)
            ixy = cv2.Sobel(sm, cv2.CV_64F, 1, 1, ksize=3)
            return ixy * ixy - ixx * iyy

        def _opencv_nms(saddle: np.ndarray, margin: int,
                        nms_r: int) -> np.ndarray | None:
            s = saddle.copy()
            s[:margin, :] = 0
            s[-margin:, :] = 0
            s[:, :margin] = 0
            s[:, -margin:] = 0
            dil = cv2.dilate(s, np.ones((2 * nms_r + 1, 2 * nms_r + 1), np.uint8))
            positive = s[s > 0]
            if positive.size == 0:
                return None
            thresh = float(np.percentile(positive, 85)) * 0.25
            ys, xs = np.where((s == dil) & (s > thresh))
            return np.stack([xs, ys], axis=1).astype(np.float32)

        # 720×540 小核：Rust O(N) NMS 与 OpenCV dilate+percentile 一致。
        s_small = _saddle_response(near, 3.0)
        nms_native_small = _nc.saddle_nms_peaks(s_small, 16, 12)
        nms_cv_small = _opencv_nms(s_small, 16, 12)
        checks.append(("v5 saddle_nms_peaks 与纯 OpenCV NMS 一致（720×540 小核）",
                       nms_native_small is not None and nms_cv_small is not None
                       and np.array_equal(nms_native_small, nms_cv_small)))

        # 1280×720 大画幅 / 大核（sigma=5.5、margin=24、nms_r=18）：
        # 这是 detect_saddle_lattice 走"OpenCV SIMD Hessian + Rust O(N) NMS"
        # 混合分流的那一段，必须逐位一致，否则大分辨率会静默改角点。
        yy, xx = np.mgrid[0:720, 0:1280]
        big = (((xx // 40) + (yy // 40)) % 2).astype(np.uint8) * 255
        s_big = _saddle_response(big, 5.5)
        nms_native_big = _nc.saddle_nms_peaks(s_big, 24, 18)
        nms_cv_big = _opencv_nms(s_big, 24, 18)
        checks.append(("v5 混合路径 1280×720 大核：Rust NMS 与 OpenCV NMS 逐位一致",
                       nms_native_big is not None and nms_cv_big is not None
                       and len(nms_native_big) > 25
                       and np.array_equal(nms_native_big, nms_cv_big)))

        # 无正响应 -> -3（Python 桥接返回 None）。
        flat_saddle = np.zeros((64, 64), dtype=np.float64)
        checks.append(("v5 saddle_nms_peaks 对全零响应返回 None（-3）",
                       _nc.saddle_nms_peaks(flat_saddle, 8, 3) is None))
    cols = int(ij[:, 0].max() - ij[:, 0].min() + 1)
    rows = int(ij[:, 1].max() - ij[:, 1].min() + 1)
    print(f"  近图检出 {len(uv)} 个角点，格网 {cols}x{rows}"
          f"（uv 铺满 x[{uv[:, 0].min():.0f}, {uv[:, 0].max():.0f}]、"
          f"y[{uv[:, 1].min():.0f}, {uv[:, 1].max():.0f}]）")
    checks.append((f"满屏无白边也能检出 > 100 个角点（实测 {len(uv)}）", len(uv) > 100))
    checks.append(("格网是二维的（行、列都 ≥ 5）", cols >= 5 and rows >= 5))

    # 反向自证：SB 检测器对"没有白边"的板必须拒检 —— 这正是本模块存在的理由
    sb_ok, sb_corners = cv2.findChessboardCornersSB(near, (10, 10))
    print(f"  对照 findChessboardCornersSB(10x10) -> "
          f"{'检出' if sb_ok else '拒检'}（{0 if sb_corners is None else len(sb_corners)} 点）")
    checks.append(("对照：SB 检测器对满屏棋盘拒检（本模块的存在理由）", not sb_ok))

    res = solve_axial_pairs([(near, far)], square_mm=SUB_L_MM,
                            delta_z_mm=SUB_ZF_MM - SUB_ZN_MM)
    rel_fx = abs(res.fx - SUB_F) / SUB_F
    rel_fy = abs(res.fy - SUB_F) / SUB_F
    err_k1 = abs(float(res.dist[0]) - SUB_K1)
    dz_err = abs(res.dz_verify_mm[0] - (SUB_ZF_MM - SUB_ZN_MM))
    print(f"  fx = {res.fx:.3f} px（真值 {SUB_F:.0f}，相对误差 {rel_fx:.3%}）")
    print(f"  fy = {res.fy:.3f} px（相对误差 {rel_fy:.3%}）")
    print(f"  cx = {res.cx:.3f}、cy = {res.cy:.3f}（真值 {SUB_CX:.0f} / {SUB_CY:.0f}）")
    print(f"  k1 = {res.dist[0]:+.5f}、k2 = {res.dist[1]:+.5f}"
          f"（真值 {SUB_K1:+.2f} / 0，k1 绝对误差 {err_k1:.5f}）")
    print(f"  独立 solvePnP 复算 RMS = {res.rms_px:.4f} px；"
          f"ΔZ = {res.dz_verify_mm[0]:.3f} mm（真值 {SUB_ZF_MM - SUB_ZN_MM:.1f}，"
          f"误差 {dz_err:.3f}）")
    checks.append((f"fx 相对误差 < 1.5%（{rel_fx:.3%}）", rel_fx < 0.015))
    checks.append((f"fy 相对误差 < 1.5%（{rel_fy:.3%}）", rel_fy < 0.015))
    checks.append((f"k1 绝对误差 < 0.02（{err_k1:.5f}）", err_k1 < 0.02))
    checks.append((f"复算 RMS < 0.35 px（{res.rms_px:.4f}）", res.rms_px < 0.35))
    checks.append((f"独立复算 ΔZ 误差 < 2.0 mm（{dz_err:.3f}）", dz_err < 2.0))
    checks.append(("每张至少 100 个角点参与",
                   all(p["corners"] >= 100 for p in res.pnp_verify)))

    # ---- 输入校验：物理前提不成立必须报错，不许硬算 ----
    small = np.zeros((SUB_H // 2, SUB_W // 2), np.uint8)
    cases = [
        ("pairs 为空", lambda: solve_axial_pairs([], square_mm=SUB_L_MM,
                                                  delta_z_mm=100.0)),
        ("square_mm <= 0", lambda: solve_axial_pairs([(near, far)], square_mm=0.0,
                                                     delta_z_mm=100.0)),
        ("delta_z_mm <= 0", lambda: solve_axial_pairs([(near, far)], square_mm=SUB_L_MM,
                                                      delta_z_mm=0.0)),
        ("图像尺寸不一致", lambda: solve_axial_pairs([(near, small)], square_mm=SUB_L_MM,
                                                     delta_z_mm=100.0)),
    ]
    for label, fn in cases:
        raised, msg = _raises_value_error(fn)
        print(f"  {label} -> {'按预期报错' if raised else '[不达标] 没报错'}：{msg[:50]}")
        checks.append((f"输入校验：{label} 抛 ValueError", raised))
    return checks


def test_intrinsics_only_and_custom_mono_loader(tmp: Path) -> list[tuple[str, bool]]:
    """9. intrinsics_only 护栏 + 自定义单目内参切换加载 + ROI 衍生。"""
    print("\n----- 9. intrinsics_only 护栏与自定义单目内参加载 -----")
    checks: list[tuple[str, bool]] = []
    import json
    from calib.mono_calib import derive_roi_mono, load_mono
    from calib.params import StereoRig
    from apps._gui_app import AppState

    # 9a. load_mono 双格式兼容 + derive_roi_mono
    mono_p = tmp / "custom_mono.json"
    mono_p.write_text(json.dumps({
        "fx": 609.0, "fy": 609.0, "cx": 358.5, "cy": 268.5,
        "dist": [-0.1, 0.09, 0.0, 0.0, 0.0],
        "image_size": [720, 540], "camera": "left", "usable": True,
    }), encoding="utf-8")
    loaded = load_mono(mono_p)
    checks.append(("load_mono 归一化 dist -> 扁平 k1..k3 且保留 dist",
                   abs(loaded["k1"] - (-0.1)) < 1e-9 and len(loaded["dist"]) == 5))
    roi = derive_roi_mono(loaded, (720, 300))
    checks.append(("derive_roi_mono 720x540->720x300 精确平移 cy-120",
                   abs(roi["cy"] - 148.5) < 1e-9 and roi["image_size"] == [720, 300]))

    # 9b. AppState.set_mono_calib_path 切换自定义内参文件
    st = AppState()
    st.set_mono_calib_path(mono_p)
    checks.append(("AppState.set_mono_calib_path 切换后读出新 fx/image_size",
                   st.mono is not None and abs(st.mono["fx"] - 609.0) < 1e-6
                   and st.mono["image_size"] == [720, 540]))

    # 9c. StereoRig.intrinsics_only 标记与 AppState 拦截
    base = tmp / "intr_only_rig"
    K = np.array([[609.0, 0.0, 360.0], [0.0, 609.0, 270.0], [0.0, 0.0, 1.0]])
    D = np.zeros(5)
    np.savez(str(base) + ".npz", K1=K, D1=D, K2=K, D2=D,
             R=np.eye(3), T=np.array([[-0.5], [0.0], [0.0]]),
             E=np.zeros((3, 3)), F=np.zeros((3, 3)),
             R1=np.eye(3), R2=np.eye(3),
             P1=np.hstack([K, np.zeros((3, 1))]), P2=np.hstack([K, np.zeros((3, 1))]),
             Q=np.eye(4), image_size=np.array([720, 540], dtype=np.int32))
    base.with_suffix(".json").write_text(json.dumps({
        "intrinsics_only": True, "image_size": [720, 540],
    }), encoding="utf-8")
    rig = StereoRig.load(str(base))
    checks.append(("StereoRig.load 正确读取 intrinsics_only=True",
                   getattr(rig, "intrinsics_only", False) is True))

    from types import SimpleNamespace
    st.rig = rig
    st.profile = SimpleNamespace(name="test", stereo_mode="parallel")
    ok_p, why_p = st.parallel_status()
    st.profile = SimpleNamespace(name="test", stereo_mode="angled")
    ok_a, why_a = st.angled_status()
    checks.append(("AppState.parallel_status 拦截 intrinsics_only",
                   (not ok_p) and ("仅含内参" in why_p)))
    checks.append(("AppState.angled_status 拦截 intrinsics_only",
                   (not ok_a) and ("仅含内参" in why_a)))
    return checks


# --------------------------------------------------------------------------- #
# Stage 2：相机硬失败 / 局部降级 / 混合留一 / 损坏视频 / RPC 契约
# --------------------------------------------------------------------------- #
# 局部降级用一套独立的真值：960×540，fx=fy=831.5，k1=-0.06，方格 50 mm。
# 为什么不用 1920×1080 / 25 mm：同样的格数下 960 图更快（单测 15 s vs 50 s），
# 但必须把方格从 25 放大到 50 mm，保证**像素节距仍是 ~48 px** —— 实测 25 mm
# 时节距只有 24 px，cornerSubPix 精度崩掉、RMS 14 px（2026-12-06）。
PART_W, PART_H = 960, 540
PART_F = 831.5
PART_K = np.array([[PART_F, 0.0, PART_W / 2], [0.0, PART_F, PART_H / 2],
                   [0.0, 0.0, 1.0]], np.float64)
PART_D = np.array([-0.06, 0.0, 0.0, 0.0, 0.0], np.float64)
PART_L = 50.0
PART_SPEC = BoardSpec(cols=COLS, rows=ROWS, square_mm=PART_L)
PART_SS = 3
PART_Z = 850.0
# 局部降级单测用 1920×1080 / 25 mm：实测这个组合下 SB 对铺满画幅的板确实拒检，
# 而 960×540 / 50 mm 时 SB 会在部分图上"找到"一个错误尺度的 8×5 子格（物体点
# 配错 → RMS 16 px）。所以两套配置各司其职：PART_* 供混合测试快速跑，EDGE_*
# 供"SB 必须拒检"这条反向自证 + 精度回收。
EDGE_W, EDGE_H = 1920, 1080
EDGE_F = 1663.0
EDGE_K = np.array([[EDGE_F, 0.0, EDGE_W / 2], [0.0, EDGE_F, EDGE_H / 2],
                   [0.0, 0.0, 1.0]], np.float64)
EDGE_D = np.array([-0.06, 0.0, 0.0, 0.0, 0.0], np.float64)
EDGE_L = 25.0
EDGE_SPEC = BoardSpec(cols=COLS, rows=ROWS, square_mm=EDGE_L)
EDGE_SS = 3
EDGE_Z = 850.0
PART_TARGETS = [(0.30, 0.30), (0.70, 0.30), (0.30, 0.70), (0.70, 0.70),
                (0.50, 0.50), (0.50, 0.30), (0.50, 0.70), (0.30, 0.50),
                (0.70, 0.50), (0.42, 0.42), (0.58, 0.58), (0.50, 0.38)]
PART_TILTS = [(28, 0), (-28, 0), (0, 28), (0, -28), (0, 0),
              (22, 22), (-22, -22), (22, -22), (-22, 22),
              (28, 10), (-20, 24), (15, -28)]


def _outer_3d_l(l_mm: float) -> np.ndarray:
    return np.array([[-l_mm, -l_mm, 0],
                     [COLS * l_mm, -l_mm, 0],
                     [COLS * l_mm, ROWS * l_mm, 0],
                     [-l_mm, ROWS * l_mm, 0]], np.float32)


def _part_pose(i: int) -> tuple[np.ndarray, float, float, float]:
    """第 i 个姿态：小角度倾斜 + 目标像素位置（不随机，保证可复现）。"""
    u, v = PART_TARGETS[i % len(PART_TARGETS)]
    tilt = PART_TILTS[i % len(PART_TILTS)]
    rvec = np.array([np.deg2rad(tilt[0]), np.deg2rad(tilt[1]), 0.0], np.float64)
    return rvec, PART_Z, u * PART_W, v * PART_H


_EDGE_RAY_CACHE: dict[tuple, np.ndarray] = {}


def _edge_ray_table(K: np.ndarray, D: np.ndarray, W: int, H: int,
                    ss: int) -> np.ndarray:
    """超采样像素 → 去畸变归一化射线 (N,2)，按 (K,D,W,H,ss) 缓存。

    16 张 EDGE 图共用同一套 K/D/画幅/超采样数：逐张重算 mgrid + undistortPoints
    约 1.3 s/张（实测 18.6M 点），而映射只依赖相机参数、与板姿态无关 ——
    缓存后与原逐张重算**逐位相同**。
    """
    key = (np.asarray(K, np.float64).tobytes(),
           np.asarray(D, np.float64).ravel().tobytes(),
           int(W), int(H), int(ss))
    hit = _EDGE_RAY_CACHE.get(key)
    if hit is not None:
        return hit
    ys, xs = np.mgrid[0:H * ss, 0:W * ss]
    pix = np.empty((xs.size, 1, 2), np.float32)
    pix[:, 0, 0] = ((xs + 0.5) / ss - 0.5).ravel()
    pix[:, 0, 1] = ((ys + 0.5) / ss - 0.5).ravel()
    und = cv2.undistortPoints(pix, K, D).reshape(-1, 2)
    if len(_EDGE_RAY_CACHE) >= 2:
        _EDGE_RAY_CACHE.pop(next(iter(_EDGE_RAY_CACHE)))
    _EDGE_RAY_CACHE[key] = und
    return und


def _render_edge_pose(rvec: np.ndarray, z_mm: float,
                      u_target: float, v_target: float, *,
                      W: int = PART_W, H: int = PART_H,
                      K: np.ndarray = PART_K, D: np.ndarray = PART_D,
                      L: float = PART_L, ss: int = PART_SS) -> np.ndarray:
    """铺满画幅、四边无白边的棋盘。

    对每个超采样像素先 ``undistortPoints`` 得到归一化射线，再用相机外参算出它
    与物平面 z=0 的交点，按 ``floor(X/L)+floor(Y/L)`` 上色 —— 画面里每个格子
    都完整，SB 靠外圈背景定位角点序列，对这种图必然拒检。
    """
    R, _ = cv2.Rodrigues(rvec)
    t = np.array([(u_target - W / 2) * z_mm / K[0, 0],
                  (v_target - H / 2) * z_mm / K[1, 1], z_mm], np.float64)
    und = _edge_ray_table(K, D, W, H, ss)
    xd, yd = und[:, 0], und[:, 1]
    a11 = R[0, 0] - xd * R[2, 0]
    a12 = R[0, 1] - xd * R[2, 1]
    a21 = R[1, 0] - yd * R[2, 0]
    a22 = R[1, 1] - yd * R[2, 1]
    b1 = xd * t[2] - t[0]
    b2 = yd * t[2] - t[1]
    det = a11 * a22 - a12 * a21
    X = (b1 * a22 - a12 * b2) / det
    Y = (a11 * b2 - b1 * a21) / det
    idx = (np.floor(X / L).astype(np.int64)
           + np.floor(Y / L).astype(np.int64))
    board = ((idx & 1).astype(np.uint8) * 255).reshape(H * ss, W * ss)
    return cv2.resize(board, (W, H), interpolation=cv2.INTER_AREA)


def _write_edge_images(out_dir: Path, n: int, *, prefix: str = "edge",
                       W: int = PART_W, H: int = PART_H,
                       K: np.ndarray = PART_K, D: np.ndarray = PART_D,
                       L: float = PART_L, ss: int = PART_SS,
                       z_mm: float = PART_Z) -> list[Path]:
    def _one(i: int) -> Path:
        rvec, _z, u, v = _part_pose(i)
        u, v = u * W / PART_W, v * H / PART_H   # 目标像素按当前画幅缩放
        img = _render_edge_pose(rvec, z_mm, u, v,
                                W=W, H=H, K=K, D=D, L=L, ss=ss)
        p = out_dir / f"{prefix}_{i:02d}.png"
        cv2.imwrite(str(p), img)
        return p

    # 预先建好共享射线表（线程内只读），之后各图独立渲染（NumPy 释放 GIL）；
    # pool.map 保序，生成的文件与串行循环逐位相同。
    _edge_ray_table(K, D, W, H, ss)
    if n <= 1:
        return [_one(i) for i in range(n)]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=min(4, n)) as pool:
        return list(pool.map(_one, range(n)))


def _write_full_images(out_dir: Path, n: int, *,
                       W: int = PART_W, H: int = PART_H,
                       K: np.ndarray = PART_K, D: np.ndarray = PART_D,
                       L: float = PART_L) -> list[Path]:
    """同一套真值下的**有白边整板**图（SB 能正常检出），供混合标定用。"""
    board = _board_image()                       # (ROWS+1)×(COLS+1) 格
    obj = _outer_3d_l(L)
    src = np.array([[0, 0], [board.shape[1], 0],
                    [board.shape[1], board.shape[0]], [0, board.shape[0]]],
                   np.float32)
    center_mm = np.array([(COLS - 1) * L / 2.0, (ROWS - 1) * L / 2.0, 0.0])
    paths: list[Path] = []
    for i in range(n):
        rvec, _z, u0, v0 = _part_pose(i)
        u, v = u0 * W / PART_W, v0 * H / PART_H
        R, _ = cv2.Rodrigues(rvec)
        for zz in (700.0, 780.0, 860.0, 950.0, 1050.0, 1160.0):
            cand = np.array([(u - K[0, 2]) * zz / K[0, 0],
                             (v - K[1, 2]) * zz / K[1, 1], zz]) - R @ center_mm
            pts = cv2.projectPoints(obj, rvec, cand, K, D)[0].reshape(4, 2)
            if (pts[:, 0].min() >= 12 and pts[:, 1].min() >= 12
                    and pts[:, 0].max() <= W - 12
                    and pts[:, 1].max() <= H - 12):
                break
        img_pts, _ = cv2.projectPoints(obj, rvec, cand, K, D)
        m = cv2.getPerspectiveTransform(src, img_pts.reshape(4, 2).astype(np.float32))
        canvas = np.full((H, W), 210, np.uint8)
        out = cv2.warpPerspective(board, m, (W, H), dst=canvas,
                                  borderMode=cv2.BORDER_TRANSPARENT)
        p = out_dir / f"full_{i:02d}.png"
        cv2.imwrite(str(p), out)
        paths.append(p)
    return paths


def test_missing_camera_role() -> list[tuple[str, bool]]:
    """10. ``record_mono.py --camera <不存在的角色>`` 必须硬失败，不静默切相机。"""
    print("\n----- 10. 显式相机不存在必须硬失败 -----")
    import contextlib
    import io
    from apps import record_mono

    checks: list[tuple[str, bool]] = []
    missing = "__selftest_missing_camera__"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = record_mono.main(["--camera", missing, "--no-preview",
                               "--duration", "0", "--countdown", "0"])
    msg = buf.getvalue()
    first = msg.strip().splitlines()[0] if msg.strip() else "(空)"
    print(f"  rc={rc}  首行={first[:90]}")
    checks.append(("缺失角色退出码非 0", rc != 0))
    checks.append(("报错点名角色且说明不可用",
                   missing in msg and "不可用" in msg))
    checks.append(("没有静默开始录制（没切到别的相机）", "[录制] 开始" not in msg))
    return checks


def test_partial_subgrid_degrade(tmp: Path) -> list[tuple[str, bool]]:
    """11. 满屏无白边多姿态 → 自动降级 partial_subgrid，回收 fx/fy/k1。"""
    print("\n----- 11. 满屏无白边多姿态 → 自动降级 partial_subgrid -----")
    from calib.board import detect_board

    checks: list[tuple[str, bool]] = []
    d = tmp / "partial"
    d.mkdir(exist_ok=True)
    paths = _write_edge_images(d, 10, prefix="big",
                               W=EDGE_W, H=EDGE_H, K=EDGE_K, D=EDGE_D,
                               L=EDGE_L, ss=EDGE_SS, z_mm=EDGE_Z)

    # 反向自证：SB 对这张图必须拒检 —— 否则"降级"根本没被触发，测了个寂寞
    g = cv2.imread(str(paths[0]), cv2.IMREAD_GRAYSCALE)
    obs = detect_board(g, EDGE_SPEC)
    checks.append(("对照：SB 对满屏无白边棋盘拒检", not obs.found))

    try:
        c = calibrate_mono(paths, EDGE_SPEC, min_regions=1)
    except MonoCalibError as exc:
        print(f"  [不达标] 标定失败：{str(exc)[:260]}")
        return checks + [("降级后能标定成功", False)]

    rel_fx = abs(c.fx - EDGE_F) / EDGE_F
    rel_fy = abs(c.fy - EDGE_F) / EDGE_F
    err_k1 = abs(c.k1 - EDGE_D[0])
    print(f"  fx={c.fx:.2f} fy={c.fy:.2f} k1={c.k1:+.5f} "
          f"rms={c.rms_px:.3f} views={c.views}")
    print(f"  detectors={c.detectors}")
    print(f"  note={c.detector_note}")
    checks.append(("自动降级标记为 partial_subgrid",
                   c.detectors.get("partial_subgrid", 0) > 0))
    checks.append(("报告写明降级提示", "partial_subgrid" in c.detector_note))
    checks.append(("fx 相对误差 ≤ 1%", rel_fx <= 0.01))
    checks.append(("fy 相对误差 ≤ 1%", rel_fy <= 0.01))
    checks.append(("k1 绝对误差 ≤ 0.01", err_k1 <= 0.01))
    checks.append(("RMS ≤ 0.5 px", c.rms_px <= 0.5))
    checks.append(("有效视角 ≥ 8", c.views >= QUALITY["min_views"]))

    # ---- 可复现性（2026-12-15）--------------------------------------------
    # ① 局部鞍点格网必须逐位可复现（BFS/原生峰值/KDTree 都不能有随机顺序）。
    ij1, uv1 = detect_saddle_lattice(g)
    ij2, uv2 = detect_saddle_lattice(g)
    checks.append(("局部鞍点格网连续两次逐位相同",
                   bool(np.array_equal(ij1, ij2) and np.array_equal(uv1, uv2))))
    # ② 同一条 partial 路径再标定一次，结果必须与第一次**逐位相同**。
    # 这里把 SB 显式钉成"未检出"（这些满屏无白边图本来就该拒检）——只重跑
    # 局部格网 + 求解，避免再花 15 s 跑一遍全分辨率 SB。OpenCV 的标定内核
    # 内部是 parallel_for 归约，不压成单线程时连续两次会差 1e-13（fx / rms
    # 末位），本判据守的正是 `mono_calib._deterministic_opencv()`。
    import calib.mono_calib as mc_mod
    from calib.board import BoardObservation
    real_detect = mc_mod.detect_board
    mc_mod.detect_board = lambda *_a, **_k: BoardObservation()
    try:
        c2 = calibrate_mono(paths, EDGE_SPEC, min_regions=1)
    finally:
        mc_mod.detect_board = real_detect
    checks.append(("重复标定逐位一致（fx/fy/rms/k1/per_view_rms）",
                   repr(c.fx) == repr(c2.fx)
                   and repr(c.fy) == repr(c2.fy)
                   and repr(c.rms_px) == repr(c2.rms_px)
                   and c.k1 == c2.k1
                   and c.per_view_rms == c2.per_view_rms
                   and c.detectors == c2.detectors))
    return checks


def test_mixed_board_and_loo(tmp: Path) -> list[tuple[str, bool]]:
    """12. 混合整板 + 局部单目标定，留一法稳定，存读往返保留 detectors。"""
    print("\n----- 12. 混合整板+局部 + 留一法稳定性 -----")
    checks: list[tuple[str, bool]] = []
    d = tmp / "mixed"
    d.mkdir(exist_ok=True)
    # 与降级测试同一套 1920 真值：960/50 那套 SB 会间歇性误检 8×5 子格，
    # 混合时一旦误检就配错物体点（RMS 4~16 px），测的是渲染噪声不是降级逻辑。
    paths = (_write_full_images(d, 6, W=EDGE_W, H=EDGE_H, K=EDGE_K,
                                D=EDGE_D, L=EDGE_L)
             + _write_edge_images(d, 6, W=EDGE_W, H=EDGE_H, K=EDGE_K,
                                  D=EDGE_D, L=EDGE_L, ss=EDGE_SS, z_mm=EDGE_Z))
    try:
        c = calibrate_mono(paths, EDGE_SPEC, min_regions=1)
    except MonoCalibError as exc:
        print(f"  [不达标] 混合标定失败：{str(exc)[:260]}")
        return [("混合标定成功", False)]

    print(f"  detectors={c.detectors}  fx={c.fx:.2f} fy={c.fy:.2f} "
          f"k1={c.k1:+.5f} spread={c.fx_spread:.3%}")
    has_full = any(k != "partial_subgrid" for k in c.detectors)
    has_partial = c.detectors.get("partial_subgrid", 0) > 0
    checks.append(("整板与局部都被记录", has_full and has_partial))
    checks.append(("fx 相对误差 ≤ 1.5%", abs(c.fx - EDGE_F) / EDGE_F <= 0.015))
    checks.append(("fy 相对误差 ≤ 1.5%", abs(c.fy - EDGE_F) / EDGE_F <= 0.015))
    checks.append(("k1 绝对误差 ≤ 0.02", abs(c.k1 - EDGE_D[0]) <= 0.02))
    checks.append(("留一法 fx 极差在否决档内",
                   0.0 <= c.fx_spread <= QUALITY["fx_spread_max"]))
    f = d / "mixed.json"
    save_mono(c, f)
    back = load_mono(f)
    checks.append(("存读往返保留 detectors 与降级提示",
                   back is not None and back.detectors == c.detectors
                   and back.detector_note == c.detector_note))
    return checks


def test_damaged_video_release(tmp: Path) -> list[tuple[str, bool]]:
    """13. VideoWriter 打不开 / 相机读抛异常 → 两者都 release，报错清晰。"""
    print("\n----- 13. 损坏视频 / 异常路径资源释放 -----")
    import contextlib
    import io

    import sphere_tracker.sources as sources
    from apps import record_mono

    class _Info:
        width, height, fps, backend = 640, 480, 30.0, "selftest"

    class _Src:
        def __init__(self, raise_on_read: bool = False):
            self.info = _Info()
            self.index = "selftest"
            self.released = False
            self._raise = raise_on_read

        def read(self):
            if self._raise:
                raise RuntimeError("模拟相机读失败")
            return True, np.zeros((480, 640, 3), np.uint8), 0.0

        def release(self):
            self.released = True

    class _Writer:
        def __init__(self, opened: bool = True):
            self._opened = opened
            self.released = False

        def isOpened(self):
            return self._opened

        def write(self, frame):
            pass

        def release(self):
            self.released = True

    checks: list[tuple[str, bool]] = []
    orig_open = sources.open_camera_arg
    orig_vw = cv2.VideoWriter
    orig_wm = record_mono.WindowManager
    try:
        # ① VideoWriter 打不开：src 必须被 release，且明确报错
        src, bad = _Src(), _Writer(False)
        sources.open_camera_arg = lambda *a, **k: src
        cv2.VideoWriter = lambda *a, **k: bad
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = record_mono.main(["--no-preview", "--out", str(tmp / "bad.mp4")])
        msg = buf.getvalue()
        print(f"  ① writer 打不开：rc={rc} src.release={src.released}")
        checks.append(("编码器打不开返回非 0", rc != 0))
        checks.append(("编码器打不开仍释放相机", src.released))
        checks.append(("编码器打不开报错清晰",
                       "编码器" in msg and "打不开" in msg))

        # ② 相机读抛异常：finally 仍释放 writer 与 src（异常再往外抛）
        src2, good = _Src(True), _Writer(True)
        sources.open_camera_arg = lambda *a, **k: src2
        cv2.VideoWriter = lambda *a, **k: good
        record_mono.WindowManager = lambda: object()
        raised = False
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                record_mono.main(["--no-preview", "--out", str(tmp / "crash.mp4"),
                                  "--countdown", "0.1"])
        except RuntimeError:
            raised = True
        print(f"  ② 读帧异常：异常外抛={raised} writer.release={good.released} "
              f"src.release={src2.released}")
        checks.append(("读帧异常仍释放 writer", good.released))
        checks.append(("读帧异常仍释放相机", src2.released))
    finally:
        sources.open_camera_arg = orig_open
        cv2.VideoWriter = orig_vw
        record_mono.WindowManager = orig_wm
    return checks


def test_daemon_rpc_contract() -> list[tuple[str, bool]]:
    """14. Electron ↔ daemon 单目 RPC 字段一致（diameter_mm / image_dir）。"""
    print("\n----- 14. Electron ↔ daemon 单目 RPC 契约 -----")
    checks: list[tuple[str, bool]] = []
    from apps.bridge.daemon_v1 import RPC_METHODS
    from apps.daemon.server import _rpc_mono_error_budget

    r = _rpc_mono_error_budget({"diameter_mm": 40.0, "fx_px": 1000.0,
                                "distance_m": 1.5})
    checks.append(("mono.error_budget 接受 Electron 的 diameter_mm",
                   isinstance(r.get("sigma_z_total_mm"), float)
                   and r["sigma_z_total_mm"] > 0))
    old = _rpc_mono_error_budget({"ball_diameter_mm": 40.0, "fx_px": 1000.0,
                                  "distance_m": 1.5})
    checks.append(("旧别名 ball_diameter_mm 仍兼容",
                   abs(r["sigma_z_total_mm"] - old["sigma_z_total_mm"]) < 1e-9))
    p = RPC_METHODS["calib.mono.start"]["params"]
    checks.append(("calib.mono.start 声明 image_dir/role/cols/rows",
                   all(k in p for k in ("image_dir", "role", "cols", "rows"))))
    p2 = RPC_METHODS["mono.error_budget"]["params"]
    checks.append(("mono.error_budget 声明 diameter_mm", "diameter_mm" in p2))
    return checks


def test_board_parameters_and_opening(tmp: Path) -> list[tuple[str, bool]]:
    """Board dimensions, metric scale, CLI guard and prompt placeholder."""
    import json
    from apps import calibrate_mono as cli
    from apps.tools import capture_board as cb
    from calib.board import detect_board

    gray = _board_image()
    good = BoardSpec(cols=8, rows=5, square_mm=25)
    wrong = BoardSpec(cols=9, rows=6, square_mm=25)
    checks = [
        ("板尺寸控制检测", detect_board(gray, good).found and
         not detect_board(gray, wrong).found),
        ("方格边长线性控制物点", np.allclose(
            BoardSpec(cols=8, rows=5, square_mm=50).object_points(),
            good.object_points() * 2)),
    ]
    d = tmp / "board_guard"
    d.mkdir()
    (d / "_capture.json").write_text(json.dumps({"board": {
        "cols": 8, "rows": 5, "square_mm": 25}}), encoding="utf-8")
    checks.append(("单目采集边车拒绝错方格", cli.main([
        "--dir", str(d), "--square", "50"]) == 2))
    class FakeWindows:
        def __init__(self):
            self.images = []
        def show(self, name, image):
            self.images.append((name, image.copy()))
    fake = FakeWindows()
    old_wait = cb.cv2.waitKey
    cb.cv2.waitKey = lambda _ms: -1
    try:
        cb._show_opening_window(fake, cb.VIEW_SINGLE)
    finally:
        cb.cv2.waitKey = old_wait
    checks.append(("开相机前立即显示占位画面", len(fake.images) == 1 and
                   fake.images[0][1].shape == (360, 640, 3)))
    return checks


def test_capture_gate_parameters() -> list[tuple[str, bool]]:
    """Exercise real board detection and both capture thresholds."""
    from apps.tools.capture_board import gate_frame
    from apps import _actions
    argv = _actions.calibrate_mono(frames_dir="frames", cols="8", rows="5",
                                   square="25", wide_angle=True,
                                   fix_principal_point=True)
    sharp = _board_image()
    blur = cv2.GaussianBlur(sharp, (21, 21), 0)
    observed, _, _, _, corners = gate_frame(blur, SPEC, None, 10.0, 200.0)
    assert observed.found and corners is not None
    shifted = corners + np.array([5.0, 0.0], np.float32)
    low = gate_frame(blur, SPEC, shifted, 1.0, 200.0)
    high = gate_frame(blur, SPEC, shifted, 10.0, 200.0)
    strict = gate_frame(blur, SPEC, shifted, 10.0, 2000.0)
    crisp = gate_frame(sharp, SPEC, corners, 10.0, 2000.0)
    print(f"  gate focus blur={observed.focus:.1f}, sharp={crisp[0].focus:.1f}; "
          f"shift={high[1]:.1f}px")
    return [("单目标定 argv 转发广角与固定主点", "--rational-model" in argv
             and "--fix-principal-point" in argv),
            ("stationary_px 1 拒 / 10 收真实位移 5 px",
             not low[2] and high[2] and abs(high[1] - 5.0) < 0.1),
            ("min_sharpness 200 收 / 2000 拒模糊板", high[2] and not strict[2]),
            ("清晰板在 2000 门限通过", crisp[2])]


def test_parallel_loo_and_input_guards(tmp: Path) -> list[tuple[str, bool]]:
    """并行留一法对拍串行基线 + 坏输入（NaN/空图/退化）明确报错。

    对应 Wave 8 对 `mono_calib.py` 的并行化与加固：
      * `_leave_one_out_fx` 的各折现在在线程池里并行（cv2 释放 GIL），
        必须与"换成串行执行器"逐项一致（同一批折、同一顺序）；
      * 连续两次 `calibrate_mono` 结果一致（并行检测/并行折仍确定）；
      * NaN/Inf 角点、NaN 图像、None/空图、非有限物理参数都必须抛点名错误的
        ValueError / MonoCalibError，不能把 NaN 静默算进去或崩 cv2 断言。
    """
    print("\n----- 19. 并行留一法对拍 + NaN/空输入守卫 -----")
    import numpy as np
    import calib.mono_calib as mc
    from calib.stereo_calib import calibrate_mono_points, CalibConfig
    from calib.subgrid_axial import detect_saddle_lattice, solve_axial_pairs

    checks: list[tuple[str, bool]] = []
    d = tmp / "parity"
    d.mkdir(exist_ok=True)
    paths = _render(d, 12)
    c1 = calibrate_mono(paths, SPEC)
    c2 = calibrate_mono(paths, SPEC)
    checks.append(("并行检测/并行留一法连续两次结果逐位相同"
                   "（fx/fy/rms/spread/per_view）",
                   repr(c1.fx) == repr(c2.fx)
                   and repr(c1.fy) == repr(c2.fy)
                   and repr(c1.rms_px) == repr(c2.rms_px)
                   and repr(c1.fx_spread) == repr(c2.fx_spread)
                   and c1.per_view_rms == c2.per_view_rms
                   and c1.views == c2.views))

    # 手工取出与 calibrate_mono 相同的检测结果，直接对拍 `_leave_one_out_fx`
    objp = np.zeros((COLS * ROWS, 3), np.float32)
    xs, ys = np.meshgrid(np.arange(COLS, dtype=np.float32),
                         np.arange(ROWS, dtype=np.float32))
    objp[:, 0] = xs.ravel() * SQ_MM
    objp[:, 1] = ys.ravel() * SQ_MM
    grays = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in paths]
    det = [mc._detect_one_image((p, g, (W, H), SPEC)) for p, g in zip(paths, grays)]
    imgpoints = [x[2] for x in det]
    regions = [mc._region_index(float(pts[:, 0].mean()),
                                float(pts[:, 1].mean()), W, H)
               for pts in imgpoints]
    names = [p.name for p in paths]
    cfg = CalibConfig()

    class _SerialPool:
        """把 ThreadPoolExecutor 换成串行 map 的同形替身（只在本测试里用）。"""
        def __init__(self, max_workers=None):
            self.max_workers = max_workers

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def map(self, fn, iterable):
            return map(fn, iterable)

    orig_pool = mc.ThreadPoolExecutor
    try:
        mc.ThreadPoolExecutor = _SerialPool
        serial = mc._leave_one_out_fx(
            [objp] * len(imgpoints), imgpoints, (W, H), cfg,
            region_of_view=regions, names=names,
            elapsed=1000.0, t_solve=0.05)
    finally:
        mc.ThreadPoolExecutor = orig_pool
    parallel = mc._leave_one_out_fx(
        [objp] * len(imgpoints), imgpoints, (W, H), cfg,
        region_of_view=regions, names=names,
        elapsed=1000.0, t_solve=0.05)
    checks.append(("留一法并行与串行基线同值（模式/spread/上下界相对差 < 1e-9）",
                   serial[1] == parallel[1] == "逐张"
                   and abs(serial[0] - parallel[0]) < 1e-9
                   and abs(serial[2] - parallel[2]) / serial[2] < 1e-9
                   and abs(serial[3] - parallel[3]) / serial[3] < 1e-9))

    # ---- 坏输入：明确报错，不允许静默算 NaN ----
    try:
        calibrate_mono([], SPEC)
        checks.append(("空图片列表 → MonoCalibError", False))
    except MonoCalibError as exc:
        checks.append(("空图片列表 → MonoCalibError（『没有图片』）", "没有图片" in str(exc)))

    bad_pts = [imgpoints[0].copy() for _ in range(8)]
    bad_pts[1] = bad_pts[1].copy()
    bad_pts[1][3, 0] = np.nan
    ok_nan, msg_nan = _raises_value_error(
        lambda: calibrate_mono_points([objp] * 8, bad_pts, (W, H), cfg))
    checks.append(("角点含 NaN → ValueError 点名第 1 个视图/NaN",
                   ok_nan and "第 1 个视图" in msg_nan and "NaN" in msg_nan))

    ok_empty, msg_empty = _raises_value_error(lambda: detect_saddle_lattice(None))
    ok_zero, msg_zero = _raises_value_error(
        lambda: detect_saddle_lattice(np.zeros((0, 0), np.uint8)))
    nan_img = np.full((64, 64), np.nan, dtype=np.float32)
    ok_nanimg, msg_nanimg = _raises_value_error(
        lambda: detect_saddle_lattice(nan_img))
    checks.append(("detect_saddle_lattice: None/空图/NaN 都抛 ValueError 且说明原因",
                   ok_empty and ok_zero and ok_nanimg
                   and "None" in msg_empty and "空" in msg_zero
                   and "NaN" in msg_nanimg))

    near = _render_edge_to_edge(SUB_ZN_MM)
    far = _render_edge_to_edge(SUB_ZF_MM)
    nan_pair = np.full_like(near, np.nan, dtype=np.float32)
    ok_axnan, msg_axnan = _raises_value_error(
        lambda: solve_axial_pairs([(nan_pair, nan_pair)], square_mm=SUB_L_MM,
                                  delta_z_mm=SUB_ZF_MM - SUB_ZN_MM))
    ok_axsq, msg_axsq = _raises_value_error(
        lambda: solve_axial_pairs([(near, far)], square_mm=float("nan"),
                                  delta_z_mm=SUB_ZF_MM - SUB_ZN_MM))
    ok_axdz, msg_axdz = _raises_value_error(
        lambda: solve_axial_pairs([(near, far)], square_mm=SUB_L_MM,
                                  delta_z_mm=float("inf")))
    checks.append(("solve_axial_pairs: NaN 图像 / NaN square_mm / Inf delta_z 都被拦",
                   ok_axnan and "NaN" in msg_axnan
                   and ok_axsq and "square_mm" in msg_axsq
                   and ok_axdz and "delta_z_mm" in msg_axdz))

    # 渲染缓存的并行/串行产物必须逐字节一致（同一批输入）
    d1, d2 = tmp / "edge_serial", tmp / "edge_parallel"
    d1.mkdir(exist_ok=True)
    d2.mkdir(exist_ok=True)
    import concurrent.futures
    orig_cls = concurrent.futures.ThreadPoolExecutor
    concurrent.futures.ThreadPoolExecutor = _SerialPool
    try:
        p_ser = _write_edge_images(d1, 2, prefix="s", W=PART_W, H=PART_H,
                                   K=PART_K, D=PART_D, L=PART_L, ss=PART_SS)
    finally:
        concurrent.futures.ThreadPoolExecutor = orig_cls
    p_par = _write_edge_images(d2, 2, prefix="s", W=PART_W, H=PART_H,
                               K=PART_K, D=PART_D, L=PART_L, ss=PART_SS)
    same = all(cv2.imread(str(a), cv2.IMREAD_UNCHANGED).tobytes()
               == cv2.imread(str(b), cv2.IMREAD_UNCHANGED).tobytes()
               for a, b in zip(p_ser, p_par))
    checks.append(("EDGE 渲染缓存+并行池：产物与串行逐字节一致", same))
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return checks


def main() -> int:
    print("=" * 74)
    print("单目内参标定自测（合成棋盘，不需要相机）")
    print("=" * 74)
    results: list[tuple[str, bool]] = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        (tmp / "few").mkdir(exist_ok=True)
        (tmp / "live").mkdir(exist_ok=True)
        (tmp / "flat").mkdir(exist_ok=True)
        results += test_recover(tmp)
        results += test_too_few(tmp)
        results += test_bad_spec()
        results += test_guard_is_live(tmp)
        results += test_fx_gate(tmp)
        results += test_session_guard(tmp)
        results += test_intrinsics_only_and_custom_mono_loader(tmp)
        # 11–13 需要落盘（合成 PNG / 临时 mp4）；14 不需要。
        results += test_partial_subgrid_degrade(tmp)
        results += test_mixed_board_and_loo(tmp)
        results += test_damaged_video_release(tmp)
        results += test_capture_argv_video(tmp)
        results += test_live_first_frame_pending(tmp)
        results += test_board_parameters_and_opening(tmp)
        results += test_capture_gate_parameters()
        results += test_parallel_loo_and_input_guards(tmp)
        if __import__("os").environ.get("SM_LIVE_CAMERA_TEST") == "1":
            results += test_physical_camera_smoke(tmp)

    # 7 / 8 不落盘、不需要临时目录（合成图在内存里渲染）。
    results += test_crop_intrinsics_roi()
    results += test_subgrid_axial()
    # 10 / 14 不落盘（纯函数调用）。
    results += test_missing_camera_role()
    results += test_daemon_rpc_contract()

    print()
    ok = 0
    for name, passed in results:
        print(f"  [{'通过' if passed else '不达标'}] {name}")
        ok += 1 if passed else 0
    failed = len(results) - ok
    print(f"\n合计 {len(results)} 项：通过 {ok}，不达标 {failed}")
    print("判定结果：全部通过" if not failed else "判定结果：有不达标项")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
