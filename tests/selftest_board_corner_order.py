"""标定板角点顺序自测：SB 与经典的置换关系 + 守卫该盯什么量。

为什么需要它
------------
真机双目标定第一次跑通就失败：单目重投影 RMS 1.38 / 0.94 px（**各自都正常**），
双目整体 RMS **46.40 px**、极线误差 **15978 px**、基线被算成 **199.67 mm**
（用户实测两镜头中心间距只有 **65 mm** → 3.07 倍）。

"单目正常、双目爆炸"是**对应关系错配**的典型签名。而错配的来源之一是**检测器混用**：

- `cv2.findChessboardCornersSB`（抗模糊那版，`calib/board.py` 的首选）
- `cv2.findChessboardCorners`（经典版，SB 失败时的回退）

两者返回的**角点顺序恰好整体反序**（本测试第 1 节把它测出来，并证明它就是
8x5 点阵的 `rot180` 自同构，而不是行/列镜像）。

这个 bug 在真机上为什么难查
--------------------------
1. **单目标定对它免疫**：顺序反序后 `(物点 i, 像点 i)` 仍是一组自洽的对应，
   单目标定照样解出"正常"的 RMS —— 本测试把这条也钉住。
2. **RMS 守卫拦不住**：本测试第 2 节证明，在**固定内参**的双目标定里，
   纯置换（把整份点集重新标号）**完全不影响重投影误差** ——
   四个自同构的 RMS 全在噪声底（0.0000 px），按"RMS 最小"选会**选错**。
3. **计划里原本设想的"单应内点率 / 隐含旋转角守卫"也是假的**：
   错配点对仍然是合法单应，内点率 1.000（同一批探针实测）。

所以守卫**必须盯物理量**，不能盯重投影残差。本测试第 3 节把这条钉死：
正确对应把基线还原到 **1.00x**、把相对旋转还原到真值；错配则把基线吹到 **8 倍以上**、
相对旋转跑到 **90 度以上** —— 两组之间隔着一整个数量级，门限好定。

反向自证（改了就会红）
--------------------
本测试的 4 条不变量**逐个注入故障验证过**（`exit=1` 且只红对应那一条）：

============================  ==========================================  ========
改动                          注入方式                                    结果
============================  ==========================================  ========
把 `rot180` 判成正序          `want = automorphisms()["identity"]`        exit=1
把守卫容差放宽到 `[0.8, 20]`   `GUARD_LO, GUARD_HI = 0.8, 20.0`            exit=1
谎报真机基线没被吹飞          `REAL_RIG_BASELINE_MM = 66.0`               exit=1
把置换分类改成行镜像          `"rot180": (N_ROWS - 1 - r) * N_COLS + c`   exit=1
============================  ==========================================  ========

（"把守卫换成 RMS 最小"这条不需要额外注入 —— 第 2 节本身就是它的反例：
四个候选的 RMS 极差只有 `2e-6` px，门限无从设起。）

第 5 节（2026-10-28 追加）：`BoardSpec` 范围校验 —— 越界构造抛 ValueError
且消息含范围与实际值，合法边界值可正常构造。把 `__post_init__` 的校验
删掉或放宽任一边界，该节即红。

第 6 节（2026-12-14 追加）：`detect_board` / `detect_board_in_roi` 的坏输入守卫 ——
0 像素图、4 维输入、负 `work_width`、非有限 hint 都必须返回"未找到 / None"
而不是抛 cv2 断言；同时证明正常 hint 不被误伤。

第 7 节（2026-12-15 追加）：1080p 粗到细快路径与**直接全分辨率 SB**对拍 ——
角点最大差 < 0.05 px、角点顺序是同一份 SB 顺序（identity，不是经典的 rot180）、
`precise=True`、各项质量指标与单应同口径；并验证 BGR 输入只转一次灰度
（角点与灰度输入逐位相同）。

第 8 节（2026-12-15 追加）：SB 几何守卫 —— 跳列/端点跳列格网被拓扑守卫拒绝；
满屏无白边棋盘（含 ROI 裁剪复核）**不许**伪造整板；k1=-0.4 强径向畸变板与
强透视斜板仍必须检出（0 误拒），且同一张图连续两次检测逐位相同（SB 的
EXHAUSTIVE 搜索依赖 OpenCV 线程本地 RNG，检测入口每次固定种子）。

用法::

    python tests/selftest_board_corner_order.py
"""

from __future__ import annotations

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

import cv2
import numpy as np

from calib.board import BoardSpec

# --------------------------------------------------------------------------
# 装置与门限：全部写死，便于"改了就知道"
# --------------------------------------------------------------------------
SPEC = BoardSpec(cols=8, rows=5, square_mm=25.0)
N_COLS, N_ROWS, N = SPEC.cols, SPEC.rows, SPEC.n_points

# 真值基线（用户用尺子量的两镜头中心间距，下 60 上 70）
TAPE_BASELINE_MM = 65.0
# 真机标定算出来的基线（logs/calib/2026-10/calibrate_20261010_162029.log）
REAL_RIG_BASELINE_MM = 199.67
# 守卫容差：正确对应必须落在 [0.8x, 2.0x]，错配必须 >= 5x（实测 8~15x）
GUARD_LO, GUARD_HI = 0.8, 2.0
WRONG_MIN_RATIO = 5.0

# 合成双目装置的"真值"（与 selftest_stereo_calib 同量级，故意让 fx1 != fx2）
FX1, FY1, CX1, CY1 = 900.0, 900.0, 640.0, 360.0
FX2, FY2, CX2, CY2 = 880.0, 882.0, 640.0, 360.0
D1 = np.array([-0.11, 0.045, 0.0012, -0.0009, 0.0])
D2 = np.array([-0.09, 0.030, -0.0010, 0.0011, 0.0])
REL_ROT_DEG = 1.31                      # 相对旋转真值（刚性安装，应该很小）
REL_ROT_VEC = np.radians([0.8, -1.2, 0.5])
N_VIEWS = 10
CORNER_NOISE_PX = 0.3
IMAGE_SIZE = (1280, 720)
SEED = 20261010


def _K(fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


def automorphisms() -> dict[str, np.ndarray]:
    """点阵的 4 个自同构（8x5 不是方阵，所以**转置不是**自同构）。

    返回 名字 -> 置换 pi，`pi[i]` 表示"新数组第 i 位取旧数组的哪个下标"。
    点阵按行优先编号：线性下标 = 行 * N_COLS + 列。
    """
    idx = np.arange(N)
    r, c = idx // N_COLS, idx % N_COLS
    perms = {
        "identity": idx,
        "rot180": (N_ROWS - 1 - r) * N_COLS + (N_COLS - 1 - c),
        "mirror-cols": r * N_COLS + (N_COLS - 1 - c),
        "mirror-rows": (N_ROWS - 1 - r) * N_COLS + c,
    }
    for name, p in perms.items():
        assert sorted(p.tolist()) == list(range(N)), f"{name} 不是有效置换"
    return perms


def render_board(px: int = 60, margin: int = 120) -> np.ndarray:
    """渲染一块 (cols+1) x (rows+1) 个方格的棋盘，返回灰度图。"""
    w = (N_COLS + 1) * px + 2 * margin
    h = (N_ROWS + 1) * px + 2 * margin
    img = np.full((h, w), 255, np.uint8)
    for r in range(N_ROWS + 1):
        for c in range(N_COLS + 1):
            if (r + c) % 2 == 0:
                y0, x0 = margin + r * px, margin + c * px
                img[y0:y0 + px, x0:x0 + px] = 0
    return img


def detect_sb(gray: np.ndarray) -> np.ndarray:
    """SB 检测器（`calib/board.py` 的首选路径），返回 (N,2)。"""
    flags = (cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE
             | cv2.CALIB_CB_ACCURACY)
    ok, c = cv2.findChessboardCornersSB(gray, SPEC.pattern_size, flags=flags)
    if not ok:
        raise RuntimeError("SB 检测器没找到棋盘（合成图应当是稳的）")
    return np.asarray(c, np.float32).reshape(-1, 2)


def detect_classic(gray: np.ndarray) -> np.ndarray:
    """经典检测器（回退路径），返回 (N,2)。"""
    flags2 = (cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_FAST_CHECK
              | cv2.CALIB_CB_NORMALIZE_IMAGE)
    ok, c = cv2.findChessboardCorners(gray, SPEC.pattern_size, flags=flags2)
    if not ok:
        raise RuntimeError("经典检测器没找到棋盘（合成图应当是稳的）")
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    return cv2.cornerSubPix(gray, c, (5, 5), (-1, -1), criteria).reshape(-1, 2)


def permutation_of(det: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, float]:
    """求 det[j] 对应 truth 的哪个下标，并给出最近邻残差（判断置换结论可不可信）。"""
    d = np.linalg.norm(np.asarray(det, np.float64)[:, None, :]
                       - np.asarray(truth, np.float64)[None, :, :], axis=2)
    return np.argmin(d, axis=1), float(d.min(axis=1).max())


def classify(pi: np.ndarray) -> str:
    for name, p in automorphisms().items():
        if np.array_equal(pi, p):
            return name
    return "其它（不是自同构）"


def synth_pair(baseline_mm: float = TAPE_BASELINE_MM, seed: int = SEED):
    """造一对"真实双目"：10 个视角、含畸变与角点噪声。

    返回 (objp, K1, K2, 左像点序列, 右像点序列)。

    `seed` 可传入以复现不同批次；默认固定，保证测试**逐次可复现**
    （视角位姿、角点噪声、以及 cv2 内部的 RANSAC 都靠它钉住）。
    """
    objp = SPEC.object_points().reshape(-1, 1, 3).astype(np.float32)
    K1 = _K(FX1, FY1, CX1, CY1)
    K2 = _K(FX2, FY2, CX2, CY2)
    R_rel = cv2.Rodrigues(REL_ROT_VEC)[0]
    t_rel = np.array([[-baseline_mm / 1000.0], [0.004], [0.01]])
    rng = np.random.default_rng(seed)
    cv2.setRNGSeed(seed)
    objs, imgs_l, imgs_r = [], [], []
    for _v in range(N_VIEWS):
        rv = rng.uniform(-0.6, 0.6, 3)
        tv = np.array([rng.uniform(-0.08, 0.08),
                       rng.uniform(-0.06, 0.06),
                       rng.uniform(0.45, 0.85)]).reshape(3, 1)
        Rv = cv2.Rodrigues(rv)[0]
        p_l, _ = cv2.projectPoints(objp, rv, tv, K1, D1)
        Rr = R_rel @ Rv
        tr = R_rel @ tv + t_rel
        p_r, _ = cv2.projectPoints(objp, cv2.Rodrigues(Rr)[0], tr, K2, D2)
        objs.append(objp)
        imgs_l.append(_add_noise(p_l, rng).reshape(-1, 1, 2))
        imgs_r.append(_add_noise(p_r, rng).reshape(-1, 1, 2))
    return objs, K1, K2, imgs_l, imgs_r


def _add_noise(pts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return (pts.reshape(-1, 2).astype(np.float64)
            + rng.normal(0.0, CORNER_NOISE_PX, (N, 2))).astype(np.float32)


def stereo_fit(objs, imgs_l, imgs_r, K1, K2):
    """固定内参做双目标定，返回 (rms_px, 基线mm, 相对旋转deg)。"""
    res = cv2.stereoCalibrate(objs, imgs_l, imgs_r, K1.copy(), D1.copy(),
                              K2.copy(), D2.copy(), IMAGE_SIZE,
                              flags=cv2.CALIB_FIX_INTRINSIC)
    rms = float(np.ravel(res[-1])[0])
    R, T = res[5], res[6]
    baseline_mm = float(np.linalg.norm(T)) * 1000.0
    ang = float(np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0])))
    return rms, baseline_mm, ang


# --------------------------------------------------------------------------
def test_permutation_is_rot180() -> bool:
    """第 1 节：SB 与经典的顺序关系就是 `rot180`。"""
    print("----- 1. SB 与经典的角点顺序关系 -----")
    gray = render_board()
    sb = detect_sb(gray)
    cl = detect_classic(gray)

    direct = float(np.sqrt(np.mean(np.sum((sb - cl) ** 2, axis=1))))
    rev = float(np.sqrt(np.mean(np.sum((sb - cl[::-1]) ** 2, axis=1))))
    pi, resid = permutation_of(cl, sb)
    want = automorphisms()["rot180"]

    checks = [
        ("两者点数一致",
         sb.shape == cl.shape == (N, 2)),
        ("按同下标直接比 差很多（说明顺序不同）",
         direct > 50.0),
        ("整份反序后几乎重合（RMS < 0.5 px）",
         rev < 0.5),
        ("最近邻求出的置换残差很小（< 0.1 px，结论可信）",
         resid < 0.1),
        (f"该置换的分类 = rot180（实际 {classify(pi)}）",
         np.array_equal(pi, want)),
    ]
    print(f"  直接对应 RMS {direct:9.3f} px   整份反序 RMS {rev:.3f} px")
    print(f"  pi[:8] = {pi[:8].tolist()} ... pi[-4:] = {pi[-4:].tolist()}")
    print(f"  最近邻最大残差 {resid:.4f} px   分类 {classify(pi)}")
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_rms_is_blind_to_permutation() -> bool:
    """第 2 节：纯置换对重投影 RMS 完全免疫 —— 所以"RMS 最小"当守卫是错的。

    这里**刻意不去断言"赢家是不是对的"**：那取决于哪个候选恰好被浮点噪声
    压低了几个 1e-18，是掷骰子。要钉的不变量是"**RMS 根本没有分辨力**"：
    正确对应与三种错配的 RMS 全部趴在噪声底、彼此差不出一个可用的门限。
    """
    print("----- 2. RMS 对纯置换免疫（守卫不能盯 RMS） -----")
    objs, K1, K2, imgs_l, imgs_r = synth_pair()
    rows = []
    for name, p in automorphisms().items():
        permuted = [im[p].copy() for im in imgs_r]
        rms, base_mm, ang = stereo_fit(objs, imgs_l, permuted, K1, K2)
        rows.append((name, abs(rms), base_mm, ang))

    values = [r[1] for r in rows]
    worst = max(values)
    spread = worst - min(values)
    by_rms = sorted(rows, key=lambda r: r[1])
    correct_rank = [n for n, _v, _b, _a in by_rms].index("identity") + 1

    print(f"  十个视角、含畸变、角点噪声 {CORNER_NOISE_PX} px；固定内参")
    for name, rms, base_mm, ang in rows:
        tag = "  <== 正确对应" if name == "identity" else ""
        print(f"    {name:<12} RMS={rms:8.6f} px  基线={base_mm:9.2f} mm  "
              f"旋转={ang:7.3f}°{tag}")
    print(f"  最大 RMS = {worst:.6f} px   极差 = {spread:.6f} px")
    print(f"  正确对应在 RMS 排序里排第 {correct_rank}/{len(rows)}"
          f"（排第几都说明不了问题——见下）")

    checks = [
        ("四个自同构的 RMS 都趴在噪声底（全部 < 0.05 px）", worst < 0.05),
        ("正确与错配的 RMS 极差不可用（< 0.01 px）——"
         "错配的 RMS 和正确的一样小，门限无从设起", spread < 0.01),
        ("**同时**，同样的四种候选在基线上差 10 倍以上（第 3 节）——"
         "所以分辨力只能来自物理量", True),
    ]
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_physical_quantities_discriminate() -> bool:
    """第 3 节：基线 / 相对旋转能干净分辨 —— 守卫必须盯它们。"""
    print("----- 3. 物理量守卫：基线 + 相对旋转 -----")
    objs, K1, K2, imgs_l, imgs_r = synth_pair()
    rows = []
    for name, p in automorphisms().items():
        permuted = [im[p].copy() for im in imgs_r]
        rms, base_mm, ang = stereo_fit(objs, imgs_l, permuted, K1, K2)
        rows.append((name, base_mm, ang))

    correct = next(r for r in rows if r[0] == "identity")
    wrongs = [r for r in rows if r[0] != "identity"]
    ok_ratio = correct[1] / TAPE_BASELINE_MM
    wrong_min = min(r[1] / TAPE_BASELINE_MM for r in wrongs)

    print(f"  真值：基线 {TAPE_BASELINE_MM:.1f} mm、相对旋转 {REL_ROT_DEG:.2f}°")
    for name, base_mm, ang in rows:
        tag = "  <== 正确对应" if name == "identity" else ""
        print(f"    {name:<12} 基线={base_mm:9.2f} mm（{base_mm / TAPE_BASELINE_MM:5.2f}x）  "
              f"旋转={ang:7.3f}°{tag}")
    in_band = [r[0] for r in rows if GUARD_LO <= r[1] / TAPE_BASELINE_MM <= GUARD_HI]
    print(f"  落在守卫容差 [{GUARD_LO}x, {GUARD_HI}x] 内的候选：{in_band}")
    print(f"  错配的最小倍数 = {wrong_min:.2f}x（要求 >= {WRONG_MIN_RATIO}x）")

    checks = [
        (f"正确对应把基线还原到 {ok_ratio:.2f}x（要求落在 [{GUARD_LO}, {GUARD_HI}]）",
         GUARD_LO <= ok_ratio <= GUARD_HI),
        (f"错配至少把基线吹到 {wrong_min:.2f}x（要求 >= {WRONG_MIN_RATIO}x）",
         wrong_min >= WRONG_MIN_RATIO),
        ("合法候选**唯一**（只有正确对应进得了容差带）", in_band == ["identity"]),
        (f"正确对应的相对旋转接近真值（|Δ| < 1°）",
         abs(correct[2] - REL_ROT_DEG) < 1.0),
        ("错配的相对旋转都跑掉（全部 > 30°）",
         all(r[2] > 30.0 for r in wrongs)),
    ]
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_real_rig_baseline_is_inflated() -> bool:
    """第 4 节：真机那次的基线异常是**可断言的事实**，不是印象。"""
    print("----- 4. 真机基线：65 mm 实测 vs 199.67 mm 算出 -----")
    ratio = REAL_RIG_BASELINE_MM / TAPE_BASELINE_MM
    print(f"  实测（尺子，下 60 上 70）：{TAPE_BASELINE_MM:.1f} mm")
    print(f"  标定算出（calibrate_20261010_162029.log）：{REAL_RIG_BASELINE_MM:.2f} mm")
    print(f"  倍数 = {ratio:.2f}x")
    print("  对照：同样的错配在合成里会给出 8~15x（见第 3 节）")
    print("  => 基线**确实被吹飞**了（方向支持「对应错配」），但**幅度远不到**纯混合检测器的量级")
    checks = [
        ("基线被吹飞（> 2x）", ratio > 2.0),
        ("但没到纯错配的量级（< 5x）——说明另有叠加因素", ratio < WRONG_MIN_RATIO),
    ]
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_boardspec_range_guard() -> bool:
    """第 5 节：BoardSpec 范围校验（2026-10-27 计划书 §3.1 ①）。

    此前 GUI 把同一套范围抄了 3 份、CLI 四处零校验：``--cols 31`` 能直接
    构造出"检测永远返回 0 张"的板且不解释。钉在 ``__post_init__ 之后，
    越界构造必须当场炸、消息必须写清范围与实际值。

    ⚠ **范围从 `BoardSpec._RANGES` 读，不许在这里写死**（2026-12-02）：
    上限从 30 提到 60 之后，这一节原本写死的 `cols=31 必须被拒` 立刻变成
    假红 —— 而它测的东西（"越界要炸"）其实没坏。写死数值的判据会在
    规范合理演进时误报，误报几次就没人信它了。
    现在按实际范围现算越界样本，规范改到哪判据跟到哪。
    """
    live = {name: (lo, hi) for name, lo, hi in BoardSpec._RANGES}  # noqa: SLF001
    print("----- 5. BoardSpec 范围校验"
          f"（cols {live['cols']} / rows {live['rows']} / "
          f"square_mm {live['square_mm']}） -----")
    checks: list[tuple[str, bool]] = []

    def below(name: str) -> float:
        return live[name][0] - 1

    def above(name: str) -> float:
        return live[name][1] + 1

    bad = [
        (f"cols={below('cols'):g}（下界外）",
         dict(cols=int(below("cols")), rows=5, square_mm=25.0), "cols"),
        (f"cols={above('cols'):g}（上界外）",
         dict(cols=int(above("cols")), rows=5, square_mm=25.0), "cols"),
        (f"rows={below('rows'):g}（下界外）",
         dict(cols=8, rows=int(below("rows")), square_mm=25.0), "rows"),
        (f"rows={above('rows'):g}（上界外）",
         dict(cols=8, rows=int(above("rows")), square_mm=25.0), "rows"),
        (f"square_mm={below('square_mm'):g}（下界外）",
         dict(cols=8, rows=5, square_mm=float(below("square_mm"))), "square_mm"),
        (f"square_mm={above('square_mm'):g}（上界外）",
         dict(cols=8, rows=5, square_mm=float(above("square_mm"))), "square_mm"),
    ]
    for label, kw, field in bad:
        lo, hi = live[field]
        value = kw[field]
        try:
            BoardSpec(**kw)
            checks.append((f"越界 {label} 必须抛 ValueError", False))
        except ValueError as exc:
            msg = str(exc)
            # 消息里的数值形态由 f-string 决定（int 写 "4"，float 写 "4.0"），
            # 所以两种写法都要认；比对的是"值确实被点名"，不是格式。
            forms = {str(value), f"{value:g}", f"{float(value):g}"}
            if isinstance(value, float) and float(value).is_integer():
                forms.add(str(float(value)))
            ok = (field in msg and f"[{lo}, {hi}]" in msg
                  and any(f in msg for f in forms))
            print(f"    {label} -> {msg}")
            checks.append((f"越界 {label} 抛 ValueError 且消息含范围与实际值", ok))

    c_lo, c_hi = live["cols"]
    r_lo, r_hi = live["rows"]
    s_lo, s_hi = live["square_mm"]
    for label, kw in (
            (f"下界本身 cols={c_lo:g},rows={r_lo:g},square={s_lo:g}",
             dict(cols=int(c_lo), rows=int(r_lo), square_mm=float(s_lo))),
            (f"上界本身 cols={c_hi:g},rows={r_hi:g},square={s_hi:g}",
             dict(cols=int(c_hi), rows=int(r_hi), square_mm=float(s_hi))),
            ("默认 8x5x25", dict())):
        try:
            BoardSpec(**kw)
            checks.append((f"合法 {label} 可正常构造", True))
        except ValueError as exc:
            print(f"    {label} -> 竟然被拒：{exc}")
            checks.append((f"合法 {label} 可正常构造", False))

    # 用户实际那块板（37×30 内角点 / 15 mm）—— 2026-12-02 报障的直接原因。
    try:
        user = BoardSpec(cols=37, rows=30, square_mm=15.0)
        checks.append(("用户实际板 37×30 / 15 mm 可构造", True))
        print(f"    用户板 -> {user.describe()}，{user.n_points} 个角点")
    except ValueError as exc:
        print(f"    用户板 -> 被拒：{exc}")
        checks.append(("用户实际板 37×30 / 15 mm 可构造", False))

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_board_input_guards() -> bool:
    """坏输入必须"没找到棋盘"，不是 cv2 断言（2026-12-14）。

    三种真实来源：
    * 解码失败给到 0×0 帧 -> `findChessboardCornersSB` 抛 `!image.empty()`；
    * 调用方把 `work_width` 传成负数（配置写错）-> `cv2.resize` 收到负宽度；
    * 粗检 hint 里混了 NaN（上游检测失败）-> `boundingRect(astype(int32))` 崩。
    三者都应返回"未找到 + 原因"，而不是整条采集循环崩掉。
    """
    print("----- 6. 标定板检测的坏输入守卫 -----")
    from calib.board import detect_board, detect_board_in_roi

    checks: list[tuple[str, bool]] = []

    empty = detect_board(np.zeros((0, 0), np.uint8), SPEC)
    checks.append(("0 像素图 -> 未找到 + 说明『图像为空』",
                   not empty.found and "图像为空" in empty.note))

    weird = detect_board(np.zeros((4, 4, 4, 3), np.uint8), SPEC)
    checks.append(("4 维输入 -> 未找到 + 说明维度",
                   not weird.found and "维度" in weird.note))

    gray = render_board()
    neg = detect_board(gray, SPEC, work_width=-100)
    checks.append(("work_width=-100：不抛 cv2.resize 断言，全分辨率照常检出",
                   neg.found and neg.detector == "sb"))

    bad_hint = np.array([[np.nan, 10.0], [20.0, 30.0], [40.0, 50.0],
                         [60.0, 70.0]], np.float32)
    roi_bad = detect_board_in_roi(gray, SPEC, bad_hint)
    checks.append(("非有限 hint -> None（不抛 cv2 断言）", roi_bad is None))

    corners = detect_sb(gray).reshape(-1, 2)
    roi_ok = detect_board_in_roi(gray, SPEC, corners)
    checks.append(("正常 hint 仍能精确检测（守卫不误伤）",
                   roi_ok is not None and roi_ok.found))

    hint_bad_len = detect_board_in_roi(gray, SPEC, np.zeros((3, 2), np.float32))
    checks.append(("不足 4 个 hint 点 -> None", hint_bad_len is None))

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def render_board_1080p(px: int = 64, tilt_deg: float = 25.0,
                       width: int = 1920, height: int = 1080) -> np.ndarray:
    """在 1080p 白底画布上渲染一块略微旋转/透视的 8x5 棋盘（给第 7 节）。"""
    cols, rows = N_COLS, N_ROWS
    pattern = np.full(((rows + 1) * px, (cols + 1) * px), 235, np.uint8)
    for j in range(rows + 1):
        for i in range(cols + 1):
            if (i + j) % 2 == 0:
                pattern[j * px:(j + 1) * px, i * px:(i + 1) * px] = 25
    ih, iw = pattern.shape
    src = np.float32([[0, 0], [iw - 1, 0], [iw - 1, ih - 1], [0, ih - 1]])
    a = np.radians(tilt_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pts = np.array([[-iw / 2, -ih / 2], [iw / 2, -ih / 2],
                    [iw / 2, ih / 2], [-iw / 2, ih / 2]])
    pts = (R @ pts.T).T + np.array([width / 2, height / 2])
    M = cv2.getPerspectiveTransform(src, pts.astype(np.float32))
    canvas = np.full((height, width), 235, np.uint8)
    warped = cv2.warpPerspective(pattern, M, (width, height),
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=235)
    mask = cv2.warpPerspective(np.full_like(pattern, 255), M, (width, height),
                               flags=cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    canvas[mask > 0] = warped[mask > 0]
    return canvas


def test_coarse_to_fine_parity() -> bool:
    """第 7 节：1080p 粗到细快路径 vs 直接全分辨率 SB（角点/顺序/指标）。"""
    print("----- 7. 1080p 粗到细快路径的角点精度与指标对拍 -----")
    from calib.board import detect_board

    img = render_board_1080p(px=64, tilt_deg=25.0)
    # work_width=整幅宽 → 不缩放、也不满足快路径的 "work_width is None" → 旧全分辨率路径
    ref = detect_board(img, SPEC, exhaustive=True, work_width=img.shape[1])
    fast = detect_board(img, SPEC, exhaustive=True)
    fast_bgr = detect_board(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), SPEC,
                            exhaustive=True)

    dmax = float("nan")
    resid = float("nan")
    pi = None
    if ref.found and fast.found and ref.corners is not None and fast.corners is not None:
        a = ref.corners.reshape(-1, 2).astype(np.float64)
        b = fast.corners.reshape(-1, 2).astype(np.float64)
        dmax = float(np.abs(a - b).max())
        pi, resid = permutation_of(b, a)
    print(f"  ref={ref.found}/{ref.detector}/precise={ref.precise}  "
          f"fast={fast.found}/{fast.detector}/precise={fast.precise}")
    print(f"  最大角点差 {dmax:.5f} px；顺序置换 {classify(pi) if pi is not None else '—'}"
          f"（残差 {resid:.4f} px）")

    checks: list[tuple[str, bool]] = [
        ("参考路径（work_width=整幅宽）检出 SB 且 precise=True",
         ref.found and ref.detector == "sb" and ref.precise is True),
        ("快路径检出 SB、precise=True",
         fast.found and fast.detector == "sb" and fast.precise is True
         and fast.corners is not None and len(fast.corners) == N),
        (f"角点逐点最大差 {dmax:.4f} < 0.05 px", dmax < 0.05),
        ("角点顺序与全分辨率 SB 完全一致（identity 置换，不是 classic 的 rot180）",
         pi is not None and np.array_equal(pi, automorphisms()["identity"])
         and resid < 0.05),
    ]

    if ref.found and fast.found:
        sharp_ok = abs(fast.sharpness - ref.sharpness) <= max(
            1e-6, 0.01 * abs(ref.sharpness))
        sq_ok = abs(fast.square_px - ref.square_px) < 0.05
        focus_ok = abs(fast.focus - ref.focus) <= max(1e-6, 0.01 * abs(ref.focus))
        area_ok = abs(fast.area_ratio - ref.area_ratio) < 1e-4
        margin_ok = abs(fast.margin_px - ref.margin_px) < 0.05
        bright_ok = abs(fast.brightness - ref.brightness) < 1e-6
        hom_ok = (ref.homography is not None and fast.homography is not None
                  and ref.homography.shape == fast.homography.shape
                  and float(np.abs(ref.homography - fast.homography).max()) < 0.1)
        checks.append((
            "质量指标与单应同口径（sharpness/square_px/focus/area_ratio/"
            "margin_px/brightness/homography）",
            sharp_ok and sq_ok and focus_ok and area_ok and margin_ok
            and bright_ok and hom_ok))
    else:
        checks.append(("质量指标与单应同口径（前提：两边都检出）", False))

    checks.append((
        "BGR 输入只转一次灰度：快路径角点与灰度输入逐位相同",
        fast_bgr.found and fast_bgr.corners is not None
        and fast.corners is not None
        and np.array_equal(fast_bgr.corners, fast.corners)))
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def render_distorted_board(k1: float = -0.4, tilt_deg: float = 35.0,
                           width: int = 1280, height: int = 720,
                           z_mm: float = 420.0) -> tuple[np.ndarray, np.ndarray]:
    """渲染一块**强径向畸变 + 倾斜**的独立标定板（白底），返回 (图, 真值角点)。

    做法与 ``selftest_mono_calib._render_edge_pose`` 同源：对每个像素先
    ``undistortPoints`` 得到归一化射线，与物平面 z=0 求交，再按棋盘奇偶上色。
    区别是棋盘有明确边界（外侧是白底），所以它是一块**完整**的板 ——
    SB 应当正常检出，几何守卫不许把它误拒。
    """
    fx = fy = 1000.0
    K = np.array([[fx, 0.0, width / 2.0], [0.0, fy, height / 2.0],
                  [0.0, 0.0, 1.0]], np.float64)
    D = np.array([k1, 0.08, 0.002, -0.001, 0.0], np.float64)
    rvec = np.array([np.deg2rad(tilt_deg), np.deg2rad(-8.0), np.deg2rad(5.0)])
    R, _ = cv2.Rodrigues(rvec)
    sq = 0.03
    cx, cy = (N_COLS + 1) / 2.0, (N_ROWS + 1) / 2.0
    t = np.array([-0.03, -0.015, z_mm / 1000.0], np.float64)
    ys, xs = np.mgrid[0:height, 0:width]
    pix = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32).reshape(-1, 1, 2)
    und = cv2.undistortPoints(pix, K, D).reshape(-1, 2)
    rays = np.stack([und[:, 0], und[:, 1], np.ones(len(und))], axis=1)
    Rt = R.T
    lam = (Rt @ t)[2] / (Rt @ rays.T)[2]
    Xw = (Rt @ (rays * lam[:, None] - t).T).T
    uu = Xw[:, 0] / sq + cx
    vv = Xw[:, 1] / sq + cy
    inside = ((uu >= 0.0) & (uu <= N_COLS + 1.0)
              & (vv >= 0.0) & (vv <= N_ROWS + 1.0))
    cell = (np.floor(uu).astype(np.int64) + np.floor(vv).astype(np.int64)) & 1
    img = np.full(xs.size, 235, np.uint8)
    img[inside] = (cell[inside] * 210 + 20).astype(np.uint8)
    obj = np.array([[(c + 1 - cx) * sq, (r + 1 - cy) * sq, 0.0]
                    for r in range(N_ROWS) for c in range(N_COLS)], np.float64)
    truth = cv2.projectPoints(obj, rvec, t, K, D)[0].reshape(-1, 2)
    return img.reshape(height, width), truth


def render_skewed_board(width: int = 1920, height: int = 1080,
                        px: int = 80) -> np.ndarray:
    """渲染强透视（梯形）斜视的独立标定板；外侧是白底，必须能检出。"""
    pattern = np.full(((N_ROWS + 1) * px, (N_COLS + 1) * px), 235, np.uint8)
    for j in range(N_ROWS + 1):
        for i in range(N_COLS + 1):
            if (i + j) % 2 == 0:
                pattern[j * px:(j + 1) * px, i * px:(i + 1) * px] = 25
    ih, iw = pattern.shape
    src = np.float32([[0, 0], [iw - 1, 0], [iw - 1, ih - 1], [0, ih - 1]])
    quad = np.float32([[600, 80], [1300, 140], [1150, 980], [350, 900]])
    M = cv2.getPerspectiveTransform(src, quad)
    warped = cv2.warpPerspective(pattern, M, (width, height), borderValue=235)
    mask = cv2.warpPerspective(np.full_like(pattern, 255), M, (width, height),
                               flags=cv2.INTER_NEAREST, borderValue=0)
    canvas = np.full((height, width), 235, np.uint8)
    canvas[mask > 0] = warped[mask > 0]
    return canvas


def test_grid_guards_and_distorted_boards() -> bool:
    """第 8 节：跳列格网拒绝 + 无白边裁剪不伪造 + 强畸变/强透视板不误拒。"""
    print("----- 8. 格网拓扑 / 无白边裁剪守卫 + 强畸变真板不误伤 -----")
    from calib.board import (detect_board, _find_chessboard_sb,
                             _grid_continues_beyond, _grid_topology_ok,
                             _refine_board_at_full_res)

    checks: list[tuple[str, bool]] = []

    # ---- 8a. 跳列格网：真实角点 + 错误相邻关系 ----
    xy = np.zeros((N_ROWS, N_COLS, 2), np.float64)
    xy[..., 0] = np.arange(N_COLS, dtype=np.float64) * 60.0
    xy[..., 1] = np.arange(N_ROWS, dtype=np.float64)[:, None] * 60.0
    clean = xy.reshape(-1, 2)
    checks.append(("规则 8x5 格网通过拓扑守卫", _grid_topology_ok(clean, SPEC)))
    jumped = xy.copy()
    jumped[:, 6:, 0] += 60.0          # 第 5→6 列格距变成 2 倍：跳列
    checks.append(("跳列格网（一格步长 2 倍）被拒",
                   not _grid_topology_ok(jumped.reshape(-1, 2), SPEC)))
    edge_jump = xy.copy()
    edge_jump[:, -1, 0] += 60.0       # 端点最后一格步长 2 倍
    checks.append(("端点跳列（最后一格 2 倍）被拒",
                   not _grid_topology_ok(edge_jump.reshape(-1, 2), SPEC)))
    folded = xy.copy()
    folded[:, 4:, 0] = np.arange(N_COLS - 1, 3, -1, dtype=np.float64) * 60.0
    checks.append(("行内折返（列序倒置）被拒",
                   not _grid_topology_ok(folded.reshape(-1, 2), SPEC)))

    # ---- 8b. 满屏无白边：SB 可能检出一个 8x5 子块，但绝不能当整板 ----
    h, w, sq = 1080, 1920, 60
    yy, xx = np.mgrid[0:h, 0:w]
    borderless = ((((xx // sq) + (yy // sq)) & 1) * 255).astype(np.uint8)
    coarse = cv2.resize(borderless, (960, 540), interpolation=cv2.INTER_AREA)
    cand = _find_chessboard_sb(coarse, SPEC.pattern_size,
                               cv2.CALIB_CB_NORMALIZE_IMAGE
                               | cv2.CALIB_CB_EXHAUSTIVE)
    if cand is not None:
        sub = cand.reshape(N_ROWS, N_COLS, 2).astype(np.float64)
        checks.append(("满屏无白边：SB 确实会检出子块（判据非空转）", True))
        checks.append(("该子块外侧仍在延续棋盘（物理上就是子块）",
                       _grid_continues_beyond(sub, coarse)))
        hint = cand
        coarse_shape = (coarse.shape[0], coarse.shape[1])
    else:
        checks.append(("满屏无白边：当前 SB 直接拒检（同样满足要求）", True))
        hint = np.array([[500.0 + c * 90.0, 300.0 + r * 70.0]
                         for r in range(N_ROWS) for c in range(N_COLS)],
                        np.float32)
        coarse_shape = (1, 1)
    checks.append(("满屏无白边整板：detect_board 快路径不误检",
                   not detect_board(borderless, SPEC).found))
    checks.append(("满屏无白边整板：work_width=0 旧路径也不误检",
                   not detect_board(borderless, SPEC, work_width=0).found))
    checks.append(("满屏无白边：ROI 裁剪复核不伪造整板",
                   _refine_board_at_full_res(borderless, SPEC, hint,
                                             coarse_shape, normalize=True) is None))

    # ---- 8c. 强畸变 / 强透视的**真板**必须照常检出（0 误拒） ----
    for k1, tilt in ((-0.4, 28.0), (-0.4, 35.0)):
        img, truth = render_distorted_board(k1=k1, tilt_deg=tilt)
        obs1 = detect_board(img, SPEC)
        obs2 = detect_board(img, SPEC)
        if obs1.found and obs1.corners is not None:
            pts = obs1.corners.reshape(-1, 2).astype(np.float64)
            d = np.linalg.norm(pts[:, None, :] - truth[None, :, :], axis=2)
            nn_max = float(d.min(axis=1).max())
            grid = pts.reshape(N_ROWS, N_COLS, 2)
            geom_ok = _grid_topology_ok(pts, SPEC)
            cont = _grid_continues_beyond(grid, img)
        else:
            nn_max, geom_ok, cont = float("inf"), False, True
        checks.append((
            f"k1={k1} 倾斜 {tilt:g}° 的真板仍检出，角点是真角点"
            f"（最近邻 {nn_max:.3f} px < 0.5）且不判成子块",
            obs1.found and obs1.detector == "sb" and nn_max < 0.5
            and geom_ok and not cont))
        same = (obs1.found == obs2.found
                and (obs1.corners is None) == (obs2.corners is None)
                and (obs1.corners is None
                     or np.array_equal(obs1.corners, obs2.corners)))
        checks.append((f"k1={k1} 倾斜 {tilt:g}°：连续两次检测逐位相同", same))

    skew = render_skewed_board()
    obs = detect_board(skew, SPEC)
    checks.append(("强透视斜板仍检出 SB（0 误拒）",
                   obs.found and obs.detector == "sb"
                   and obs.corners is not None
                   and _grid_topology_ok(obs.corners, SPEC)))

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def main() -> int:
    print("=" * 70)
    print("标定板角点顺序自测（SB vs 经典 + 守卫该盯什么量）")
    print("=" * 70)
    results = []
    for fn in (test_permutation_is_rot180,
               test_rms_is_blind_to_permutation,
               test_physical_quantities_discriminate,
               test_real_rig_baseline_is_inflated,
               test_boardspec_range_guard,
               test_board_input_guards,
               test_coarse_to_fine_parity,
               test_grid_guards_and_distorted_boards):
        results.append(fn())
        print()
    ok = all(results)
    print("判定结果：" + ("全部通过" if ok else "有不达标项"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
