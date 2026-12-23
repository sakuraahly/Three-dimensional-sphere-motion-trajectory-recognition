"""叠加层缩放自测：`viz.scale` 必须让**整张图的所有元素**一起缩放。

为什么需要它
------------
`sphere_tracker/pipeline.py` 的 `render()` 会先按 `cfg.viz.scale` 放大画布，
再往上面画叠加。**画布放大了、坐标没放大**，叠加就会画到画面外。

这个 bug 真的存在过（2026-10-10 修）：

| 元素 | 修复前 |
| ---- | ------ |
| 轨迹 `draw_trail` | 用 `TrailPoint` 的**原始坐标** → 画到画面外 |
| 检测圆 `draw_detection` | 用 `det.x/det.y/det.radius` 的**原始值**，连 `det.contour` 也没缩放 |
| 预测线 `draw_prediction` | **只有它乘了 scale**（同一张图里一半缩放、一半没缩放） |
| HUD `draw_hud` | 字号写死 0.52，不跟 scale |

后果：`run_realtime.py --scale 2` 时圆和轨迹画在画面外，
看起来像"检测不到"，而它**只是画错地方了**。

判据：尺度不变性（**不是**像素相等）
-----------------------------------
语义（本次定死）：`viz.scale = k` 的含义是「整张原始图的 k 倍」，几何与文字全按 k 缩放。
所以每个叠加元素的**外接框**在 scale=k 时必须恰好是 scale=1 时的 **k 倍**。

⚠️ 走过的两条弯路，都记在这里免得重犯：

1. **"整图不一致率 < 固定阈值"抓不到 bug** —— 叠加只占全图 ~6%，
   整块画错位置也只有 5~7%，永远低于任何合理阈值。
   变异测试当场证明：把 5 处 scale 逐个去掉，只有 1 处能红。
   → 判据必须**只在内容像素上算**。
2. **"render(k) ≈ resize(render(1))" 在像素上不成立** ——
   抗锯齿是按各自分辨率算的，实测内容像素上差 86%，**那不是 bug**。
   → 不要拿"近似"当等式；改用**尺度不变性**：外接框按 k 缩放。
   它对颜色纯度不敏感（只取包围盒），因此不会被"圆被预测线盖住"这类遮挡影响。

反向自证（改了就会红）
--------------------
==================================  ==========================================  ========
改动                                注入方式                                    结果
==================================  ==========================================  ========
轨迹不乘 scale                       `draw_trail` 里去掉 `* scale`              exit=1
检测圆不乘 scale                     `draw_detection` 里去掉 `* scale`          exit=1
预测线不乘 scale                     `draw_prediction` 里去掉 `* scale`         exit=1
轮廓不乘 scale                       `draw_detection` 里 contour 那段不缩放     exit=1
==================================  ==========================================  ========

**本测试没覆盖的（如实写明，不假装覆盖了）**

- **HUD 内部几何**（`pad` / `lh` / `origin` 不乘 scale）：**不会红**。
  实测过：`pad = int(round(8*scale))` 改成 `pad = 8`，测试照样通过。
  原因是 HUD 面板的外接框**本来就被"原点 + 画布边界"框住** —— 它是从
  `(10*scale, 10*scale)` 画到画布右边界，所以内部调小 padding 根本不影响外框。
  这不是判据写松了，而是**这个量从外部不可观测**。
- **HUD 字号**（`fscale` 不乘 scale）：同理不可观测 —— 面板宽度由 `getTextSize`
  同时决定，两者混在一起分不开。
- 后果评估：这两项只影响"文字相对面板偏小/偏挤"，属**观感**，不是几何错位。
  真正会画错位置的（轨迹 / 圆 / 轮廓 / 预测线 / 面板整体位置）**全部覆盖**。

用法::

    python tests/selftest_viz_scale.py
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

from sphere_tracker.config import AppConfig, ColorConfig
from sphere_tracker.pipeline import SpherePipeline
from sphere_tracker.stats import Health
from sphere_tracker.types import Detection, FrameResult, TrailPoint
from sphere_tracker.viz import draw_3d_panel, hud_lines

W, H = 320, 240
BG = np.array([40, 40, 40], np.int16)
SCALE = 2.0
# 外接框的容差（像素，按 scale=1 的尺度算）。
# 抗锯齿与线宽/字号取整会让边界抖 1~5 px（实测预测线的起点差 5.0），
# 所以给 6 px；而"没乘 scale"的误差是**几十** px 级（实测差 64 px），仍然拦得住。
BBOX_TOL_PX = 6.0
# 颜色匹配：逐通道、宽容差（要把抗锯齿的边缘也算进去，才能得到完整外接框）
COLOR_TOL = 60
# 每种颜色至少要这么多像素才算"这个元素存在"
MIN_PIXELS = 20

TRAIL = np.array([0, 255, 255], np.int16)      # 青/黄（BGR，见 viz.py 的 base_color）
CIRCLE = np.array([0, 255, 0], np.int16)       # 绿（viz.py 的 color=(0,255,0)）
PRED = np.array([0, 140, 255], np.int16)       # 橙（BGR；viz.py 的 color=(0,140,255)）
ANY = None                                     # 不限颜色：所有非背景


def make_cfg(scale: float, hud: bool = False) -> AppConfig:
    """`hud` 默认**关**。

    ⚠️ 为什么几何判据要把 HUD 关掉：HUD 面板会**超出画布右边界**（文字太长时
    `draw_hud` 用 `min(x+w, frame.shape[1])` 截断）。被截断的元素**不满足**
    尺度不变性 —— scale=1 时被截到 320，scale=2 时被截到 640，
    两者不是 k 倍关系。那是**画布边界**的行为，不是缩放 bug。
    HUD 单独在第 4 节测。
    """
    cfg = AppConfig()
    cfg.viz.scale = scale
    cfg.viz.show_circle = True
    cfg.viz.show_prediction = True
    cfg.viz.show_hud = hud
    cfg.viz.show_mask = False
    cfg.viz.show_axes_3d = False
    # 关掉渐隐：否则轨迹颜色随位置变化，按固定色找不全
    cfg.viz.trail_enabled = True
    cfg.viz.trail_fade = False
    return cfg


def make_result() -> FrameResult:
    """斜穿画面的轨迹 + 一个检测圆（带轮廓）+ 一条预测线。"""
    trail = [TrailPoint(t=i * 0.05, x=40 + i * 8, y=60 + i * 4, score=1.0)
             for i in range(14)]
    cx, cy, r = 150.0, 90.0, 18.0
    contour = cv2.ellipse2Poly((int(cx), int(cy)), (int(r), int(r)), 0, 0, 360, 10)
    det = Detection(x=cx, y=cy, radius=r, score=0.9, method="color",
                    contour=contour.astype(np.float32))
    pred = np.array([[cx + 12 * i, cy + 6 * i] for i in range(6)], dtype=np.float64)
    return FrameResult(t=1.0, frame_index=7, detection=det, trail=trail,
                       prediction=pred, fps=30.0, detect_ms=12.0)


def render(scale: float, hud: bool = False, display_width: int | None = None) -> np.ndarray:
    """纯色背景上渲染（背景必须干净 —— 底图纹理会被算进"内容"）。

    `display_width` 传下去是为了第 6 节：它**只该影响几何，不该影响文字**。
    """
    frame = np.full((H, W, 3), BG.astype(np.uint8), np.uint8)
    return SpherePipeline(make_cfg(scale, hud=hud)).render(
        frame, make_result(), display_width=display_width)


def bbox(img: np.ndarray, color: np.ndarray | None, tol: int = COLOR_TOL):
    """某个颜色的像素外接框 (w, h, x0, y0)。`color=None` 表示所有非背景。"""
    if color is None:
        m = np.abs(img.astype(np.int16) - BG.reshape(1, 1, 3)).max(axis=2) > 25
    else:
        d = np.abs(img.astype(np.int16) - color.reshape(1, 1, 3))
        m = (d < tol).all(axis=2)
    ys, xs = np.nonzero(m)
    if len(xs) < MIN_PIXELS:
        return None, int(m.sum())
    return (int(xs.max() - xs.min()) + 1, int(ys.max() - ys.min()) + 1,
            int(xs.min()), int(ys.min())), int(m.sum())


ELEMENTS = (("轨迹", TRAIL), ("检测圆", CIRCLE), ("预测线", PRED), ("全部内容", ANY))


def test_every_element_scales_by_k() -> bool:
    """核心判据：每个元素的外接框在 scale=k 时恰为 scale=1 的 k 倍。"""
    print("----- 1. 每个叠加元素的尺寸与位置都按 k 缩放 -----")
    small, big = render(1.0), render(SCALE)
    print(f"  scale=1 画布 {small.shape[1]}x{small.shape[0]}，"
          f"scale={SCALE:g} 画布 {big.shape[1]}x{big.shape[0]}")

    checks = [("大图尺寸 = 小图 × k",
               big.shape[:2] == (int(H * SCALE), int(W * SCALE)))]
    for name, color in ELEMENTS:
        b1, n1 = bbox(small, color)
        b2, n2 = bbox(big, color)
        if b1 is None or b2 is None:
            print(f"  {name}：scale=1 {b1}（{n1}px）/ scale=k {b2}（{n2}px）")
            checks.append((f"{name} 在两种缩放下都能找到", False))
            continue
        # 期望：宽高与位置都 ×k；容差按 scale=1 的尺度给
        errs = [abs(b2[i] - b1[i] * SCALE) / SCALE for i in range(4)]
        ok = max(errs) <= BBOX_TOL_PX
        print(f"  {name}：scale=1 bbox(w,h,x,y)={b1} -> 期望 "
              f"{tuple(round(v * SCALE, 1) for v in b1)}；实际 {b2}；"
              f"最大误差 {max(errs):.1f}px（容差 {BBOX_TOL_PX:g}）")
        checks.append((f"{name} 的尺寸与位置都按 k 缩放（误差 ≤ {BBOX_TOL_PX:g}px）", ok))

    for nm, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {nm}")
    return all(ok for _n, ok in checks)


def test_everything_stays_inside_the_canvas() -> bool:
    """叠加不许被画布边缘裁掉 —— 修复前预测线会画到画面之外。"""
    print("----- 2. 叠加不许跑到画面外 -----")
    big = render(SCALE)
    h, w = big.shape[:2]
    b, n = bbox(big, ANY)
    if b is None:
        print("  [不达标] 画面上什么都没有")
        return False
    bw, bh, x0, y0 = b
    x1, y1 = x0 + bw - 1, y0 + bh - 1
    margins = (x0, y0, w - 1 - x1, h - 1 - y1)
    print(f"  内容 bbox=({x0},{y0})-({x1},{y1})  画布 {w}x{h}  像素 {n}")
    print(f"  四边留白 = {margins}"
          f"（修复前预测线会被画到画布外，这里会出现 0 或紧贴边）")

    checks = [
        ("画面里有内容", n > 0),
        ("四条边都留有余量（没有元素被画到画布外）", all(v > 2 for v in margins)),
    ]
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_scale_one_is_unchanged() -> bool:
    """scale=1 时行为不许变（默认路径）。"""
    print("----- 3. scale=1 的行为不变（默认路径） -----")
    img = render(1.0)
    b, n = bbox(img, ANY)
    print(f"  画布 {img.shape[1]}x{img.shape[0]}，内容像素 {n}"
          f"（{n / img.shape[0] / img.shape[1] * 100:.2f}%）bbox={b}")
    checks = [
        ("画布尺寸不变", img.shape[:2] == (H, W)),
        ("内容仍被画出", b is not None and n > 200),
    ]
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_hud_scales_too() -> bool:
    """HUD 也要跟 scale —— 单独测（几何判据里它是关着的，见 `make_cfg` 的说明）。

    ⚠️ **能验证到什么程度，这里要说清楚。** 走过的三条弯路：

    - 用**面积**不行：面积随倍率是 k²，但"行数/截断/抗锯齿"都掺进来，
      实测比值只有 3.84（不是 4），容差一放宽就抓不住变异。
    - 用**外接框宽度**也**抓不住字号**：面板自身的宽高也乘了 scale，
      墨迹外接框量到的其实是**面板**而不是文字 ——
      把 `fscale` 改回不缩放，宽度比依然是 2.00。**字体大小无法从外部观测。**
    - 最终判据 = **面板外接框的宽与高都按 k 缩放**。
      这正好覆盖真正会画错的部分（面板位置、内边距、行高）。
      **`fscale` 是否跟着缩放，本测试不声称能验证** —— 它的可见后果仅是文字
      相对面板偏小，属观感问题，不是几何错位。
    """
    print("----- 4. HUD 面板随 scale 变 -----")

    def hud_panel(img: np.ndarray):
        h, w = img.shape[:2]
        region = img[:, : w // 2]      # 只取左半，避开面板被画布右边界截断的影响
        m = np.abs(region.astype(np.int16) - BG.reshape(1, 1, 3)).max(axis=2) > 25
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            return None, 0
        return (int(xs.max() - xs.min()) + 1, int(ys.max() - ys.min()) + 1), int(m.sum())

    b1, n1 = hud_panel(render(1.0, hud=True))
    b2, n2 = hud_panel(render(SCALE, hud=True))
    if b1 is None or b2 is None:
        print(f"  scale=1 {b1}（{n1}px）/ scale=k {b2}（{n2}px）")
        print("  [不达标] HUD 没有画出来")
        return False
    rw, rh = b2[0] / b1[0], b2[1] / b1[1]
    print(f"  HUD 面板外接框：scale=1 {b1} -> 期望 "
          f"({b1[0] * SCALE:.0f}, {b1[1] * SCALE:.0f})；实际 {b2}")
    print(f"  宽比 {rw:.2f} / 高比 {rh:.2f}（应都约 {SCALE:g}）")
    print("  注：面板的**内部**几何（padding/行高）与字号从外部不可观测 ——")
    print("      面板外框由「原点 + 画布边界」框住，见文件头的「本测试没覆盖的」。")

    checks = [
        ("HUD 确实画出来了", n1 > 50 and n2 > 50),
        (f"面板宽度按 k 缩放（{0.9 * SCALE:.1f}~{1.15 * SCALE:.1f}）",
         0.9 * SCALE < rw < 1.15 * SCALE),
        (f"面板高度按 k 缩放（{0.9 * SCALE:.1f}~{1.15 * SCALE:.1f}）", 
         0.9 * SCALE < rh < 1.15 * SCALE),
    ]
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_hud_text_is_immune_to_display_width() -> bool:
    """第 6 节：**显示缩放的倍率不许作用在文字上**（2026-10-14 用户的反馈）。

    ## 这一节补的是第 4 节明确"不声称能验证"的那个洞

    第 4 节写着「**`fscale` 是否跟着缩放，本测试不声称能验证** ——
    它的可见后果仅是文字相对面板偏小，属观感问题」。**那句评估是错的**：
    实际后果不是"偏小"，是**根本认不出来**。

    用户实测反馈原话：「为什么字还是如此模糊，这种文字应该设置为
    不受清晰度设置影响」。查下来是第二个、独立的字号问题：

    - 第 4 节覆盖的是「先缩图再画字」那个回归（已修，`pipeline.render()` 有记录）；
    - 而**字号本身**仍被 `display_width` 折进去的 `scale` 乘小：
      实时默认 `display_width=960`（1920 的 0.5 倍）→ `fscale=0.52*0.5=0.26`、
      笔画 `max(1,...)` 退到 **1 px**、行高 `20*0.5=10 px`。
      **字不是被重采样糊掉，是被缩到 10 像素高。**

    `display_width` 存在的唯一理由是省 `cv2.imshow` 的缩放开销
    （实测 17.74 ms → 1.84 ms/帧），它是**性能手段，不是显示意图**，
    所以没有理由把信息面板一起缩小。

    ## 判据为什么这次**能**从外部观测（第 4 节说不能）

    第 4 节量的是**面板**墨迹（相对背景色），面板框由"原点 + 画布边界"决定，
    所以量到的是面板不是字。这里换个量法：`draw_hud` 的**文字是纯白 (255,255,255)**，
    而底图是纯色背景 —— 所以「近白像素」的外接框**就是字形本身**，
    面板的黑底与背景都不满足。
    """
    print("----- 6. HUD 文字不随 display_width 变 -----")

    # ⚠️ 这一节**必须用全尺寸底图（1920x1080）**，不能用本文件默认的 `W, H = 320, 240`。
    # 原因：HUD 是"左上角一块按文字宽度自适应的面板"，实测 3 行文字的框就有
    # 350x53。底图只有 320 宽时，**面板会超出画布右边界被 `min(x+w, ...)` 截断**，
    # 于是"近白像素的外接框"量到的是**被裁掉的字**，而不是字本身 ——
    # 我第一版就是这么搭的台子：量出来 236x91 / 150x72 / 75x50，
    # 看起来像"文字跟着 display_width 缩"，其实**代码是对的、判据是错的**。
    # （`draw_hud` 的截断行为本身见第 4 节的说明，那里也踩过同一个坑。）
    #
    # ⚠️⚠️ **还必须只画 HUD**：轨迹的采样点是纯白 `(255,255,255)` 的实心小圆
    # （`draw_trail` 最后那段 `cv2.circle(..., (255,255,255), -1)`），
    # 它们同样满足"近白"判据，会把外接框一路撑到轨迹所在的位置 ——
    # 我第二版就是被这个骗了：同一个 display_width 下量到 91 而不是 53，
    # 差值恰好等于那些白点。所以这一节用 `hud_only` 把其余叠加全关掉。
    FRAME_W, FRAME_H = 1920, 1080

    def hud_only(scale: float) -> AppConfig:
        cfg = make_cfg(scale, hud=True)
        cfg.viz.trail_enabled = False
        cfg.viz.show_circle = False
        cfg.viz.show_prediction = False
        return cfg

    def render_full(scale: float, display_width: int | None = None) -> np.ndarray:
        frame = np.full((FRAME_H, FRAME_W, 3), BG.astype(np.uint8), np.uint8)
        return SpherePipeline(hud_only(scale)).render(
            frame, make_result(), display_width=display_width)

    def glyph_box(img: np.ndarray):
        """纯白字形的外接框（宽, 高）。底图与面板黑底都不是近白。"""
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ys, xs = np.nonzero(g > 200)
        if len(xs) == 0:
            return None
        return (int(xs.max() - xs.min()) + 1, int(ys.max() - ys.min()) + 1)

    full = glyph_box(render_full(1.0))
    half = glyph_box(render_full(1.0, display_width=FRAME_W // 2))
    quarter = glyph_box(render_full(1.0, display_width=FRAME_W // 4))
    print(f"  字号外接框：display_width={FRAME_W} {full}"
          f" / {FRAME_W // 2} {half} / {FRAME_W // 4} {quarter}")
    if full is None or half is None or quarter is None:
        print("  [不达标] 有一档没量到文字")
        return False

    # 显式放大意图必须仍然生效：viz.scale=2 时文字也该变大（这是既有契约）
    doubled = glyph_box(render_full(SCALE))
    ratio = (doubled[1] / full[1]) if doubled else 0.0
    print(f"  viz.scale={SCALE:g} 时字号外接框 {doubled}，高比 {ratio:.2f}"
          f"（应约 {SCALE:g} —— 显式放大意图仍然生效）")

    checks = [
        (f"display_width 缩到 1/2，文字**逐像素不变**（{full} -> {half}）", full == half),
        (f"display_width 缩到 1/4，文字仍逐像素不变（{full} -> {quarter}）",
         full == quarter),
        ("文字确实量到了（不是空框）", full[1] >= 8 and full[0] >= 40),
        (f"显式 viz.scale={SCALE:g} 仍让文字变大（高比 {ratio:.2f}）",
         0.9 * SCALE < ratio < 1.2 * SCALE),
    ]
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_3d_panel_text_scales() -> bool:
    """3D 面板内部的**文字**也要跟 scale。

    面板的画布由调用方按 `scale` 给尺寸（`pipeline.py` 传 `size=(320*k, 240*k)`），
    但**字号不会因为画布变大而自动变大** —— `draw_3d_panel` 里原来写死 `0.42/0.38`，
    所以 `viz.scale=2` 时面板里的一切实测比外面小一半。2026-10-10 修。

    判据用**标题文字的高度**：它是干净的一维量，且正是被改的那个。
    不整块量面板，因为面板里还叠着**数据投影**（坐标跟着 `size` 走，是另一回事，
    放大后相对观感本来就不同）——混在一起量会得到一条抓不住 bug 的判据。
    """
    print("----- 5. 3D 面板的标题文字随 scale 变 -----")

    def title_ink_height(scale: float) -> int:
        hist = np.array([[10 + i, 20 + i * 2, 300 + i * 5] for i in range(12)], dtype=np.float64)
        pred = np.array([[30 + i, 40 + i, 350 + i * 5] for i in range(6)], dtype=np.float64)
        panel = draw_3d_panel(size=(int(320 * scale), int(240 * scale)),
                              history=hist, prediction=pred, scale=scale)
        # ⚠️ 量程必须**只圈住标题那一行**。
        # 第一版取"上面 1/4 且靠左 3/4"，把 y=30*scale 处的 "top view" 标签也圈了进去
        # —— 那行的位置也乘了 scale，于是变异后比值仍有 1.81，判据抓不住。
        # 标题的基线在 16*scale、字号 0.42*scale（≈10*scale 高），所以 [0, 22*scale) 够。
        band = panel[: max(2, int(round(22 * scale))), :]
        m = np.abs(band.astype(np.int16) - np.array([28, 28, 28], np.int16)).max(axis=2) > 25
        ys, _xs = np.nonzero(m)
        return 0 if len(ys) == 0 else int(ys.max() - ys.min()) + 1

    h1, h2 = title_ink_height(1.0), title_ink_height(SCALE)
    ratio = h2 / max(h1, 1)
    print(f"  标题文字高度：scale=1 -> {h1}px；{SCALE:g} -> {h2}px；比值 {ratio:.2f}"
          f"（字号×k 时应约 {SCALE:g}）")
    checks = [
        ("两种缩放下标题都画出来了", h1 > 2 and h2 > 2),
        (f"文字高度比 ≈ k（{0.9 * SCALE:.1f}~{1.25 * SCALE:.1f}）"
         f"—— 抓「面板字号没跟 scale」", 0.9 * SCALE < ratio < 1.25 * SCALE),
    ]
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_content_area_grows_with_k_squared() -> bool:
    """内容**面积**应随 k² 增长（线宽/半径/字号都乘了 k）。"""
    print("----- 8. 内容面积随 k² 增长 -----")
    _, n1 = bbox(render(1.0), ANY)
    _, n2 = bbox(render(SCALE), ANY)
    ratio = n2 / max(n1, 1)
    expect = SCALE ** 2
    print(f"  内容像素：1 -> {n1}；{SCALE:g} -> {n2}；比值 {ratio:.2f}"
          f"（预期 ≈ {expect:g}）")
    checks = [
        (f"面积比值落在 k² 的 0.6~1.6 倍（{expect * 0.6:.1f}~{expect * 1.6:.1f}）",
         expect * 0.6 < ratio < expect * 1.6),
    ]
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_hud_separates_the_three_frame_rates() -> bool:
    """HUD 必须把 **cap / loop / detect** 三个口径分开写，且**永不出现裸 `FPS`**。

    改之前第一行是 `FPS {result.fps}` —— 而 `result.fps` 量的是**主循环**速率，
    **不是相机采集帧率**。两件事在画面上长得一样，但含义差很远：

    - 主循环 15 fps 可能是"相机 30 fps 但检测太慢"，也可能是"相机只给了 15 fps"；
    - 只看一个数**分不出是哪一种**，"往哪个方向优化"纯靠猜。

    这正是 §10.10 与坑清单反复引用的"走错方向的根因"。
    """
    print("----- 6. HUD 的三个帧率口径分得开 -----")
    cfg = make_cfg(1.0)
    result = make_result()

    # 没接 Health 时：只能说清这是"loop"，不许再叫 FPS
    fallback = " ".join(hud_lines(result, cfg))
    has_bare_fps = "FPS" in fallback.upper().replace("LOOP", "")
    print(f"  未接 Health：{fallback.strip()[:76]}")
    print(f"    含裸 FPS = {has_bare_fps}（必须 False）")

    h = Health()
    h.note_capture(capture_ms=33.3, frame_age_ms=4.0)     # -> cap ≈ 30.0
    h.end_frame(detect_ms=12.5, process_ms=40.0)          # -> loop ≈ 25.0
    line = " ".join(hud_lines(result, cfg, health=h))
    print(f"  接了 Health：{line.strip()[:86]}")
    checks = [
        ("未接 Health 时也不出现裸 `FPS`（裸 FPS 就是歧义来源）", not has_bare_fps),
        ("未接 Health 时明确写 `loop`", "loop" in fallback),
        ("接了 Health 后有 `cap`", "cap" in line),
        ("接了 Health 后有 `loop`", "loop" in line),
        ("接了 Health 后有 `detect`", "detect" in line),
        ("三个数都在同一行（一眼能对比）",
         all(k in line.split("method")[0] for k in ("cap", "loop", "detect"))),
        ("cap 与 loop 是**不同**的值（否则等于没分开）",
         abs(h.capture_fps - h.loop_fps) > 0.5),
    ]
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_hud_shows_stall() -> bool:
    """采集停住时 HUD 必须打出来。

    **没有这个提示，"球没动"与"相机没了"在画面上完全一样** ——
    那是本项目头号成本（出事了但没人知道）最纯粹的形态。
    """
    print("----- 7. 采集停住时 HUD 打 STALL -----")
    cfg = make_cfg(1.0)
    result = make_result()
    quiet = " ".join(hud_lines(result, cfg))
    result.stalled = True
    loud = " ".join(hud_lines(result, cfg))
    print(f"  stalled=False：{'STALL' in quiet}（必须 False）")
    print(f"  stalled=True ：{'STALL' in loud}（必须 True）")
    line = [ln for ln in hud_lines(result, cfg) if "STALL" in ln]
    if line:
        print(f"    {line[0]}")
    checks = [
        ("正常时不打 STALL（不许误报）", "STALL" not in quiet),
        ("停住时打 STALL", "STALL" in loud),
        ("提示里说清了是什么问题（不只是「卡住」）",
         any(k in loud for k in ("相机", "采集"))),
    ]
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_display_width_contract() -> bool:
    """`render(display_width=...)` 的契约（2026-10-14 加）。

    ## 这一节守什么

    实测 `cv2.imshow` 把 1920x1080 的图缩进窗口显示要 **17.74 ms/帧**，
    而先把图缩到 960x540 再 imshow 只要 **1.84 ms** —— 便宜 9.6 倍。
    实测对照（同机同相机、各跑 20 秒、取最后三次采样）：

        --display-width 0    （1920x1080 显示，旧行为）  loop 65.2 fps
        --display-width 960  （新默认）                  loop 78.5 fps

    所以 `display_width` 是**流畅度**的一根支柱，钉三件事：

    1. 输出图**宽度确实是**要的那个值（否则"没生效"没人发现）；
    2. **叠加层跟着缩**（否则圈会画在错误的像素位置上 —— 比不缩更糟）；
    3. `None` / `0` 时行为**与从前完全一致**（不改旧路径）。

    第 2 条最要紧：只缩图不缩坐标，圈就偏了。
    """
    print("----- display_width：只缩输出图，叠加层必须跟着缩 -----")
    cfg = AppConfig()
    cfg.viz.show_mask = False
    pipe = SpherePipeline(cfg)
    base = np.full((1080, 1920, 3), 40, np.uint8)
    result = None
    for i in range(8):
        f = base.copy()
        cv2.circle(f, (860 + i * 20, 540), 120, (205, 205, 205), -1)
        result = pipe.process(f, i * 0.033)
    if result is None:                                        # 理论上不会
        print("  [不达标] pipeline 没能产生结果")
        return False

    checks: list[tuple[str, bool]] = []

    for want in (480, 960, 1280):
        out = pipe.render(base, result, display_width=want)
        gw, gh = out.shape[1], out.shape[0]
        expect_h = round(1080 * want / 1920)
        print(f"  display_width={want:5} -> 输出 {gw}x{gh}（高度期望 {expect_h}）")
        checks.append((f"display_width={want} 时输出宽度就是 {want}", gw == want))
        checks.append((f"display_width={want} 时高度按比例", abs(gh - expect_h) <= 2))

    for kw in (None, 0):
        out = pipe.render(base, result, display_width=kw)
        print(f"  display_width={kw!r:5} -> 输出 {out.shape[1]}x{out.shape[0]}（应为原尺寸）")
        checks.append((f"display_width={kw!r} 保持原尺寸（旧路径不变）",
                       out.shape[1] == 1920 and out.shape[0] == 1080))

    # ---- 叠加层跟着缩：比较"内容重心"的相对位置 ----
    #
    # 判据要选对。直接比像素没意义（采样分辨率不同）。
    # 用**亮度重心**：叠加层（亮圈、亮线、白字）会把它拉向球所在的位置。
    # 若坐标没跟着缩，小图里的圈会落在完全错误的地方，重心差到几百像素；
    # 正常缩放的抗锯齿差异只有几个像素 —— 两者量级差两个数量级，判得开。
    big = pipe.render(base, result, display_width=None)
    small = pipe.render(base, result, display_width=960)
    big_small = cv2.resize(cv2.cvtColor(big, cv2.COLOR_BGR2GRAY),
                           (small.shape[1], small.shape[0]),
                           interpolation=cv2.INTER_AREA)
    g_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    def centroid(g: np.ndarray) -> tuple[float, float]:
        m = g.astype(np.float32)
        m -= m.min()
        tot = float(m.sum()) or 1.0
        ys, xs = np.indices(m.shape)
        return float((xs * m).sum() / tot), float((ys * m).sum() / tot)

    cb, cs = centroid(big_small), centroid(g_small)
    dx, dy = abs(cb[0] - cs[0]), abs(cb[1] - cs[1])
    print(f"  内容重心：大图缩后 ({cb[0]:.1f},{cb[1]:.1f})  小图 ({cs[0]:.1f},{cs[1]:.1f})"
          f"  差 ({dx:.1f},{dy:.1f}) px")
    # ⚠️ 这条**是冗余护栏**，如实说明：把 `scale` 改成 1.0（缩了图却按原坐标画）
    # 时，本节第 1~8 节的"轨迹/检测/预测随 k 缩放"断言会**先**红，
    # 所以重心这条抓不到"独家"的 bug。留着它是因为它检查的是**端到端对齐**
    # （叠加层相对图像内容的位置），而不是"某个函数有没有用 scale"——
    # 将来若有叠加层不走 `scale` 参数而是自己算坐标，它才是唯一的守门人。
    checks.append(("叠加层位置随图一起缩（重心偏差 < 40px；不缩会差几百 px）"
                   "（与前面的 scale 断言冗余，留作端到端对齐检查）",
                   dx < 40 and dy < 40))

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_detect_width_rescales_coordinates() -> bool:
    """`pipe.set_detect_width()` 的契约（2026-10-14 加）。

    ## 这一节守什么

    实测（1080p、**真实纹理**画面 —— 书架那种）：

        color    17.8 ms
        hough  4384.9 ms   ← 4.4 秒一帧
        fusion 3740.5 ms   ← 3.7 秒一帧

    而同样的帧若是**纯色合成图**，`hough` 只要 132 ms。差别在于 `HoughCircles`
    先做 Canny，纹理一多边缘就爆炸。**真实房间永远是纹理丰富的**，
    所以"合成图上测得挺快"没有参考价值 —— 这是本项目的老教训。

    降检测分辨率是有效的杠杆，但降了分辨率就**必须把坐标换算回原图**：
    不换算的话，圈画在错位置，而且**半径错一倍 → 三维深度错一倍**
    （`camera.depth_from_radius` 直接吃半径）。

    判据：**同一个球，在不同 `detect_width` 下解出的圆心/半径必须一致**
    （换算正确 → 一致；漏换算 → 差一个倍率）。
    """
    print("----- detect_width：检测在缩图上跑，坐标必须换算回原图 -----")
    checks: list[tuple[str, bool]] = []

    # 造一个"灰底 + 一个大白球"的帧：color 检测器对它有稳定响应。
    # 球放在**非中心**位置，这样"位置错一个倍率"会立刻暴露。
    H, W = 1080, 1920
    frame = np.full((H, W, 3), 60, np.uint8)
    truth_x, truth_y, truth_r = 1300.0, 400.0, 90.0

    def make() -> np.ndarray:
        f = frame.copy()
        cv2.circle(f, (int(truth_x), int(truth_y)), int(truth_r),
                   (235, 235, 235), -1)
        return f

    got: dict[int, tuple[float, float, float]] = {}
    for dw in (0, 960, 640):
        cfg = AppConfig()
        cfg.detector.color = ColorConfig.preset("white_ball")   # 白色球的预设
        pipe = SpherePipeline(cfg)
        if dw:
            pipe.set_detect_width(dw)
        res = None
        for i in range(3):                          # 跑几帧让内部状态稳
            res = pipe.process(make(), i * 0.033)
        det = res.detection
        if det is None:
            print(f"  detect_width={dw or '原始':>6} -> **没检出**")
            checks.append((f"detect_width={dw} 时能检出球", False))
            continue
        got[dw] = (det.x, det.y, det.radius)
        print(f"  detect_width={dw or '原始':>6} -> "
              f"({det.x:7.1f},{det.y:6.1f}) r={det.radius:6.1f}"
              f"   真值 ({truth_x:.0f},{truth_y:.0f}) r={truth_r:.0f}")

    checks.append(("三种检测宽度都能检出球", len(got) == 3))
    if len(got) == 3:
        base = got[0]
        for dw in (960, 640):
            g = got[dw]
            dx = abs(g[0] - base[0])
            dy = abs(g[1] - base[1])
            dr = abs(g[2] - base[2])
            print(f"  detect_width={dw} 与原始分辨率之差："
                  f"位置 ({dx:.1f},{dy:.1f}) px  半径 {dr:.1f} px")
            # 换算正确 -> 差在抗锯齿/取整的量级（几 px）；
            # 漏换算 -> 位置差几百 px、半径差一个倍率。两者量级完全不同。
            checks.append((f"detect_width={dw} 时**位置**换算正确（误差 < 15px，"
                           f"漏换算会差几百 px）", dx < 15 and dy < 15))
            checks.append((f"detect_width={dw} 时**半径**换算正确（误差 < 15px，"
                           f"漏换算会差一个倍率 —— 深度会跟着错）", dr < 15))
        # 与真值比：确认球确实被找到对的地方（不只是"两次都错得一样"）
        bx, by, br = base
        checks.append(("原始分辨率下与真值一致（位置 < 15px、半径 < 20px）",
                       abs(bx - truth_x) < 15 and abs(by - truth_y) < 15
                       and abs(br - truth_r) < 20))

    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_mono_visualization_contract() -> bool:
    """第 9 节：单目三维可视化的 schema / 扫描 / 0 检出判据（2026-10-29 增）。

    ## 为什么这一节存在

    用户原话："主界面 3D 查看器只能查看双目会话的内容，单目那里没有查看器"。
    查下去比"没有入口"更糟：单目离线检测**什么都没测到却静默报成功**
    （现场 288 帧的一段，默认 ``color`` 40 帧里检出 0 帧，退出码 0、
    CSV 写出但 x/y 全空）。三件事必须钉住：

    1. 单目**本来就有**三维（``Z=f·D/(2r)``），导出的文件要能被查看器读；
    2. 那个文件**不能冒充双目** —— schema 必须不同名（尺度来源不同：
       先验 vs 视差），把 `mode` 读成 mono；
    3. **2026-11-14 新原则**：质量差也要能出结果、不中止程序，只有错误才紧急。
       0 检出（``hits==0``）→ 退出码 **0**、三份产物**照常写**，但每份带显眼
       degraded 标记 + stdout 醒目诊断；``total==0``（一帧没读到）才是真错误 → 退出码 2。
       低检出仍是一行警告 + exit 0（已符合新原则的范例，保持不动）。

    当年"0 检出不写空文件"是为防"看起来成功"那个坑；现在不靠不写文件，
    而靠"写了、但一眼看得出是空的"（vis-json 顶层 ``quality.degraded``）。

    全部用 `tempfile`：判据不许依赖这台机器录过什么；端到端判据用
    ``tempfile.mkdtemp()`` + ``finally: shutil.rmtree`` 造一段无球图片序列真跑。
    """
    print("----- 9. 单目可视化：schema / 扫描 / 检出判据 -----")
    import json
    import tempfile

    from apps.run_video import (LOW_HIT_RATE, build_vis, hit_report,
                                session_name)
    from apps.view_3d import (MONO_SCHEMA, is_mono, load_view, scan_sources,
                             source_label)

    checks: list[tuple[str, bool]] = []

    def ck(label: str, ok: bool, detail: str = "") -> None:
        print(f"  [{'通过' if ok else '不达标'}] {label}"
              + (f"（{detail}）" if detail else ""))
        checks.append((label, ok))

    # ---- 1. 生产者 → 磁盘 → 查看器：一条真链路 ----
    rows = [{"frame": i, "t": round(i / 30, 5), "coasting": 0 if i % 5 else 1,
             "X_m": 0.01 * i, "Y_m": 0.02, "Z_m": 0.8 + 0.001 * i}
            for i in range(6)]
    rows.append({"frame": 6, "t": 0.2, "coasting": ""})   # 没有 position_3d 的行
    with tempfile.TemporaryDirectory() as tmp:
        sess = Path(tmp) / "20260101-000000"
        (sess / "derived").mkdir(parents=True)
        vis = build_vis(rows, session=session_name(sess / "clip.mkv"),
                        source="clip.mkv", ball_diameter_mm=21.6, fx=1387.5,
                        created="2026-01-01 00:00:00")
        assert vis is not None
        f = sess / "derived" / "visualization.json"
        f.write_text(json.dumps(vis, ensure_ascii=False, indent=2), encoding="utf-8")

        data = load_view(f)
        ck("查看器能读单目文件，且点数 = 有 position_3d 的行数（6，不是 7）",
           len(data["trajectory"]) == 6, f"{len(data['trajectory'])} 点")
        ck("mode 读成 mono（不冒充双目）",
           data.get("mode") == "mono" and is_mono(data),
           f"schema={data.get('schema')} mode={data.get('mode')}")
        ck("schema 与双目**不同名**（同名会让下游以为在读视差测量）",
           data.get("schema") == MONO_SCHEMA
           and data.get("schema") != "sphere-stereo-visualization",
           str(data.get("schema")))
        ck("尺度来源可追溯（D / fx 都落盘，不是缺省值）",
           abs(float(data["ball_diameter_mm"]) - 21.6) < 1e-6
           and abs(float(data["fx"]) - 1387.5) < 1e-6,
           f"D={data.get('ball_diameter_mm')} fx={data.get('fx')}")
        ck("confident = not coasting（跟踪器外推的点不许算可信）",
           [p["confident"] for p in data["trajectory"]]
           == [not bool(r.get("coasting")) for r in rows[:6]],
           str([p["confident"] for p in data["trajectory"]]))

        found = scan_sources(roots=(Path(tmp),))
        ck("扫描能把单目会话列进来（以前只扫双目根）",
           [q.parent.parent.name for q in found] == ["20260101-000000"],
           str([q.name for q in found]))
        if found:
            label = source_label(found[0])
            ck("下拉文案带 [单目] 前缀（一眼分出类型）",
               label.startswith("[单目]"), label)

        # ---- 2. 空轨迹 / 错 schema：必须抛错，不许"读进来 0 点" ----
        bad = Path(tmp) / "bad_schema" / "derived"
        bad.mkdir(parents=True)
        (bad / "visualization.json").write_text(
            json.dumps({"schema": "sphere-visualization", "version": 1,
                        "trajectory": [{"xyz": [0, 0, 1]}]}), encoding="utf-8")
        try:
            load_view(bad / "visualization.json")
            ck("错 schema 抛错（没有被当成双目放过）", False)
        except ValueError as exc:
            ck("错 schema 抛错（没有被当成双目放过）", True, str(exc)[:40])

        # ---- 2b. 空结果 = 降级视图（不抛错、也不是"读进来 0 点当成功"）----
        # 查看器侧 2026-11-11 已修好：load_view 对「空 visualization.json /
        # 空 traj3d.json / 目录里只有 left.mkv」都返回 degraded=True +
        # degraded_reason，不抛异常。这组钉住"质量差也出结果"在查看器那头成立。
        empty = Path(tmp) / "empty" / "derived"
        empty.mkdir(parents=True)
        (empty / "visualization.json").write_text(
            json.dumps({"schema": MONO_SCHEMA, "version": 1, "mode": "mono",
                        "trajectory": []}), encoding="utf-8")
        d1 = load_view(empty / "visualization.json")
        ck("空 visualization.json → 降级视图（degraded=True + 原因非空，不抛错）",
           d1.get("degraded") is True and bool(d1.get("degraded_reason")),
           str(d1.get("degraded_reason"))[:40])

        empty2 = Path(tmp) / "empty2" / "derived"
        empty2.mkdir(parents=True)
        (empty2 / "traj3d.json").write_text(
            json.dumps({"schema": "sphere-stereo-visualization", "version": 1,
                        "trajectory": []}), encoding="utf-8")
        d2 = load_view(empty2 / "traj3d.json")
        ck("空 traj3d.json → 降级视图（degraded=True + 原因非空）",
           d2.get("degraded") is True and bool(d2.get("degraded_reason")),
           str(d2.get("degraded_reason"))[:40])

        only_mkv = Path(tmp) / "only_mkv"
        only_mkv.mkdir(parents=True)
        (only_mkv / "left.mkv").write_bytes(b"")
        d3 = load_view(only_mkv)
        ck("目录里只有 left.mkv、没有三维 JSON → 降级视图（不抛错）",
           d3.get("degraded") is True and bool(d3.get("degraded_reason")),
           str(d3.get("degraded_reason"))[:40])

    # ---- 3. 生产侧的判据：0 检出 / 低检出 / 正常 ----
    empty_vis = build_vis([{"frame": 0, "t": 0.0, "coasting": ""}],
                          session="s", source="c.mkv", ball_diameter_mm=21.6,
                          fx=1000.0)
    ck("0 检出 → build_vis 返回 dict（不是 None，照常写文件）",
       isinstance(empty_vis, dict))
    ck("0 检出 → quality.degraded is True / n_points==0 / trajectory 为空",
       empty_vis["quality"]["degraded"] is True
       and empty_vis["n_points"] == 0 and empty_vis["trajectory"] == [],
       f"quality={empty_vis['quality']}")
    ck("0 检出 → quality 带 verdict=zero_hit / grade=degraded / warnings 非空",
       empty_vis["quality"]["verdict"] == "zero_hit"
       and empty_vis["quality"]["grade"] == "degraded"
       and bool(empty_vis["quality"]["warnings"]),
       str(empty_vis["quality"]["verdict"]))
    ck("有三维点 → quality.degraded is False（正常结果不许被误标降级）",
       build_vis([{"frame": 0, "t": 0.0, "coasting": 0,
                   "X_m": 0.1, "Y_m": 0.2, "Z_m": 0.8}],
                 session="s", source="c.mkv", ball_diameter_mm=21.6,
                 fx=1000.0)["quality"]["degraded"] is False)

    code, lines = hit_report(0, 40, "color")
    txt = "\n".join(lines)
    ck("0 检出 → 退出码 0（质量差不中止程序，不是 2）", code == 0, f"EXIT={code}")
    ck("0 检出的诊断里写了当前检测器 + 该改试哪个",
       "color" in txt and "--method hough" in txt and "--method fusion" in txt,
       txt.splitlines()[1].strip() if len(lines) > 1 else "")
    ck("0 检出的诊断不静默（[降级] + degraded 标记 + 「看起来成功」）",
       "[降级]" in txt and "degraded" in txt and "看起来成功" in txt)
    ck("total==0（一帧没读到，真错误）→ 退出码仍是 2",
       hit_report(0, 0, "color")[0] == 2)

    code_w, lines_w = hit_report(3, 40, "motion")
    ck(f"低检出（7.5% < {LOW_HIT_RATE:.0%}）→ 退出码仍是 0（有数据不假装失败）",
       code_w == 0 and any("[警告]" in ln for ln in lines_w),
       f"EXIT={code_w}")

    code_ok, lines_ok = hit_report(38, 40, "hough")
    ck("正常检出 → 退出码 0 且不告警", code_ok == 0 and not lines_ok)

    # ---- 4. 端到端：0 检出真跑 run_video.py → 三产物都在 + degraded 标记 ----
    # 纯色无球图片序列（hough 的 Canny 找不到圆 ⇒ 稳定 0 检出）。
    # tempfile.mkdtemp() + finally: shutil.rmtree，绝不写项目里的 data/ 等目录。
    import os
    import shutil
    import subprocess

    e2e_dir = tempfile.mkdtemp(prefix="mono_zero_hit_")
    try:
        root_e = Path(e2e_dir)
        frames_dir = root_e / "frames"
        frames_dir.mkdir()
        for i in range(4):
            cv2.imwrite(str(frames_dir / f"f_{i:03d}.png"),
                        np.full((64, 96, 3), 60, np.uint8))
        out_dir = root_e / "out"
        out_dir.mkdir()
        csv_p = out_dir / "traj.csv"
        vis_p = out_dir / "visualization.json"
        vid_p = out_dir / "annotated.mp4"
        cmd = [sys.executable, str(ROOT / "apps" / "run_video.py"),
               str(frames_dir), "--no-show", "--method", "hough",
               "--ball-diameter", "0.025",
               "--csv", str(csv_p), "--vis-json", str(vis_p), "--out", str(vid_p)]
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT),
                              encoding="utf-8", errors="replace", env=env)
        stdout = proc.stdout + proc.stderr
        ck("0 检出真跑 → 退出码 0（质量差不中止程序）",
           proc.returncode == 0, f"EXIT={proc.returncode}")
        ck("0 检出真跑 → CSV / vis-json / 标注视频三产物都在",
           csv_p.is_file() and vis_p.is_file() and vid_p.is_file(),
           f"csv={csv_p.is_file()} vis={vis_p.is_file()} vid={vid_p.is_file()} "
           f"sizes={[p.stat().st_size for p in (csv_p, vis_p, vid_p) if p.is_file()]}")
        ck("0 检出真跑 → 临时 .tmp.mp4 已原子改名（不残留）",
           not (out_dir / "annotated.tmp.mp4").exists())
        vis_data = (json.loads(vis_p.read_text(encoding="utf-8"))
                    if vis_p.is_file() else {})
        q = vis_data.get("quality", {})
        ck("0 检出真跑 → vis_json.quality.degraded is True",
           q.get("degraded") is True, f"quality={q}")
        ck("0 检出真跑 → n_points==0 且 trajectory 为空",
           vis_data.get("n_points") == 0 and vis_data.get("trajectory") == [])
        ck("0 检出真跑 → stdout 有醒目诊断（[降级] + degraded）",
           "[降级]" in stdout and "degraded" in stdout)
        ck("0 检出真跑 → stdout 带统一质量标记 [质量] verdict=zero_hit（GUI/CLI 可解析）",
           "[质量] verdict=zero_hit" in stdout
           and "结果仅供参考" in stdout)
    finally:
        shutil.rmtree(e2e_dir, ignore_errors=True)

    print(f"  共 {len(checks)} 项：" + ("全部通过" if all(k for _l, k in checks)
                                      else "有不达标项"))
    return all(k for _l, k in checks)


def test_valid_frame_gate_contract() -> bool:
    """第 10 节：`--seed` 与"有效帧"口径（2026-10-30 增）。

    ## 为什么这一节存在

    上一版的"检出"= 检测器给了东西。同一段录像（`20261029-205522`）实测：

    ==========  ==============  ==================
    方法        有输出          真的落在球上
    ==========  ==============  ==================
    color       0/40            0%
    hough       139/144 = 96%   **2/144 = 1.4%**
    ==========  ==============  ==================

    hough 那 96% 是书架/椅子上的小圆（r≈11~13 px），球的半径约 91 px。
    也就是说"有输出"这个口径**本身**就是那个"看起来成功"的 bug。

    本节的判据只钉**能钉住的部分**（纯函数，不需要素材）：

    1. `--seed x,y,r` 写得不对必须报错退出，不许猜；
    2. 跳变护栏只回退半径、帧仍算有效；带越界要**整帧**不算；
    3. **给了种子时带锚在种子半径上**（`seed_r × [0.75, 1.35]`），不许锚滚动
       中位 —— 旧 `derived/traj.csv` 里 277 帧半径全是 11 px（真值 91），
       中位就是 11，锚中位等于自证，每帧都"在带内"；
    4. 四段报告的拆项**加得起来**（无检测 + 半径不一致 = 总数 − 有效帧），
       且没有种子时必须明说"半径未经确认、绝对深度不可信"；
    5. 丢失按连续段报，不逐帧一行；
    6. 退出码按新原则（2026-11-14）：0 有效帧但帧读到了 → 0（质量差不中止，
       照常出结果 + 降级诊断）；total==0 才是真错误 → 2。诊断里仍给 `--seed` 出路。

    ⚠️ **本节不声称能验证**"有效帧就是那颗球"。实测：给了**错误**种子
    （书架上的 `300,200,20`）时，CSRT 老实跟住那块纹理，细化每帧都在它周围
    找到边缘，量出 19.5 px（IQR 18.2~20.0），落在种子带 `[15, 27]` 内，
    60/60 全过门。**种子只能把门的锚点钉死，锚错了它照样自洽地错** ——
    种子带挡的是"跟丢后锁到别处"，不是"一开始就点错"。
    """
    print("----- 10. --seed 与「有效帧」口径 -----")
    import json
    import tempfile

    from apps.run_video import (RadiusGate, build_vis, consistency_lines,
                                hit_report, loss_segments, parse_seed)
    from sphere_tracker.config import TrackerConfig
    # 帧层半径门的五个门限现在**单点**在 `TrackerConfig`（2026-10-31 S1d′）：
    # 本节既验证"越界默认值与改前逐字一致"，也验证"门限真的从配置读"（见 3c）。
    _tcfg = TrackerConfig()
    MAX_RADIUS_JUMP = _tcfg.radius_max_jump
    RADIUS_BAND = _tcfg.radius_band
    RADIUS_WINDOW = _tcfg.radius_window
    SEED_BAND_HI = _tcfg.radius_seed_band_hi
    SEED_BAND_LO = _tcfg.radius_seed_band_lo

    checks: list[tuple[str, bool]] = []

    def ck(label: str, ok: bool, detail: str = "") -> None:
        print(f"  [{'通过' if ok else '不达标'}] {label}"
              + (f"（{detail}）" if detail else ""))
        checks.append((label, ok))

    # ---- 1. --seed 解析 ----
    seed = parse_seed("895,718,88")
    ck("--seed 895,718,88 解析成 (895,718,88)", seed == (895.0, 718.0, 88.0), str(seed))
    for bad in ("1,2", "a,b,c", "1,2,0", "1,2,-3", ""):
        try:
            parse_seed(bad)
            ok = False
        except SystemExit:
            ok = True
        ck(f"非法 --seed {bad!r} → 报错退出（不猜）", ok)

    # ---- 3. 带必须锚在**种子半径**上，不能锚滚动中位 ----
    # 这一段守两个东西：① 顺序（先护栏后判带，带就永远触发不了，8% < 25%）；
    # ② 锚点（锚滚动中位是**自证**的：一屋子 11 px 的小圆中位就是 11）。
    g2 = RadiusGate(seed_radius=88.0)
    r_used2, verdict2 = g2.accept(11.0)      # 旧 traj.csv 的半径中位
    ck(f"种子 88 px 下，旧 csv 的 11 px（-{1 - 11 / 88:.0%}）→ 整帧被拒",
       r_used2 is None and verdict2 == "inconsistent" and g2.inconsistent == 1,
       f"verdict={verdict2} 带={g2.band()}")
    ck("被拒的帧不进入已接受半径序列（不污染后面的统计）",
       g2.radii == [] and abs(g2.r_prev - 88.0) < 1e-6, f"radii={g2.radii}")
    ck(f"上界给到 +{SEED_BAND_HI:.0%}（球被甩近时半径会变大，实测 +5%）",
       RadiusGate(seed_radius=88.0).accept(88.0 * (1 + SEED_BAND_HI - 0.01))[0]
       is not None)
    ck(f"下界 -{SEED_BAND_LO:.0%} 之外整帧拒（锁到小球）",
       RadiusGate(seed_radius=88.0).accept(88.0 * (1 - SEED_BAND_LO - 0.01))[0]
       is None)
    ck("没给种子时才退回滚动中位（±25%），且它仍能触发",
       RadiusGate().accept(11.0)[0] is not None)   # 前 2 帧样本不足，不过带
    g3 = RadiusGate()
    for _ in range(3):
        g3.accept(11.0)
    ck("无种子 + 滚动中位：偏离中位 2×25% 仍被拒（带不是死代码）",
       g3.accept(11.0 * (1 + 2 * RADIUS_BAND))[0] is None and g3.inconsistent == 1)

    # ---- 3b. 跳变护栏在种子带之后才生效：两者分工不重叠 ----
    g4 = RadiusGate(seed_radius=90.0)
    g4.accept(90.0)
    g4.accept(90.4)
    r_used4, verdict4 = g4.accept(90.0 * (1.0 + 2 * MAX_RADIUS_JUMP))
    ck("带内但跳 16% → jump、沿用上一帧半径（帧仍算有效）",
       verdict4 == "jump" and abs(r_used4 - 90.4) < 1e-6 and g4.jumps == 1,
       f"verdict={verdict4} r={r_used4:.2f}")

    # ---- 3c. 门限真的从 TrackerConfig 读（2026-10-31 S1d′：门限单点化）----
    # 把 `radius_max_jump` 调到极端值，同一份输入（都在种子带内）的 jump 判定
    # 必须跟着变 —— 这是"门限不再写死、真读配置"的功能证据（比 grep 硬）。
    loose = TrackerConfig()
    loose.radius_max_jump = 10.0            # 放到极大：任何带内跳变都不过护栏
    g5 = RadiusGate(seed_radius=90.0, cfg=loose)
    g5.accept(90.0)
    _r5, v5 = g5.accept(90.0 * 1.3)         # 跳 30%，仍在带 [67.5,121.5] 内
    ck("调大 TrackerConfig.radius_max_jump=10 -> 带内跳 30% 不再判 jump",
       v5 == "ok" and g5.jumps == 0, f"verdict={v5}")
    tight = TrackerConfig()
    tight.radius_max_jump = 0.01            # 放到极小：稍有抖动就 jump
    g6 = RadiusGate(seed_radius=90.0, cfg=tight)
    g6.accept(90.0)
    r6, v6 = g6.accept(90.0 * 1.02)         # 跳 2% > 1%
    ck("调小 TrackerConfig.radius_max_jump=0.01 -> 跳 2% 即判 jump（沿用上一帧半径）",
       v6 == "jump" and abs(r6 - 90.0) < 1e-6 and g6.jumps == 1, f"verdict={v6} r={r6}")

    # ---- 4. 四段报告：拆项加得起来，尺度必须交代 ----
    lines = consistency_lines(
        total=10, accepted=7, no_detection=2, inconsistent=1, jumps=3,
        radii=[90.0, 91.0, 92.0], jump_ratios=[0.003, 0.009, 0.014],
        bad_frames=[3, 4, 5, 9], fps=35.0, seed=None)
    txt = "\n".join(lines)
    ck("有效帧写成 7/10 = 70.0%（分母是读到的帧数）", "7/10 = 70.0%" in txt)
    ck("拆项加得起来：无检测 2 + 半径不一致 1 = 10 − 7",
       "无检测 2" in txt and "半径不一致 1" in txt and 10 - 7 == 2 + 1)
    ck("跳变护栏单独报**次数**（回退半径不丢帧，混进拆分会加不平）",
       "跳变护栏触发 3 次" in txt)
    ck("半径给中位与 IQR（只看中位看不出逐帧抖动）",
       "半径 91.0 px" in txt and "IQR" in txt)
    ck("丢失按**连续段**报（2 段：帧 3..5、帧 9..9）",
       "连续丢失 2 段" in txt and "帧 3..5" in txt and "帧 9..9" in txt,
       txt.splitlines()[-2][:40])
    ck("没给种子 → `[尺度]` 明说半径未经确认、绝对深度不可信",
       "[尺度] 无人工种子：半径未经确认，绝对深度不可信" in txt, "")
    seeded_txt = "\n".join(consistency_lines(
        total=2, accepted=2, no_detection=0, inconsistent=0, jumps=0,
        radii=[90.0, 90.1], jump_ratios=[0.001], bad_frames=[],
        fps=35.0, seed=(895.0, 718.0, 88.0)))
    ck("给了种子 → `[尺度]` 报锚点与接受区间（66.0~118.8）",
       "人工种子 88 px 锚定" in seeded_txt and "66.0~118.8" in seeded_txt)
    ck("一帧都没过门时不编造半径统计",
       "半径统计无数据" in "\n".join(consistency_lines(
           total=5, accepted=0, no_detection=5, inconsistent=0, jumps=0,
           radii=[], jump_ratios=[], bad_frames=[0, 1, 2, 3, 4],
           fps=35.0, seed=None)))
    ck("无丢失时打「无」，而不是空着",
       consistency_lines(total=2, accepted=2, no_detection=0, inconsistent=0,
                         jumps=0, radii=[90.0, 90.0], jump_ratios=[0.0],
                         bad_frames=[], fps=35.0, seed=None)[-2].strip()
       == "[丢失]   无")

    # ---- 5. 丢失分段（纯函数）----
    ck("连续段把单帧也当一个段",
       loss_segments([5]) == [(5, 5)] and loss_segments([]) == [])
    ck("段之间断开不合并",
       loss_segments([1, 2, 3, 7, 8]) == [(1, 3), (7, 8)])

    # ---- 6. 退出码按新原则：质量差出结果、真错误才 2 ----
    code, lines0 = hit_report(0, 60, "hough", detector_error="跟丢")
    txt0 = "\n".join(lines0)
    ck("0 有效帧 → 退出码 0（质量差不中止，不是 2）", code == 0, f"EXIT={code}")
    ck("0 有效帧的诊断不静默（[降级] + degraded 标记）",
       "[降级]" in txt0 and "degraded" in txt0)
    ck("total==0（真错误）→ 退出码仍是 2", hit_report(0, 0, "hough")[0] == 2)
    ck("0 有效帧的诊断给出 --seed 这条出路（金属球只能人工点一下）",
       "--seed" in txt0 and "金属" in txt0)
    ck("0 有效帧的诊断带上检测器自述原因（不然只能靠猜）", "跟丢" in txt0)
    ck("有效帧 59/60 → 退出码 0（有数据不假装失败）", hit_report(59, 60, "hough")[0] == 0)

    # ---- 7. 可视化文件能溯源：这条轨迹是不是种子跟出来的 ----
    rows = [{"frame": i, "t": i / 30.0, "coasting": 0,
             "X_m": 0.01 * i, "Y_m": 0.0, "Z_m": 0.16} for i in range(4)]
    vis = build_vis(rows, session="s", source="clip.mkv", ball_diameter_mm=21.6,
                    fx=1387.5, seed=(895.0, 718.0, 88.0),
                    accepted_frames=4, rejected_frames=2)
    ck("vis 里有 seed（半年后能看出是人工种子跟出来的）",
       vis is not None and vis["seed"] == [895.0, 718.0, 88.0], str(vis and vis["seed"]))
    ck("vis 里有 accepted/rejected 帧数",
       vis is not None and vis["accepted_frames"] == 4 and vis["rejected_frames"] == 2)
    auto = build_vis(rows, session="s", source="clip.mkv", ball_diameter_mm=21.6,
                     fx=1387.5)
    ck("没给种子时 seed 落成 null（不是缺字段 —— 缺字段会被读成「没这个功能」）",
       auto is not None and "seed" in auto and auto["seed"] is None)
    ck("没给种子 → scale_unverified=true（尺度没人背书，落盘要能看出来）",
       auto is not None and auto.get("scale_unverified") is True)
    ck("给了种子 → scale_unverified=false",
       vis is not None and vis.get("scale_unverified") is False)
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "visualization.json"
        assert vis is not None
        f.write_text(json.dumps(vis, ensure_ascii=False), encoding="utf-8")
        ck("落盘后仍是合法 JSON（种子是元组，不转 list 会写不出来）",
           json.loads(f.read_text(encoding="utf-8"))["seed"] == [895.0, 718.0, 88.0])

    # ---- 11. 半径 → 深度只有一个出口：`SpherePipeline.apply_depth`（S1c）----
    # 单目深度 Z=f·D/(2r)：视频 HUD 读 `result.position_3d`，CSV/可视化文件读
    # 过门半径算出的三元组。两者必须是**同一个数**，且"半径→深度"只有一处实现
    # （`apply_depth`），否则同一趟会跑出两个深度（2026-10-30 实测差 29%）。
    _cfg = AppConfig()
    _cfg.camera.ball_diameter_m = 0.0216
    _pipe = SpherePipeline(_cfg)
    _frame = np.full((480, 640, 3), 60, np.uint8)
    cv2.circle(_frame, (320, 240), 70, (235, 235, 235), -1)
    _res = None
    for _i in range(6):
        _res = _pipe.process(_frame.copy(), _i * 0.03)
    ck("pipeline 在 process 里就调了 apply_depth（默认口径 = 检测器半径）",
       _res is not None and _res.track is not None and _res.position_3d is not None)
    if _res is not None and _res.track is not None and _res.position_3d is not None:
        _z_a = float(_res.position_3d[2])
        _r_b = float(_res.track.radius) * 1.6
        _ok = _pipe.apply_depth(_res, _r_b, float(_res.track.x), float(_res.track.y))
        _z_b = float(_pipe.camera.depth_from_radius(
            _r_b, float(_res.track.x), float(_res.track.y)))
        ck("apply_depth 用**给定半径**重算（不吃检测器半径）：position_3d 随之变",
           _ok and abs(float(_res.position_3d[2]) - _z_b) < 1e-9 and abs(_z_b - _z_a) > 1e-6,
           f"框半径 Z={_z_a:.4f} → 细化半径 Z={_res.position_3d[2]:.4f}")
        ck("同一帧重算不会在 history3d 里多出一个点（替换而非追加）",
           sum(1 for p in _pipe.history3d if abs(p.t - _res.track.t) < 1e-9) == 1)
    ck("半径非法（≤1e-3）→ 不写三维、返回 False",
       _res is not None and _pipe.apply_depth(_res, 0.0) is False)

    ck(f"窗口长度 {RADIUS_WINDOW} 帧 ≈ 0.86 s @35 fps（覆盖不了更长的目标切换）",
       RADIUS_WINDOW == 30)

    print(f"  共 {len(checks)} 项：" + ("全部通过" if all(k for _l, k in checks)
                                      else "有不达标项"))
    return all(k for _l, k in checks)


def test_viewer_inset_smoothing() -> bool:
    """第 11 节：3D 查看器右下角俯视小图的数据口径（2026-11-03 增）。

    ## 为什么这一节存在

    查看器要在主图上叠一张 X–Z 俯视小图，把**平滑后**的轨迹和**原始**轨迹画在
    一起（用户要的是"去掉毛刺后再和真实轨道对照"）。三件事全是离线可判的，
    不需要开 Tk 窗口：

    1. **缺口不补点**：`track_arrays` 的四个数组长度都等于原始点数。
       丢帧留下的缺口若被插值填平，图上就会出现一段**从来没有测到过**的轨迹 ——
       这个项目最不该出的错就是"看起来成功了"。
    2. **平滑真的压掉毛刺**：段内二阶差分平均模长（`rough_positions`）变小。
       这是"勾了平滑之后图上确实少毛刺"的可计算形式（不是看截图说"好像顺了"）。
    3. **段太短时不画平滑线**：`valid` 全 False 时 `draw_xz_inset` 只画一条线。
       画两条重合的线等于假装平滑生效了。
    4. **小图矩形在右下、且不出画布**：位置写死在 `INSET_RECT`，改飞了要有人知道。

    ⚠️ **本节不声称**验证"小图没有压住主图的轴标签" —— 那要拿真实渲染的像素
    去比（3D 轴的刻度数字在 `draw()` 之前 `get_window_extent()` 不更新，按 bbox
    判会得到假的"没重叠"）。逐像素检查在 `outputs/_diag/check_inset_overlap.py`，
    默认窗口与放大窗口都跑过；它不进测试套件是因为它依赖字体渲染，比这条脆。
    """
    print("----- 11. 查看器俯视小图：缺口不补点 / 平滑压毛刺 -----")
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from apps.view_3d import (INSET_RECT, draw_xz_inset, rough_positions,
                              track_arrays)

    checks: list[tuple[str, bool]] = []

    def ck(label: str, ok: bool, detail: str = "") -> None:
        print(f"  [{'通过' if ok else '不达标'}] {label}"
              + (f"（{detail}）" if detail else ""))
        checks.append((label, ok))

    # 一段圆周运动 + 2 mm 噪声（实测抖动中位 3.6 mm，同量级），中间丢 12 帧。
    rng = np.random.default_rng(3)
    pts = []
    for i in range(80):
        if 30 <= i < 42:
            continue                      # 0.4 s 的缺口，远大于 0.1 s 的断段阈值
        t = i / 30.0
        pts.append({"frame": i, "t": round(t, 5), "xyz": [
            0.30 * np.sin(2 * np.pi * t / 3) + rng.normal(0, 0.002),
            0.02 * np.cos(2 * np.pi * t / 3) + rng.normal(0, 0.002),
            0.75 + 0.22 * np.cos(2 * np.pi * t / 3) + rng.normal(0, 0.002)]})

    t, P, P_s, valid = track_arrays(pts)
    ck("缺口不补点：t / P / P_smooth / valid 的长度都等于原始点数",
       t.size == P.shape[0] == P_s.shape[0] == valid.size == len(pts),
       f"{len(pts)} 点（含 12 帧缺口）")
    ck("缺口两侧各自成段、段内都被平滑（不是整条跳过）",
       int(valid.sum()) == len(pts),
       f"valid {int(valid.sum())}/{len(pts)}")

    r_raw, r_sm = rough_positions(t, P), rough_positions(t, P_s)
    if r_raw <= 0:
        print("  [跳过] 抖动量算不出来（合成数据有问题）")
        return False
    ck("平滑后段内抖动（二阶差分平均模长）至少降到 60% 以下",
       r_sm < 0.6 * r_raw,
       f"{r_raw * 1000:.2f} mm -> {r_sm * 1000:.2f} mm（{r_sm / r_raw:.0%}）")

    # 段太短：3 个点 < poly+2，`smooth_positions` 原样返回并标 valid=False
    short = [{"t": i / 30.0, "xyz": [0.1 * i, 0.0, 1.0]} for i in range(3)]
    _t2, P2, P2_s, v2 = track_arrays(short)
    ck("段太短（3 点）→ valid 全 False，且 P_smooth 与原始逐点相同",
       not v2.any() and np.allclose(P2, P2_s))
    fig = Figure(figsize=(2, 2), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0.1, 0.1, 0.8, 0.8))
    draw_xz_inset(ax, P2, P2_s, smooth=False)
    ck("段太短时小图只画原始一条线（不画一条重合的假「平滑」线）",
       len(ax.lines) == 1, f"ax.lines={len(ax.lines)}")

    fig2 = Figure(figsize=(2, 2), dpi=100)
    FigureCanvasAgg(fig2)
    ax2 = fig2.add_axes((0.1, 0.1, 0.8, 0.8))
    draw_xz_inset(ax2, P, P_s, smooth=True)
    ck("有平滑时小图画两条线（灰=原始、橙=平滑）", len(ax2.lines) == 2,
       f"ax.lines={len(ax2.lines)}")

    x0, y0, w, h = INSET_RECT
    ck(f"小图矩形 {tuple(round(v, 3) for v in INSET_RECT)} 在画布内且落在右下象限",
       x0 > 0.5 and y0 < 0.5 and x0 + w <= 1.0 and y0 + h <= 1.0,
       "右下 = x>0.5, y<0.5")

    print(f"  共 {len(checks)} 项：" + ("全部通过" if all(k for _l, k in checks)
                                      else "有不达标项"))
    return all(k for _l, k in checks)


def test_viewer_tick_step_scales_trajectory() -> bool:
    """第 12 节：分度值 = 「每格多少米」，改它图线必须跟着缩放（2026-11-15 增）。

    ## 为什么这一节存在

    用户原话：「3D数据查看的时候，修改分度值，确实坐标轴会变，但是图线不会
    自动的匹配放大和缩小。」

    根因：旧实现只设 locator/formatter，**从不碰 `lims`** ——
    视图跨度一动不动，网格线与刻度变了、曲线却原地不动。而且
    `span / step > 20` 时静默退回 `MaxNLocator(4)`，用户填 0.0001 既不缩放
    也没有任何提示（一次静默的无视）。

    新语义照示波器的「V/格」：格子数固定 `TICK_GRID_CELLS`（8），每格代表
    多少米由分度值决定 → 每格变细就是放大，每格变粗就是缩小。

    ## 判据（每条都打印实测数值）

    1. 填 `S/4` → 目标 8 格 = 2S 超过数据跨度 → 被夹回「数据范围 + 12% 留白」，
       且窗口左边界是 step 的整数倍（刻度对齐）；
    2. 填 `S/20` → 跨度 = 0.4S，**真的比数据范围小**（证明是放大不是画着玩），
       且 `ax.get_xlim()` 与 `self.lims` 一致（范围真的写进了 ax）；
    3. 分度值比数据跨度还大（`10*S`）→ 夹成数据范围，不炸、不出空白窗口；
    4. 三个格子清空 → 回到数据范围（与第 1 条之前完全一致）；
    5. 网格条数有上界：极小分度值 + 把范围放大 1000 倍后，刻度条数
       ≤ `TICK_MAX_GRID + 2`（「按整数倍变粗」，不是退回自动档）；
    6. 非等比例提示：跨度过分悬殊且未勾「等比例坐标」时，已有的
       `plane_note` 里必须写出放大倍数；勾上后这句话消失。

    ## 反向自证（实测，2026-11-15）

    把 `_on_tick_edit` 里 `changed = self._apply_tick_span()` 一行注掉（换成
    `changed = False`）→ **第 2 条的两项变红**（跨度停在 0.5952，不是 0.192；
    `lo/step = -0.48` 也不再是整数）。

    ⚠️ 如实写明：第 1 / 3 / 4 条**不能**抓到这个变异 —— 它们的期望值就是
    「数据范围」，而初始范围本来就是数据范围，范围一动不动时它们照样绿。
    真正有鉴别力的只有第 2 条（跨度**变小**）。第 4 条守的是另一件事：
    清空格子后必须回到自动，而不是停在某个分度值窗口。

    字节级还原后 `sha256` 与改前一致（`7b3445739f28…`）。
    """
    print("----- 12. 3D 查看器：分度值 = 每格多少米（图线跟着缩放）-----")
    import json
    import tempfile
    import tkinter as tk

    from apps.view_3d import (TICK_GRID_CELLS, TICK_MAX_GRID, Viewer3D,
                              load_view)

    checks: list[tuple[str, bool]] = []

    def ck(label: str, ok: bool, detail: str = "") -> None:
        print(f"  [{'通过' if ok else '不达标'}] {label}"
              + (f"（{detail}）" if detail else ""))
        checks.append((label, ok))

    # 造一段只有自己能看到的合成轨迹（**不读 data/ 里用户的真实录制**）。
    # 跨度照用户那次的实际数据来：X 0.48 m、Y 0.065 m（X/Y ≈ 7.4，加留白后
    # 不比 Y 更短的 Z 是 0.30 m，所以最短轴确实是 Y）—— 正好触发第 6 条的
    # 「非等比例」提示。**Z 必须比 Y 长**，否则最短轴会变成 Z，提示写的是
    # "Z 轴"，而那跟用户那次的情形不是一回事。
    S = 0.48
    pts = [{"frame": i, "t": round(i / 40.0, 5),
            "xyz": [S * i / 40.0, 0.065 * i / 40.0, 1.20 + 0.30 * i / 40.0]}
           for i in range(41)]

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "20260101-000000" / "derived"
        d.mkdir(parents=True)
        (d / "visualization.json").write_text(json.dumps({
            "schema": "sphere-stereo-visualization", "version": 1,
            "session": "20260101-000000", "trajectory": pts,
            "coordinate_system": "left_camera", "unit": "m",
            "stereo_mode": "parallel"}, ensure_ascii=False), encoding="utf-8")
        root = tk.Tk()
        root.withdraw()
        v = None
        try:
            v = Viewer3D(root, load_view(d / "visualization.json"))
            base_lo, base_hi = v._current_lims()
            base = [list(base_lo), list(base_hi)]
            span_data = base_hi[0] - base_lo[0]     # 已含 12% 留白

            # ① 8 格 = 2S，超过数据跨度 → 夹回数据范围，且左边对齐到 step
            v.tick_vars["x"].set(str(S / 4))
            v._on_tick_edit()
            lo, hi = v._current_lims()
            span1 = hi[0] - lo[0]
            k1 = lo[0] / (S / 4)
            # 2026-11-17 改成**全局无限坐标布**：窗口只按 step×8 走，
            # 不再夹回数据包围盒。旧判据（夹回数据范围）随需求作废。
            ck(f"分度值 S/4 -> 8 格 = 2S，坐标布无限延伸（跨度 {span1:.6f}，"
               f"数据范围 {span_data:.6f}）",
               abs(span1 - 2 * S) < 1e-9 and span1 > span_data)
            ck(f"窗口左边界对齐到分度值整数倍（lo/step = {k1:.9f}）",
               abs(k1 - round(k1)) < 1e-6)

            # ② S/20 → 8 格 × S/20 = 0.4S，**比数据范围小**（真的放大）
            v.tick_vars["x"].set(str(S / 20))
            v._on_tick_edit()
            lo, hi = v._current_lims()
            span2 = hi[0] - lo[0]
            ax_lo, ax_hi = v.ax.get_xlim()
            ck(f"分度值 S/20 → 跨度 {span2:.6f} ≈ 0.4S（S=0.48 → 0.192），"
               f"比数据范围 {span_data:.6f} 小 = 真的放大了",
               abs(span2 - 0.4 * S) < 1e-9 and span2 < span_data)
            ck(f"ax.get_xlim() 与 self.lims 一致"
               f"（[{ax_lo:.6f},{ax_hi:.6f}] vs [{lo[0]:.6f},{hi[0]:.6f}]）",
               abs(ax_lo - lo[0]) < 1e-12 and abs(ax_hi - hi[0]) < 1e-12)

            # ③ 分度值比数据跨度还大 → 夹成数据范围，不炸
            v.tick_vars["x"].set(str(10 * S))
            v._on_tick_edit()
            lo, hi = v._current_lims()
            span3 = hi[0] - lo[0]
            ck(f"分度值 10S → 跨度 80S（{span3:.6f}），全局坐标布不钳制"
               f"（数据范围 {span_data:.6f}）",
               abs(span3 - 80 * S) < 1e-9
               and all(float(x) == float(x) for x in (lo[0], hi[0])))

            # ③b 极小分度值：窗口远小于数据跨度，视外轨迹必须被断开。
            # mplot3d 的 Line3D 不理 clip_on，线段会从轴盒两侧漏出去
            # （2026-11-17 用户截图"分度值很小依旧溢出"）。
            v.tick_vars["x"].set(str(S / 200))
            v._on_tick_edit()
            v._redraw()
            c_lo, c_hi = v._current_lims()
            # **逐条**检查：只要有一条线把视外的有限点画出来，就算溢出。
            # 早先写成"任意一条满足"—— 变异只去掉一条线的裁剪时照样绿，是假判据。
            checked, has_nan, no_leak = 0, False, True
            for ln in v.ax.lines:
                xd = np.asarray(ln.get_xdata(), dtype=float)
                if not len(xd):
                    continue
                finite = np.isfinite(xd)
                if not finite.any():
                    continue
                checked += 1
                has_nan = has_nan or bool((~finite).any())
                if not np.all((xd[finite] >= c_lo[0] - 1e-12)
                              & (xd[finite] <= c_hi[0] + 1e-12)):
                    no_leak = False
            ck(f"极小分度值（窗口 {c_hi[0]-c_lo[0]:.6f} << 数据 {span_data:.6f}）"
               f"时每条线都在窗口内（{checked} 条，有 NaN={has_nan}）",
               checked >= 1 and has_nan and no_leak)

            # ④ 三个格子清空 → 回到「自动」（与 ① 之前完全一致）
            #    两个坑，2026-11-15 实测各踩过一次：
            #    (a) 必须先把视图真的推离数据范围再清空。③ 结束时 ax 已经停在数据
            #        范围上，直接清空会白拿一个绿。
            #    (b) 必须量 **ax**，不能量 `_current_lims()`：后者见到 `lims is None`
            #        会自己按数据算回来，等于替被测代码把活干了 —— 真实现场是
            #        `_apply_lims()` 见到 None 直接 return，暂停时 ax 一动不动。
            v.tick_vars["x"].set(str(S / 20))
            v._on_tick_edit()
            z_lo, z_hi = v.ax.get_xlim()
            zoomed = abs((z_hi - z_lo) - (base[1][0] - base[0][0])) > 1e-3
            for _k in ("x", "y", "z"):
                v.tick_vars[_k].set("")
            v._on_tick_edit()
            ax_lo, ax_hi = v.ax.get_xlim()
            ck(f"三个格子清空 → ax 立刻回到数据范围（清空前跨度 "
               f"{z_hi - z_lo:.6f} 确实离开了数据范围：{zoomed}）",
               zoomed
               and abs(ax_lo - base[0][0]) < 1e-9
               and abs(ax_hi - base[1][0]) < 1e-9,
               f"ax=[{ax_lo:.6f},{ax_hi:.6f}] vs "
               f"[{base[0][0]:.6f},{base[1][0]:.6f}]")

            # ⑤ 网格条数上界：极小分度值 + 范围放大 1000 倍 → 间隔按整数倍变粗
            v.tick_vars["x"].set("0.001")
            v._on_tick_edit()
            lo, hi = v._current_lims()
            cx = (lo[0] + hi[0]) / 2.0
            cy = (lo[1] + hi[1]) / 2.0
            cz = (lo[2] + hi[2]) / 2.0
            v._zoom_around(1000.0, cx, cy, cz)     # 跨度 ×1000，step 还是 0.001
            v._apply_tick_locators()
            n_ticks = len(v.ax.get_xticks())
            ck(f"范围放大 1000 倍后网格间隔按整数倍变粗，不退回自动档"
               f"（X 刻度 {n_ticks} 条 ≤ {TICK_MAX_GRID + 2}）",
               n_ticks <= TICK_MAX_GRID + 2 and n_ticks >= 2)

            # ⑥ 非等比例提示：跨度过分悬殊时必须说出来（这次用户就是被它误导）
            v._redraw()
            note = v.plane_note.cget("text")
            ratio = ((base[1][0] - base[0][0]) / (base[1][1] - base[0][1]))
            ck(f"未勾等比例且跨度过分悬殊（X/Y ≈ {ratio:.1f}）→ 已有提示标签"
               f"写明放大倍数",
               "非等比例" in note and "Y 轴" in note)
            v.equal_axes.set(True)
            v._redraw()
            ck("勾上「等比例坐标」后这句提示消失（形状不再是假的）",
               "非等比例" not in v.plane_note.cget("text"))
            v.equal_axes.set(False)

            # ⑦ 正视 2D 方格纸：改分度值图线必须跟着缩放（2026-11-18 用户报）。
            # 根因：`_on_tick_edit` 改完 lims 只写 3D 的 ax，可见的 ax2d 没动，
            # 于是网格变了画面却不动。这条钉 ax2d 的实际跨度 = step×8。
            v.view_box.set("前视（相机看到的）")
            v._on_view_preset()
            for _step in ("0.01", "0.005", "0.001"):
                v.tick_vars["x"].set(_step)
                v._on_tick_edit()
                _lo, _hi = v.ax2d.get_xlim()
                _span = float(_hi - _lo)
                ck(f"正视2D 分度值 {_step} → 图线跨度 {_span:.6f} = 8 格",
                   abs(_span - float(_step) * TICK_GRID_CELLS) < 1e-9)

            # ⑧ 正视 2D 右键上下拖动方向：内容跟手（2026-11-18 用户报反了）。
            # 反转轴（ylim=(hi,lo)）的 y 位移符号与非反转轴相反，早先共用同一个
            # 减号 → 鼠标上拖内容反而下移。用 matplotlib 屏幕坐标量位移。
            import types as _types
            v.tick_vars["x"].set("0.005")
            v._on_tick_edit()
            _P = v.P_raw
            _h, _vv = v._ax2d_pair
            _yl = v.ax2d.get_ylim()
            _inside = (_P[:, _vv] >= min(_yl)) & (_P[:, _vv] <= max(_yl))
            _j = int(np.where(_inside)[0][0]) if _inside.any() else 0
            _yd = float(_P[_j, _vv])

            def _screen_y(_viewer):
                _l = _viewer.ax2d.get_ylim()
                _bb = _viewer.ax2d.bbox
                return ((_yd - _l[0]) / (_l[1] - _l[0]) * _bb.height
                        + _bb.y0)

            _ev = lambda _x, _y: _types.SimpleNamespace(
                x=_x, y=_y, button=3, key=None, inaxes=v.ax2d)
            for _label, _dy in (("上", 100), ("下", -100)):
                _before = _screen_y(v)
                v._on_press(_ev(250, 150))
                v._on_motion(_ev(250, 150 + _dy))
                v._on_release(_ev(250, 150 + _dy))
                _after = _screen_y(v)
                ck(f"正视2D（反转轴）鼠标{_label}拖100px → 内容同向移 "
                   f"{_after - _before:+.1f}px",
                   (_after > _before) if _dy > 0 else (_after < _before))
        finally:
            if v is not None:
                v.close()            # 释放视频句柄再 destroy，Windows 才删得掉临时目录

    print(f"  共 {len(checks)} 项：" + ("全部通过" if all(k for _l, k in checks)
                                      else "有不达标项"))
    return all(k for _l, k in checks)


def test_viewer_switch_session_and_bad_source() -> bool:
    """第 13 节：3D 查看器换会话 / 无视频会话 / 坏源恢复（用户可见行为，2026-10-28）。

    迁移自 `selftest_launcher_params.py` 的 `_check_view_3d_switch`，只保留
    **现用且独有的用户业务行为**：换会话后点数/游标/标题跟着换；切到没有视频的
    会话时上一段的解码帧必须被清掉、cap 关掉（否则「标题换了、画面还是上一条」）；
    坏源抛错但**正在看的会话一点没动**。不迁视角预设 / 平面 / 缩放等已有覆盖项。

    全部用临时合成会话，不依赖这台机器录过什么。
    """
    print("----- 13. 查看器换会话 / 无视频会话 / 坏源恢复 -----")
    import json
    import tempfile
    import tkinter as tk

    import cv2
    import numpy as np

    from apps.view_3d import Viewer3D, load_view

    checks: list[tuple[str, bool]] = []

    def ck(label: str, ok: bool, detail: str = "") -> None:
        print(f"  [{'通过' if ok else '不达标'}] {label}"
              + (f"（{detail}）" if detail else ""))
        checks.append((label, ok))

    def mk(base: Path, name: str, *, n: int = 3, video: bool = True) -> Path:
        sess = base / name
        (sess / "derived").mkdir(parents=True)
        pts = [{"xyz": [0.01 * i, 0.0, 1.0 + 0.001 * i], "frame": i,
                "t": 0.01 * i} for i in range(n)]
        (sess / "derived" / "visualization.json").write_text(json.dumps({
            "schema": "sphere-stereo-visualization", "version": 1,
            "session": name, "trajectory": pts,
            "coordinate_system": "left_camera", "unit": "m",
            "stereo_mode": "parallel"}, ensure_ascii=False), encoding="utf-8")
        if video:
            dst = sess / "derived" / "annotated.mp4"
            vw = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"),
                                 5.0, (128, 64))
            if not vw.isOpened():
                raise RuntimeError(f"视频写不了：{dst}")
            for i in range(6):
                vw.write(np.full((64, 128, 3), 40 + i * 25, np.uint8))
            vw.release()
        return sess

    # ① 换会话：点数 / 游标 / 标题都跟着换
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        a = mk(base, "20260101-000000", n=5, video=True)
        b = mk(base, "20260202-000000", n=9, video=True)
        root = tk.Tk()
        root.withdraw()
        v = None
        try:
            v = Viewer3D(root, load_view(a / "derived" / "visualization.json"))
            n0, title0 = v.n, root.title()
            v.idx = 3
            v.open_source(b / "derived" / "visualization.json")
            ck("换会话后点数换成新的（5 → 9）", v.n == 9 and n0 == 5)
            ck("游标归零（不沿用上一个会话的帧号）", v.idx == 0)
            ck("标题与滑杆上限都跟着换",
               root.title() != title0 and "20260202-000000" in root.title()
               and int(float(v.slider.cget("to"))) == 8)
        finally:
            if v is not None:
                v.close()             # 释放 cap，否则临时目录删不掉（WinError 32）
            else:
                root.destroy()

    # ② 切到没有视频的会话：上一段的解码帧必须清掉、cap 关掉
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        a = mk(base, "20260101-000000", n=4, video=True)
        b = mk(base, "20260202-000000", n=4, video=False)
        root = tk.Tk()
        root.withdraw()
        v = None
        try:
            v = Viewer3D(root, load_view(a / "derived" / "visualization.json"))
            had = v._left_raw is not None and v._right_raw is not None
            v.open_source(b / "derived" / "visualization.json")
            ck("切换前确实解码到了帧（否则这条是空跑）", had)
            ck("新会话没视频 → 两路都是 None（不是旧帧）",
               v._left_raw is None and v._right_raw is None)
            ck("cap 也关掉了（不占文件句柄）", v.cap is None)
        finally:
            if v is not None:
                v.close()
            else:
                root.destroy()

    # ③ 坏源：抛错，但不能把正在看的会话弄没
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        a = mk(base, "20260101-000000", n=6, video=False)
        empty = base / "20260303-000000"
        empty.mkdir()
        root = tk.Tk()
        root.withdraw()
        v = None
        try:
            v = Viewer3D(root, load_view(a / "derived" / "visualization.json"))
            before_path, before_n = str(v.data.get("_path")), v.n
            raised = False
            try:
                v.open_source(empty)
            except Exception:                               # noqa: BLE001
                raised = True
            ck("坏源抛错（不是静默忽略）", raised)
            ck("当前视图没变（路径与点数都还是原来那个）",
               str(v.data.get("_path")) == before_path and v.n == before_n)
        finally:
            if v is not None:
                v.close()
            else:
                root.destroy()

    print(f"  共 {len(checks)} 项：" + ("全部通过" if all(k for _l, k in checks)
                                      else "有不达标项"))
    return all(k for _l, k in checks)


def test_viewer_csv_fallback() -> bool:
    """§6.16：坏 `traj3d.json` + 好 `traj3d.csv` 时查看器必须真能打开。

    这里故意**不测 `step_states`**：状态/按钮可点已经由
    `selftest_session_index` / `selftest_gui_budget` 钉住；本条只走用户真正
    点开时用的加载入口 `apps.view_3d.load_view()` 与真实命令行
    `view_3d.py --check`。全部使用临时合成会话，不碰真 `data/`。
    """
    print("----- 10. 查看器证据降级：坏 JSON → 内存回退 CSV（§6.16）-----")
    import json
    import subprocess
    import tempfile
    import tkinter as tk

    from apps.view_3d import Viewer3D, load_view

    checks: list[tuple[str, bool]] = []

    def ck(label: str, ok: bool, detail: str = "") -> None:
        print(f"  [{'通过' if ok else '不达标'}] {label}"
              + (f"（{detail}）" if detail else ""))
        checks.append((label, ok))

    header = ("frame,t,matched,X,Y,Z,u_left,v_left,u_right,v_right,"
              "epipolar_px,residual_px,confident,method_left,method_right")

    def csv_body(n: int = 300, m: int = 250) -> str:
        rows = [header]
        for i in range(n):
            if i < m:
                rows.append(
                    f"{i},{i / 30.0:.4f},1,0.1,0.05,0.25,100,100,200,100,"
                    "0.2,1.5,1,specular,specular")
            else:
                rows.append(f"{i},{i / 30.0:.4f},0,,,,,,,,,0,0,0,none,none")
        return "\n".join(rows) + "\n"

    def mk(root: Path, name: str, *, json_text: str | None = None,
           csv_text: str | None = None, viz: dict | None = None) -> Path:
        sess = root / name
        (sess / "derived").mkdir(parents=True)
        (sess / "session.json").write_text(json.dumps({
            "id": name,
            "left": {"frame_count": 300, "width": 1920, "height": 1080},
            "right": {"frame_count": 300, "width": 1920, "height": 1080},
        }), encoding="utf-8")
        if json_text is not None:
            (sess / "derived" / "traj3d.json").write_text(
                json_text, encoding="utf-8")
        if csv_text is not None:
            (sess / "derived" / "traj3d.csv").write_text(
                csv_text, encoding="utf-8")
        if viz is not None:
            (sess / "derived" / "visualization.json").write_text(
                json.dumps(viz), encoding="utf-8")
        return sess

    with tempfile.TemporaryDirectory(prefix="viz_csv_fallback_") as td:
        root = Path(td)

        # ---- 1. 坏 JSON + 好 CSV：真实 load_view 必须成功 ----
        fallback = mk(root, "20260101-120000",
                      json_text="{ this is not json", csv_text=csv_body())
        json_before = (fallback / "derived" / "traj3d.json").read_bytes()
        csv_before = (fallback / "derived" / "traj3d.csv").read_bytes()
        data = load_view(fallback)
        ck("坏 JSON + 好 CSV：load_view 成功并得到 250 个三维点",
           len(data.get("trajectory") or []) == 250,
           f"points={len(data.get('trajectory') or [])}")
        ck("坏 JSON + 好 CSV：标记 csv_fallback，且不是降级空场景",
           data.get("csv_fallback") is True and not data.get("degraded"),
           f"csv_fallback={data.get('csv_fallback')} degraded={data.get('degraded')}")
        ck("坏 JSON + 好 CSV：schema 仍是查看器认识的 visualization",
           data.get("schema") == "sphere-stereo-visualization",
           str(data.get("schema")))
        ck("只读：load_view 前后坏 JSON / 原 CSV 逐字节不变",
           (fallback / "derived" / "traj3d.json").read_bytes() == json_before
           and (fallback / "derived" / "traj3d.csv").read_bytes() == csv_before)

        # ---- 2. 真实查看器命令行入口（数据管理/工作台最终都是它）----
        proc = subprocess.run(
            [sys.executable, str(ROOT / "apps" / "view_3d.py"),
             str(fallback), "--check", "--no-video"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=180)
        out = (proc.stdout or "") + (proc.stderr or "")
        ck("真实 view_3d.py --check 退出 0", proc.returncode == 0,
           f"rc={proc.returncode} out={out[-300:]}")
        ck("真实 view_3d.py --check 输出 points=250", "points=250" in out,
           out[-200:])
        ck("真实入口不再抛 JSONDecodeError", "JSONDecodeError" not in out,
           out[-200:])

        # ---- 3. 视频缺失：查看器要给出准确说明 ----
        tkroot = tk.Tk()
        tkroot.withdraw()
        viewer = None
        try:
            viewer = Viewer3D(tkroot, load_view(fallback))
            ck("视频缺失：video_path 为 None（没有静默指向坏文件）",
               viewer.video_path is None, str(viewer.video_path))
            btn = getattr(viewer, "btn_open_video", None)
            btn_text = str(btn.cget("text")) if btn is not None else ""
            ck("视频缺失：视频按钮说明含「没有标注视频」（中/英均可）",
               btn is not None and (
                   "没有标注视频" in btn_text
                   or "no annotated video" in btn_text.lower()),
               btn_text or "缺按钮")
            ck("视频缺失：视频按钮被禁用（不假装能打开）",
               btn is not None and str(btn.cget("state")) == "disabled",
               str(btn.cget("state")) if btn is not None else "缺按钮")
        finally:
            if viewer is not None:
                viewer.close()
            else:
                tkroot.destroy()

        # ---- 4. 好 JSON 优先：同目录 CSV 点数不同也不能覆盖 ----
        good = mk(root, "20260102-120000", csv_text=csv_body(),
                  viz={"schema": "sphere-stereo-visualization", "version": 1,
                       "trajectory": [
                           {"frame": i, "t": i / 30.0, "xyz": [0.1, 0.2, 0.3]}
                           for i in range(7)]})
        good_data = load_view(good)
        ck("好 JSON 优先：点数取 JSON 的 7，不读 CSV",
           len(good_data.get("trajectory") or []) == 7
           and not good_data.get("csv_fallback"),
           f"points={len(good_data.get('trajectory') or [])} "
           f"csv_fallback={good_data.get('csv_fallback')}")

        # ---- 5. 双坏：明确失败 ----
        both_bad = mk(root, "20260103-120000",
                      json_text="{ still not json",
                      csv_text="not,a,trajectory\n1,2,3\n")
        msg = ""
        raised = False
        try:
            load_view(both_bad)
        except ValueError as exc:                       # noqa: PERF203
            raised = True
            msg = str(exc)
        ck("坏 JSON + 坏 CSV：load_view 明确抛 ValueError", raised, msg[:160])
        ck("双坏消息同时指出 JSON 与 CSV 不能作证据",
           "JSON" in msg and "csv" in msg.lower(), msg[:160])
        proc2 = subprocess.run(
            [sys.executable, str(ROOT / "apps" / "view_3d.py"),
             str(both_bad), "--check", "--no-video"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=180)
        ck("双坏：真实入口非 0 退出（不假装成功）", proc2.returncode != 0,
           f"rc={proc2.returncode} out={((proc2.stdout or '') + (proc2.stderr or ''))[-200:]}")

    print(f"  共 {len(checks)} 项：" + ("全部通过" if all(k for _l, k in checks)
                                      else "有不达标项"))
    return all(k for _l, k in checks)


def test_scan_sources_csv_only() -> bool:
    """§6.17：只有 `derived/traj3d.csv` 的旧会话必须进「数据源」下拉。

    §6.16 让 `load_view()` 能读 CSV，但下拉由 `scan_sources()` 提供，它只认
    两个 JSON。本判据走**真实** `scan_sources` → `load_view` 链路，并确认
    坏/空/0 匹配 CSV 不被冒充成结果、JSON 仍优先且同会话只出现一次。
    全部使用临时会话，不依赖相机，不写真实 `data/`、`config/`。
    """
    print("----- 11. 数据源扫描：CSV-only 会话（§6.17）-----")
    import json
    import tempfile

    from apps.view_3d import (CSV_SCAN_MAX_BYTES, MONO_SCHEMA, load_view,
                              scan_sources, source_label)

    checks: list[tuple[str, bool]] = []

    def ck(label: str, ok: bool, detail: str = "") -> None:
        print(f"  [{'通过' if ok else '不达标'}] {label}"
              + (f"（{detail}）" if detail else ""))
        checks.append((label, ok))

    header = ("frame,t,matched,X,Y,Z,u_left,v_left,u_right,v_right,"
              "epipolar_px,residual_px,confident,method_left,method_right")

    def csv_body(n: int = 300, m: int = 250) -> str:
        rows = [header]
        for i in range(n):
            if i < m:
                rows.append(
                    f"{i},{i / 30.0:.4f},1,0.1,0.05,0.25,100,100,200,100,"
                    "0.2,1.5,1,specular,specular")
            else:
                rows.append(f"{i},{i / 30.0:.4f},0,,,,,,,,,0,0,0,none,none")
        return "\n".join(rows) + "\n"

    def payload(n: int, schema: str = "sphere-stereo-visualization") -> dict:
        return {"schema": schema, "version": 1,
                "trajectory": [{"frame": i, "t": i / 30.0,
                                "xyz": [0.1, 0.2, 0.3]} for i in range(n)]}

    def mk(root: Path, name: str, *, viz: dict | None = None,
           traj: dict | None = None, csv_text: str | None = None) -> Path:
        sess = root / name
        (sess / "derived").mkdir(parents=True)
        (sess / "session.json").write_text(json.dumps({
            "id": name,
            "left": {"width": 1920, "height": 1080},
            "right": {"width": 1920, "height": 1080},
        }), encoding="utf-8")
        if viz is not None:
            (sess / "derived" / "visualization.json").write_text(
                json.dumps(viz), encoding="utf-8")
        if traj is not None:
            (sess / "derived" / "traj3d.json").write_text(
                json.dumps(traj), encoding="utf-8")
        if csv_text is not None:
            (sess / "derived" / "traj3d.csv").write_text(
                csv_text, encoding="utf-8")
        return sess

    with tempfile.TemporaryDirectory(prefix="viz_scan_csv_") as td:
        root = Path(td)
        csv_only = mk(root, "20260101-100000", csv_text=csv_body())
        old_traj = mk(root, "20260102-100000",
                      traj=payload(3, "sphere-stereo-trajectory"))
        mono = mk(root, "20260103-100000", viz=payload(4, MONO_SCHEMA))
        both = mk(root, "20260104-100000", viz=payload(7),
                  traj=payload(9, "sphere-stereo-trajectory"),
                  csv_text=csv_body())
        bad_header = mk(root, "20260105-100000",
                        csv_text="not,a,trajectory\n1,2,3\n")
        empty_csv = mk(root, "20260106-100000", csv_text=header + "\n")
        unmatched = mk(root, "20260107-100000", csv_text=(
            header + "\n0,0.0,0,,,,,,,,,0,0,0,none,none\n"))
        # 不在会话目录里的 CSV 不该被枚举（发现契约只认会话目录）
        stray = root / "not_a_session"
        stray.mkdir()
        (stray / "traj3d.csv").write_text(csv_body(), encoding="utf-8")

        found = scan_sources(roots=(root,))
        names = [f.parent.parent.name for f in found]
        by = {f.parent.parent.name: f for f in found}

        ck("CSV-only 会话进入数据源列表（代表文件是 traj3d.csv）",
           by.get("20260101-100000") is not None
           and by["20260101-100000"].name == "traj3d.csv",
           str(by.get("20260101-100000")))
        ck("坏表头 CSV 不被列为结果", "20260105-100000" not in by)
        ck("只有表头的空 CSV 不被列为结果", "20260106-100000" not in by)
        ck("0 matched 的 CSV 不被列为结果", "20260107-100000" not in by)
        ck("会话目录外的 CSV 不被枚举", "not_a_session" not in names,
           str(names))
        ck("旧的 traj3d.json 会话仍在列表里", "20260102-100000" in by,
           str(by.get("20260102-100000")))
        ck("单目 visualization.json 会话仍在列表里", "20260103-100000" in by,
           str(by.get("20260103-100000")))
        ck("同会话多份结果只出现一次，且 visualization.json 优先",
           names.count("20260104-100000") == 1
           and by["20260104-100000"].name == "visualization.json",
           f"count={names.count('20260104-100000')} "
           f"file={by.get('20260104-100000')}")
        ck("结果顺序仍按目录名时间戳新→旧",
           names == ["20260104-100000", "20260103-100000",
                     "20260102-100000", "20260101-100000"], str(names))

        # ---- 真实链路：scan_sources 选出的 CSV-only 项交给 load_view ----
        data = load_view(by["20260101-100000"])
        ck("选中 CSV-only 项后 load_view 得到 250 个点",
           len(data.get("trajectory") or []) == 250,
           f"points={len(data.get('trajectory') or [])}")
        ck("CSV-only 数据标记 csv_fallback=True 且不是降级空场景",
           data.get("csv_fallback") is True and not data.get("degraded"),
           f"csv_fallback={data.get('csv_fallback')} "
           f"degraded={data.get('degraded')}")
        label = source_label(by["20260101-100000"])
        ck("CSV-only 下拉文案带双目前缀（中文/英文均可）",
           label.startswith("[双目]") or label.startswith("[Stereo]"), label)

        # ---- JSON 优先：同一会话有 7 点 JSON + 300 行 CSV ----
        both_data = load_view(by["20260104-100000"])
        ck("JSON 优先：点数取 visualization.json 的 7，不读 300 行 CSV",
           len(both_data.get("trajectory") or []) == 7
           and not both_data.get("csv_fallback"),
           f"points={len(both_data.get('trajectory') or [])} "
           f"csv_fallback={both_data.get('csv_fallback')}")

        # ---- 有界 IO（§6.17 性能验收）：>4MB 单行不许把整行读进内存 ----
        # 这一行以一串**看着像合法 matched 行**的字段开头，然后在行内追加 4MB 填充，
        # 且**没有换行 / 没有结尾换行**。真上限实现只会读到前缀、丢掉落半行，
        # 既不会把整行读进内存，也不会把截断的半行当成完整结果。
        giant_row = ("1,1.0,1,0.1,0.1,0.1,100,100,200,100,0.2,1.5,1,specular,"
                     "specular," + "x" * (4 * 1024 * 1024))
        mk(root, "20260108-100000", csv_text=header + "\n" + giant_row)

        import builtins
        import apps.view_3d as view_3d

        read_log: list[tuple[Path, int, int]] = []

        class _Counting:
            def __init__(self, fh, path):
                self._fh = fh
                self._path = Path(path)

            def __enter__(self):
                self._fh.__enter__()
                return self

            def __exit__(self, *exc):
                return self._fh.__exit__(*exc)

            def read(self, n=-1):
                data = self._fh.read(n)
                read_log.append((self._path, n, len(data)))
                return data

            def __getattr__(self, name):
                return getattr(self._fh, name)

        _real_open = builtins.open

        def _spy_open(file, mode="r", *a, **k):
            return _Counting(_real_open(file, mode, *a, **k), file)

        view_3d.open = _spy_open   # 只影响 view_3d 的全局查找，不碰别的模块
        try:
            big_found = scan_sources(roots=(root,))
        finally:
            del view_3d.open

        big_by = {f.parent.parent.name: f for f in big_found}
        big_reads = [r for r in read_log
                     if r[0].parent.parent.name == "20260108-100000"]

        ck(">4MB 单行 CSV 不被误判为有结果（截断半行被丢弃）",
           "20260108-100000" not in big_by,
           str(big_by.get("20260108-100000")))
        ck("扫描的单次 read 请求不超过 CSV_SCAN_MAX_BYTES",
           all(n <= CSV_SCAN_MAX_BYTES for _p, n, _b in read_log),
           f"max_req={max((n for _p, n, _b in read_log), default=0)}")
        ck("扫描实际读取字节不超过上限（真正的 IO/内存硬上限）",
           all(b <= CSV_SCAN_MAX_BYTES for _p, _n, b in read_log),
           f"max_bytes={max((b for _p, _n, b in read_log), default=0)}")
        ck(">4MB 文件只发生一次有界读取（不整行读入）",
           len(big_reads) == 1
           and big_reads[0][2] <= CSV_SCAN_MAX_BYTES,
           f"reads={[(n, b) for _p, n, b in big_reads]}")

    print(f"  共 {len(checks)} 项：" + ("全部通过" if all(k for _l, k in checks)
                                      else "有不达标项"))
    return all(k for _l, k in checks)


def test_viewer_schema_validation_and_tick_lifecycle() -> bool:
    """F-D03 / F-D04：恶意字段类型 JSON 回退 CSV + 播放中关窗取消 _tick。"""
    print("----- 19. 查看器字段类型校验 + CSV 回退 + _tick 生命周期 -----")
    import json
    import tempfile
    import tkinter as tk

    from apps.view_3d import Viewer3D, _read_json_file, load_view

    checks: list[tuple[str, bool]] = []

    def ck(label: str, ok: bool, detail: str = "") -> None:
        print(f"  [{'通过' if ok else '不达标'}] {label}"
              + (f"（{detail}）" if detail else ""))
        checks.append((label, ok))

    header = ("frame,t,matched,X,Y,Z,u_left,v_left,u_right,v_right,"
              "epipolar_px,residual_px,confident,method_left,method_right")
    csv_rows = [header] + [
        f"{i},{i / 30.0:.4f},1,0.1,0.05,0.25,100,100,200,100,0.2,1.5,1,specular,specular"
        for i in range(6)
    ]
    csv_text = "\n".join(csv_rows) + "\n"

    bad_payloads = {
        "version=null": {
            "schema": "sphere-stereo-trajectory", "version": None,
            "samples": [{"frame": 0, "matched": True, "xyz": [0.1, 0.2, 0.3]}],
        },
        "trajectory=[null]": {
            "schema": "sphere-stereo-visualization", "version": 1,
            "trajectory": [None],
        },
        "samples=[123]": {
            "schema": "sphere-stereo-trajectory", "version": 1,
            "samples": [123],
        },
        "xyz=['x',0,0]": {
            "schema": "sphere-stereo-visualization", "version": 1,
            "trajectory": [{"frame": 0, "t": 0.1, "xyz": ["x", 0, 0]}],
        },
        "t='bad'": {
            "schema": "sphere-stereo-visualization", "version": 1,
            "trajectory": [{"frame": 0, "t": "bad", "xyz": [0.1, 0.2, 0.3]}],
        },
        "frame='bad'": {
            "schema": "sphere-stereo-visualization", "version": 1,
            "trajectory": [{"frame": "bad", "t": 0.1, "xyz": [0.1, 0.2, 0.3]}],
        },
    }

    with tempfile.TemporaryDirectory(prefix="viz_fd03_04_") as td:
        root = Path(td)
        for idx, (label, payload) in enumerate(bad_payloads.items()):
            sess = root / f"20260101-12000{idx}"
            (sess / "derived").mkdir(parents=True)
            (sess / "session.json").write_text(
                json.dumps({"id": sess.name}), encoding="utf-8")
            jname = ("visualization.json"
                     if payload.get("schema") == "sphere-stereo-visualization"
                     else "traj3d.json")
            jf = sess / "derived" / jname
            jf.write_text(json.dumps(payload), encoding="utf-8")

            raised_val = False
            try:
                _read_json_file(jf)
            except ValueError:
                raised_val = True
            ck(f"_read_json_file({label}) 抛 ValueError", raised_val)

            # 无 CSV 时 load_view 应明确抛 ValueError（而非 TypeError/AttributeError）
            no_csv_val = False
            try:
                load_view(sess)
            except ValueError:
                no_csv_val = True
            ck(f"无 CSV 时 load_view({label}) 抛 ValueError", no_csv_val)

            # 有合法 CSV 时 load_view 必须回退到 CSV
            (sess / "derived" / "traj3d.csv").write_text(csv_text, encoding="utf-8")
            fb = load_view(sess)
            ck(f"有 CSV 时 load_view({label}) 回退成功",
               fb.get("csv_fallback") is True
               and len(fb.get("trajectory") or []) == 6,
               f"points={len(fb.get('trajectory') or [])}")

        # ---- F-D04: 播放中 close() 取消 _tick，不再抛 TclError ----
        play_sess = root / "20260102-120000"
        (play_sess / "derived").mkdir(parents=True)
        (play_sess / "derived" / "visualization.json").write_text(json.dumps({
            "schema": "sphere-stereo-visualization", "version": 1,
            "session": play_sess.name,
            "trajectory": [
                {"frame": i, "t": i * 0.03, "xyz": [0.1 * i, 0.0, 0.5]}
                for i in range(5)
            ],
        }), encoding="utf-8")
        tkroot = tk.Tk()
        tkroot.withdraw()
        v = Viewer3D(tkroot, load_view(play_sess), auto_video=False)
        try:
            v._toggle_play()
            armed = v.playing and v._tick_after_id is not None
            v.close()
            cancelled = (not v.playing) and (v._tick_after_id is None)
            tick_safe = True
            try:
                v._tick()
            except tk.TclError:
                tick_safe = False
            ck("播放启动后记录 _tick_after_id", armed)
            ck("close() 停播并清空 _tick_after_id", cancelled)
            ck("close() 后再调 _tick() 安全返回不抛 TclError", tick_safe)
        finally:
            try:
                if tkroot.winfo_exists():
                    tkroot.destroy()
            except tk.TclError:
                pass

    print(f"  共 {len(checks)} 项：" + ("全部通过" if all(k for _l, k in checks)
                                      else "有不达标项"))
    return all(k for _l, k in checks)


def test_viewer_projection_is_vectorized() -> bool:
    """第 17 节：3D 查看器投影**整批**算 + 1 万点重绘预算（2026-12-14 性能整改）。

    ## 为什么这一节存在

    `_cache_point_px()` 在播放时每帧都要把**全部**采样点投到屏幕像素（点击拾取
    用）。旧写法若逐点 ``proj3d.proj_transform`` + ``transData.transform``，
    1 万点就是 1 万次 Python 调用 —— 按本节实测的逐点速度（300 点 0.85 ms）
    外推约 **28 ms/帧**，在 10k 点的会话里播放会明显卡顿。

    现在投影收在模块级 :func:`apps.view_3d.project_points_px`：一次 4x4 齐次
    变换 + 一次 ``transData.transform``，点数只决定 NumPy 的循环长度。

    ## 判据（每条都打印实测值）

    1. **与逐点参考逐点一致**：拿 mplot3d 自己的 ``proj3d.proj_transform``
       逐点算 300 个点，与整批结果比，最大偏差 < 1e-6 px（实测 ~6e-14）；
    2. **调用次数**：用一个计数代理 axes，断言 1 万点只调 **1 次**
       ``transData.transform`` —— 这条不依赖计时，逐点循环实现会直接变成 1 万次；
    3. **1 万点耗时上界**：< 100 ms（实测 ~0.25 ms；上界留足余量，避免慢机器假红）；
    4. **小图不再逐帧重画**：`_redraw` 两次，`draw_xz_inset` 只应被调一次
       （小图画的是整条轨迹，与帧号无关）；切一次平滑开关后必须再画一次。

    反向自证：把 `project_points_px` 换成逐点循环 → 第 2 条立刻变成 10000 次；
    把 `_redraw_inset` 的缓存去掉 → 第 4 条变成 2 次。两条都不是"看代码存在"。
    """
    print("----- 17. 3D 查看器：整批投影（不逐点）+ 1 万点重绘预算 -----")
    import time
    import tkinter as tk

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d import proj3d

    from apps import view_3d as v3

    checks: list[tuple[str, bool]] = []

    def ck(label: str, ok: bool, detail: str = "") -> None:
        print(f"  [{'通过' if ok else '不达标'}] {label}"
              + (f"（{detail}）" if detail else ""))
        checks.append((label, ok))

    # ---- ① 与逐点 proj3d 参考对拍（不需要 Tk：Agg 画布就够）----
    fig = Figure(figsize=(6, 4), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111, projection="3d")
    ax.view_init(elev=35.264, azim=-45.0, roll=0.0)
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-0.5, 0.5)
    ax.set_zlim(0.5, 1.5)
    fig.canvas.draw()
    rng = np.random.default_rng(20261214)
    P = rng.uniform(-0.4, 0.4, (10_000, 3)) + np.array([0.0, 0.0, 1.0])
    got = v3.project_points_px(P, ax)
    M = ax.get_proj()
    ref = np.array([
        ax.transData.transform([[x, y]])[0]
        for x, y, _z in (proj3d.proj_transform(P[i, 0], P[i, 1], P[i, 2], M)
                         for i in range(300))
    ])
    err = float(np.max(np.abs(ref - got[:300])))
    ck(f"整批投影与逐点 proj3d 对拍：最大偏差 {err:.2e} px（< 1e-6）",
       err < 1e-6 and got.shape == (10_000, 2), f"shape={got.shape}")

    # ---- ② 调用次数：1 万点必须只调一次 transData.transform ----
    sentinel: list[int] = []

    class _CountTransform:
        def __init__(self, real) -> None:
            self._real = real

        def transform(self, xy):
            sentinel.append(int(len(xy)))
            return self._real.transform(xy)

    class _ProxyAxes:
        def __init__(self, real) -> None:
            self._real = real
            self.transData = _CountTransform(real.transData)

        def get_proj(self):
            return self._real.get_proj()

    v3.project_points_px(P, _ProxyAxes(ax))
    ck(f"1 万点只调 1 次 transData.transform（实测 {sentinel}）",
       sentinel == [10_000], f"calls={sentinel}")

    def _median_ms(fn, reps: int = 7) -> float:
        for _ in range(2):
            fn()
        xs = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            xs.append((time.perf_counter() - t0) * 1000.0)
        return float(sorted(xs)[len(xs) // 2])

    cost = _median_ms(lambda: v3.project_points_px(P, ax))
    ck(f"1 万点整批投影 {cost:.3f} ms（上界 100 ms）", cost < 100.0)

    # ---- ③ 真窗口：1 万点 _redraw 预算 + 小图不逐帧重画 ----
    root = tk.Tk()
    root.withdraw()
    calls = {"n": 0}
    real_inset = v3.draw_xz_inset
    viewer = None
    try:
        pts = [{"frame": i, "t": i / 120.0,
                "xyz": [float(0.3 * np.sin(i / 40.0)),
                        float(0.02 * np.cos(i / 40.0)),
                        float(1.2 + 0.22 * np.cos(i / 40.0))]}
               for i in range(10_000)]

        def _count_inset(ax_, raw, smooth, flag):
            calls["n"] += 1
            return real_inset(ax_, raw, smooth, flag)

        # 构造期就会 `_redraw` 一次：先打桩，才能量到"首画 1 次、之后不重画"。
        v3.draw_xz_inset = _count_inset
        try:
            viewer = v3.Viewer3D(root, {
                "schema": v3.VIS_SCHEMA, "session": "bench-10k",
                "unit": "m", "stereo_mode": "parallel",
                "coordinate_system": "rectified_left_camera",
                "trajectory": pts,
            }, auto_video=False)
            after_build = calls["n"]
            t0 = time.perf_counter()
            viewer._redraw()
            first = (time.perf_counter() - t0) * 1000.0
            t0 = time.perf_counter()
            viewer._redraw()
            second = (time.perf_counter() - t0) * 1000.0
            after_redraws = calls["n"]
            viewer.use_smooth.set(False)
            viewer._on_toggle_smooth()
            after_toggle = calls["n"]
        finally:
            v3.draw_xz_inset = real_inset
        ck(f"1 万点 _redraw：{first:.1f} ms / 再画 {second:.1f} ms（各 < 2000 ms）",
           first < 2000.0 and second < 2000.0)
        ck(f"小图只在数据/平滑变化时重画（构造 {after_build} 次，"
           f"两次重绘后 {after_redraws} 次，切平滑后 {after_toggle} 次）",
           after_build == 1 and after_redraws == 1 and after_toggle == 2,
           f"{after_build}/{after_redraws}/{after_toggle}")
        ck("小图确实画出了内容（不是空 axes）",
           len(viewer.ax_inset.lines) >= 1, f"lines={len(viewer.ax_inset.lines)}")
    finally:
        if viewer is not None:
            try:
                viewer._release_cap()
            except Exception:                           # noqa: BLE001
                pass
        try:
            root.destroy()
        except Exception:                               # noqa: BLE001
            pass

    print(f"  共 {len(checks)} 项：" + ("全部通过" if all(k for _l, k in checks)
                                      else "有不达标项"))
    return all(k for _l, k in checks)


def test_viz_vectorized_helpers_and_panel() -> bool:
    """第 20 节：viz.py 向量化改写与标量颜色运算的逐项等价（Wave 10）。

    `_project_2d` 去掉逐点 Python 循环、`draw_3d_panel` 用一条
    `cv2.polylines` 替代 299 次 `cv2.line`、`_color_from_progress` 用纯标量
    浮点运算替代每段两次 `np.array` 分配。这里钉住三件事：

    1. 向量化投影与逐点参考循环**数值一致**（< 1e-12）；退化边界不产生 NaN。
    2. 标量颜色插值与旧 `start*(1-p)+end*p` 的 int 截断**逐项相同**（含夹取）。
    3. 3D 面板仍把 history / prediction 画在上下两半的正确包围框里
       （折线连接后的保真；标题文字缩放已在第 5 节验证）。
    """
    print("----- 20. viz 向量化：_project_2d / _color_from_progress / draw_3d_panel -----")
    from sphere_tracker.viz import _color_from_progress, _project_2d

    checks: list[tuple[str, bool]] = []

    def ck(label: str, ok: bool, detail: str = "") -> None:
        print(f"  [{'通过' if ok else '不达标'}] {label}"
              + (f"（{detail}）" if detail else ""))
        checks.append((label, ok))

    # ---- 1) _project_2d 向量化 vs 逐点参考循环 ----
    rng = np.random.default_rng(20261215)
    pts = (rng.normal(0.0, 1.0, (37, 3))
           * np.array([0.4, 0.2, 0.5]) + np.array([0.1, -0.2, 1.2]))
    for view in ("top", "side"):
        xs, ys = 320, 120
        axis = 0 if view == "top" else 1
        bounds = (float(pts[:, axis].min()) - 0.05, float(pts[:, axis].max()) + 0.05,
                  float(pts[:, 2].min()) - 0.05, float(pts[:, 2].max()) + 0.05)
        got = _project_2d(pts, xs, ys, view, bounds)
        x_min, x_max, v_min, v_max = bounds
        ref = np.empty((pts.shape[0], 2), dtype=np.float64)
        for i, p in enumerate(pts):
            a, b = (p[0], p[2]) if view == "top" else (p[1], p[2])
            ref[i, 0] = (a - x_min) / (x_max - x_min) * (xs - 1)
            ref[i, 1] = (ys - 1) - (b - v_min) / (v_max - v_min) * (ys - 1)
        diff = float(np.max(np.abs(got - ref)))
        ck(f"_project_2d({view}) 向量化结果与逐点参考循环一致（max|diff|={diff:.2e}）",
           diff < 1e-12)

    flat_pts = np.column_stack([np.ones(5), np.ones(5), np.full(5, 2.0)])
    out_flat = _project_2d(flat_pts, 100, 80, "top", (1.0, 1.0, 2.0, 2.0))
    ck("_project_2d 退化边界（跨度为 0）不产生 NaN/Inf",
       bool(np.all(np.isfinite(out_flat))))

    # ---- 2) _color_from_progress 标量 vs 旧 numpy 公式（int 截断/夹取） ----
    color_ok = True
    worst = ""
    start = np.array([120.0, 40.0, 0.0], dtype=np.float64)
    for base in ((0, 255, 255), (0, 140, 255), (17, 99, 201)):
        end = np.array(base, dtype=np.float64)
        for p in (-2.0, 0.0, 0.13, 0.5, 0.77, 1.0, 3.0):
            pp = float(max(0.0, min(1.0, p)))
            c = start * (1.0 - pp) + end * pp
            exp = (int(c[0]), int(c[1]), int(c[2]))
            got_c = _color_from_progress(p, base)
            if got_c != exp:
                color_ok = False
                worst = f"p={p} base={base}: {got_c} != {exp}"
                break
        if not color_ok:
            break
    ck("_color_from_progress 标量实现与旧 numpy 插值逐项相同（含截断/夹取）",
       color_ok, worst)

    # ---- 3) draw_3d_panel：折线连接后内容仍落在投影包围框内（上下两半） ----
    t = np.linspace(0.0, 1.0, 120)
    hist = np.column_stack([0.40 * t - 0.10, 0.25 * np.sin(np.pi * t) - 0.05,
                            0.80 + 0.30 * t])
    pred = np.column_stack([0.30 + 0.10 * t[:24], -0.05 + 0.05 * t[:24],
                            1.10 + 0.20 * t[:24]])
    panel = draw_3d_panel(size=(320, 240), history=hist, prediction=pred, scale=1.0)
    yellow = ((np.abs(panel.astype(np.int16) - np.array([0, 255, 255], np.int16)) < 60)
              .all(axis=2))
    orange = ((np.abs(panel.astype(np.int16) - np.array([0, 140, 255], np.int16)) < 60)
              .all(axis=2))
    ys_y, xs_y = np.nonzero(yellow)
    ys_o, xs_o = np.nonzero(orange)

    def _expected_box(arr, view):
        axis = 0 if view == "top" else 1
        allv = np.vstack([hist, pred])
        pad_x = max(0.02, 0.15 * (allv[:, axis].max() - allv[:, axis].min()))
        pad_z = max(0.02, 0.15 * (allv[:, 2].max() - allv[:, 2].min()))
        bounds = (float(allv[:, axis].min()) - pad_x, float(allv[:, axis].max()) + pad_x,
                  float(allv[:, 2].min()) - pad_z, float(allv[:, 2].max()) + pad_z)
        sub_h = 120 if view == "top" else 120
        off = 0 if view == "top" else 120
        p2 = _project_2d(np.asarray(arr, dtype=np.float64), 320, sub_h, view, bounds)
        p2[:, 1] += off
        return int(np.floor(p2[:, 0].min())), int(np.ceil(p2[:, 0].max())), \
            int(np.floor(p2[:, 1].min())), int(np.ceil(p2[:, 1].max()))

    top_ok = side_ok = True
    for view, (y0, y1) in (("top", (0, 119)), ("side", (120, 239))):
        for arr, ys_all, xs_all, color_name in (
            (hist, ys_y, xs_y, "history"),
            (pred, ys_o, xs_o, "prediction"),
        ):
            sel = (ys_all >= y0) & (ys_all <= y1)
            if int(sel.sum()) < 10:
                if view == "top":
                    top_ok = False
                else:
                    side_ok = False
                continue
            bx0, bx1, by0, by1 = _expected_box(arr, view)
            # 线宽 2px + 抗锯齿余量 4px
            ok_box = (xs_all[sel].min() >= bx0 - 4 and xs_all[sel].max() <= bx1 + 4
                      and ys_all[sel].min() >= by0 - 4 and ys_all[sel].max() <= by1 + 4)
            if not ok_box:
                if view == "top":
                    top_ok = False
                else:
                    side_ok = False
    ck(f"draw_3d_panel 折线绘制内容覆盖上下两半且落在投影包围框内"
       f"（yellow={int(yellow.sum())}px orange={int(orange.sum())}px）",
       len(xs_y) > 50 and len(xs_o) > 10 and top_ok and side_ok)
    ck("draw_3d_panel 预测虚线仍按每 3 段跳 1 段（颜色像素少于同长度实线）",
       int(orange.sum()) > 10 and int(orange.sum()) < int(yellow.sum()))

    print(f"  共 {len(checks)} 项：" + ("全部通过" if all(k for _l, k in checks)
                                      else "有不达标项"))
    return all(k for _l, k in checks)


def main() -> int:
    print("=" * 70)
    print("叠加层缩放自测（viz.scale：整张图所有元素一起缩放）")
    print("=" * 70)
    results = []
    for fn in (test_every_element_scales_by_k,
               test_everything_stays_inside_the_canvas,
               test_scale_one_is_unchanged,
               test_hud_scales_too,
               test_3d_panel_text_scales,
               test_hud_separates_the_three_frame_rates,
               test_hud_shows_stall,
               test_content_area_grows_with_k_squared,
               test_display_width_contract,
               test_detect_width_rescales_coordinates,
               test_hud_text_is_immune_to_display_width,
               test_mono_visualization_contract,
               test_valid_frame_gate_contract,
               test_viewer_inset_smoothing,
               test_viewer_tick_step_scales_trajectory,
               test_viewer_switch_session_and_bad_source,
               test_viewer_csv_fallback,
               test_scan_sources_csv_only,
               test_viewer_projection_is_vectorized,
               test_viewer_schema_validation_and_tick_lifecycle,
               test_viz_vectorized_helpers_and_panel):
        results.append(fn())
        print()
    ok = all(results)
    print("判定结果：" + ("全部通过" if ok else "有不达标项"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
