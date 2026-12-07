"""采集健康度自测：`LatestFrameCamera` 必须能说出"相机没了"，而不只是"球没动"。

为什么需要它
------------
改之前，`LatestFrameCamera._run()` 的采集循环是这样：

```python
while not self._stop:
    try:
        ok, frame, _t = self.source.read()
    except Exception:
        time.sleep(0.05)
        continue          # ← 纯静默重试
    if not ok or frame is None:
        time.sleep(0.005)
        continue
    with self._lock:
        self._frame = frame
        self._seq += 1
```

**相机被拔掉 / USB 掉带宽 / 驱动崩掉**之后会发生什么：

1. 采集线程每 50 ms 静默重试一次，**重试到进程结束**；
2. `self._seq` 不再增长，`self._frame` 停在最后一帧；
3. 主循环照常 `latest()` 取帧 —— 拿到的是**同一张旧帧**，于是
   检测、跟踪、预测、HUD **全部继续正常运转**；
4. 程序**不报错、不退出、日志里一行都没有**。

操作员看到画面卡住，而 HUD 上的三维位置是静止的 ——
**"球没动"和"相机没了"长得一模一样**。这是本项目头号成本
（"出事了但没人知道"）最纯粹的形态，也是静默失效普查里唯一的 high。

修法：把"采集出问题了"变成**可观测**的 ——
`read_errors`（连续失败次数，成功清零）+ `last_ok_t`（最后成功时刻），
再由 `stalled()` 给出一个调用方能直接问的判据。

判据
----
- 正常取帧时 `read_errors == 0`、`stalled()` 为 False；
- 读抛异常时 `read_errors` 增长；
- **读"成功但返回空"时也要增长** —— 拔线之后 `read()` 往往返回 `(False, None)`
  而不是抛异常，只计异常的话拔线仍然看不出来（这一条是刻意分开测的）；
- 连续失败超过超时后 `stalled()` 为 True；
- **成功一帧之后必须清零**，否则一次瞬断会永久显示"卡住"。

反向自证（改了就会红）
--------------------
======================================  ==========================================  ========
改动                                    注入方式                                    结果
======================================  ==========================================  ========
不统计异常失败                          删 `self.read_errors += 1`（except 分支）     exit=1
不统计"空帧"失败                        删 `self.read_errors += 1`（空帧分支）        exit=1
成功不清零                              删 `self.read_errors = 0`                    exit=1
不更新 last_ok_t                        删 `self.last_ok_t = time.monotonic()`       exit=1
`stalled()` 恒为 False                  改成 `return False`                          exit=1
======================================  ==========================================  ========

用法::

    python tests/selftest_capture_health.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src", ROOT / "apps" / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cv2
import numpy as np

from sphere_tracker.sources import LatestFrameCamera

# capture_board 自己会把 ROOT/src 顶到 sys.path[0]；这里只是拿到模块对象。
import capture_board as cb  # noqa: E402


def _edge_to_edge() -> np.ndarray:
    """满屏无白边棋盘（抗锯齿），`findChessboardCornersSB` 必拒检。

    与 `selftest_mono_calib._render_edge_to_edge` 同一套渲染：超采样后
    `INTER_AREA` 缩小。硬边的 0/255 棋盘的 Hessian 鞍点响应会连成一片，
    NMS 后最近邻只剩 1 px，连 local 格网也长不出来 —— 那不是产品缺陷，
    是合成图不真实；真实相机/抗锯齿渲染走的是这条路径。
    """
    k = np.array([[610.0, 0, 360.0], [0, 610.0, 270.0], [0, 0, 1]])
    d = np.array([-0.1, 0.0, 0.0, 0.0, 0.0])
    ss, h, w, l_mm, z_mm = 3, 540, 720, 15.0, 300.0
    ys, xs = np.mgrid[0:h * ss, 0:w * ss]
    pts = np.empty((xs.size, 1, 2), np.float32)
    pts[:, 0, 0] = ((xs + 0.5) / ss - 0.5).ravel()
    pts[:, 0, 1] = ((ys + 0.5) / ss - 0.5).ravel()
    und = cv2.undistortPoints(pts, k, d).reshape(-1, 2)
    idx = (np.floor(und[:, 0] * z_mm / l_mm).astype(np.int64)
           + np.floor(und[:, 1] * z_mm / l_mm).astype(np.int64))
    return cv2.resize(((idx & 1).astype(np.uint8) * 255).reshape(h * ss, w * ss),
                      (w, h), interpolation=cv2.INTER_AREA)


def _spec() -> object:
    return cb.BoardSpec(cols=8, rows=5, square_mm=15.0)

FRAME = np.zeros((8, 8, 3), np.uint8)


class ScriptedSource:
    """按剧本返回结果的假采集源。

    `script` 里每项是 `"ok"` / `"empty"` / `"raise"`；用完之后按最后一项重复，
    这样"一直失败"的场景不用写长剧本。

    ⚠️ **每次 read 都要睡一下**（`delay`）：第一版没睡，采集线程在毫秒内跑了
    **5 万帧**，既白烧 CPU，又让"距最后一次成功多久"这类时间判据在负载下变得脆弱。
    假源也要有接近真实的节奏（真相机 ~30 fps）。

    ⚠️ **时间戳必须用 `perf_counter`**（与 `CameraSource.read()` 同钟）。
    这里原来写的是 `time.monotonic()` —— 两个时钟在 Windows 上起点不同，
    而 `FramePump` 用 `perf_counter` 算帧年龄，混起来会得到"负的年龄"或荒唐的大数。
    测试替身和生产代码用不同的钟，是**测试自己造出来的 bug**，见第 6 节。
    """

    def __init__(self, script: list[str], delay: float = 0.004) -> None:
        self.script = list(script)
        self.calls = 0
        self.delay = delay

    def read(self):
        i = min(self.calls, len(self.script) - 1)
        self.calls += 1
        kind = self.script[i]
        # 按剧本走到哪一步，就在这一步的"节奏"上停一下
        time.sleep(self.delay * (10 if kind != "ok" else 1))
        if kind == "raise":
            raise RuntimeError("模拟驱动崩掉")
        if kind == "empty":
            return False, None, 0.0
        return True, FRAME.copy(), time.perf_counter()


def wait_for(pred, timeout: float = 2.0) -> bool:
    """等 `pred()` 为真（采集是异步的，不能直接断言）。"""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


def make(script: list[str]) -> tuple[LatestFrameCamera, ScriptedSource]:
    src = ScriptedSource(script)
    cam = LatestFrameCamera(src)          # type: ignore[arg-type]
    return cam, src


def stop(cam: LatestFrameCamera) -> None:
    cam._stop = True
    cam._thread.join(timeout=1.0)


# --------------------------------------------------------------------------
def test_healthy_capture_has_no_errors() -> bool:
    """第 1 节：正常取帧时，计数器必须是干净的，且 `last_ok_t` 要**在推进**。"""
    print("----- 1. 正常采集：read_errors 保持 0、last_ok_t 推进 -----")
    cam, src = make(["ok"])
    try:
        wait_for(lambda: cam.latest()[0] >= 3)
        t_first = cam.last_ok_t
        seq, frame, _t_cap = cam.latest()
        # 再等几帧，last_ok_t 必须往前走
        wait_for(lambda: cam.latest()[0] >= seq + 5)
        t_later = cam.last_ok_t
        ok_stalled = cam.stalled(timeout=0.5)
        print(f"  取到 {cam.latest()[0]} 帧（源被读 {src.calls} 次）；"
              f"read_errors={cam.read_errors}；stalled={ok_stalled}")
        print(f"  last_ok_t：{t_first:.3f} -> {t_later:.3f}（必须递增）")
        checks = [
            ("确实采到了帧", frame is not None),
            ("read_errors == 0", cam.read_errors == 0),
            ("stalled() 为 False（正常时不许误报卡住）", ok_stalled is False),
            # ⚠️ 这一条不能写成"距最后成功 > 0.1s" —— `last_ok_t` 的**初值**就满足它，
            # 于是"成功时忘了更新 last_ok_t"这个变异照样能过（实测 M4 没红）。
            # 要证明它在更新，只能比较**两次读取之间**它有没有前进。
            ("last_ok_t 确实随成功帧推进（不是只有初值）", t_later > t_first),
        ]
    finally:
        stop(cam)
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_exceptions_are_counted() -> bool:
    """第 2 节：采集抛异常要计入 `read_errors`（不是静默重试）。"""
    print("----- 2. 采集抛异常 → read_errors 增长 -----")
    cam, _src = make(["ok", "raise"])
    try:
        wait_for(lambda: cam.latest()[0] >= 1)
        grew = wait_for(lambda: cam.read_errors >= 3)
        print(f"  read_errors={cam.read_errors}（期望 ≥3）；seq={cam.latest()[0]}")
        checks = [
            ("异常被计入 read_errors", grew),
            ("seq 停止增长（旧帧被冻结 —— 正因如此才必须能看出卡住）",
             cam.latest()[0] <= 2),
        ]
    finally:
        stop(cam)
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_empty_frames_are_counted_too() -> bool:
    """第 3 节：**读成功但返回空**也要计入 —— 拔线走的是这条路径。

    这一节是刻意与第 2 节分开的：只统计异常的实现会在拔线时给出
    "一切正常"，而那正是最常见的故障。
    """
    print("----- 3. 空帧（拔线的典型形态）→ read_errors 增长 -----")
    cam, _src = make(["ok", "empty"])
    try:
        wait_for(lambda: cam.latest()[0] >= 1)
        grew = wait_for(lambda: cam.read_errors >= 3)
        print(f"  read_errors={cam.read_errors}（期望 ≥3，且**没有抛异常**）")
        checks = [
            ("空帧被计入 read_errors（不抛异常也要能看出来）", grew),
        ]
    finally:
        stop(cam)
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_success_resets_the_counter() -> bool:
    """第 4 节：成功一帧必须清零 —— 否则一次瞬断会永久显示"卡住"。"""
    print("----- 4. 恢复之后 read_errors 清零 -----")
    cam, _src = make(["ok", "raise", "raise", "ok"])
    try:
        wait_for(lambda: cam.read_errors >= 1)
        peak = cam.read_errors
        # 剧本走完 raise 之后回到 ok，计数应当回到 0
        recovered = wait_for(lambda: cam.read_errors == 0 and cam.latest()[0] >= 3)
        print(f"  失败时峰值 {peak}；恢复后 read_errors={cam.read_errors}；"
              f"seq={cam.latest()[0]}")
        checks = [
            ("失败期间计数确实涨过", peak >= 1),
            ("恢复成功后计数清零", recovered),
            ("且不再报 stalled", cam.stalled(timeout=0.5) is False),
        ]
    finally:
        stop(cam)
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_stalled_reports_true_after_timeout() -> bool:
    """第 5 节：连续失败超过超时后，`stalled()` 必须为 True。"""
    print("----- 5. 持续失败 → stalled() 为 True -----")
    cam, _src = make(["raise"])
    try:
        wait_for(lambda: cam.read_errors >= 1)
        # 等超过超时
        became = wait_for(lambda: cam.stalled(timeout=0.15), timeout=2.0)
        age = time.monotonic() - cam.last_ok_t
        print(f"  read_errors={cam.read_errors}；距最后一次成功 {age:.2f}s；"
              f"stalled(timeout=0.15)={cam.stalled(timeout=0.15)}")
        checks = [
            ("stalled() 报 True（调用方这才分得清「球没动」与「相机没了」）", became),
            ("并且 last_ok_t 在那之前（不是一个恒定值）", age > 0.1),
        ]
    finally:
        stop(cam)
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


def test_frame_time_travels_with_frame() -> bool:
    """第 6 节：**采集时刻必须跟着帧一起交到消费方手里**（交接文档 §P0-1 判据①②）。

    ## 这条守的是什么（2026-10-27）

    `LatestFrameCamera._run` 原来把 `read()` 的第三个值直接扔了：

    ```python
    ok, frame, _t = self.source.read()      # ← 时间在这儿被丢掉
    ...
    def latest(self, last_seq=-1): return self._seq, self._frame   # 只回两个
    ```

    后果链：消费方拿不到帧时间 → 只能用"我开始处理它的时刻"顶替 →
    处理慢一点，整条时间轴就往后移，而且**随负载抖动** → 预测器吃的是这条轴。
    项目自己量化过：滞后 1 帧（17 ms）→ 三维误差 **440 mm**（34 倍）。

    所以判据是三条，缺一不可：

    1. **单调**：seq 前进时 `t_capture` 不许倒退；
    2. **同一帧两次取出同一个时间**（若每次刷新 = 还是"取的时刻"，不是采集时刻）；
    3. **同钟**：`t_capture` 与消费方 `perf_counter()` 之差必须是个**小正数**
       —— 这一条专门抓"假源用 monotonic、生产用 perf_counter"这种测试自己造的 bug。
    """
    print("----- 6. 采集时刻随帧走（单调 / 同一帧不刷新 / 与消费方同钟）-----")
    cam, _src = make(["ok"])
    try:
        wait_for(lambda: cam.latest()[0] >= 5)
        s1, _f1, t1 = cam.latest()
        # 同一帧连取两次：时间不许变（这是"采集时刻"与"取的时刻"的分水岭）
        s2, _f2, t2 = cam.latest()
        same_frame_same_t = (s1 == s2) and (t1 == t2)
        # 再等几帧，时间必须往前走
        wait_for(lambda: cam.latest()[0] >= s1 + 5)
        s3, _f3, t3 = cam.latest()
        # 同钟验证：拿 perf_counter 去减，差值必须落在"刚采到"的范围内
        age_ms = (time.perf_counter() - t3) * 1000.0
        print(f"  seq {s1}->{s3}：t {t1:.4f} -> {t3:.4f}"
              f"（递增={t3 > t1}）；同一帧两次取 t 相同={same_frame_same_t}")
        print(f"  消费方用 perf_counter 算出的帧年龄 = {age_ms:.1f}ms"
              f"（同一条时钟链，应落在 0~200ms）")
        checks = [
            ("seq 前进时 t_capture 递增（单调）", t3 > t1),
            ("同一帧被取两次时 t_capture 不刷新", same_frame_same_t),
            ("t_capture 与消费方同钟（年龄是合理的小正数，不是垃圾值）",
             0.0 <= age_ms <= 200.0),
        ]
    finally:
        stop(cam)
    for name, ok in checks:
        print(f"  [{'通过' if ok else '不达标'}] {name}")
    return all(ok for _n, ok in checks)


# --------------------------------------------------------------------------
def test_partial_board_downgrade() -> bool:
    """第 7 节：整板 SB 拒检 → partial_subgrid 降级，`judge_capture` 不再硬锁。"""
    print("----- 7. 满屏无白边：SB 拒检 → 局部格网降级，judge_capture 放行 -----")
    spec = _spec()
    gray = _edge_to_edge()
    sb = cb.detect_board(gray, spec, work_width=cb.GATE_WORK_WIDTH, exhaustive=False)
    p = cb._detect_partial_board(gray, spec)
    prev = None
    for _ in range(3):                       # 首帧无基准，后两帧才可能判"停稳"
        obs, still, can, reason, prev = cb.gate_frame(gray, spec, prev, 3.0, 0.0)
    ok, why = cb.judge_capture(obs.found, still, obs.focus, 3.0, 0.0)
    blank = np.zeros_like(gray)
    bobs, _bs, bcan, breason, _ = cb.gate_frame(blank, spec, None, 3.0, 0.0)
    n_p = 0 if p.corners is None else len(p.corners)
    print(f"  SB={sb.found}；局部 detector={p.detector!r}，{n_p} 点，"
          f"focus={p.focus:.0f}，面积={p.area_ratio:.1%}")
    print(f"  第三帧 gate：detector={obs.detector!r}，位移={still:.1f}px，can={can}（{reason}）")
    checks = [
        ("满屏无白边让 SB 拒检（降级路径的前提）", not sb.found),
        ("局部观测 detector=partial_subgrid", p.found and p.detector == "partial_subgrid"),
        ("角点 ≥25", n_p >= 25),
        ("area_ratio / focus 不虚报 0", p.area_ratio > 0 and p.focus > 0),
        ("检测入口自动降级", obs.detector == "partial_subgrid"),
        ("judge_capture 放行", ok and can),
        ("两级都失败时保留原整板失败原因",
         not bobs.found and not bcan and "没检出" in breason),
    ]
    for name, good in checks:
        print(f"  [{'通过' if good else '不达标'}] {name}")
    return all(good for _n, good in checks)


def test_paint_lane_partial_never_crashes() -> bool:
    """第 8 节：角点数 != cols*rows 时预览绘制绝不触发 OpenCV 断言。"""
    print("----- 8. 局部观测绘制：点数不等也不调用 drawChessboardCorners -----")
    spec = _spec()
    frame = cv2.cvtColor(_edge_to_edge(), cv2.COLOR_GRAY2BGR)
    p = cb._detect_partial_board(_edge_to_edge(), spec)
    fake = cb.BoardObservation()             # 非 partial 分支，但点数也不等
    fake.found = True
    fake.detector = ""
    fake.corners = np.zeros((25, 1, 2), np.float32)
    full = cb.BoardObservation()             # 整板分支仍走 drawChessboardCorners
    full.found = True
    full.detector = "sb"
    full.corners = np.zeros((spec.n_points, 1, 2), np.float32)
    err = ""
    try:
        for obs in (p, fake, full):
            canvas = np.zeros((480, 640, 3), np.uint8)
            cb._paint_lane(canvas, 0, 0, 640, 400, frame, spec, obs,
                           ok=True, reason="", title="左")
    except cv2.error as exc:
        err = str(exc)
    src = Path(cb.__file__).read_text(encoding="utf-8")
    paint = src[src.index("def _paint_lane("):src.index("def _compose(")]
    guarded = ("is_partial" in paint
               and paint.index("is_partial") < paint.index("drawChessboardCorners"))
    print(f"  三种观测绘制完毕；OpenCV 异常={err!r}；源码守卫={guarded}")
    checks = [
        ("partial_subgrid 观测不崩", err == "" and p.found),
        ("点数 != n_points 的普通观测也不崩", err == "" and len(p.corners) != spec.n_points),
        ("源码里 drawChessboardCorners 在 is_partial 守卫之后", guarded),
    ]
    for name, good in checks:
        print(f"  [{'通过' if good else '不达标'}] {name}")
    return all(good for _n, good in checks)


def test_sidecar_shots_and_source_e2e() -> bool:
    """第 9 节：逐张溯源写进 sidecar（纯函数 + 离线 `--source` 端到端）。"""
    print("----- 9. 边车 shots / detector_summary + 离线 --source 端到端 -----")
    spec = _spec()
    checks: list[tuple[str, bool]] = []
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        out = root / "sidecar"; out.mkdir()
        cb.write_capture_sidecar(
            out, spec, camera="left", width=720, height=540, fps=30.0,
            backend="file", count=3,
            shots=[
                {"file": "a.png", "detector": "sb", "n_corners": 40, "focus": 1000.0},
                {"file": "b.png", "detector": "partial_subgrid", "n_corners": 30, "focus": 2000.0},
                {"file": "c.png", "detector": "manual_raw", "n_corners": 0, "focus": 0.0},
            ])
        data = json.loads((out / cb.SIDECAR_NAME).read_text(encoding="utf-8"))
        summary = data.get("detector_summary") or {}
        print(f"  纯函数：shots={len(data.get('shots') or [])}，summary={summary}")
        checks.extend([
            ("原有字段仍在（向后兼容）",
             data.get("schema") == cb.SIDECAR_SCHEMA and data.get("count") == 3),
            ("shots 逐张落盘（含 manual_raw 零角点）",
             len(data.get("shots") or []) == 3
             and data["shots"][2]["detector"] == "manual_raw"
             and data["shots"][2]["n_corners"] == 0),
            ("detector_summary 三态齐全",
             all(summary.get(k) == 1 for k in ("sb", "partial_subgrid", "manual_raw"))),
        ])

        # 离线源端到端：局部降级帧自动存下来 → shots/summary 真写进文件。
        src_dir = root / "src"; src_dir.mkdir()
        frame = cv2.cvtColor(_edge_to_edge(), cv2.COLOR_GRAY2BGR)
        for i in range(3):
            cv2.imwrite(str(src_dir / f"f{i}.png"), frame)
        out2 = root / "e2e"
        old_argv, old_gate = sys.argv, cb.GATE_EVERY_S
        try:
            sys.argv = ["capture_board.py", "--out", str(out2),
                        "--source", str(src_dir), "--target", "1", "--auto",
                        "--auto-hold", "1", "--min-sharpness", "0",
                        "--stationary-px", "3", "--cols", "8", "--rows", "5",
                        "--square", "15"]
            cb.GATE_EVERY_S = 0.0      # 图片源帧间隔 <0.2s，关节流让每帧都重算
            rc = cb.main()
        finally:
            sys.argv, cb.GATE_EVERY_S = old_argv, old_gate
        sidecar = out2 / cb.SIDECAR_NAME
        data2 = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}
        shots2 = data2.get("shots") or []
        print(f"  端到端 rc={rc}，count={data2.get('count')}，shots={shots2}")
        checks.extend([
            ("离线 --source 端到端存下 1 张", rc == 0 and data2.get("count") == 1),
            ("端到端 shots 带 detector",
             bool(shots2) and shots2[0].get("detector") == "partial_subgrid"),
            ("端到端 detector_summary 落盘",
             (data2.get("detector_summary") or {}).get("partial_subgrid") == 1),
        ])
    for name, good in checks:
        print(f"  [{'通过' if good else '不达标'}] {name}")
    return all(good for _n, good in checks)


def test_manual_space_and_shift_guards() -> bool:
    """第 10 节：Space 先于 `if not can` / `not both_ok`，点数增减不误判静止。"""
    print("----- 10. 空格先于门禁 + manual_raw + 局部点数增减 -----")
    src = Path(cb.__file__).read_text(encoding="utf-8")
    single = src[src.index("def _run_single("):src.index("def _run_both(")]
    both = src[src.index("def _run_both("):src.index("def main(")]
    marker = "manual = show and pressed == 32"
    checks = [
        ("单路 Space 在 if not can 之前",
         single.count(marker) == 1
         and single.index(marker) < single.index("if not can and not manual:")),
        ("双路 Space 在 if not both_ok 之前",
         both.count(marker) == 1
         and both.index(marker) < both.index("if not both_ok and not manual:")),
        ("三态溯源齐全（含 manual_raw）", src.count("manual_raw") >= 4),
        ("手动存原图日志存在",
         "[手动存原图] 未检出完整/局部棋盘，已直接保存原图" in src),
    ]
    a = np.array([[0, 0], [10, 0], [0, 10], [10, 10], [5, 5]], np.float32)
    b = np.vstack([a, [[6, 6]]]).astype(np.float32)   # 边缘增减 1 个点
    v = cb.corner_shift_px(a, b)
    moved = b.copy()
    moved[:, 0] += 50.0
    vm = cb.corner_shift_px(a, moved)
    print(f"  角点 5→6 的位移={v:.1f}px；整体平移 50px 的位移={vm:.1f}px")
    checks.extend([
        ("点数不等不再返回 inf（局部自动拍不卡死）", np.isfinite(v)),
        ("板真在动时仍报大位移", vm > 40.0),
    ])
    for name, good in checks:
        print(f"  [{'通过' if good else '不达标'}] {name}")
    return all(good for _n, good in checks)


def main() -> int:
    print("=" * 70)
    print("采集健康度自测（相机没了 ≠ 球没动；局部/遮挡棋盘可降级采集）")
    print("=" * 70)
    results = []
    for fn in (test_healthy_capture_has_no_errors,
               test_exceptions_are_counted,
               test_empty_frames_are_counted_too,
               test_success_resets_the_counter,
               test_stalled_reports_true_after_timeout,
               test_frame_time_travels_with_frame,
               test_partial_board_downgrade,
               test_paint_lane_partial_never_crashes,
               test_sidecar_shots_and_source_e2e,
               test_manual_space_and_shift_guards):
        results.append(fn())
        print()
    ok = all(results)
    print("判定结果：" + ("全部通过" if ok else "有不达标项"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
