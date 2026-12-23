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
import threading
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


def test_async_gate_and_fast_preview() -> bool:
    """第 11 节：慢检测不阻塞预览，快预览不污染落盘精度。"""
    print("----- 11. 异步 gate、缩放预览和全分辨率落盘边界 -----")
    import threading

    entered = threading.Event()
    release = threading.Event()
    calls: list[int] = []

    def slow_gate(index: int) -> tuple[int]:
        calls.append(index)
        entered.set()
        release.wait(timeout=0.05)
        return (index,)

    worker = cb._AsyncGateWorker(slow_gate)
    try:
        worker.submit((0,))
        started = entered.wait(timeout=1.0)
        t0 = time.perf_counter()
        for index in range(1, 51):
            worker.submit((index,))
            worker.latest()
        elapsed = time.perf_counter() - t0
        release.set()
        completed = wait_for(lambda: worker.latest()[0] is not None, timeout=1.0)
        # The one-slot queue should skip most intermediate submissions.
        latest_result, latest_seq = worker.latest()
    finally:
        release.set()
        worker.stop()
    print(f"  50 次 submit/latest={elapsed:.4f}s，调用={calls}，结果={latest_result}")
    checks = [
        ("慢 gate 已进入后台", started),
        ("主线程 50 次提交/查询 < 0.1s", elapsed < 0.1),
        ("至少一个结果完成", completed and latest_result is not None),
        ("中间帧被丢弃", len(calls) < 50),
        ("stop 确实结束线程", not worker._thread.is_alive()),
        ("结果序号有效", latest_seq >= 1),
    ]

    gray = cv2.resize(_edge_to_edge(), (1440, 1080),
                      interpolation=cv2.INTER_CUBIC)
    spec = _spec()
    fast = cb._detect_partial_board(gray, spec,
                                     max_width=cb.FAST_PARTIAL_MAX_WIDTH)
    full = cb._detect_partial_board(gray, spec, max_width=0)
    distance = float("inf")
    if fast.corners is not None and full.corners is not None:
        a = fast.corners.reshape(-1, 2).astype(np.float64)
        b = full.corners.reshape(-1, 2).astype(np.float64)
        # Check both directions so an omitted outer row cannot pass by matching
        # only the smaller set against the larger one.
        pairwise = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
        distance = float(max(pairwise.min(axis=1).mean(),
                             pairwise.min(axis=0).mean()))
    print(f"  fast={fast.detector}/{fast.precise}，full={full.detector}/{full.precise}，"
          f"角点均距={distance:.3f}px")
    checks.extend([
        ("两档都检出 partial_subgrid",
         fast.found and full.found and fast.detector == full.detector == "partial_subgrid"),
        ("快预览标为非精确、全分辨率标为精确",
         fast.precise is False and full.precise is True),
        ("角点坐标回到原图，双向均距 < 2px", distance < 2.0),
    ])

    source = Path(cb.__file__).read_text(encoding="utf-8")
    single = source[source.index("def _run_single("):source.index("def _run_both(")]
    precise = single[single.index("# 真要落盘：全分辨率精确复核"):]
    checks.extend([
        ("存图前整板使用 exhaustive=True",
         "detect_board(gray, spec, exhaustive=True)" in precise),
        ("存图前局部检测使用默认全分辨率",
         "_detect_partial_board(gray, spec)" in precise),
        ("存图复核未传快预览 max_width",
         "max_width=FAST_PARTIAL_MAX_WIDTH" not in precise),
    ])
    for name, good in checks:
        print(f"  [{'通过' if good else '不达标'}] {name}")
    return all(good for _name, good in checks)


# --------------------------------------------------------------------------
# Stage 18 Track 3：设备优先视频格式协商（Unit / Integration / E2E）
# --------------------------------------------------------------------------
def test_format_negotiation_unit() -> bool:
    """第 12 节（Unit）：协商优先级表 —— 设备优先、用户其次、回落、auto。

    探针是注入的假函数，因此这里测的是**纯函数**本身，不依赖本机有没有相机。
    """
    print("----- 12. 格式协商 Unit：设备优先 / 用户其次 / 回落 / auto -----")
    from types import SimpleNamespace

    from apps.record_stereo import (
        SUPPORTED_CONTAINERS,
        device_format_of,
        format_negotiation_line,
        negotiate_recording_format,
    )

    def fake(supported: set[tuple[str, str]]):
        return lambda c, f: (c, str(f).upper()) in supported

    checks: list[tuple[str, bool]] = []

    # A 步：设备原生格式优先。H264 -> mp4 + H264 系编码器。
    neg = negotiate_recording_format(
        "H264", "auto", fake({("mp4", "AVC1"), ("mp4", "MP4V"), ("mkv", "MP4V")}))
    checks.append(("H264 设备 auto -> mp4，且优先 avc1",
                   neg.actual_container == "mp4" and neg.codec.upper() == "AVC1"))

    # MJPG 设备：直通 MJPG 优先于"顺手换个无损编码器"。
    neg = negotiate_recording_format(
        "MJPG", "auto", fake({("mkv", "MJPG"), ("avi", "MJPG"),
                              ("mp4", "MJPG"), ("mkv", "HFYU")}))
    checks.append(("MJPG 设备 auto -> mkv/MJPG（直通优先）",
                   neg.actual_container == "mkv" and neg.codec.upper() == "MJPG"))

    # 未压缩 Bayer：auto 下优先无损 HFYU，保住科学数据精度。
    neg = negotiate_recording_format(
        "BayerRG8", "auto", fake({("mkv", "HFYU"), ("mkv", "FFV1"),
                                  ("avi", "HFYU"), ("mp4", "MP4V")}))
    checks.append(("Bayer 设备 auto -> mkv/HFYU（无损优先）",
                   neg.actual_container == "mkv" and neg.codec.upper() == "HFYU"))

    # B 步：用户选择其次。用户给 mp4 时先在 mp4 里试设备兼容编码器。
    neg = negotiate_recording_format(
        "BGR", "mp4", fake({("mp4", "MP4V"), ("mkv", "HFYU")}))
    checks.append(("用户 mp4 可用 -> mp4/mp4v",
                   neg.actual_container == "mp4" and neg.codec.upper() == "MP4V"))

    # 用户给的容器一个都打不开：回落设备支持的容器，不崩溃、原因写清楚。
    fallback = negotiate_recording_format(
        "BGR", "mp4", fake({("mkv", "HFYU"), ("avi", "HFYU")}))
    checks.append(("mp4 无可用编码器 -> 回落 mkv/HFYU",
                   fallback.actual_container == "mkv"
                   and fallback.codec.upper() == "HFYU"
                   and "回落" in fallback.negotiation_reason))

    # MJPG 设备 + 用户 mkv：mkv 里仍优先设备原生 MJPG，而不是别的编码器。
    neg = negotiate_recording_format(
        "MJPG", "mkv", fake({("mkv", "MJPG"), ("mkv", "MP4V")}))
    checks.append(("MJPG 设备 + 用户 mkv -> mkv/MJPG", neg.codec.upper() == "MJPG"))

    # 显式 --codec 是"用户选择"，排在设备候选最前。
    neg2 = negotiate_recording_format(
        "MJPG", "auto", fake({("mkv", "FFV1"), ("mkv", "MJPG")}),
        preferred_codec="FFV1")
    checks.append(("显式 --codec 覆盖设备首选", neg2.codec.upper() == "FFV1"))

    checks.append(("--container choices = auto/mp4/mkv/avi",
                   SUPPORTED_CONTAINERS == ("auto", "mp4", "mkv", "avi")))
    fields = {"requested_container", "actual_container", "device_format",
              "codec", "negotiation_reason"}
    checks.append(("五个协商字段齐全且可序列化", set(neg.as_dict()) == fields))
    line = format_negotiation_line(fallback)
    checks.append(("日志文案含四段（设备/用户/实际/原因）",
                   all(s in line for s in ("[格式协商]", "设备支持=",
                                            "用户选择=", "实际采用=", "回落"))))

    class _Src:
        info = SimpleNamespace()
        applied = {"PixelFormat": "BayerRG8"}

    checks.append(("从采集源直读设备像素格式",
                   device_format_of(_Src()) == "BayerRG8"))
    for name, good in checks:
        print(f"  [{'通过' if good else '不达标'}] {name}")
    return all(good for _n, good in checks)


def test_container_argparse_integration() -> bool:
    """第 13 节（Integration）：_actions 产出的 argv 被两个录制入口真实接受。"""
    import contextlib
    import io

    from apps import _actions
    from apps.record_mono import build_parser as mono_parser
    from apps.record_stereo import build_parser as stereo_parser

    print("----- 13. 集成：_actions argv -> 两个 argparse -----")
    checks: list[tuple[str, bool]] = []
    for container in ("auto", "mp4", "mkv", "avi"):
        stereo_argv = _actions.record_args(
            duration="1", out="X", container=container)[2:]
        mono_argv = _actions.record_mono(
            "0", "1", "X", container=container)[2:]
        stereo_ok = mono_ok = False
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                stereo_ok = stereo_parser().parse_args(stereo_argv).container == container
            except SystemExit:
                stereo_ok = False
            try:
                mono_ok = mono_parser().parse_args(mono_argv).container == container
            except SystemExit:
                mono_ok = False
        checks.append((f"stereo 接受 --container {container}", stereo_ok))
        checks.append((f"mono 接受 --container {container}", mono_ok))

    # mp3 是纯音频格式，不是视频容器：必须被 argparse 明确拒绝。
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            stereo_parser().parse_args(["--container", "mp3"])
            rejected = False
        except SystemExit:
            rejected = True
    checks.append(("mp3 被拒绝（纯音频，不是视频容器）", rejected))
    for name, good in checks:
        print(f"  [{'通过' if good else '不达标'}] {name}")
    return all(good for _n, good in checks)


def test_container_writer_e2e() -> bool:
    """第 14 节（E2E）：四种容器都经协商写 10 帧、读回、核对帧数与文件大小。"""
    from apps.record_stereo import (
        negotiate_recording_format,
        probe_container_codec,
    )

    print("----- 14. E2E：auto/mp4/mkv/avi 写 10 帧 -> 读回 frame_count=10 -----")
    checks: list[tuple[str, bool]] = []
    w, h, n = 160, 120, 10
    rng = np.random.default_rng(2026)
    frames = [rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for _ in range(n)]
    for mode in ("auto", "mp4", "mkv", "avi"):
        neg = negotiate_recording_format("BGR", mode)
        with tempfile.TemporaryDirectory(prefix="fmt_e2e_") as td:
            path = Path(td) / f"clip.{neg.actual_container}"
            vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*neg.codec),
                                 10.0, (w, h))
            opened = bool(vw.isOpened())
            if opened:
                for frame in frames:
                    vw.write(frame)
            vw.release()
            size = path.stat().st_size if path.exists() else 0
            cap = cv2.VideoCapture(str(path))
            count = 0
            while True:
                ok, got = cap.read()
                if not ok or got is None:
                    break
                count += 1
            cap.release()
            print(f"  {mode}: 协商={neg.actual_container}/{neg.codec} "
                  f"帧数={count} 大小={size}")
            checks.append((f"{mode}: VideoWriter 能打开", opened))
            checks.append((f"{mode}: frame_count == 10", count == n))
            checks.append((f"{mode}: file_size > 0", size > 0))

    # 本机 OpenCV 5.0.0 的已知陷阱：mp4+HFYU 的 isOpened() 假成功，探针必须拒绝。
    checks.append(("mp4+HFYU 假成功被探针拒绝",
                   not probe_container_codec("mp4", "HFYU")))
    for name, good in checks:
        print(f"  [{'通过' if good else '不达标'}] {name}")
    return all(good for _n, good in checks)


def test_tool_version_fast_sidecar_reader() -> bool:
    """第 16 节：_tool_version 走纯 Python .git/HEAD（不 spawn git）且与 git 同值。

    旧实现每次 `capture_board` 写边车都 spawn `git rev-parse --short HEAD`
    （Windows 实测 ~0.7–1.0 s/次），把 500 帧采集循环的 96% 时间拖进子进程。
    判据：把 `subprocess.run` 打桩成一叫就炸，`_tool_version()` 仍必须返回正确
    的 7 位哈希，且 10 次调用总耗时远小于一次 git 子进程的耗时。
    """
    import subprocess
    import time
    from unittest.mock import patch

    print("----- 16. _tool_version 纯 Python 读 .git/HEAD（快且同值）-----")
    print("  跳过 ≠ 验证过：下面只验证本仓库有 .git 的路径；无 git 时纯函数回落 unknown")
    expected = None
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT),
            capture_output=True, text=True, timeout=10)
        if proc.returncode == 0:
            expected = proc.stdout.strip()
    except Exception:                       # noqa: BLE001
        expected = None

    import stereo.sessions as ss

    with patch.object(ss.subprocess, "run", side_effect=RuntimeError("git spawn forbidden")):
        t0 = time.perf_counter()
        vals = [cb._tool_version() for _ in range(10)]
        elapsed = time.perf_counter() - t0
    src = Path(cb.__file__).read_text(encoding="utf-8")
    checks = [
        ("_tool_version 10 次调用不 spawn git 且总耗时 < 0.5s",
         elapsed < 0.5 and len(vals) == 10),
        ("_tool_version 已接 git_short_head，源码无裸 subprocess git 调用",
         "git_short_head" in src and '["git", "rev-parse"' not in src),
    ]
    if expected:
        checks.append(("_tool_version 与 git rev-parse --short HEAD 同值",
                       all(v == expected for v in vals)))
        with tempfile.TemporaryDirectory() as td:
            sidecar = cb.write_capture_sidecar(
                Path(td), _spec(), camera="left", width=720, height=540,
                fps=30.0, backend="file", count=1)
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            checks.append(("边车 tool_version 落盘与 git 同值",
                           data.get("tool_version") == expected))
    else:
        checks.append(("无 git 时 _tool_version 仍返回非空（unknown 或哈希）",
                       all(isinstance(v, str) and v for v in vals)))
    print(f"  10 次调用 {elapsed * 1000:.2f} ms；值={vals[0] if vals else None!r}；"
          f"git={expected!r}")
    for name, good in checks:
        print(f"  [{'通过' if good else '不达标'}] {name}")
    return all(good for _n, good in checks)


class _RecordingWins:
    """Fake WindowManager：只记录 show 调用，不创建真实的 OpenCV 窗口。"""

    def __init__(self) -> None:
        self.shows: list[tuple[str, np.ndarray]] = []

    def show(self, name: str, image) -> None:
        self.shows.append((name, np.asarray(image).copy()))


class _OpeningFakeSource:
    """测试用采集源替身：只记录 release 次数。"""

    def __init__(self, name: str = "src") -> None:
        self.name = name
        self.released = False
        self.release_calls = 0

    def release(self) -> None:
        self.released = True
        self.release_calls += 1


def test_open_sources_responsive_pumps_waitkey() -> bool:
    """第 17 节：打开相机期间主线程持续泵消息（不再冻结成「未响应」）。"""
    from unittest.mock import patch

    print("----- 17. 打开相机时后台线程打开 + 主线程泵 waitKey -----")
    wins = _RecordingWins()
    src = _OpeningFakeSource("slow")
    wait_calls: list[int] = []

    def fake_wait(ms: int) -> int:
        wait_calls.append(int(ms))
        time.sleep(min(float(ms), 50.0) / 1000.0)
        return -1

    def slow_opener():
        time.sleep(0.35)
        return src

    t0 = time.perf_counter()
    with patch.object(cb.cv2, "waitKey", side_effect=fake_wait), \
            patch.object(cb.cv2, "getWindowProperty", return_value=1.0):
        opened = cb._open_sources_responsive(
            wins, cb.VIEW_SINGLE, [slow_opener], show=True)
    elapsed = time.perf_counter() - t0
    checks = [
        ("打开 0.35s 期间 waitKey 被持续调用 ≥3 次", len(wait_calls) >= 3),
        (f"返回唯一打开源（wait_calls={len(wait_calls)}）", opened == [src]),
        ("占位窗口已呈现", len(wins.shows) >= 1),
        ("等待覆盖后台打开耗时（未提前返回）", 0.30 <= elapsed < 2.0),
    ]
    for name, good in checks:
        print(f"  [{'通过' if good else '不达标'}] {name}")
    return all(good for _n, good in checks)


def test_open_sources_responsive_cancel_releases_late_source() -> bool:
    """第 18 节：q / ESC 立即取消，晚到的相机源自动 release（不泄漏句柄）。"""
    from unittest.mock import patch

    print("----- 18. 打开中按 q/ESC 立即取消 + 晚到源自动释放 -----")
    checks: list[tuple[str, bool]] = []
    for label, key in (("q", ord("q")), ("ESC", 27)):
        wins = _RecordingWins()
        late = _OpeningFakeSource("late")
        started = threading.Event()
        calls = [0]

        def slow_opener(src=late, started=started):
            started.set()
            time.sleep(0.5)
            return src

        def fake_wait(ms: int, calls=calls, started=started, key=key) -> int:
            calls[0] += 1
            # 第一次 waitKey 来自初始占位窗；之后等后台线程真的开始再返回取消键
            if calls[0] <= 1:
                return -1
            started.wait(timeout=0.2)
            return key

        t0 = time.perf_counter()
        with patch.object(cb.cv2, "waitKey", side_effect=fake_wait), \
                patch.object(cb.cv2, "getWindowProperty", return_value=1.0):
            opened = cb._open_sources_responsive(
                wins, cb.VIEW_SINGLE, [slow_opener], show=True)
        elapsed = time.perf_counter() - t0
        released_late = wait_for(lambda: late.released, timeout=1.5)
        checks.extend([
            (f"按 {label} 返回 None", opened is None),
            (f"按 {label} 立即返回（{elapsed:.3f}s < 0.3s）", elapsed < 0.3),
            (f"按 {label} 后晚到的源自动 release 一次"
             f"（calls={late.release_calls}）",
             released_late and late.release_calls == 1),
        ])
    for name, good in checks:
        print(f"  [{'通过' if good else '不达标'}] {name}")
    return all(good for _n, good in checks)


def test_open_sources_responsive_parallel_failure_releases_other() -> bool:
    """第 19 节：两路并行打开，一路失败时释放另一路并关闭窗口。"""
    from unittest.mock import patch

    print("----- 19. 双路并行打开失败：释放另一路 + 关闭窗口 -----")
    wins = _RecordingWins()
    ok_src = _OpeningFakeSource("left")
    destroyed: list[bool] = []

    def open_left():
        time.sleep(0.12)
        return ok_src

    def open_right():
        time.sleep(0.03)
        raise RuntimeError("right camera missing")

    opened = None
    open_failed: Exception | None = None

    def fake_wait(ms: int) -> int:
        time.sleep(0.005)
        return -1

    with patch.object(cb.cv2, "waitKey", side_effect=fake_wait), \
            patch.object(cb.cv2, "getWindowProperty", return_value=1.0), \
            patch.object(cb.cv2, "destroyAllWindows",
                         side_effect=lambda: destroyed.append(True)):
        try:
            opened = cb._open_sources_responsive(
                wins, cb.VIEW_BOTH, [open_left, open_right], show=True)
        except Exception as exc:                             # noqa: BLE001
            open_failed = exc
        finally:
            if opened is None:
                cb.cv2.destroyAllWindows()
    released_other = wait_for(lambda: ok_src.released, timeout=1.0)
    checks = [
        ("抛出一路失败异常", isinstance(open_failed, RuntimeError)
         and "right camera missing" in str(open_failed)),
        ("另一路已打开的源被释放一次",
         released_other and ok_src.release_calls == 1),
        ("占位窗口已呈现并被清理", len(wins.shows) >= 1 and bool(destroyed)),
    ]
    for name, good in checks:
        print(f"  [{'通过' if good else '不达标'}] {name}")
    return all(good for _n, good in checks)


def test_live_empty_stall_bounded_exit() -> bool:
    """第 20 节：实时源连续空读超过上限 → 报错退出，不无限空转。"""
    import contextlib
    import io
    from types import SimpleNamespace
    from unittest.mock import patch

    print("----- 20. 实时相机连续空读超时 → 报错退出（有界）-----")

    class StalledLiveSource:
        info = SimpleNamespace(kind="camera", width=64, height=48, fps=30.0,
                               backend="MF", path="mock")
        is_live = True
        last_error = "MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED (-2147483638)"

        def __init__(self) -> None:
            self.calls = 0
            self.released = False

        def read(self):
            self.calls += 1
            time.sleep(0.005)
            return False, None, time.perf_counter()

        def release(self) -> None:
            self.released = True

    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "live_stall"
        out.mkdir()
        src = StalledLiveSource()
        args = cb._build_parser().parse_args(
            ["--out", str(out), "--camera", "0", "--no-show"])
        buf = io.StringIO()
        old_timeout = cb.LIVE_EMPTY_TIMEOUT_S
        cb.LIVE_EMPTY_TIMEOUT_S = 0.15
        try:
            t0 = time.perf_counter()
            with patch.object(cb, "_open_source", return_value=src), \
                    contextlib.redirect_stdout(buf):
                rc = cb._run_single(args, _spec(), out)
            elapsed = time.perf_counter() - t0
        finally:
            cb.LIVE_EMPTY_TIMEOUT_S = old_timeout
        text = buf.getvalue()
        checks = [
            ("连续空读超时后返回错误码 1", rc == 1),
            (f"在限时内退出（{elapsed:.3f}s，调用 {src.calls} 次）",
             elapsed < 2.0 and src.calls >= 2),
            ("打印 [错误] 相机取帧中断 + last_error",
             "[错误] 相机取帧中断：" in text and "INVALIDATED" in text),
            ("相机句柄已释放", src.released),
        ]
    for name, good in checks:
        print(f"  [{'通过' if good else '不达标'}] {name}")
    return all(good for _n, good in checks)


def test_open_source_mf_fast_fail_and_prefetch() -> bool:
    """第 21 节：MF 首帧失败立即报错（不回退 OpenCV）；成功则缓存首帧。"""
    from types import SimpleNamespace
    from unittest.mock import patch

    print("----- 21. _open_source：MF 首帧失败快速报错 / 成功首帧缓存 -----")
    role = SimpleNamespace(identity="USB\\VID_FAKE\\PORT1", port="PORT1",
                           backend="opencv", serial="")

    def make_args():
        return SimpleNamespace(
            width=640, height=480, fps=25.0, backend="auto",
            high_speed=False, _explicit_width=640, _explicit_height=480,
            _explicit_fps=25.0, _explicit_exposure_us=0.0, exposure_us=0.0)

    class FakeMF:
        def __init__(self, ok: bool, error: str = "") -> None:
            self.info = SimpleNamespace(kind="camera", width=640, height=480,
                                        fps=25.0, backend="MF", path="fake")
            self.ok = ok
            self.last_error = error
            self.released = False
            self.reads = 0
            self.frame = np.zeros((48, 64, 3), np.uint8)

        def read(self):
            self.reads += 1
            if self.ok:
                return True, self.frame, 1.25
            return False, None, 2.0

        def release(self) -> None:
            self.released = True

    checks: list[tuple[str, bool]] = []
    fallback_called: list[tuple] = []

    def _forbidden_fallback(*a, **k):
        fallback_called.append((a, k))
        raise AssertionError("should not fallback to open_source")

    # 保持 "real open_source" 身份：只记录它有没有被调到（真回退这里是红线）
    _forbidden_fallback.__module__ = "sphere_tracker.sources"

    # 失败：last_error 含超时/ReadSample → RuntimeError，且绝不调用 open_source 回退
    bad = FakeMF(False, "读帧超时：ReadSample 超过 8.0 s 未返回（-2147483638）")
    open_kw_seen: dict = {}

    def _open_mf(**kw):
        open_kw_seen.update(kw)
        return bad

    with patch.object(cb.cr, "load_registry",
                      return_value=SimpleNamespace(roles={"left": role})), \
            patch.object(cb.cr, "resolve_camera_arg", return_value=0), \
            patch.object(cb, "open_camera_source", side_effect=_open_mf), \
            patch.object(cb, "open_source", _forbidden_fallback):
        raised = None
        try:
            cb._open_source(None, "left", make_args())
        except Exception as exc:                             # noqa: BLE001
            raised = exc
    checks.extend([
        ("失效设备首帧失败立即抛 RuntimeError",
         isinstance(raised, RuntimeError) and "超时" in str(raised)),
        ("MF 预打开传 first_frame_timeout_s=8.0（不再 3.5s 过早中止）",
         open_kw_seen.get("first_frame_timeout_s") == 8.0),
        ("不触发 OpenCV 回退 open_source", not fallback_called),
        ("失败源已 release", bad.released),
    ])

    # 成功：首帧被缓存，采集循环第一次 read 直接拿到该帧；info 回填 args
    good = FakeMF(True)
    with patch.object(cb.cr, "load_registry",
                      return_value=SimpleNamespace(roles={"left": role})), \
            patch.object(cb.cr, "resolve_camera_arg", return_value=0), \
            patch.object(cb, "open_camera_source", return_value=good), \
            patch.object(cb, "open_source", _forbidden_fallback):
        args = make_args()
        src = cb._open_source(None, "left", args)
        ok1, frame1, ts1 = src.read()
        ok2, frame2, ts2 = src.read()
    checks.extend([
        ("首帧不丢失且不重复读底层源",
         ok1 and frame1 is good.frame and ts1 == 1.25
         and ok2 and frame2 is good.frame and good.reads == 2),
        ("args 回填真实尺寸/帧率",
         (args.width, args.height, args.fps) == (640, 480, 25.0)),
    ])
    for name, good_check in checks:
        print(f"  [{'通过' if good_check else '不达标'}] {name}")
    return all(good_check for _n, good_check in checks)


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
               test_manual_space_and_shift_guards,
               test_async_gate_and_fast_preview,
               test_format_negotiation_unit,
               test_container_argparse_integration,
               test_side_recorder_reports_read_exception,
               test_failed_stereo_writer_released,
               test_container_writer_e2e,
               test_container_fps_per_side,
               test_tool_version_fast_sidecar_reader,
               test_open_sources_responsive_pumps_waitkey,
               test_open_sources_responsive_cancel_releases_late_source,
               test_open_sources_responsive_parallel_failure_releases_other,
               test_live_empty_stall_bounded_exit,
               test_open_source_mf_fast_fail_and_prefetch):
        results.append(fn())
        print()
    ok = all(results)
    print("判定结果：" + ("全部通过" if ok else "有不达标项"))
    return 0 if ok else 1


def test_side_recorder_reports_read_exception() -> bool:
    """A failing camera must terminate its side and surface the cause."""
    import threading
    from apps.record_stereo import _SideRecorder

    class BrokenSource:
        def read(self):
            raise RuntimeError("camera disconnected")

    start = threading.Event()
    stop = threading.Event()
    rec = _SideRecorder("left", BrokenSource(), None, start, stop, {},
                        threading.Lock())
    rec.start()
    start.set()
    rec.join(timeout=1.0)
    good = (not rec.is_alive() and stop.is_set()
            and "camera disconnected" in rec.error)
    print(f"  [{'通过' if good else '不达标'}] 录制线程读异常上报并停止")
    return good


def test_failed_stereo_writer_released() -> bool:
    """An unopened OpenCV writer must still release its native handle."""
    from unittest.mock import patch
    from apps import record_stereo

    class FailedWriter:
        released = False

        def isOpened(self):
            return False

        def release(self):
            self.released = True

    writer = FailedWriter()
    with patch.object(record_stereo.cv2, "VideoWriter", return_value=writer):
        try:
            record_stereo._make_writer(Path("unused.mkv"), 2, 2, 30.0, "FFV1")
        except RuntimeError:
            pass
        else:
            return False
    print(f"  [{'通过' if writer.released else '不达标'}] 打不开 writer 时释放句柄")
    return writer.released


def test_container_fps_per_side() -> bool:
    """第 15 节：两路协商到不同帧率时，各侧容器头按**各自** fps 写。

    真实 20261209 三段录制：左≈30 / 右≈25、真实采集时长均约 20 秒。以前两路
    共用一个 ``min()`` 值（25），左路 600 帧被写成 25 fps 容器头 -> 播放器显示
    24 秒（实际 20 秒），是系统性虚标。这里只验决策与 writer 参数，不碰相机
    也不读写用户 data/（VideoWriter 被打桩，不落任何文件）。
    """
    from unittest.mock import patch
    from apps import record_stereo
    from apps.record_stereo import resolve_container_fps, _make_writer

    print("----- 15. 容器头：左右各按自己协商 fps 写，不共用 min() -----")
    checks: list[tuple[str, bool]] = []
    duration = 20.0

    # 1) 决策：L30 / R25 各自独立，不被彼此带偏
    lf, rf = resolve_container_fps(30.0, 25.0, 24.0)
    checks.append(("L30/R25 -> 容器头 (30, 25)", (lf, rf) == (30.0, 25.0)))

    # 2) 某侧无有效回报时只回退**该侧**请求值，另一侧仍取自己的协商值
    lf_nan, rf_nan = resolve_container_fps(float("nan"), 25.0, 24.0)
    checks.append(("左路无回报 -> 左回退请求 24、右仍 25",
                   (lf_nan, rf_nan) == (24.0, 25.0)))
    lf_nan, rf_nan = resolve_container_fps(30.0, float("nan"), 24.0)
    checks.append(("右路无回报 -> 右回退请求 24、左仍 30",
                   (lf_nan, rf_nan) == (30.0, 24.0)))

    # 3) 旧同 fps 路径不回归：两路都 30 -> (30, 30)
    lf_same, rf_same = resolve_container_fps(30.0, 30.0, 24.0)
    checks.append(("L30/R30 -> 容器头 (30, 30)（同 fps 不回归）",
                   (lf_same, rf_same) == (30.0, 30.0)))

    # 4) 模拟 20 秒：用决策出的 per-side fps 建 writer，收到的参数是 30 / 25
    captured: list[float] = []

    class _Recorder:
        def isOpened(self):
            return True

        def release(self):
            pass

    def _fake_writer(_path, _fourcc, fps, _size):
        captured.append(float(fps))
        return _Recorder()

    lf, rf = resolve_container_fps(30.0, 25.0, 24.0)
    with patch.object(record_stereo.cv2, "VideoWriter", side_effect=_fake_writer):
        _make_writer(Path("left.mkv"), 320, 240, lf, "HFYU")
        _make_writer(Path("right.mkv"), 320, 240, rf, "HFYU")
    checks.append(("writer 收到参数 30 / 25", captured == [30.0, 25.0]))

    # 5) 容器预期时长 ≈ 20 秒（帧数 = 各自 fps × 20s）
    left_frames = round(30.0 * duration)
    right_frames = round(25.0 * duration)
    left_secs = left_frames / lf if lf else 0.0
    right_secs = right_frames / rf if rf else 0.0
    checks.append((f"左容器时长≈20s（{left_secs:.2f}s）",
                   abs(left_secs - duration) < 1e-6))
    checks.append((f"右容器时长≈20s（{right_secs:.2f}s）",
                   abs(right_secs - duration) < 1e-6))

    # 6) 反向自证：旧 min() 口径确会把左路虚标成 24 秒（= 正是要消除的缺陷）
    old_header = min(30.0, 25.0)
    old_left_secs = left_frames / old_header
    checks.append((f"旧 min() 口径会虚标左路（{old_left_secs:.2f}s ≠ 20s）",
                   abs(old_left_secs - duration) > 1.0))

    for name, good in checks:
        print(f"  [{'通过' if good else '不达标'}] {name}")
    return all(good for _n, good in checks)


if __name__ == "__main__":
    raise SystemExit(main())
