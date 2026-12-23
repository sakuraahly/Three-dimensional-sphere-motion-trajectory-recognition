"""GUI 会话工作台的事实层：只读 session.json / derived/，不依赖 Tk。

为什么单独成文件
----------------
`apps/gui_main.py` 已经很大；工作台需要回答"这条会话现在到哪一步、能不能点下一步"。
把读取/判定放在这里，GUI 只负责展示和调用现有脚本；测试也不需要开窗口。
"""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

SESSION_SCHEMA = "sphere-stereo-session"

# 所有面板共用的状态符号：工作台、数据管理都从这里取，避免两套图标各说各话
STATUS_SYMBOLS = {
    "empty": "—",
    "bad": "✗",
    "zero_match": "◎",      # 跑过三维，但匹配结果是 0（不是"还没跑"）
    "recorded": "○",
    "seeded": "◐",
    "traj_thin": "◑",      # 跑过三维，但匹配率低到画不出可用轨迹
    "traj_low_coverage": "◒",  # 三维有了，但匹配帧覆盖偏低，值得复查（仍可打开）
    "traj": "✓",
    # 实时双目自动落盘的会话：三维由实时链路自动算出，没有人工点选的 seeds 也完整可用。
    "traj_realtime": "✦",
}

#: 三维匹配率低于这个比例就判「三维点过少」（◑）而不是「有三维」（✓）。
#: 依据是本机 24 段有 traj3d.json 的会话实测，分布是双峰的：
#:   0.0% / 0.1% / 0.7% / 0.7% / 2.7% / 3.0%   ← 跑了但基本没检出
#:   9.4% / 10.2% / 22.2% / 38.1% / ... / 100%  ← 真轨迹
#: 5% 落在两簇之间的空档（3.0% 与 9.4% 之间），两侧都不贴样本。
#: 不是"质量评分"——`◑` 仍然照常可以打开 3D 查看器，只是不谎称"有三维"。
THIN_MATCH_RATIO = 0.05

#: 「匹配帧覆盖偏低」（◒）的门槛，与 ``run_stereo_video.coverage_block`` 的
#: ``low`` 判据（``rate < 0.5``）同源。它比 ``THIN_MATCH_RATIO`` 宽：5% 以下
#: 是真画不出轨迹（``◑``），5%–50% 是「画得出来但覆盖偏低，值得复查」（``◒``）。
#: 旧格式（traj3d 缺 coverage 块）没有有效帧口径，只能拿 n_matched/n_samples
#: 作**样本占比估算**，绝不把它当成有效帧。
LOW_COVERAGE_RATIO = 0.5


@dataclass
class SessionSummary:
    path: Path
    id: str = ""
    created: str = ""
    frames_left: int = 0
    frames_right: int = 0
    fps: float = 0.0
    sync_method: str = "none"
    sync_offset: int = 0
    sync_confidence: float = 0.0
    mean_left: float | None = None
    mean_right: float | None = None
    has_seeds: bool = False
    has_traj: bool = False
    has_traj_csv: bool = False
    has_3d_products: bool = False
    has_visualization: bool = False
    has_annotated: bool = False
    n_samples: int = 0
    n_matched: int = 0
    z_min: float | None = None
    z_max: float | None = None
    residual_median: float | None = None
    quality_verdict: str = ""   # traj3d.json["quality"]["verdict"]；没有这个键就是 ""
    quality_note: str = ""      # 同上的 note / reason
    coverage_status: str = ""   # traj3d.json["quality"]["coverage"]["status"]；旧文件为空
    coverage_effective_frames: int | None = None  # 同上的分母（有效帧，已扣预热）
    stereo_mode: str = "parallel"
    #: session.json 的 source 字段；"realtime" = 实时双目退出时自动落的会话
    source: str = ""
    status: str = "empty"       # empty / bad / recorded / seeded / traj_thin / traj_low_coverage / traj / traj_realtime
    problems: list[str] = field(default_factory=list)
    #: traj3d.json 的 quality.epipolar_median_px；缺省时从已读样本的
    #: epipolar_px（matched 为真）取中位数。旧文件没有就是 None。
    epipolar_median: float | None = None
    #: traj3d.json 的 annotated_video 分辨率（width×height）；旧文件为空串。
    annotated_resolution: str = ""

    @property
    def label(self) -> str:
        tag = "  [大角度]" if self.stereo_mode == "angled" else ""
        return f"{self.symbol} {self.id or self.path.name}{tag}"

    @property
    def symbol(self) -> str:
        return STATUS_SYMBOLS.get(self.status, "?")

    @property
    def can_check(self) -> bool:
        return self.frames_left > 0 and self.frames_right > 0

    @property
    def can_seed(self) -> bool:
        return self.can_check

    @property
    def can_run(self) -> bool:
        # color/hough 不需要 seed；工作台按 specular 的主线判断，
        # 调用方可在非 specular 时覆盖。
        return self.has_seeds

    @property
    def can_view(self) -> bool:
        return self.has_traj and self.n_matched > 0


def _quality_problem(verdict: str, note: str) -> str:
    """把 traj3d 的 ``quality.verdict`` 翻成一条用户看得懂的问题。

    正常判定分支与 bad 分支共用这一条文，避免同一个质检结论出现两种说法。
    ``zero_match`` 必须点明「0 匹配」，不能只丢一个英文码给用户；文案里若已
    含「0 匹配」就不再重复叠加。
    """
    detail = note or "结果仅供参考"
    if verdict == "zero_match" and "0 匹配" not in detail:
        detail = f"0 匹配，{detail}"
    return f"质检结论 {verdict}：{detail}"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_int(value: object, default: int = 0) -> int:
    if isinstance(value, bool) or value is None:
        return default
    try:
        if isinstance(value, float) and not math.isfinite(value):
            return default
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _safe_float(value: object, default: float = 0.0) -> float:
    if isinstance(value, bool) or value is None:
        return default
    try:
        v = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _positive_fps(value: object) -> float:
    """把 session.json 里的 fps 字段变成“可信正数”或 0.0（不可信）。"""
    if isinstance(value, bool):
        return 0.0
    try:
        v = float(value)                       # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0
    return v if math.isfinite(v) and v > 0 else 0.0


def _finite_number(value: object) -> float | None:
    """把 JSON 里的数值字段变成有限 float 或 None（bool / 字符串 / NaN 都不算）。"""
    if isinstance(value, bool) or value is None:
        return None
    try:
        v = float(value)                       # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _positive_int(value: object) -> int | None:
    """只接受正整数（JSON 里写成 1920.0 的整值浮点也接受）；其他返回 None。"""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value) if value > 0 else None
    return None


def _duration_comparison(frames_left: int, frames_right: int,
                         fps_left: float, fps_right: float):
    """按真实采集时长比较两路，而不是只比帧数。

    2026-12-09 三段实测：左 ≈30 fps / 右 ≈25 fps，帧数差 ~98，但两路都拍了
    约 20 秒 —— 那是**采样率不同**，不是掉帧。只凭帧数差判 bad 会误诊。

    返回三态：

    * ``None``：至少一路缺可信正数 ``fps_measured``，调用方退回旧帧数规则；
    * ``(True, msg)``：采集时长一致（差 ≤ max(0.2s, 5% 较长时长)），
      只是采样率不同，``msg`` 是给用户的中性提示；
    * ``(False, None)``：采集时长差超限，确实是掉帧。

    时长用 ``(frame_count - 1) / fps``：帧数的时间跨度是“首帧→末帧”，
    不是“帧数 × 帧间隔”。
    """
    if fps_left <= 0 or fps_right <= 0:
        return None
    dur_left = (frames_left - 1) / fps_left
    dur_right = (frames_right - 1) / fps_right
    dur_diff = abs(dur_left - dur_right)
    dur_tol = max(0.2, 0.05 * max(dur_left, dur_right))
    if dur_diff <= dur_tol:
        return (True,
                "左右采样帧率不同，按真实时间戳配对"
                f"（左 {dur_left:.2f}s @ {fps_left:g} fps，"
                f"右 {dur_right:.2f}s @ {fps_right:g} fps）")
    return (False, None)


def _video_mean_from_checks(checks: list[str], side: str) -> float | None:
    """从 session.checks 的“平均亮度：left=... right=...”行取数。"""
    for text in checks:
        m = re.search(r"平均亮度[：:]\s*left=([0-9.]+)\s*right=([0-9.]+)", str(text))
        if m:
            return float(m.group(1) if side == "left" else m.group(2))
    return None


def _read_traj_metrics(path: Path) -> tuple[int, int, float | None, float | None, float | None]:
    """返回 (n_samples, n_matched, z_min, z_max, residual_median)。"""
    data = _read_json(path)
    samples = data.get("samples") or []
    matched = [s for s in samples if s.get("matched") and s.get("xyz")]
    zs = [float(s["xyz"][2]) for s in matched]
    res = [float(s["residual_px"]) for s in matched
           if s.get("residual_px") is not None]
    med = None
    if res:
        res.sort()
        med = res[len(res) // 2]
    return len(samples), len(matched), (min(zs) if zs else None), (max(zs) if zs else None), med


def _read_csv_metrics(path: Path) -> tuple[int, int, bool]:
    """从 `traj3d.csv` 数 (总行数, matched 为 1 的行数, 是否见到表头)。

    为什么需要它：`traj3d.json` 是后来的格式，2026-10 那批老会话只有 CSV。
    只看 JSON 会让"匹配了 276/304 帧"的会话被判成"未点选球心"
    （实测 data/stereo/20261019-193809）。
    文件读不了就返回 (0, 0, False)，绝不抛。

    ``header_seen`` 只给"JSON 坏了、拿 CSV 当替代证据"的回退用：那种情况必须
    确认它真是一份轨迹 CSV（有 `frame` 表头），而不是随便一个同名文件/半截
    文件。没有 JSON 的老会话仍按"文件在就算跑过三维"的旧口径，不看这一位。
    """
    total = 0
    matched = 0
    header_seen = False
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.reader(fh):
                if not row:
                    continue
                if row[0].strip().lower() == "frame":
                    header_seen = True
                    continue            # 表头
                total += 1
                if len(row) > 2 and row[2].strip() == "1":
                    matched += 1
    except Exception:                                   # noqa: BLE001
        return 0, 0, False
    return total, matched, header_seen


def summarize_session(path: str | Path) -> SessionSummary:
    path = Path(path)
    s = SessionSummary(path=path, id=path.name)
    sess_path = path / "session.json"
    if not sess_path.exists():
        s.status = "bad"
        s.problems.append("缺 session.json")
        return s
    try:
        data = _read_json(sess_path)
    except Exception as exc:                                # noqa: BLE001
        s.status = "bad"
        s.problems.append(f"session.json 读不了：{exc}")
        return s
    if not isinstance(data, dict):
        s.status = "bad"
        s.problems.append("session.json 不是对象")
        return s
    s.id = str(data.get("id") or path.name)
    s.created = str(data.get("created") or "")
    s.source = str(data.get("source") or "")
    mode = data.get("stereo_mode")
    rig_data = data.get("rig")
    if not mode and isinstance(rig_data, dict):
        mode = rig_data.get("stereo_mode")
    s.stereo_mode = "angled" if str(mode or "parallel").strip().lower() in (
        "angled", "auto", "90", "90deg", "orthogonal", "angle") else "parallel"
    raw_left = data.get("left")
    left = raw_left if isinstance(raw_left, dict) else {}
    raw_right = data.get("right")
    right = raw_right if isinstance(raw_right, dict) else {}
    s.frames_left = _safe_int(left.get("frame_count"), 0)
    s.frames_right = _safe_int(right.get("frame_count"), 0)
    fps_left_measured = _positive_fps(left.get("fps_measured"))
    fps_right_measured = _positive_fps(right.get("fps_measured"))
    s.fps = fps_left_measured or _positive_fps(left.get("fps_requested")) or 0.0
    raw_sync = data.get("sync")
    sync = raw_sync if isinstance(raw_sync, dict) else {}
    s.sync_method = str(sync.get("method") or "none")
    s.sync_offset = _safe_int(sync.get("offset"), 0)
    s.sync_confidence = _safe_float(sync.get("confidence"), 0.0)
    raw_checks = data.get("checks")
    checks = [str(x) for x in raw_checks] if isinstance(raw_checks, list) else []
    s.mean_left = _video_mean_from_checks(checks, "left")
    s.mean_right = _video_mean_from_checks(checks, "right")

    derived = path / "derived"
    s.has_seeds = (derived / "seeds.json").exists()
    s.has_visualization = (derived / "visualization.json").exists()
    # 空文件也算"有标注视频"会让 0 字节的半成品点亮「打开标注视频」，
    # 点下去播放器只报错（2026-12-16 的 annotated.mp4 实测为 0 字节）。
    _annot = derived / "annotated.mp4"
    s.has_annotated = _annot.is_file() and _annot.stat().st_size > 0
    traj_json = derived / "traj3d.json"
    traj_csv = derived / "traj3d.csv"
    s.has_traj_csv = traj_csv.is_file()
    json_broken = False
    if traj_json.exists():
        s.has_traj = True
        try:
            s.n_samples, s.n_matched, s.z_min, s.z_max, s.residual_median = _read_traj_metrics(traj_json)
        except Exception as exc:                        # noqa: BLE001
            s.has_traj = False
            json_broken = True
            s.problems.append(f"traj3d.json 读不了：{exc}")
        else:
            try:
                data_traj = _read_json(traj_json)
                q = (data_traj.get("quality") or {}) if isinstance(data_traj, dict) else {}
                if isinstance(q, dict):
                    s.quality_verdict = str(q.get("verdict") or "")
                    s.quality_note = str(q.get("note") or q.get("reason") or "")
                    cov = q.get("coverage")
                    if isinstance(cov, dict):
                        s.coverage_status = str(cov.get("status") or "")
                        eff = cov.get("effective_frames")
                        if eff is not None:
                            try:
                                s.coverage_effective_frames = int(eff)
                            except (TypeError, ValueError):
                                s.coverage_effective_frames = None
                    # 极线中位优先取 quality.epipolar_median_px；缺失时从
                    # 已读进内存的 matched 样本 epipolar_px 取中位数（零额外 IO）。
                    epi = _finite_number(q.get("epipolar_median_px"))
                    if epi is None:
                        vals: list[float] = []
                        raw_samples = data_traj.get("samples") or []
                        if isinstance(raw_samples, list):
                            for sample in raw_samples:
                                if (not isinstance(sample, dict)
                                        or not sample.get("matched")):
                                    continue
                                v = _finite_number(sample.get("epipolar_px"))
                                if v is not None:
                                    vals.append(v)
                        if vals:
                            vals.sort()
                            epi = vals[len(vals) // 2]
                    s.epipolar_median = epi
                    # 残差中位缺失时用 quality.residual_median_px 兜底
                    # （只补 None，不覆盖样本算出的既有值）。
                    if s.residual_median is None:
                        s.residual_median = _finite_number(
                            q.get("residual_median_px"))
                # 标注视频分辨率：只认带正整数 width/height 的 dict。
                ann_video = data_traj.get("annotated_video")
                if isinstance(ann_video, dict):
                    ann_w = _positive_int(ann_video.get("width"))
                    ann_h = _positive_int(ann_video.get("height"))
                    if ann_w is not None and ann_h is not None:
                        s.annotated_resolution = f"{ann_w}×{ann_h}"
            except Exception:                           # noqa: BLE001
                pass
    # 证据降级：JSON 不存在（老会话）或存在但读不了，都只能看 CSV。
    # 这里**不能**再写成 `elif traj_csv.exists()` —— 那会让"文件在但坏了"
    # 永远进不了 CSV 分支（2026-12-13 修的静默误判：坏 json + 好 csv 被判 recorded）。
    if not s.has_traj and traj_csv.is_file():
        total, matched, header_seen = _read_csv_metrics(traj_csv)
        if json_broken:
            # 只有"JSON 坏了"才叫回退；必须确认它真是轨迹 CSV（有表头、有数据），
            # 否则宁可保持 has_traj=False，也不把随便一个同名文件当成功。
            if header_seen and total > 0:
                s.has_traj = True
                s.n_samples, s.n_matched = total, matched
                s.problems.append(
                    "traj3d.json 已损坏，改用 traj3d.csv 统计："
                    f"{total} 帧，匹配 {matched}（原文件未改动）")
            else:
                s.problems.append(
                    "traj3d.csv 也不能作为轨迹证据（缺表头或没有数据行）")
        else:
            # 老会话只有 CSV：保持原口径（文件在就算跑过三维），不因缺 JSON 就说没跑。
            s.has_traj = True
            s.n_samples, s.n_matched = total, matched
    s.has_3d_products = bool(s.has_traj or s.has_visualization or s.has_annotated)

    # 判定顺序：**证据强度从硬到软**。
    # 硬事实（元数据缺失 / 帧数矛盾）先压过质量评价；
    # 再按"三维产物三种证据（json > csv > 可视化/标注视频）"逐级降级；
    # 最后才看输入文件（seeds）。绝对不能让某个"输入"或"某个特定产物文件"
    # 当唯一闸门 —— 2026-11-18 用户实测：seeds.json 判过一次、traj3d.json 又判过一次，
    # 两次都是"文件在但状态说没有"。
    judged = False
    if s.frames_left <= 0 or s.frames_right <= 0:
        s.problems.append("缺视频帧数")
        if s.has_seeds or s.has_3d_products:
            # 有产物却读不到帧数 = 元数据与产物矛盾，是真问题
            s.status = "bad"
        else:
            # 什么产物都没有 = 录制根本没起来（相机打不开 / 立刻退出），
            # 这种不是"数据坏了"，是"没录成"，重录即可
            s.status = "empty"
            s.problems.append("录制未完成：左右两路都是 0 帧（视频只有文件头）")
        judged = True
    else:
        # 帧数差多少才算"坏"：**按管线能不能跑**定，不按"差 1 帧就不行"定。
        # 管线遇到帧数不一致只是警告「取到短的那路结束」，照常出轨迹；
        # 实测（2026-11-03）：364/362（0.5%）→ 匹配 317/335，完全可用；
        # 450/378（19%）→ 右路掉到 25 fps，那才是真的废。
        # 所以阈值取 max(5 帧, 5%)：小数差只记"提醒"，大比例差才判死。
        diff = abs(s.frames_left - s.frames_right)
        longer = max(s.frames_left, s.frames_right)
        tol = max(5, int(round(0.05 * longer)))
        if diff > tol:
            # 帧数差大 ≠ 掉帧：两路采样率不同（30/25 fps）时帧数差会很大，
            # 但采集时长一致。有可信 fps_measured 时先比时长，只有时长也差
            # 超限才判 bad；缺可信测量 fps 才退回旧的帧数规则。
            comp = _duration_comparison(s.frames_left, s.frames_right,
                                        fps_left_measured, fps_right_measured)
            if comp is not None and comp[0]:
                s.problems.append(str(comp[1]))
            else:
                s.problems.append(
                    f"左右帧数差 {diff}（超过 {tol}）：有一路明显掉帧，三维会断续")
                s.status = "bad"
                judged = True
        elif diff > 1:
            s.problems.append(
                f"左右帧数差 {diff} 帧（管线按短的那路跑，可继续）")
    if s.sync_method == "none":
        s.problems.append("未同步（sync=none）")
    if any("几乎全黑" in c for c in checks):
        s.problems.append("视频几乎全黑")
        s.status = "bad"
        judged = True
    if not judged:
        # 顺序**按产物判**，不按输入判：`seeds.json` 是手动点球心的输入，
        # 而 color/motion 方法不需要它也能跑出三维。拿输入当闸门会让
        # "三维已经跑好、只是没点过球心"的会话永远停在 ○（2026-11-18 用户实测：
        # data/stereo/parallel/20261118-152728 有 163 个匹配点却显示 ○）。
        ratio = (s.n_matched / s.n_samples) if s.n_samples > 0 else 0.0
        if s.has_traj and s.n_matched > 0:
            if s.quality_verdict and s.quality_verdict != "ok":
                # 质检结论（run_stereo_video.py 写入）比匹配率更硬：
                # 几何与标定不一致时，匹配率恰好高也不能谎称"有三维"。
                s.status = "traj_thin"
                s.problems.append(
                    _quality_problem(s.quality_verdict, s.quality_note))
            elif s.n_samples > 0 and ratio < THIN_MATCH_RATIO:
                s.status = "traj_thin"
                s.problems.append(
                    f"三维匹配点过少：{s.n_matched}/{s.n_samples}"
                    f"（{ratio * 100:.1f}%，低于 {THIN_MATCH_RATIO * 100:g}%），"
                    "轨迹画不出来；检查球心是否选对 / 换检测方法重跑 / 标定是否匹配")
            elif s.coverage_status == "low" and s.coverage_effective_frames:
                # 新格式：traj3d.json 带 quality.coverage 块，分母是**有效帧**
                # （已扣预热）。三维点已经有了，只是覆盖偏低、值得复查 ——
                # 这**不是**「三维点过少」（那是 <5% 的 traj_thin，上面更严）。
                s.status = "traj_low_coverage"
                s.problems.append(
                    f"匹配帧覆盖偏低：{s.n_matched}/{s.coverage_effective_frames}，需复查")
            elif (not s.coverage_status and s.n_samples >= 30
                  and ratio < LOW_COVERAGE_RATIO):
                # 旧格式（缺 coverage 块）没有有效帧口径，只能拿
                # n_matched/n_samples 作**样本占比估算** —— 文案必须点明，
                # 绝不把它当成有效帧。
                s.status = "traj_low_coverage"
                s.problems.append(
                    f"匹配覆盖可能偏低（旧格式样本占比估算）："
                    f"{s.n_matched}/{s.n_samples}"
                    f"（{ratio * 100:.1f}%，低于 {LOW_COVERAGE_RATIO * 100:g}%），需复查")
            else:
                # 实时双目自动落盘：没有人工 seeds，但三维是实时链路自动算出的完整结果，
                # 给独立状态并解释「无需点选」，避免用户误以为必须手动补点。
                # 离线会话（source 非 realtime）不在此列，仍按普通「有三维」处理。
                if s.source == "realtime" and not s.has_seeds:
                    s.status = "traj_realtime"
                    s.problems.append(
                        "实时自动采集：三维由实时链路自动算出，无需手动点选球心")
                else:
                    s.status = "traj"
        elif s.has_traj:
            # 跑过三维但一个点都没匹配上：产物在、结果空。
            # 2026-12-09：真实 20261209-171257 的 traj3d.json 明明写了
            # quality.verdict=zero_match + note，但这里只写「没有匹配点」，
            # 界面看不出为什么、也看不到质检结论。现在点明「0 匹配」（含帧数），
            # 再把 quality.note/原因接上；zero_match 与本条开头同义，不再让
            # _quality_problem 叠一遍「0 匹配」。
            # 2026-12-16：状态从 seeded 改成独立的 zero_match —— 「跑过三维但
            # 结果为 0」与「还没跑」以前共用 ◐seeded，用户据此看不出解算到底
            # 跑没跑过（正是本轮要修的"解算后仍显示没跑过"）。can_view 仍为
            # False（n_matched==0），查看器照旧打不开。
            s.status = "zero_match"
            msg = f"三维轨迹 0 匹配（{s.n_matched}/{s.n_samples} 帧），结果为空"
            if s.quality_verdict and s.quality_verdict != "ok":
                if s.quality_verdict == "zero_match":
                    note = (s.quality_note or "").strip() or "结果仅供参考"
                    msg += f"；质检结论 {s.quality_verdict}：{note}"
                else:
                    msg += f"；{_quality_problem(s.quality_verdict, s.quality_note)}"
            s.problems.append(msg)
        elif s.has_3d_products:
            s.status = "seeded"
            s.problems.append(
                "跑过三维，但缺 traj3d.json / traj3d.csv（只剩可视化或标注视频），"
                "匹配率无法判定；建议用同一份 seeds 重跑一次离线三维")
        elif s.has_seeds:
            s.status = "seeded"
            s.problems.append("尚未跑离线双目")
        else:
            s.status = "recorded"
            s.problems.append("未点选球心 seed")
    if s.status == "bad" and s.has_traj:
        # bad 的硬告警（掉帧 / 全黑 / 元数据矛盾）优先压过质量评价，但**不等于**
        # 质量问题就不存在，也不等于可以吞掉 traj3d 的质检结论。这里只把质量提示
        # **追加**到 problems，不改 bad/✗，也不动 can_view 门禁。与上面
        # `if not judged:` 的分支互斥（bad ⇒ judged），不会重复添加。
        # ① 质检结论非空且非 ok：像正常判定分支那样追加（zero_match 点明 0 匹配）。
        if s.quality_verdict and s.quality_verdict != "ok":
            s.problems.append(
                _quality_problem(s.quality_verdict, s.quality_note))
        # ② 覆盖提示只在真有匹配点时才有意义（零匹配已由上面的质检结论说清）。
        ratio = (s.n_matched / s.n_samples) if s.n_samples > 0 else 0.0
        if s.n_matched > 0 and s.coverage_status == "low" \
                and s.coverage_effective_frames:
            s.problems.append(
                f"匹配帧覆盖偏低：{s.n_matched}/{s.coverage_effective_frames}，需复查")
        elif (s.n_matched > 0 and not s.coverage_status
              and s.n_samples >= 30 and ratio < LOW_COVERAGE_RATIO):
            s.problems.append(
                f"匹配覆盖可能偏低（旧格式样本占比估算）："
                f"{s.n_matched}/{s.n_samples}"
                f"（{ratio * 100:.1f}%，低于 {LOW_COVERAGE_RATIO * 100:g}%），需复查")
    return s


def button_states(s: SessionSummary, specular: bool,
                  check_ok: bool | None = None) -> dict[str, bool]:
    """工作台按钮的启用规则；放在纯逻辑层，GUI 只套用。"""
    # `empty` 是"没录成"（0 帧、零产物）的空壳会话：视频里根本没有帧可读，
    # 校验/点球心/跑三维全是白点，和坏数据一样要拦住。它单独成一个状态只是为了
    # 告诉用户"重录即可"而不是"去修数据"。
    data_ok = s.status not in ("bad", "empty")
    return {
        "check": s.can_check,
        "seed": s.can_seed and data_ok and check_ok is not False,
        "run": data_ok and s.can_check and check_ok is not False
               and (s.has_seeds or not specular),
        # 2026-11-11：**没有三维结果也能打开查看器** —— 它会降级成"空场景 +
        # 会话信息 + 为什么没有结果"，所以不再要求 has_traj/n_matched>0。
        # 仍按坏数据拦（status=="bad"）：那时会话本身都读不出来。
        "view": data_ok,
        "export": s.has_traj,
        "open": s.path.exists(),
        "files": s.path.exists(),
    }


def scan_sessions(root: str | Path, limit: int = 12) -> list[SessionSummary]:
    """按会话时间倒序扫描；坏会话也返回摘要，不静默跳过。

    「坏」指**有** ``session.json`` 但内容/帧数不对 —— 那种要列出来让人处理。
    连 ``session.json`` 都没有的半成品这里不列（枚举是严判据，见
    ``sphere_tracker/discovery.py``）：它们跑不了工作台的任何一步，显示出来只会
    让人白点；**要看见它们去数据管理面板**（那边是宽判据，`_trash` 除外）。

    排序用目录名里的 `YYYYMMDD-HHMMSS`，**不用目录 mtime**：
    跑一次离线双目会写 derived/，把旧会话的目录 mtime 刷新到今天，
    结果“昨天刚处理过的会话”会跳到第一条，默认选中就漂了。
    名字不是标准时间戳的目录，退回用 mtime。

    枚举走 `apps/_stereo_layout.candidate_session_dirs`（==
    ``sphere_tracker.discovery`` 的递归口径）：会话按装置分区后（``data/stereo/parallel/<时间戳>``）
    只扫一层会把分区目录本身当会话，工作台里就会出现两条"坏会话"
    （名字叫 parallel / angled）。
    """
    from apps._stereo_layout import candidate_session_dirs

    root = Path(root)
    if not root.exists():
        return []
    dirs = candidate_session_dirs([root])

    def sort_key(p: Path) -> tuple[str, float]:
        m = re.match(r"(\d{8}-\d{6})", p.name)
        try:
            mtime = p.stat().st_mtime
        except OSError:
            mtime = 0.0
        return (m.group(1) if m else "", mtime)

    dirs.sort(key=sort_key, reverse=True)
    return [summarize_session(p) for p in dirs[:max(1, limit)]]
