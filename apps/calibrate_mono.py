"""单目内参标定入口：一组棋盘图 → `config/mono_calibration.json`。

为什么它必须是一个独立入口（2026-10-27 计划书 §3.3 / B-100）
------------------------------------------------------------
``calib/stereo_calib.py:641`` 早就有单目内参算法，chain 标定的左右两支一直在用它，
但它**没有对外的命令行入口** —— 于是想标单目的人只能去读源码、或者误以为
"单目不用标定，填个 fx 就行"。事实是：按 60° 视场猜出来的 fx 误差 1% 就是
0.6 m 处 6 mm，而单目本身在 0.6 m 的预算只有 ±7 mm。

本入口只做三件事：读图、调 :func:`calib.mono_calib.calibrate_mono`、存结果。
**判定逻辑全在库里**（RMS 分档 / 留一法 fx 稳定性 / 视角数 / 姿态覆盖 / 板面积），
这里不重复实现；``--check`` 时连存都不存，只报告。
相机身份从同目录的 ``_capture.json`` 读（读不到就留空，不影响标定）。

用法::

    python apps/calibrate_mono.py --dir outputs/mono_calib_frames
    python apps/calibrate_mono.py --dir <目录> --check          # 只校验
    python apps/calibrate_mono.py --dir <目录> --cols 9 --rows 6 --square 20

退出码：0 = 标定完成（或 --check 通过）；1 = 这组图不可用（带原因）；2 = 参数错。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
while not (ROOT / "src" / "sphere_tracker").is_dir() and ROOT.parent != ROOT:
    ROOT = ROOT.parent                      # 按标记上溯（不写死 parents[N]）
sys.path.insert(0, str(ROOT))
# 与 record_mono / run_realtime 同口径：myenv 里 editable 安装的旧工作区会抢先
# 提供 calib / sphere_tracker，必须让本仓库的 src 排在 sys.path 最前（2026-12-06）。
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np                                          # noqa: E402

from calib.board import BoardSpec                            # noqa: E402
from calib.mono_calib import (MonoCalibError, QUALITY, SCHEMA,  # noqa: E402
                              calibrate_mono, camera_note, save_mono)

DEFAULT_DIR = ROOT / "outputs" / "mono_calib_frames"
DEFAULT_OUT = ROOT / "config" / "mono_calibration.json"

LOG = logging.getLogger("calibrate_mono")


def _setup_logging() -> Path:
    """日志落到 ``logs/calib/<年月>/calibrate_mono_<时间>.log``。

    复用 `apps/_common.setup_logging`：这里原来自带一份 ``basicConfig``，路径与
    分区规则各写一遍 —— 改日志布局时最容易漏掉的正是这种"第二处实现"。
    """
    from apps._common import setup_logging

    return setup_logging("calibrate_mono")


def _image_paths(d: Path) -> list[Path]:
    """目录里的图片（不递归，按名字排序）。

    收 ``.bmp`` / ``.tif`` / ``.tiff`` 不只是"多认几种格式"：工业相机
    （Hikrobot MVS 默认存 BMP，部分型号 TIFF）**无损落盘就是这几种**，
    以前只认 png/jpg，于是拍完的标定图一张都进不来、报"目录里没有图片"。
    """
    suffixes = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    items = [p for p in d.iterdir() if p.suffix.lower() in suffixes]
    return sorted(items)


def _camera_from_sidecar(d: Path) -> tuple[str, str]:
    """从 ``<dir>/_capture.json`` 取"这批图是哪台相机拍的"，返回 (标识, 来源)。

    来源是**枚举**（``identity`` / ``role-only`` / ``unknown``），会原样写进
    配置产物，所以这里**只放事实、不放中文**；人话留给 ``report_text`` 与命令行。
    ``identity`` 与 ``role-only`` 的可信度差一个量级，混成一个字段就没法比较了。

    为什么必须记（2026-10-29）：边车原来只有 ``"camera": "left"`` —— 那是**角色名**。
    ``config/cameras.json`` 里 ``left`` 指向的设备可以换、离线的设备会回退到别的索引，
    于是"fx 在 1268~1457 之间差 15%"这种事发生后**无从归因**。身份要跟着图走。

    ``identity`` 时标识形如 ``"aoni webcam A25 left | 0"``（设备名 | OpenCV 索引）。
    **不抛**：边车缺失/损坏只是"这批图的出身不明"，不该让标定跑不起来。

    GenTL（工业相机）走另一条分支（2026-12-02）：它们**没有 OpenCV 编号**，
    身份就是 serial，所以标识形如 ``"Hikrobot MV-CS004-10UC | serial:DB0448677"``。
    不认这个键的话，一批 MVS 拍的 BMP 会退成 ``role-only`` / ``unknown`` ——
    而这两台相机恰恰是靠 serial 区分的（同型号、改名也没用）。
    """
    try:
        raw = json.loads((d / "_capture.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "", "unknown"
    if not isinstance(raw, dict):
        return "", "unknown"
    serial = str(raw.get("camera_serial") or "")
    name = str(raw.get("camera_name") or "")
    if serial:
        # serial 是比"名字"更硬的身份：名字可以改、可以重复，serial 出厂唯一。
        return f"{name or 'GenTL'} | serial:{serial}", "identity"
    ident = str(raw.get("camera_identity") or "")
    port = str(raw.get("camera_port") or "")
    idx = raw.get("camera_index")
    role = str(raw.get("camera") or "")
    label = name or ident or port
    if label and (name or ident):
        # 只有 name / identity 才算"身份"；光有 port 不足以核对设备，退成 role-only。
        return (f"{label} | {idx}"
                if isinstance(idx, (int, str)) and str(idx) else label), "identity"
    if role:
        # 老边车（只有角色名）：标识就是角色名本身，来源如实标 role-only，
        # 别拿角色名冒充身份（这个区分正是本轮要解决的）。
        return role, "role-only"
    return "", "unknown"


def _device_identity(d: Path, camera_label: str) -> str:
    """把这次标定绑到**稳定的 USB 身份**，而不是 `camera="left"` 这种角色名。

    优先用边车里的 `camera_identity`（录制时写下的真实 instance id）；
    老边车没有就退回 `config/cameras.json` 的 roles 表按角色查。
    都查不到就返回空串 —— 读取方会据此提示"没绑定，换相机不会报警"。
    """
    try:
        raw = json.loads((d / "_capture.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raw = {}
    if isinstance(raw, dict):
        ident = str(raw.get("camera_identity") or "")
        if ident:
            return ident
        role = str(raw.get("camera") or "")
    else:
        role = ""
    if not role and camera_label in ("left", "right"):
        role = camera_label
    try:
        reg = json.loads((ROOT / "config" / "cameras.json").read_text(
            encoding="utf-8"))
        spec = (reg.get("roles") or {}).get(role) or {}
        return str(spec.get("identity") or "")
    except (OSError, ValueError):
        return ""


def _parse_axial_pairs(items: list[str]) -> list[tuple[Path, Path]]:
    """``["近.bmp,远.bmp", ...]`` → ``[(近, 远), ...]``；格式不对抛 ``ValueError``。

    为什么用"一个参数里逗号分隔"而不是两个参数交替（``--axial-pairs a b c d``）：
    交替写法在配错数量时会把"远近"错位一格，而错位**不会报错** —— 只是远图被
    当成近图，解出来的焦距偏差肉眼看不出来（见 subgrid_axial 的"节距关系反了"）。
    逗号把一组绑死，少一个、多一个都当场报错。
    """
    pairs: list[tuple[Path, Path]] = []
    for i, item in enumerate(items, start=1):
        parts = [s.strip() for s in str(item).split(",")]
        if len(parts) != 2 or not all(parts):
            raise ValueError(
                f"第 {i} 组 --axial-pairs 要写成「近图,远图」（逗号分隔两条路径），"
                f"收到 {item!r}")
        near, far = Path(parts[0]), Path(parts[1])
        for label, p in (("近图", near), ("远图", far)):
            if not p.is_file():
                raise ValueError(f"第 {i} 组的{label}不存在：{p}")
        pairs.append((near, far))
    return pairs


def _run_axial_pairs(args, d: Path) -> int:
    """``--axial-pairs`` 分支：满屏棋盘 + 已知 ΔZ → 内参，按 ``save_mono`` 口径落盘。

    为什么它与 ``--dir`` 那条路径**并列**而不是合并：两者的物理前提完全不同。
    棋盘图那条要求板摆满四角与中央（靠多姿态打破 f/Z 歧义）；这条要求板
    **正对相机**、只沿光轴推进一个**已知** ΔZ（靠物理量打破歧义）。
    合成一条路径的话，两套前提会互相稀释，判据也就没法各自说清。
    """
    import cv2

    from calib.subgrid_axial import solve_axial_pairs

    try:
        pairs_raw = _parse_axial_pairs(args.axial_pairs)
    except ValueError as exc:
        print(f"[参数错误] {exc}")
        return 2

    print(f"[输入] 轴向推进 {len(pairs_raw)} 组，方格 {args.square:g} mm，"
          f"ΔZ {args.delta_z_mm:g} mm")
    images: list[tuple[Any, Any]] = []
    for i, (near, far) in enumerate(pairs_raw, start=1):
        a = cv2.imread(str(near), cv2.IMREAD_GRAYSCALE)
        b = cv2.imread(str(far), cv2.IMREAD_GRAYSCALE)
        if a is None:
            print(f"[错误] 读不出来：{near}")
            return 2
        if b is None:
            print(f"[错误] 读不出来：{far}")
            return 2
        print(f"[输入] 第 {i} 组：{near.name} → {far.name}")
        images.append((a, b))

    try:
        res = solve_axial_pairs(images, square_mm=args.square,
                                delta_z_mm=args.delta_z_mm)
    except ValueError as exc:
        print(f"[不可用] {exc}")
        print("[下一步] ΔZ 与方格边长是两个**物理量**，必须如实给："
              "量错了解出来的焦距就是错的，且 RMS 照样好看")
        return 1

    cam, cam_src = _camera_from_sidecar(d)
    serial = ""
    try:
        raw_side = json.loads((d / "_capture.json").read_text(encoding="utf-8"))
        if isinstance(raw_side, dict):
            serial = str(raw_side.get("camera_serial") or "")
            model = str(raw_side.get("camera_model") or "")
        else:
            model = ""
    except (OSError, ValueError):
        model = ""

    dz_err = [abs(v - args.delta_z_mm) for v in res.dz_verify_mm]
    print()
    print(f"轴向内参标定 · {len(pairs_raw)} 组、{len(res.per_view_rms)} 张视图")
    print(f"  fx = {res.fx:.3f} px，fy = {res.fy:.3f} px")
    print(f"  主点 = ({res.cx:.1f}, {res.cy:.1f})，图 {res.image_size[0]}×{res.image_size[1]}")
    print(f"  畸变 k1={res.dist[0]:+.5f} k2={res.dist[1]:+.5f}"
          f"（p1/p2/k3 未标定，恒 0）")
    print(f"  复算 RMS = {res.rms_px:.4f} px；ΔZ 复算误差最大 {max(dz_err):.3f} mm")
    print(f"  相机：{camera_note(cam, cam_src)}")

    out = Path(args.out)
    if out.suffix.lower() != ".json":
        out = out / "mono_calibration.json"
    payload = {
        "schema": SCHEMA,
        "version": 1,
        # 与 save_mono 的口径**逐键对齐**：fx/fy/cx/cy + 扁平 + dist 两份畸变
        # + rms_px + image_size + usable/grade。少写哪个键，读的一方就得走
        # "老文件"分支，而那条分支只会把缺失项当 0 —— 静默变成"无畸变"。
        "fx": float(res.fx), "fy": float(res.fy),
        "cx": float(res.cx), "cy": float(res.cy),
        "k1": float(res.dist[0]), "k2": float(res.dist[1]),
        "p1": 0.0, "p2": 0.0, "k3": 0.0,
        "dist": [float(v) for v in np.asarray(res.dist, np.float64).ravel()[:5]]
                + [0.0] * max(0, 5 - len(res.dist)),
        "rms_px": float(res.rms_px),
        "image_size": [int(res.image_size[0]), int(res.image_size[1])],
        "usable": True,
        "grade": "可用",
        "method": "axial_subgrid",
        "dz_verify_mm": [float(v) for v in res.dz_verify_mm],
        "board": {"square_mm": float(args.square)},
        "camera": cam,
        "camera_source": cam_src,
        "camera_serial": serial,
        "camera_model": model,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_dir": str(d),
    }
    try:
        from apps._common import atomic_write_json

        atomic_write_json(out, payload)
    except (OSError, TypeError, ValueError) as exc:
        print(f"[错误] 写不进 {out}：{exc}")
        return 1
    print()
    print(f"[已保存] {out}")
    print("[注意] p1/p2/k3 **未标定**（正对 + 纯 Z 推进对它们没有约束），"
          "不是\"标出来是 0\"")
    return 0


class _CliParser(argparse.ArgumentParser):
    """命令行参数错误统一给中文前缀，退出码仍为 2。"""

    def error(self, message):
        self.print_usage(sys.stderr)
        print(f"[参数错误] {message}", file=sys.stderr)
        raise SystemExit(2)


def main(argv: list[str] | None = None) -> int:
    from apps._common import ensure_utf8_stdio

    ensure_utf8_stdio()
    ap = _CliParser(
        description="单目内参标定（棋盘图 → config/mono_calibration.json）")
    ap.add_argument("--dir", "--frames", dest="dir", default=str(DEFAULT_DIR),
                    help=f"标定图目录（默认 {DEFAULT_DIR.relative_to(ROOT)}；--frames 同义）")
    ap.add_argument("--cols", type=int, default=8, help="棋盘内角点列数（默认 8）")
    ap.add_argument("--rows", type=int, default=5, help="棋盘内角点行数（默认 5）")
    ap.add_argument("--square", type=float, default=25.0,
                    help="方格边长 mm（默认 25）")
    ap.add_argument("--out", default=str(DEFAULT_OUT),
                    help=f"输出文件，或**目录**（目录时写 <dir>/mono_calibration.json）。"
                         f"默认 {DEFAULT_OUT.relative_to(ROOT)}")
    ap.add_argument("--session", default=None,
                    help="目录里混了多次采集时选哪一次：last=最近一次，"
                         "或 20261029-1922（可只给到分钟）。不给且检出多次采集会被拒")
    ap.add_argument("--check", action="store_true",
                    help="只校验并报告，不写文件")
    ap.add_argument("--force-save", action="store_true",
                    help="用户采用未达自动门限的可求解结果，备份旧文件后写正式路径")
    ap.add_argument("--fix-principal-point", action="store_true",
                    help="标定时固定主点在图像中心（图少时更稳，但可能引入偏差）")
    ap.add_argument("--rational-model", action="store_true",
                    help="启用 8 参数有理畸变模型（需要足够多且覆盖全面的视角）")

    # ---- 轴向推进（满屏无白边棋盘 + 已知 ΔZ）：与 --dir 并列的另一套前提 ----
    axial = ap.add_argument_group(
        "轴向推进（工业相机满屏棋盘）",
        "板**正对相机**、只沿光轴推进一个**已知** ΔZ。适合棋盘铺满画幅、"
        "findChessboardCornersSB 必然拒检的工业相机图（MVS 默认存 .bmp）。")
    axial.add_argument("--axial-pairs", nargs="+", default=None, metavar="近图,远图",
                       help="一组或多组「近图,远图」（逗号分隔，例：左近1.bmp,左远1.bmp）。"
                            "给了它就只走轴向求解，不读 --dir")
    axial.add_argument("--delta-z-mm", type=float, default=100.0,
                       help="近 → 远的推进量（毫米，默认 100）；**必须实测**，"
                            "它是打破焦距-距离歧义的那个物理约束")

    args = ap.parse_args(argv)

    log_path = _setup_logging()
    print(f"本次日志：{log_path}")

    d = Path(args.dir)
    if args.axial_pairs:
        # 轴向分支只需要 --dir 来读 _capture.json（相机身份）；目录本身可以不存在。
        if not (math.isfinite(args.square) and args.square > 0):
            print(f"[参数错误] --square 必须是有限正数（毫米），收到 {args.square!r}")
            return 2
        if not (math.isfinite(args.delta_z_mm) and args.delta_z_mm > 0):
            print("[参数错误] --delta-z-mm 必须是有限正数（毫米；近→远的推进量），"
                  f"收到 {args.delta_z_mm!r}")
            return 2
        return _run_axial_pairs(args, d)
    if not d.is_dir():
        print(f"[错误] 目录不存在：{d}")
        print("       先拍图：在单目窗第①步点「拍标定图」，或用手册里的采集命令")
        return 2
    try:
        spec = BoardSpec(cols=args.cols, rows=args.rows, square_mm=args.square)
    except ValueError as exc:
        print(f"[参数错误] {exc}")
        return 2

    sidecar = d / "_capture.json"
    if sidecar.is_file():
        try:
            captured = json.loads(sidecar.read_text(encoding="utf-8"))["board"]
            actual = BoardSpec(cols=int(captured["cols"]), rows=int(captured["rows"]),
                               square_mm=float(captured["square_mm"]))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"[参数错误] 采集边车的板规格不可读：{exc}")
            return 2
        if actual != spec:
            print(f"[板规格] 采集时 {actual.describe()}，本次输入 {spec.describe()}；"
                  "请按采集规格重试。")
            return 2

    paths = _image_paths(d)
    cam, cam_src = _camera_from_sidecar(d)
    print(f"[输入] {d}")
    print(f"[输入] {len(paths)} 张图，板 {spec.cols}×{spec.rows}，方格 {spec.square_mm:g} mm")
    print(f"[输入] 相机：{camera_note(cam, cam_src)}")
    if args.session:
        print(f"[输入] 只标一次采集：{args.session}（目录里共 {len(paths)} 张，其余不参与）")
    if not paths:
        print("[错误] 目录里没有图片")
        return 2
    LOG.info("开始标定：%d 张，板 %dx%d，方格 %g mm，相机 %s",
             len(paths), spec.cols, spec.rows, spec.square_mm, cam or "未知")

    try:
        calib = calibrate_mono(paths, spec,
                               allow_unusable=args.force_save,
                               fix_principal_point=args.fix_principal_point,
                               rational_model=args.rational_model,
                               session=args.session,
                               camera=cam, camera_source=cam_src)
    except MonoCalibError as exc:
        print()
        print("[不可用] " + str(exc))
        if exc.rejected:
            print(f"[逐图] 共 {len(exc.rejected)} 张被拒：")
            for name, why in exc.rejected[:12]:
                print(f"        · {name}：{why}")
            if len(exc.rejected) > 12:
                print(f"        …… 其余 {len(exc.rejected) - 12} 张略（见日志）")
        print()
        # 建议跟着**实际失败的那一条**走：以前不管什么原因都印同一段"板要摆到四角"，
        # 而焦距不稳定时真正该做的是"加倾斜"（平移多少张都救不回来）。
        msg = str(exc)
        if "次采集" in msg or "没找到会话" in msg:
            print("[下一步] 加 --session last（最近一次）或 --session "
                  "<上面列出的时间，如 20261029-1922> 指定一次采集")
        elif "焦距不稳定" in msg:
            print("[下一步] 这是姿态问题，不是清晰度问题：补拍 3~5 张明显倾斜的"
                  "（±20° 以上）再重标")
        elif "RMS" in msg:
            print("[下一步] 先删掉上面列出的最差几张（拖影/反光/被遮挡），再重标")
        else:
            print("[下一步] 按上面的原因重拍。最常见的两条：")
            print(f"        · 板要摆到画面四角与中央"
                  f"（现在需要覆盖 ≥{QUALITY['min_regions']}/5 个区域）")
            print("        · 每个姿态倾斜 30–45°，不要一直平放在画面中间")
        LOG.warning("标定质量不合格（仅质量差，非程序错误，不中止）：%s", exc)
        # --check 是「只校验不写文件」的显式语义，保持不写。
        # 但退出码必须如实：模块头写着「0 = --check 通过；1 = 这组图不可用」。
        # 以前这里 return 0 → 一张棋盘都没检出的图集也会被脚本/GUI 当成“通过”。
        if args.check:
            print("[--check] 不通过：这组图不可用（未写任何文件）。")
            return 1
        # 新原则：质量差也要出结果、只有错误才紧急。单目质量差时库里直接抛
        # MonoCalibError（没有 MonoCalib 对象可存），所以另存一份**诊断 JSON**到
        # 旁路路径供检查：产物形态照 save_mono（单个 .json），带 forced_unusable /
        # grade / verdict 自证「仅链路测试，不得用于数据结论」；正式的
        # config/mono_calibration.json 绝不改动。
        out = Path(args.out)
        if out.suffix.lower() != ".json":
            out = out / "mono_calibration.json"
        stamp = time.strftime("%Y%m%d-%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
        bypass = out.with_name(f"{out.stem}_unusable_{stamp}.json")
        diag = {
            "schema": SCHEMA,
            "version": 1,
            "usable": False,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source_dir": str(d),
            "quality": {
                **QUALITY,
                "forced_unusable": True,
                "grade": "不可用",
                "verdict": f"{exc} 【仅链路测试，不得用于数据结论】",
                "reason": str(exc),
                "rejected": [{"name": n, "why": w} for n, w in exc.rejected],
            },
        }
        try:
            from apps._common import atomic_write_json

            atomic_write_json(bypass, diag)
        except (OSError, TypeError, ValueError) as wexc:
            # 旁路都写不进 = 真错误（磁盘/权限），照常报错中止。
            print(f"[错误] 写不进旁路诊断文件 {bypass}：{wexc}")
            return 1
        print()
        print("!" * 66)
        print("⚠ 标定质量不合格（仅质量差，非程序错误，不中止）")
        print(f"  诊断结果另存为旁路文件供检查：{bypass}")
        print("  激活装置档案未改动（正式标定路径保持原样）。")
        print("!" * 66)
        return 0

    print()
    print(calib.report())
    LOG.info("标定完成：fx=%.2f fy=%.2f RMS=%.3f 视角=%d 焦距抖动=%s 相机=%s",
             calib.fx, calib.fy, calib.rms_px, calib.views,
             f"{calib.fx_spread:.1%}" if calib.fx_spread >= 0 else "未算",
             camera_note(calib.camera, calib.camera_source))

    if args.check:
        print()
        print("[--check] 只校验，不写文件。去掉 --check 即保存。")
        return 0

    # ``--out`` 两种写法都收：``xxx.json`` 是文件；其它一律当**目录**
    # （目录里写固定的 mono_calibration.json）。为什么允许目录：落一份试验性标定
    # 时人不该被迫在命令行里拼文件名，而拼错后缀（``outputs/mono_calib_batch4``
    # 不带 .json）以前会写出一个没有扩展名的文件，行为难猜。
    out = Path(args.out)
    if out.suffix.lower() != ".json":
        out = out / "mono_calibration.json"
    # 绑定设备身份（2026-11-08）：不绑定时换相机只会静默沿用旧 fx。
    calib = dataclasses.replace(calib, device_identity=_device_identity(d, cam))
    try:
        if args.force_save and out.is_file():
            stamp = time.strftime("%Y%m%d-%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
            backup = out.with_name(f"{out.stem}_before_force_{stamp}{out.suffix}")
            shutil.copy2(out, backup)
            print(f"[旧标定备份] {backup}")
        written = save_mono(calib, out)
    except OSError as exc:
        print(f"[错误] 写不进 {out}：{exc}")
        return 1
    print()
    print(f"[已保存] {written}")
    if calib.user_adopted:
        print("⚠ 用户强制采用标定结果，原始质量告警已保留；可用于正式流程")
    print("[下一步] 运行期会自动读它（run_realtime 会按标定值算焦距，不再按 60° 视场猜）")
    LOG.info("已保存：%s", written)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
