"""把**左右两次单目标定**合成一份中轴 90° 模式能吃的双目内参。

## 为什么需要它（2026-12-02 用户报障）

用户原话：「获取内参能不能直接通过单目的模式来获得（肯定应该可以，
所以现在的程序还是很反人类）」。

**他说的对，而且缺口很具体**：

* 单目模式（`apps/calibrate_mono.py`）产出的是**单镜头**内参
  —— `config/mono_calibration.json`，只有一份 `K/D`；
* 中轴 90° 模式（`apps/calibrate_device90.py`）的 `--intrinsics` 要的是
  `StereoRig` 基名，**必须同时含 K1/D1/K2/D2**；
* 两者之间**没有任何工具把它们接起来** —— 于是用户只能去找一份已有的
  双目标定结果，而双目标定又要求两路共视（中轴装置恰恰没有）。

本工具补上这一步：读左右两份单目内参 + 机械实测基线，写出一份
`StereoRig` 兼容的 `.json`。外参部分（R/T）用**占位 + 明确标记**：

* `R = I`（中轴装置的量法本身就假设两光轴相对板面垂直，旋转由
  `--rot-axis/--rot-angle` 在 `calibrate_device90` 里另行给定）；
* `T = [-baseline, 0, 0]`（基线方向由 `--baseline-mm` 或两路 z 差给出）；
* 元数据里写 `"intrinsics_only": true` 与 `"extrinsics_source"`，
  让下游一眼看出这份文件的 R/T **不是**标定解，不要拿去当外参用。

⚠ **这不是"完整标定"**：它只解决"中轴模式要一双内参"这个前置条件。
真正的 `T_AB` 由 `calibrate_device90` 自己解。写清这一点，是为了避免
下一个人把它当成一份普通标定结果直接喂给三维重建。

用法：
    python apps/tools/merge_mono_intrinsics.py \
        --left  outputs/mono_left/mono_calibration.json \
        --right outputs/mono_right/mono_calibration.json \
        --baseline-mm 707 \
        --out config/calib/轴向内参

退出码：0 成功；2 输入不可用（缺文件 / 字段 / 标定被判不可用）。
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "sphere_tracker").is_dir())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from apps._common import atomic_write_json, ensure_utf8_stdio  # noqa: E402
from calib.mono_calib import derive_roi_mono           # noqa: E402


def _load_mono(path: Path) -> tuple[dict, str]:
    """读一份单目内参；返回 (归一化 payload, 问题描述)。问题描述为空 = 可用。

    解析**全部交给** :func:`calib.mono_calib.load_mono`：这里以前自带一份
    "读 json → 查 fx → 判 usable" 的手抄版，与本模块之外的读取方各写一遍
    字段名（``dist`` / ``D`` / ``distortion``）。少认一种写法就静默把畸变
    当成 0，而画面"看起来只是略微变形"根本发现不了 —— 这不是格式洁癖，
    是两个产地必然漂移的典型现场。
    """
    from calib.mono_calib import load_mono

    try:
        mono = load_mono(path, strict=True)
    except ValueError as exc:
        return {}, str(exc)
    assert mono is not None                          # strict=True 不会返回 None
    if mono.get("usable") is False:
        return dict(mono), (f"{path} 的标定被判**不可用**"
                            f"（{mono.get('grade') or '见文件'}）；"
                            f"先重拍重标，别拿它当内参")
    return dict(mono), ""


def _k_of(mono: dict) -> list[list[float]]:
    return [[float(mono["fx"]), 0.0, float(mono["cx"])],
            [0.0, float(mono["fy"]), float(mono["cy"])],
            [0.0, 0.0, 1.0]]


def _d_of(mono: dict) -> list[float]:
    """畸变系数（5 元）。``load_mono`` 已归一化到 ``dist``，这里只补长度。"""
    value = mono.get("dist") or []
    out = [float(v) for v in value][:5]
    return out + [0.0] * (5 - len(out))


def main(argv: list[str] | None = None) -> int:
    ensure_utf8_stdio()
    ap = argparse.ArgumentParser(
        description="把左右两份单目内参合成中轴 90° 模式能用的双目内参")
    ap.add_argument("--left", required=True, help="左相机单目内参 json")
    ap.add_argument("--right", required=True, help="右相机单目内参 json")
    ap.add_argument("--baseline-mm", type=float, required=True,
                    help="机械实测基线（毫米）。中轴装置**必须自己量**，不要照抄")
    ap.add_argument("--out", required=True,
                    help="输出基名（无扩展名，写 <out>.json）")
    ap.add_argument("--image-size", default="",
                    help="可选 WxH（如 1920x1080）；不给就用左图的")
    ap.add_argument("--roi", default="",
                    help="可选 WxH（如 720x300）：把左右内参**同步裁剪**到这个"
                         "居中 ROI 再合并。用于高速档（相机只传 ROI 时，"
                         "主点必须跟着平移，否则所有射线整体偏一个固定量）")
    args = ap.parse_args(argv)

    # NaN 会让 `abs(nan) < 1.0` 为 False 从而**通过**这道检查，接着 T=[path,
    # 0, 0] 里的 NaN 被原样写进标定文件（下游所有深度变 nan，没有任何报错）。
    # 参数校验放在读输入之前：错的是命令行，不该先去读两份文件才报。
    if not math.isfinite(args.baseline_mm) or abs(args.baseline_mm) < 1.0:
        print(f"\n[错误] --baseline-mm={args.baseline_mm} 明显不对（单位是毫米，"
              f"应给有限、机械实测的值，例如 707）")
        return 2

    left, why_l = _load_mono(Path(args.left))
    right, why_r = _load_mono(Path(args.right))
    problems = [w for w in (why_l, why_r) if w]
    if problems:
        print("\n[错误] 输入不可用：")
        for p in problems:
            print(f"  · {p}")
        return 2

    size = []
    if args.image_size:
        try:
            w_s, h_s = args.image_size.lower().split("x")
            size = [int(w_s), int(h_s)]
        except ValueError:
            print(f"\n[错误] --image-size 要写成 1920x1080，收到 "
                  f"{args.image_size!r}")
            return 2
    for mono in (left, right):
        got = mono.get("image_size")
        if isinstance(got, (list, tuple)) and len(got) == 2:
            if not size:
                size = [int(got[0]), int(got[1])]
            elif [int(got[0]), int(got[1])] != size:
                print(f"\n[错误] 左右单目标定的图像尺寸不一致"
                      f"（{got} vs {size}）—— 两路分辨率不同时必须先统一再标")
                return 2

    # ---- ROI 裁剪（可选）：先确认左右**源尺寸一致**，再各自精确平移主点 ----
    # 顺序不能反：裁完再比尺寸会把"左右本来就不一致"掩盖成"都等于 ROI"。
    roi_from: dict | None = None
    if args.roi:
        try:
            w_r, h_r = args.roi.lower().split("x")
            dst = (int(w_r), int(h_r))
        except ValueError:
            print(f"\n[错误] --roi 要写成 720x300，收到 {args.roi!r}")
            return 2
        try:
            left = derive_roi_mono(left, dst)
            right = derive_roi_mono(right, dst)
        except ValueError as exc:
            print(f"\n[错误] ROI 裁剪失败：{exc}")
            return 2
        size = [dst[0], dst[1]]
        roi_from = {
            "source_size": list(left["roi_derived_from"]["source_size"]),
            "offset": list(left["roi_derived_from"]["offset"]),
            "note": ("居中裁剪，主点已精确平移（fx/fy/D 不变）；"
                     "下游必须用同一 ROI 的画面，否则所有射线整体偏 offset"),
        }
        print(f"\n[ROI] 裁剪到 {dst[0]}x{dst[1]}，偏移 "
              f"{tuple(left['roi_derived_from']['offset'])}（左右同步）")

    baseline_m = args.baseline_mm / 1000.0
    payload = {
        # 与 StereoRig 的键名逐字一致（calib/params.py 的 _MAT_KEYS）
        "K1": _k_of(left), "D1": _d_of(left),
        "K2": _k_of(right), "D2": _d_of(right),
        "R": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "T": [[-baseline_m], [0.0], [0.0]],
        "image_size": size or [0, 0],
        "baseline_mm": float(args.baseline_mm),
        # ---- 出处与边界（下游据此判断"能不能当外参用"）----
        "intrinsics_only": True,
        "extrinsics_source": "placeholder",
        "extrinsics_note": ("R=I、T=[-baseline,0,0] 是**占位**，"
                            "不是标定解。本文件只提供 K1/D1/K2/D2，"
                            "供 calibrate_device90 的 --intrinsics 使用；"
                            "真正的 T_AB 由 calibrate_device90 自己解。"),
        "source": {"left": str(Path(args.left)), "right": str(Path(args.right))},
        "created_by": "apps/tools/merge_mono_intrinsics.py",
    }
    if roi_from is not None:
        # 元数据里必须留痕：看到 image_size=720x300 的人要知道它是**裁出来的**，
        # 而不是"本来就这么小的图" —— 后者意味着另一支内参，不能混用。
        payload["roi_derived_from"] = roi_from

    out = Path(args.out)
    if out.suffix.lower() == ".json":
        out = out.with_suffix("")
    out.parent.mkdir(parents=True, exist_ok=True)

    # ⚠ 必须写**两份**：`StereoRig.load()` 只从 `.npz` 读矩阵，`.json` 只当元数据
    # （见 calib/params.py:454-472）。第一版只写了 json，加载直接
    # `FileNotFoundError: 找不到标定文件：xxx.npz` —— 而 `--intrinsics` 就是走
    # `StereoRig.load()` 的，所以那样写等于没写。
    import numpy as np

    matrices = {
        "K1": np.asarray(payload["K1"], dtype=np.float64),
        "D1": np.asarray(payload["D1"], dtype=np.float64),
        "K2": np.asarray(payload["K2"], dtype=np.float64),
        "D2": np.asarray(payload["D2"], dtype=np.float64),
        "R": np.asarray(payload["R"], dtype=np.float64),
        "T": np.asarray(payload["T"], dtype=np.float64),
        "image_size": np.asarray(payload["image_size"], dtype=np.int32),
    }
    npz_path = out.with_suffix(".npz")
    json_path = out.with_suffix(".json")
    # 这两份是**标定输入**（下一环 calibrate_device90 --intrinsics 直接吃）。
    # 直接 np.savez(目标) / write_text(目标) 在写盘中途被杀会留下半截文件，
    # 而包含它的标定文件此后每次加载都报"读不出来"。先写同目录临时文件再
    # os.replace：目标要么是旧的、要么是完整的。
    tmp_npz = npz_path.with_name(f"{npz_path.stem}.tmp-{os.getpid()}.npz")
    try:
        # 传文件对象而不是路径：np.savez(路径) 在名字不以 .npz 结尾时会自动
        # 再补一个 .npz，临时文件就会变成 xxx.tmp-123.npz.npz。
        with open(tmp_npz, "wb") as fh:
            np.savez(fh, **matrices)
        os.replace(tmp_npz, npz_path)
        # 矩阵也留在 json 里：人读得懂，且 `check_doc_claims` 那类工具能核对。
        atomic_write_json(json_path, payload)
    except OSError as exc:
        try:
            if tmp_npz.exists():
                tmp_npz.unlink()
        except OSError:
            pass
        print(f"\n[错误] 写不进去：{npz_path} / {json_path}（{exc}）")
        return 2

    print(f"\n[已写] {npz_path}（矩阵）+ {json_path}（元数据）")
    print(f"  K1 fx={left['fx']:.2f} cx={left['cx']:.2f}  "
          f"K2 fx={right['fx']:.2f} cx={right['cx']:.2f}  基线 {args.baseline_mm:g} mm")
    print("  左右 fx 差："
          f"{abs(float(left['fx']) - float(right['fx'])) / max(float(left['fx']), 1e-9) * 100:.1f}%"
          "（>30% 应复核，可能一台相机没标好）")
    print("\n[下一步] 中轴 90° 标定的「内参文件」填：")
    print(f"  {out}")
    print("  （不要把它当普通标定结果喂给三维重建 —— 它的 R/T 是占位的）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
