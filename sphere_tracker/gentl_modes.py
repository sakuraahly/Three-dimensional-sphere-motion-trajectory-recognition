"""GenTL 相机的"这次开多大" —— 唯一决策点（纯逻辑，不依赖 SDK）。

## 为什么需要它（2026-11-29 全流程审计）

工业相机这条链上，**三个地方各自决定开多大**，且互不知情：

| 环节 | 决定的来源 | 证据 |
| --- | --- | --- |
| 拍标定图 | 装置档案的 `capture_size`（默认 1920×1080），或命令行默认 2560×1440 | `apps/tools/capture_board.py:329-332,712-717` |
| 标定本体 | 非高速档 → 传 0/0 = **相机最大档** | `stereo/pair_source.py:1463-1466,612-613` |
| 录制 | 标定记录的 `capture_size` | `apps/record_stereo.py:181-187` |

后果是硬性的：拍图用 1920×1080 标出来的内参，喂给"相机最大档 2448×2048"
的实时画面 → `run_realtime_stereo.py:1538-1548` 直接 `return 2`。
而它给的补救是"加 `--width/--height`"，**但这两个参数在 gentl 非高速档会被
丢弃**（`pair_source.py:1463-1466`）——用户照着做也无效，报同一句。

所以这里把"这次该开多大"收成一个函数，并**返回决定来源**，
让界面/命令行能说清"为什么是这个尺寸"。

## 与 OpenCV 链的关系

本模块只服务 `backend="gentl"`。OpenCV 链有自己的分辨率协商
（`sources.py:886-1012 optimize_mode`），**不要**把这个逻辑套过去 ——
那套是"逐档试出能出图的档位"，这里的是"用户/档案已经指定了档位"。
"""
from __future__ import annotations

from dataclasses import dataclass

#: 需求的来源。界面/报错要把这个说出来，别只给一个数字。
SOURCE_PROFILE = "profile"        # 装置档案 / 标定记录指定
SOURCE_CLI = "cli"                # 命令行 / 界面显式给了宽高
SOURCE_HIGH_SPEED = "high-speed"  # --high-speed 预设
SOURCE_NATIVE = "native"          # 都没给 → 用相机自身最高档

#: `--high-speed` 的预设（与 `stereo/pair_source.py:111-116` 同一组数字）。
#: 这里不 import 那边，避免库层反向依赖；两处一致性由测试钉住。
HIGH_SPEED_WIDTH = 720
HIGH_SPEED_HEIGHT = 300
HIGH_SPEED_EXPOSURE_US = 100.0
HIGH_SPEED_FPS = 526.0


@dataclass(frozen=True)
class GentlRequest:
    """这次要以什么分辨率/帧率/曝光打开 GenTL 相机。"""

    width: int          # 0 = 用相机最大档
    height: int         # 0 = 用相机最大档
    fps: float          # 0.0 = 用相机最大档
    exposure_us: float  # 0.0 = 不改曝光
    source: str         # SOURCE_* 之一

    @property
    def is_native(self) -> bool:
        return self.width <= 0 or self.height <= 0

    def describe(self) -> str:
        """给报错/状态条用的一句话（中文原文，翻译发生在显示点）。"""
        if self.is_native:
            return "相机自身最高分辨率（没有指定档位）"
        return f"{self.width}×{self.height}"


def resolve_request(*, profile_size: tuple[int, int] | None = None,
                    cli_width: int = 0, cli_height: int = 0,
                    cli_fps: float = 0.0, cli_exposure_us: float = 0.0,
                    high_speed: bool = False,
                    calibration_size: tuple[int, int] | None = None) -> GentlRequest:
    """决定这次开多大。优先级：高速预设 > 命令行显式 > 标定档 > 档案档 > 相机最大。

    ## 为什么"标定档"要参与

    实时/录制如果已有标定，**必须**按标定档开 —— 否则内参对不上。
    以前这一步只在报错时才提示用户手动加 `--width/--height`，
    而 gentl 非高速档又把这两个参数丢了，等于死循环。

    这里让标定档自动生效：只要调用方传了 `calibration_size` 且没有别的
    更高优先级来源，就用它。

    ## 为什么"命令行为空"不等于"命令行为 0"

    `cli_width=0` 表示"没给"。显式给 0 没有意义（宽不能是 0），所以可以直接
    用 0 当哨兵，不需要额外的 None。
    """
    if high_speed:
        return GentlRequest(width=HIGH_SPEED_WIDTH, height=HIGH_SPEED_HEIGHT,
                            fps=HIGH_SPEED_FPS,
                            exposure_us=(cli_exposure_us
                                         or HIGH_SPEED_EXPOSURE_US),
                            source=SOURCE_HIGH_SPEED)

    # 命令行/界面显式给了宽高：两个都要给才认，只给一个视为没给
    # （只给宽不给高会让宽高比无从确定，宁可回落也不瞎猜）。
    if cli_width > 0 and cli_height > 0:
        return GentlRequest(width=int(cli_width), height=int(cli_height),
                            fps=float(cli_fps or 0.0),
                            exposure_us=float(cli_exposure_us or 0.0),
                            source=SOURCE_CLI)

    if calibration_size is not None:
        cw, ch = int(calibration_size[0]), int(calibration_size[1])
        if cw > 0 and ch > 0:
            return GentlRequest(width=cw, height=ch,
                                fps=float(cli_fps or 0.0),
                                exposure_us=float(cli_exposure_us or 0.0),
                                source=SOURCE_PROFILE)

    if profile_size is not None:
        pw, ph = int(profile_size[0]), int(profile_size[1])
        if pw > 0 and ph > 0:
            return GentlRequest(width=pw, height=ph,
                                fps=float(cli_fps or 0.0),
                                exposure_us=float(cli_exposure_us or 0.0),
                                source=SOURCE_PROFILE)

    return GentlRequest(width=0, height=0, fps=float(cli_fps or 0.0),
                        exposure_us=float(cli_exposure_us or 0.0),
                        source=SOURCE_NATIVE)


def check_consistency(*, request: GentlRequest,
                      calibration_size: tuple[int, int] | None = None,
                      profile_size: tuple[int, int] | None = None,
                      ) -> list[str]:
    """三处档位对不上时，给出**可执行**的修法（空列表 = 一致）。

    返回的每一行都是一个完整句子，可以直接打印/放进错误条。
    刻意**不**说"加 --width/--height" —— 那句话在 2026-11-29 之前是无效建议
    （gentl 非高速档会丢弃它）。现在它有效了，但仍然优先建议改档案/标定，
    因为那才是"一次改好、下次不用再记"的做法。
    """
    out: list[str] = []
    req_w, req_h = request.width, request.height

    if calibration_size is not None:
        cw, ch = int(calibration_size[0]), int(calibration_size[1])
        if not request.is_native and (cw, ch) != (req_w, req_h):
            out.append(
                f"这次要开 {req_w}×{req_h}，但标定是按 {cw}×{ch} 做的 —— "
                f"内参对不上。修法（任选一条）："
                f"① 把相机改回 {cw}×{ch}；"
                f"② 按 {req_w}×{req_h} 重新标定。")

    if profile_size is not None and calibration_size is not None:
        pw, ph = int(profile_size[0]), int(profile_size[1])
        cw, ch = int(calibration_size[0]), int(calibration_size[1])
        if (pw, ph) != (cw, ch):
            out.append(
                f"装置档案的采集尺寸是 {pw}×{ph}，但标定是 {cw}×{ch} —— "
                f"拍标定图会按档案尺寸，标定本体却按 {cw}×{ch}，"
                f"两次的几何不一致。修法：把档案的采集尺寸改成 {cw}×{ch}"
                f"（装置档案 → 采集尺寸），或按档案尺寸重拍/重标。")

    return out


__all__ = [
    "GentlRequest",
    "HIGH_SPEED_EXPOSURE_US",
    "HIGH_SPEED_FPS",
    "HIGH_SPEED_HEIGHT",
    "HIGH_SPEED_WIDTH",
    "SOURCE_CLI",
    "SOURCE_HIGH_SPEED",
    "SOURCE_NATIVE",
    "SOURCE_PROFILE",
    "check_consistency",
    "resolve_request",
]
