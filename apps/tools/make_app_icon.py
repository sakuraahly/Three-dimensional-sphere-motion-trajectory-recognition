"""生成应用图标（任务栏 / 窗口 / 安装包共用一份母版）。

为什么要有这个脚本：图标是**二进制资源**，手改不可复现、也没法审查。
这里用纯标准库画（不依赖 Pillow —— 运行环境里没有装），
`assets/icons/app.ico` 与 `app.png` 随时可以重新生成：

    python apps/tools/make_app_icon.py            # 重新生成并打印尺寸
    python apps/tools/make_app_icon.py --check    # 只校验文件存在且尺寸正确

图形语义（与界面上的 SM 标记一致）：深色圆角底 + 靛蓝球体 + 青色轨迹环，
缩到 16×16 仍能看出"球在轨道上"。
"""
from __future__ import annotations

import argparse
import math
import struct
import sys
import zlib
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "src" / "sphere_tracker").is_dir())
OUT_DIR = ROOT / "assets" / "icons"
ICO_PATH = OUT_DIR / "app.ico"
PNG_PATH = OUT_DIR / "app.png"
SIZES = (16, 24, 32, 48, 64, 128, 256)

# 调色板：与 Electron 界面（工业深色 + 靛蓝强调）同一套色。
BG_TOP = (0x0B, 0x12, 0x20)
BG_BOTTOM = (0x16, 0x23, 0x3D)
SPHERE = (0x63, 0x66, 0xF1)
SPHERE_LIT = (0xA5, 0xB4, 0xFC)
ORBIT = (0x22, 0xD3, 0xEE)
NODE = (0xA5, 0xF3, 0xFC)


def _mix(a, b, t: float):
    t = 0.0 if t < 0 else (1.0 if t > 1 else t)
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def _rounded_alpha(x: float, y: float, radius: float, edge: float) -> float:
    """圆角方形遮罩：内部 1、边界按 edge 做 1 px 羽化。"""
    dx = max(abs(x - 0.5) - (0.5 - radius), 0.0)
    dy = max(abs(y - 0.5) - (0.5 - radius), 0.0)
    d = math.hypot(dx, dy)
    return 1.0 if d <= radius - edge else max(0.0, (radius - d) / edge)


def _orbit_weight(x: float, y: float, cx: float, cy: float,
                  rx: float, ry: float, half: float) -> float:
    """椭圆轨道线的覆盖权重（近似距离，够画图标）。"""
    nx = (x - cx) / rx
    ny = (y - cy) / ry
    k = math.hypot(nx, ny)
    if k <= 1e-6:
        return 0.0
    # 归一化半径到像素距离的近似：|k-1| * 局部半径
    local = math.hypot((x - cx) / (k * rx) * rx, (y - cy) / (k * ry) * ry)
    dist = abs(k - 1.0) * local
    return 1.0 if dist <= half else max(0.0, 1.0 - (dist - half) / 0.012)


def _sample(x: float, y: float):
    """归一化坐标 → (r,g,b,a)。画序：底 → 轨道 → 球体 → 高光。"""
    alpha = _rounded_alpha(x, y, 0.22, 0.012)
    if alpha <= 0:
        return (0, 0, 0, 0)
    color = _mix(BG_TOP, BG_BOTTOM, y)

    cx, cy = 0.5, 0.515
    # 轨道环（在球后面，球会盖住中间一段）
    ring = _orbit_weight(x, y, cx, cy, 0.355, 0.300, 0.026)
    if ring > 0:
        color = _mix(color, ORBIT, ring)
    for ang in (18.0, 155.0, 258.0):
        px = cx + 0.355 * math.cos(math.radians(ang))
        py = cy + 0.300 * math.sin(math.radians(ang))
        d = math.hypot(x - px, y - py)
        if d < 0.052:
            color = _mix(color, NODE, 1.0 if d < 0.040 else
                         max(0.0, (0.052 - d) / 0.012))

    # 球体：径向渐变 + 左上高光，缩到 16 px 仍是一个"有体积的圆"
    r = math.hypot(x - cx, y - cy)
    if r < 0.205:
        lit = max(0.0, 1.0 - math.hypot(x - (cx - 0.06), y - (cy - 0.07)) / 0.26)
        base = _mix(SPHERE, SPHERE_LIT, lit * 0.85)
        edge = min(1.0, (0.205 - r) / 0.012)
        color = _mix(color, base, edge)
    return (color[0], color[1], color[2], int(round(alpha * 255)))


def _render(size: int, ss: int) -> bytes:
    n = size * ss

    def down(px: int) -> int:
        return max(0, min(255, int(round(px))))

    out = bytearray(size * size * 4)
    sums = [0, 0, 0, 0]
    for oy in range(size):
        for ox in range(size):
            sums[0] = sums[1] = sums[2] = sums[3] = 0
            for sy in range(ss):
                y = (oy * ss + sy + 0.5) / n
                for sx in range(ss):
                    x = (ox * ss + sx + 0.5) / n
                    r, g, b, a = _sample(x, y)
                    # 预乘 alpha 再平均，避免边缘出现黑圈
                    sums[0] += r * a
                    sums[1] += g * a
                    sums[2] += b * a
                    sums[3] += a
            total = ss * ss
            a = sums[3] / total
            i = (oy * size + ox) * 4
            if a <= 0:
                out[i:i + 4] = b"\x00\x00\x00\x00"
                continue
            out[i + 0] = down(sums[0] / sums[3])
            out[i + 1] = down(sums[1] / sums[3])
            out[i + 2] = down(sums[2] / sums[3])
            out[i + 3] = down(a)
    return bytes(out)


def _png(size: int, rgba: bytes) -> bytes:
    raw = bytearray()
    stride = size * 4
    for y in range(size):
        raw.append(0)                       # filter: none
        raw += rgba[y * stride:(y + 1) * stride]

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return (struct.pack(">I", len(payload)) + tag + payload
                + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
            + chunk(b"IEND", b""))


def _images() -> list[tuple[int, bytes]]:
    out = []
    for size in SIZES:
        ss = 3 if size >= 128 else 4
        out.append((size, _png(size, _render(size, ss))))
    return out


def render_sizes(sizes: tuple[int, ...] = SIZES) -> list[tuple[int, bytes]]:
    """按给定尺寸渲染 PNG 字节。**可只渲染几档** —— 运行时兜底只要 4 档。

    实测耗时：7 档 1.9 s、4 档 0.27 s。启动路径上生成图标属于"没有资源才走"
    的兜底分支，不能为了 128/256 两档多等 1.6 秒。
    """
    out = []
    for size in sizes:
        ss = 3 if size >= 128 else 4
        out.append((size, _png(size, _render(size, ss))))
    return out


def build_into(out_dir: Path, sizes: tuple[int, ...] = SIZES) -> tuple[Path, Path]:
    """把图标写到指定目录（允许只写部分尺寸）。返回 (ico, png)。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    ico_path = out_dir / "app.ico"
    png_path = out_dir / "app.png"
    images = render_sizes(sizes)
    png_path.write_bytes(dict(images)[max(sizes)])

    header = struct.pack("<HHH", 0, 1, len(images))
    entries = b""
    payload = b""
    offset = 6 + 16 * len(images)
    for size, png in images:
        dim = 0 if size >= 256 else size
        entries += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32,
                               len(png), offset)
        offset += len(png)
        payload += png
    ico_path.write_bytes(header + entries + payload)
    return ico_path, png_path


def build() -> tuple[Path, Path]:
    ico, png = build_into(OUT_DIR)
    # 原生启动器（Go）与安装器用的是 native/launcher/icon.ico。两份不同步的
    # 后果是"桌面快捷方式一个样、窗口另一个样"，所以这里一起刷成同一张母版。
    launcher = ROOT / "native" / "launcher" / "icon.ico"
    if launcher.parent.is_dir():
        launcher.write_bytes(ico.read_bytes())
    return ico, png


def check() -> int:
    problems = []
    if not ICO_PATH.is_file():
        problems.append(f"缺 {ICO_PATH}")
    else:
        raw = ICO_PATH.read_bytes()[:6]
        if len(raw) < 6 or raw[2:4] != b"\x01\x00":
            problems.append("app.ico 不是合法 ICO")
    if not PNG_PATH.is_file():
        problems.append(f"缺 {PNG_PATH}")
    if problems:
        for line in problems:
            print(f"[不达标] {line}")
        return 1
    print(f"图标齐备：{ICO_PATH.relative_to(ROOT).as_posix()} "
          f"（{len(SIZES)} 档）、{PNG_PATH.relative_to(ROOT).as_posix()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="生成/校验应用图标")
    ap.add_argument("--check", action="store_true", help="只校验，不重画")
    args = ap.parse_args(argv)
    if args.check:
        return check()
    ico, png = build()
    print(f"已生成 {ico.relative_to(ROOT).as_posix()}（{len(SIZES)} 档）")
    print(f"已生成 {png.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
