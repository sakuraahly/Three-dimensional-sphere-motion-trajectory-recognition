"""面向用户的命令行入口目录（架构阶段 3B，AGENTS.md §7.5）。

集中登记本项目所有对外可运行的 CLI 入口脚本，方便新开发者一眼区分
「可执行入口」与「内部私有模块」。
"""

from __future__ import annotations

from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "sphere_tracker").is_dir())

#: 命令简称 -> (相对路径, 一句话职责)
CLI_ENTRYPOINTS: dict[str, tuple[str, str]] = {
    # 主线入口
    "gui": ("apps/gui_main.py", "Tk 桌面图形界面入口"),
    "cli": ("apps/cli_main.py", "交互式命令行界面入口"),
    # 单目与实时
    "run-realtime": ("apps/run_realtime.py", "单目实时球体检测与三维测距"),
    "run-video": ("apps/run_video.py", "单目离线视频球体检测"),
    "record-mono": ("apps/record_mono.py", "单目原始视频录制"),
    "calibrate-mono": ("apps/calibrate_mono.py", "单目棋盘/轴向内参标定"),
    # 双目采集、标定与重建
    "record-stereo": ("apps/record_stereo.py", "双目同步录制"),
    "calibrate-stereo": ("apps/calibrate_stereo.py", "双目平行/大角度联合与链式标定"),
    "calibrate-axial": ("apps/calibrate_axial.py", "工业相机满屏棋盘轴向推进内参标定"),
    "calibrate-device90": ("apps/calibrate_device90.py", "90° 大角度双目单/双板外参标定"),
    "verify-stereo": ("apps/verify_stereo.py", "双目标定精度复检"),
    "run-stereo-video": ("apps/run_stereo_video.py", "双目离线三维轨迹重建"),
    "run-realtime-stereo": ("apps/run_realtime_stereo.py", "双目实时三维检测"),
    "run-all": ("apps/run_all.py", "双目会话一键全流程（校验→重建→导出）"),
    # 数据与可视化
    "view-3d": ("apps/view_3d.py", "三维轨迹交互查看器"),
    "data-manager": ("apps/data_manager.py", "会话数据管理与导出窗口"),
    "export-visualization": ("apps/export_visualization.py", "标准轨迹与可视化 JSON 导出"),
    "seed-picker": ("apps/seed_picker.py", "交互式点选球心种子"),
    # 权限与相机工具
    "privilege": ("apps/privilege.py", "进程权限完整性级别诊断"),
    "cameras": ("apps/tools/cameras.py", "相机枚举、体检（doctor）、画质与绑定"),
    "capture-board": ("apps/tools/capture_board.py", "标定板拍照采集"),
}


def resolve_entrypoint(name: str) -> Path:
    """按命令简称解析出脚本绝对路径；未知名称抛 KeyError。"""
    rel, _desc = CLI_ENTRYPOINTS[name]
    return ROOT / rel


__all__ = ["CLI_ENTRYPOINTS", "resolve_entrypoint"]
