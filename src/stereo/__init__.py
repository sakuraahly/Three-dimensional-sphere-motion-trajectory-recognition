"""双目：同步、成对取帧、极线配对、三角测量。

本包里"能算的"都已经能跑了（同步、配对、三角测量），
"还没接"的是把它们串进实时主流程 —— 见 docs/计划书.md 的 M3。

    sync.py         双路视频同步（闪光/拍手对齐），算出帧偏移
    pair_source.py  成对帧源：按 sync_offset 取到"同一时刻"的左右两帧
    triangulate.py  极线约束配对 + 三角测量 + 三维轨迹
    visualization.py 标准数据：seeds / traj3d.json / visualization.json
    sessions.py     采集会话：session.json 的读写与校验（data/ 的契约）

分工说明：
    calib/    负责"标定出参数"（离线、一次）
    sphere_tracker/  负责"单目 2D 检测与跟踪"（逐帧）
    stereo/   负责"把两路合成三维"（逐帧，依赖上面两者）
"""

from __future__ import annotations

from importlib import import_module

# Keep package exports while loading numerical and camera modules only when used.
_EXPORT_MODULES = {
    'AngledMatchConfig': 'angled',
    'AngledPoint': 'angled',
    'AngledReconstructor': 'angled',
    'AngledTriangulation': 'angled_geometry',
    'apply_offset': 'sync',
    'BallisticState': 'predict3d',
    'brightness_jumps': 'sync',
    'brightness_series': 'sync',
    'build_trajectory_payload': 'visualization',
    'build_visualization_payload': 'visualization',
    'CalibrationInfo': 'sessions',
    'CameraInfo': 'sessions',
    'canary_safe': 'timestamp_pair',
    'create_session': 'sessions',
    'detect_bounce': 'predict3d',
    'epipolar_dy': 'triangulate',
    'export_session_visualization': 'visualization',
    'find_offset': 'sync',
    'fit_ballistic': 'predict3d',
    'from_args': 'pair_source',
    'fuse_depth': 'depth_fusion',
    'geometry_advice': 'stereo_mode',
    'geometry_verdict': 'triangulate',
    'GeometryVerdict': 'triangulate',
    'infer_mode': 'stereo_mode',
    'jitter_rms': 'trajectory',
    'Kalman3D': 'trajectory',
    'list_sessions': 'sessions',
    'load_seeds': 'visualization',
    'load_session': 'sessions',
    'match_epipolar': 'triangulate',
    'MatchConfig': 'triangulate',
    'mode_label': 'stereo_mode',
    'MODES': 'stereo_mode',
    'mono_depth': 'depth_fusion',
    'normalize_mode': 'stereo_mode',
    'optical_axes_angle_deg': 'stereo_mode',
    'PairSource': 'pair_source',
    'plan_timestamp_pairs': 'timestamp_pair',
    'predict': 'predict3d',
    'PredictConfig': 'predict3d',
    'read_time_sidecar': 'timestamp_pair',
    'read_trajectory_csv': 'visualization',
    'save_session': 'sessions',
    'savgol_trajectory': 'trajectory',
    'Session': 'sessions',
    'SessionError': 'sessions',
    'sha256_file': 'sessions',
    'sidecar_for_video': 'timestamp_pair',
    'SMOOTH_METHODS': 'trajectory',
    'smooth_trajectory': 'trajectory',
    'stereo_depth': 'depth_fusion',
    'StereoPoint': 'triangulate',
    'StereoReconstructor': 'triangulate',
    'SyncConfig': 'sync',
    'SyncInfo': 'sessions',
    'SyncResult': 'sync',
    'timestamp_offset': 'sync',
    'TimestampPairPlan': 'timestamp_pair',
    'TimestampSync': 'sync',
    'triangulate_one': 'triangulate',
    'triangulate_pixels': 'angled_geometry',
    'validate_session': 'sessions',
    'write_seeds': 'visualization',
}

def __getattr__(name):
    module = _EXPORT_MODULES.get(name)
    if module is None:
        raise AttributeError(name)
    value = getattr(import_module(f'.{module}', __name__), name)
    globals()[name] = value
    return value

__all__ = [
    "PairSource",
    "from_args",
    "SyncConfig",
    "SyncResult",
    "find_offset",
    "brightness_series",
    "brightness_jumps",
    "timestamp_offset",
    "TimestampSync",
    "TimestampPairPlan",
    "plan_timestamp_pairs",
    "canary_safe",
    "read_time_sidecar",
    "sidecar_for_video",
    "apply_offset",
    "Kalman3D",
    "savgol_trajectory",
    "smooth_trajectory",
    "jitter_rms",
    "SMOOTH_METHODS",
    "PredictConfig",
    "BallisticState",
    "fit_ballistic",
    "predict",
    "detect_bounce",
    "fuse_depth",
    "mono_depth",
    "stereo_depth",
    "MatchConfig",
    "StereoPoint",
    "StereoReconstructor",
    "GeometryVerdict",
    "match_epipolar",
    "epipolar_dy",
    "geometry_verdict",
    "triangulate_one",
    "AngledMatchConfig",
    "AngledPoint",
    "AngledReconstructor",
    "AngledTriangulation",
    "triangulate_pixels",
    "MODES",
    "infer_mode",
    "normalize_mode",
    "mode_label",
    "optical_axes_angle_deg",
    "geometry_advice",
    "write_seeds",
    "load_seeds",
    "read_trajectory_csv",
    "build_trajectory_payload",
    "build_visualization_payload",
    "export_session_visualization",
    "CameraInfo",
    "CalibrationInfo",
    "Session",
    "SessionError",
    "SyncInfo",
    "create_session",
    "save_session",
    "load_session",
    "validate_session",
    "list_sessions",
    "sha256_file",
]
