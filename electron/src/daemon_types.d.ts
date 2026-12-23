/**
 * TypeScript definitions for SphereMotion daemon_v1 JSON-RPC & binary media protocol.
 */

export type DaemonErrorCode =
  | 'OK'
  | 'INVALID_REQUEST'
  | 'UNAUTHORIZED'
  | 'METHOD_NOT_FOUND'
  | 'INVALID_PARAMS'
  | 'BAD_PARAMS'
  | 'NOT_FOUND'
  | 'CONFLICT'
  | 'PRECONDITION'
  | 'PREFLIGHT_FAILED'
  | 'INTERNAL_ERROR'
  | 'DAEMON_UNAVAILABLE'
  | 'TIMEOUT'
  | (string & {});

export interface DaemonError {
  code: DaemonErrorCode;
  message: string;
  details?: Record<string, unknown>;
}

export type DaemonResponse<T = unknown> =
  | {
      ok: true;
      id?: unknown;
      code?: string;
      data: T;
      error?: string;
      hint?: string;
    }
  | {
      ok: false;
      id?: unknown;
      code?: DaemonErrorCode;
      data?: undefined;
      error: DaemonError | string;
      hint?: string;
    };

export interface DaemonHandshake {
  ok: true;
  protocol: 1;
  port: number;
  pid: number;
}

export interface DaemonInfo {
  running: boolean;
  protocol: number | null;
  port: number | null;
  pid: number | null;
  startedAt: string | null;
  lastError: string | null;
}

/**
 * 24-byte little-endian binary frame header (`<2sBBBBHHIQH`):
 * - magic:       2 bytes ASCII ("SM")
 * - version:     uint8
 * - streamId:    uint8
 * - codec:       uint8 (e.g. 1=JPEG, 2=PNG, 3=RAW)
 * - flags:       uint8
 * - width:       uint16 LE
 * - height:      uint16 LE
 * - seq:         uint32 LE
 * - timestampUs: uint64 LE
 * - metaLen:     uint16 LE
 */
export interface MediaFrameHeader {
  magic: 'SM';
  version: number;
  streamId: number;
  codec: number;
  flags: number;
  width: number;
  height: number;
  seq: number;
  timestampUs: number;
  metaLen: number;
}

export interface MediaFrame {
  header: MediaFrameHeader;
  meta: Record<string, unknown>;
  payload: Uint8Array;
}

export type RigCalibrationStatus =
  | 'calibrated'
  | 'uncalibrated'
  | 'path_mismatch'
  | 'mode_conflict';

export interface ProfileCalibrationSpecs {
  baseline_mm?: number | null;
  angle_deg?: number | null;
  epipolar_px?: number | null;
  reproj_err?: number | null;
  stereo_mode?: string | null;
  created?: string | null;
}

export interface RigProfileItem {
  name: string;
  stereo_mode: 'parallel' | 'angled';
  width: number | null;
  height: number | null;
  fps: number | null;
  calibration_path: string | null;
  notes: string;
  created?: string;
  fov?: Record<string, unknown> | null;
  fov_apply?: boolean;
  left_camera?: string;
  right_camera?: string;
  left_intrinsics_path?: string | null;
  right_intrinsics_path?: string | null;
  left_intrinsics_exists?: boolean | null;
  right_intrinsics_exists?: boolean | null;
  calibration_status?: RigCalibrationStatus | { code: RigCalibrationStatus; label?: string; detail?: string };
  calibration_specs?: ProfileCalibrationSpecs | null;
  [key: string]: unknown;
}

export interface RigProfileUpsertParams {
  name: string;
  stereo_mode: 'parallel' | 'angled';
  width?: number | null;
  height?: number | null;
  fps?: number | null;
  calibration_path?: string | null;
  notes?: string;
  left_camera?: string;
  right_camera?: string;
  left_intrinsics_path?: string | null;
  right_intrinsics_path?: string | null;
  fov_apply?: boolean;
  replace?: boolean;
  activate?: boolean;
}

/** 装置档案里的 FOV 记录（stereo.profiles / apps._fov_store 的权威字段）。 */
export interface FovRecord {
  reference_side?: 'left' | 'right';
  crop_side?: 'left' | 'right' | 'none';
  crop_rect?: [number, number, number, number];
  target_size?: [number, number];
  scale?: number;
  method?: string;
  inliers?: number;
  quality?: number;
  left_size?: [number, number];
  right_size?: [number, number];
  measured_at?: string;
  source?: string;
  [key: string]: unknown;
}

export interface FovMargin {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

export interface FovCalibrationLinkage {
  state: 'calibrated' | 'uncalibrated' | 'path_mismatch' | 'mode_conflict' | string;
  label: string;
  detail: string;
  path: string | null;
  specs_inline: string;
  has_fov_record: boolean;
  fov: Record<string, unknown> | null;
  /** 标定 JSON 里的完整 FOV 记录，可直接交给 fov.set 做「从标定同步」。 */
  fov_record: FovRecord | null;
  fov_matches: boolean | null;
}

/** fov.get / fov.set / fov.reset 共用的干净快照。 */
export interface FovState {
  profile: string | null;
  stereo_mode?: 'parallel' | 'angled' | string;
  enabled: boolean;
  fov_apply: boolean;
  has_record: boolean;
  fov: FovRecord | null;
  scale?: number | null;
  reference_side?: 'left' | 'right' | null;
  crop_side?: 'left' | 'right' | 'none' | null;
  crop_rect?: [number, number, number, number] | null;
  target_size?: [number, number] | null;
  margin?: FovMargin | null;
  method?: string | null;
  inliers?: number | null;
  quality?: number | null;
  left_size?: [number, number] | null;
  right_size?: [number, number] | null;
  measured_at?: string | null;
  source?: string | null;
  status: 'applied' | 'stored' | 'empty' | 'no_active_profile' | string;
  calibration: FovCalibrationLinkage | null;
  store: string;
  backup?: string | null;
  fov_deg?: number | null;
  reset?: boolean;
}

export interface FovScopeParams {
  /** 档案名；留空 = 当前激活档案。 */
  profile?: string;
  /** profiles.json 路径覆盖（隔离测试用）。 */
  path?: string;
  /** 仓库根覆盖；解析为 <root>/config/profiles.json。 */
  root?: string;
}

export interface FovSetParams extends FovScopeParams {
  enabled?: boolean;
  /** 整份 FOV 记录；给了就替换旧记录。 */
  fov?: FovRecord | null;
  reference_side?: 'left' | 'right';
  crop_side?: 'left' | 'right' | 'none';
  crop_rect?: [number, number, number, number];
  target_size?: [number, number];
  scale?: number;
  method?: string;
  inliers?: number;
  quality?: number;
  left_size?: [number, number];
  right_size?: [number, number];
  measured_at?: string;
  source?: string;
  /** 可选测量角度标注，写入 fov.source，不伪造裁剪几何。 */
  fov_deg?: number;
}

/** Tk MonoWindow/StereoWindow 与 Electron 共用的 UI 偏好值（标量）。 */
export type UiPrefValue = string | number | boolean;

/** 白名单：mono.* / stereo.* 命名空间 + Tk 两窗口共用的 board.* 棋盘键。 */
export type UiPrefKey =
  | 'board.cols' | 'board.rows' | 'board.square_mm'
  | `mono.${string}` | `stereo.${string}`;

export interface PrefsGetParams {
  /** 可选命名空间过滤，如 'mono.' / 'stereo.'；不传 = 全部白名单键。 */
  prefix?: string;
  /** 仓库根覆盖（隔离测试用）：解析为 <root>/config/gui_state.json。 */
  root?: string;
}

export interface PrefsSetParams {
  /** 只接受白名单键；未知前缀 / 派生量键会以 bad_params 被拒。 */
  values: Partial<Record<UiPrefKey, UiPrefValue>>;
  root?: string;
}

export interface PrefsResult {
  values: Record<string, UiPrefValue>;
  store: string;
  prefix?: string;
  saved?: boolean;
  total?: number;
}

export interface TaskListItem {
  key: string;
  title: string;
  owner: string;
  exit_code: number | null;
  state: 'running' | 'done' | 'failed' | 'unknown';
  elapsed_s: number | null;
  started_at: string;
}

/** task.events 的单条任务增量（沿用 task.list 的字段形状）。 */
export interface TaskEventItem {
  key: string;
  title: string;
  owner: string;
  exit_code: number | null;
  state: 'running' | 'done' | 'failed' | 'unknown';
  elapsed_s: number | null;
  started_at: string;
}

/**
 * 任务账本增量：stamp 未变时 changed=false 且 tasks/dropped 为空，
 * 客户端据此跳过重绘（空闲时近乎零开销）。
 */
export interface TaskEventsResult {
  stamp: string;
  changed: boolean;
  running_count: number;
  tasks: TaskEventItem[];
  dropped: string[];
}

export interface TaskEventsParams {
  /** 上一次 task.events 返回的 stamp；省略则强制全量。 */
  since_stamp?: string;
}

export interface TaskLogResult {
  key: string;
  lines: string[];
  synthetic: boolean;
  text?: string;
  running: boolean;
  exit_code: number | null;
  stop_reason?: string | null;
  title?: string;
  log?: string;
  /** 仅传 offset/max_bytes 时出现的增量尾字段。 */
  offset?: number;
  next_offset?: number;
  truncated?: boolean;
}

export interface NativeInfoResult {
  rust_core_available: boolean;
  rust_core_version?: string | null;
  backend?: string;
  simd?: string | null;
  features?: string[];
  [key: string]: unknown;
}

export interface MonoErrorBudgetParams {
  diameter_mm: number;
  fx_px: number;
  distance_m: number;
  radius_noise_px?: number;
  df_rel?: number;
  diameter_err_mm?: number;
  radius_bias?: number;
}

export interface MonoErrorBudgetBreakdown {
  radius_noise_mm?: number;
  focal_mm?: number;
  diameter_mm?: number;
  bias_mm?: number;
  [key: string]: number | undefined;
}

export interface MonoErrorBudgetResult {
  distance_m: number;
  z_mm?: number;
  radius_px?: number;
  total_err_mm: number;
  rel_err_pct: number;
  breakdown?: MonoErrorBudgetBreakdown;
  [key: string]: unknown;
}

export interface CalibDevice90StartParams {
  root: string;
  left_intrinsics?: string;
  right_intrinsics?: string;
  intrinsics?: string;
  axis?: 'x' | 'y' | 'z' | '-x' | '-y' | '-z';
  angle_deg?: number;
  expected_baseline_mm?: number | null;
  board_cols?: number;
  board_rows?: number;
  square_mm?: number;
  out?: string;
  force_save?: boolean;
}

export interface CalibMonoStartParams {
  image_dir: string;
  role?: string;
  cols?: number;
  rows?: number;
  square_mm?: number;
  output?: string;
  force_save?: boolean;
}

export interface CalibStartTaskResult {
  key: string;
  title?: string;
  log?: string;
  argv?: string[];
  [key: string]: unknown;
}

export interface ViewerTrajectoryPoint {
  frame?: number;
  t?: number;
  x: number;
  y: number;
  z: number;
  v?: number;
  vx?: number;
  vy?: number;
  vz?: number;
  confident?: boolean | number;
}

export interface ViewerTrajectoryParams {
  session_dir: string;
  smooth?: boolean;
}

export interface ViewerTrajectoryResult {
  session?: string;
  rel?: string;
  present: boolean;
  smoothed?: boolean;
  points: Array<ViewerTrajectoryPoint | number[]>;
  total_points?: number;
  bounds?: {
    min: [number, number, number];
    max: [number, number, number];
  };
  meta?: Record<string, unknown>;
  [key: string]: unknown;
}

/** Normalized session row returned by data.sessions.list. */
export interface DataSessionItem {
  id: string;
  rel_path: string;
  kind: 'stereo' | 'mono' | 'calib';
  label: string;
  created_at: string;
  frame_count: number;
  has_traj3d: boolean;
  usable: boolean;
  size_bytes: number;
  is_trashed: boolean;
}

export interface DataTrajectorySummary {
  status: string;
  has_traj3d: boolean;
  n_samples: number;
  n_matched: number;
  z_min: number | null;
  z_max: number | null;
  residual_median: number | null;
  verdict: string;
  note: string;
  problems: string[];
}

export interface DataCalibrationSummary {
  present: boolean;
  path: string;
  usable: boolean;
  user_adopted: boolean;
  warnings: string[];
  verdict: string;
  baseline_mm: number | null;
}

export interface DataSessionInspectResult extends DataSessionItem {
  metadata: Record<string, unknown>;
  sidecars: Array<{ name: string; bytes: number; schema: string }>;
  trajectory: DataTrajectorySummary;
  calibration: DataCalibrationSummary;
  files: Array<{ path: string; bytes: number }>;
}

export interface DataCalibItem {
  path: string;
  name: string;
  kind: 'mono' | 'stereo';
  active: boolean;
  is_backup: boolean;
  size_bytes: number;
  modified: string;
  usable: boolean;
  user_adopted: boolean;
  verdict: string;
  grade: string;
  warnings: string[];
  rms_px: number | null;
  epipolar_rms: number | null;
  baseline_mm: number | null;
  image_size: number[];
}

export interface DataExportResult {
  mode: 'zip' | 'dir';
  output: string;
  n_files: number;
  bytes_written: number;
  sessions: string[];
}

export interface DaemonRpcMethods {
  'device90.session.create': { params: { root: string; left_cam?: string; right_cam?: string; cols?: number; rows?: number; square: number; step_mm: number }; result: Device90SessionStatus };
  'device90.session.load': { params: { root: string }; result: Device90SessionStatus };
  'device90.session.status': { params: { root: string }; result: Device90SessionStatus };
  'device90.session.capture': { params: { root: string }; result: Device90SessionStatus };
  'device90.session.retake': { params: { root: string }; result: Device90SessionStatus };
  'device90.session.advance': { params: { root: string; delta_d_mm: number }; result: Device90SessionStatus };
  'device90.session.finish_segment': { params: { root: string }; result: Device90SessionStatus };
  'device90.session.switch_b': { params: { root: string; confirmed_reset_and_rotate: true }; result: Device90SessionStatus };
  'system.state': { params?: Record<string, never>; result: DaemonStateSnapshot };
  'help.topics': { params?: { query?: string }; result: Record<string, unknown> };
  'camera.probe': { params?: Record<string, never>; result: CalibStartTaskResult };
  'stereo.validate': { params?: StereoStartParams; result: Record<string, unknown> };
  'stereo.start': { params: StereoStartParams; result: CalibStartTaskResult };
  'stereo.verify_calib': { params?: { npz?: string; calib?: string }; result: CalibStartTaskResult };
  'stereo.check_setup': { params?: StereoStartParams; result: CalibStartTaskResult };
  'stereo.realtime.start': { params?: StereoRealtimeParams; result: CalibStartTaskResult };
  'stereo.sessions.list': { params?: Record<string, never>; result: { items: Array<Record<string, unknown>>; total: number } };
  'mono.capture.start': { params?: MonoCaptureParams; result: CalibStartTaskResult };
  'mono.calib.load': { params: { path: string }; result: Record<string, unknown> };
  'mono.record.start': { params?: MonoRecordParams; result: CalibStartTaskResult };
  'mono.video.analyze': { params: { session?: string; video?: string; diameter_mm: number; method?: string; detector?: string }; result: CalibStartTaskResult };
  'mono.realtime.start': { params: { camera?: string; diameter_mm: number; method?: string; preset?: string;
    width?: number; height?: number; fps?: number; detect_width?: number; display_width?: number }; result: CalibStartTaskResult };
  'mono.focal_estimate.start': { params: { camera?: string; diameter_mm: number; distance_mm: number }; result: CalibStartTaskResult };
  'mono.color_calib.start': { params?: { camera?: string }; result: CalibStartTaskResult };
  'mono.sessions.list': { params?: Record<string, never>; result: { items: Array<Record<string, unknown>>; total: number } };
  'media.echo_test': { params?: Record<string, unknown>; result: Record<string, unknown> };
  'media.preview.status': { params?: Record<string, never>; result: { active: number; active_preview_streams: number; held_camera_keys: string[]; arbitration_releases: number; last_release_reason: string | null; last_release_at: number | null } };
  'media.preview.stop_all': { params?: Record<string, never>; result: { released: number; active: number } };
  'media.snapshot': { params?: { camera?: string; source?: string; width?: number; height?: number }; result: { ok: boolean; codec?: 'jpeg'; mime_type?: 'image/jpeg'; width?: number; height?: number; byte_length?: number; jpeg_b64?: string; source?: string; error?: string; message?: string } };
  'system.ping': {
    params?: Record<string, never>;
    result: {
      pong: boolean;
      protocol: number;
      pid: number;
      uptime_s?: number;
    };
  };
  'system.status': {
    params?: Record<string, never>;
    result: Record<string, unknown>;
  };
  'system.native_info': {
    params?: Record<string, never>;
    result: NativeInfoResult;
  };
  'mono.error_budget': {
    params: MonoErrorBudgetParams;
    result: MonoErrorBudgetResult;
  };
  'calib.device90.start': {
    params: CalibDevice90StartParams;
    result: CalibStartTaskResult;
  };
  'calib.mono.start': {
    params: CalibMonoStartParams;
    result: CalibStartTaskResult;
  };
  'viewer.trajectory': {
    params: ViewerTrajectoryParams;
    result: ViewerTrajectoryResult;
  };
  'profile.list': {
    params?: Record<string, never>;
    result: {
      active: string | null;
      items: RigProfileItem[];
      total?: number;
    };
  };
  'profile.get_active': {
    params?: Record<string, never>;
    result: RigProfileItem | null;
  };
  'profile.set_active': {
    params: {
      name: string | null;
    };
    result: RigProfileItem | null;
  };
  'profile.upsert': {
    params: RigProfileUpsertParams;
    result: RigProfileItem;
  };
  'profile.delete': {
    params: {
      name: string;
    };
    result: {
      deleted: boolean;
      name: string;
      active?: string | null;
    };
  };
  'fov.get': {
    params?: FovScopeParams;
    result: FovState;
  };
  'fov.set': {
    params: FovSetParams;
    result: FovState;
  };
  'fov.reset': {
    params?: FovScopeParams;
    result: FovState;
  };
  'prefs.get': {
    params?: PrefsGetParams;
    result: PrefsResult;
  };
  'prefs.set': {
    params: PrefsSetParams;
    result: PrefsResult;
  };
  'camera.list': {
    params?: Record<string, never>;
    result: {
      devices: Array<Record<string, unknown>>;
      bound: Record<string, Record<string, unknown>>;
      auto_bind_ready?: boolean;
      gentl?: Record<string, unknown>;
    };
  };
  'camera.pin': {
    params: {
      /** left / right / main（其它值会被守护进程拒绝） */
      role: string;
      /** cameras.py pin 的取值语法：id:/port:/name:/serial:/capture-index:/N/#N/auto。
       *  与下面的显式字段二选一；给 value 时优先走这条。 */
      value?: string;
      /** 显式字段形式：与 value 二选一，可同时给多个 */
      identity?: string;
      serial?: string;
      name?: string;
      port?: string;
      index?: number | null;
      capture_index?: number | null;
      backend?: string;
    };
    result: {
      role: string;
      value?: string;
      tail?: string[];
      cameras?: Record<string, unknown>;
      spec?: Record<string, unknown> | null;
      roles?: Record<string, Record<string, unknown>>;
    };
  };
  'session.list': {
    params?: {
      limit?: number;
    };
    result: {
      items: Array<Record<string, unknown>>;
      total?: number;
    };
  };
  'task.list': {
    params?: {
      limit?: number;
    };
    result: {
      items: TaskListItem[];
      total?: number;
    };
  };
  'task.events': {
    params?: TaskEventsParams;
    result: TaskEventsResult;
  };
  'task.log': {
    params: {
      key: string;
      tail?: number;
      tail_lines?: number;
      /** 增量尾部读取的字节偏移；不传则保持旧契约（tail 行）。 */
      offset?: number;
      max_bytes?: number;
    };
    result: TaskLogResult;
  };
  'task.stop': {
    params: {
      key: string;
    };
    result: {
      key: string;
      stopped: boolean;
      already?: boolean;
      error?: string;
    };
  };
  'i18n.catalog': {
    params?: {
      lang?: string;
    };
    result: {
      lang: string;
      entries: Record<string, string>;
    };
  };
  'data.sessions.list': {
    params?: { root?: string; kind?: 'all' | 'mono' | 'stereo' | 'calib'; include_trash?: boolean };
    result: { items: DataSessionItem[]; total: number; root: string };
  };
  'data.session.inspect': {
    params: { rel_path: string; root?: string };
    result: DataSessionInspectResult;
  };
  'data.session.rename': {
    params: { rel_path: string; label?: string; notes?: string; root?: string };
    result: { rel_path: string; label: string; notes: string };
  };
  'data.session.export': {
    params: { rel_path: string; dest_zip?: string; dest_dir?: string; root?: string };
    result: DataExportResult;
  };
  'data.session.trash': {
    params: { rel_path: string; root?: string };
    result: { is_trashed: boolean; rel_path: string; batch: string; size_bytes: number };
  };
  'data.session.restore': {
    params: { trash_rel_path: string; root?: string };
    result: { restored: number; batch: string };
  };
  'data.calibs.list': {
    params?: { root?: string };
    result: { items: DataCalibItem[]; total: number; root: string; calib_dir: string };
  };
  'data.calib.activate': {
    params: { calib_path: string; kind: 'mono' | 'stereo'; root?: string };
    result: { kind: string; calib_path: string; activated: string[]; backups: string[]; active: string };
  };
}

export interface Device90SessionStatus {
  root: string;
  capture_schema: 2;
  active_segment: 'A' | 'B';
  k: number;
  delta_d_mm: number;
  step_mm: number;
  awaiting_move: boolean;
  status: '待拍摄' | '待移动' | '本段已结束';
  board: { cols: number; rows: number; square_mm: number };
  cameras: { A: string; B: string };
  stations: Array<{ segment: 'A' | 'B'; k: number; delta_d_mm: number; file: string;
    qc_status: string; detection_mode: string; detected_corners: number; sharpness: number | null }>;
}

export interface StereoStartParams {
  action: 'capture' | 'check-chain' | 'calibrate' | 'record' | 'analyze';
  method?: 'joint' | 'chain' | 'chain_dual' | 'axial' | 'device90';
  mode?: 'parallel' | 'angled';
  root?: string; stage?: string; cols?: number; rows?: number;
  square?: number; target?: number; force_save?: boolean;
  container?: 'auto' | 'mp4' | 'mkv' | 'avi'; duration?: number;
  width?: number; height?: number; fps?: number; high_speed?: boolean;
  session?: string; detector?: string;
  stationary_px?: number; min_sharpness?: number; relaxed?: boolean;
  apply_fov?: boolean; wide_angle?: boolean; fix_principal_point?: boolean;
  expected_baseline_mm?: number; axis?: string; rot_angle_deg?: number;
  left_intrinsics?: string; right_intrinsics?: string; merged_intrinsics?: string;
  co_frame_camera?: 'left' | 'right'; pair_capture?: boolean;
  exposure_us?: number; label?: string;
}

// `stereo.realtime.start` 不是标定动作：没有 action，只有检测方法 + 取帧/显示参数。
// 2026-12-13 之前这里错挂成 StereoStartParams（要求 action），且 daemon 只透传了
// method/宽/高/fps/曝光 —— 预设与检测宽高根本没有通路（§6.8 第 2 卡）。
export interface StereoRealtimeParams {
  method?: 'color' | 'motion';
  left?: string; right?: string;
  width?: number; height?: number; fps?: number;
  detect_width?: number; display_width?: number; max_skew_ms?: number;
  calib?: string; preset?: string;
  exposure_us?: number; high_speed?: boolean;
}

export interface MonoCaptureParams {
  camera?: string; cols?: number; rows?: number; square?: number; target?: number;
  relax_after?: number; stationary_px?: number; min_sharpness?: number;
  relaxed?: boolean; high_speed?: boolean; width?: number; height?: number;
  fps?: number; exposure_us?: number; timeout?: number;
}

export interface MonoRecordParams {
  camera?: string; duration?: number; width?: number; height?: number;
  fps?: number; exposure_us?: number; high_speed?: boolean;
  container?: 'auto' | 'mp4' | 'mkv' | 'avi'; label?: string;
  backend?: 'auto' | 'msmf' | 'dshow'; countdown?: number; codec?: string; no_preview?: boolean;
}

export interface DaemonStateSnapshot {
  mono: Record<string, unknown>; stereo: Record<string, unknown>;
  active_profile: string | null;
  camera_roles: Record<'left' | 'right' | 'main', Record<string, unknown> | null>;
  detectors: string[]; containers: string[];
  device90: Record<string, unknown>;
}

export type ExtendedDaemonMethodName = DaemonMethodName;

export type DaemonMethodName = keyof DaemonRpcMethods;

export type DaemonParams<M extends DaemonMethodName> =
  DaemonRpcMethods[M]['params'];

export type DaemonResult<M extends DaemonMethodName> =
  DaemonRpcMethods[M]['result'];
