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

export interface TaskListItem {
  key: string;
  title: string;
  owner: string;
  exit_code: number | null;
  state: 'running' | 'done' | 'failed' | 'unknown';
  elapsed_s: number | null;
  started_at: string;
}

export interface TaskLogResult {
  key: string;
  lines: string[];
  running: boolean;
  exit_code: number | null;
  stop_reason?: string | null;
  title?: string;
  log?: string;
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
  z_a_mm?: number;
  z_b_mm?: number;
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

export interface DaemonRpcMethods {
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
      role: string;
      value: string;
    };
    result: {
      role: string;
      value: string;
      tail?: string[];
      cameras?: Record<string, unknown>;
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
  'task.log': {
    params: {
      key: string;
      tail?: number;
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
}

export type DaemonMethodName = keyof DaemonRpcMethods;

export type DaemonParams<M extends DaemonMethodName> =
  DaemonRpcMethods[M]['params'];

export type DaemonResult<M extends DaemonMethodName> =
  DaemonRpcMethods[M]['result'];
