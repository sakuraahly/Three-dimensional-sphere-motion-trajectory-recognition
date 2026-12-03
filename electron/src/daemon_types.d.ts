/**
 * TypeScript definitions for SphereMotion daemon_v1 JSON-RPC & binary media protocol.
 */

export type DaemonErrorCode =
  | 'INVALID_REQUEST'
  | 'UNAUTHORIZED'
  | 'METHOD_NOT_FOUND'
  | 'INVALID_PARAMS'
  | 'NOT_FOUND'
  | 'CONFLICT'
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
      data: T;
      error?: undefined;
    }
  | {
      ok: false;
      data?: undefined;
      error: DaemonError | string;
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
  'profile.list': {
    params?: Record<string, never>;
    result: {
      active: string | null;
      items: Array<Record<string, unknown>>;
    };
  };
  'profile.get_active': {
    params?: Record<string, never>;
    result: {
      active: string | null;
      profile: Record<string, unknown> | null;
    };
  };
  'profile.set_active': {
    params: {
      name: string;
    };
    result: {
      active: string;
      profile?: Record<string, unknown>;
    };
  };
  'session.list': {
    params?: {
      limit?: number;
    };
    result: {
      items: Array<Record<string, unknown>>;
    };
  };
  'task.list': {
    params?: {
      limit?: number;
    };
    result: {
      items: Array<Record<string, unknown>>;
    };
  };
}

export type DaemonMethodName = keyof DaemonRpcMethods;

export type DaemonParams<M extends DaemonMethodName> =
  DaemonRpcMethods[M]['params'];

export type DaemonResult<M extends DaemonMethodName> =
  DaemonRpcMethods[M]['result'];
