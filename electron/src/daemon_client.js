'use strict';

/**
 * CommonJS client for SphereMotion daemon_v1 (apps/daemon/server.py).
 *
 * Responsibilities:
 * - Lazily spawn `<python> -B apps/daemon/server.py --watch-stdin` with
 *   `windowsHide: true`, a per-session 256-bit `SM_DAEMON_TOKEN`, and piped stdio.
 * - Parse the startup handshake JSON line on stdout.
 * - Perform authenticated JSON-RPC calls over loopback HTTP (`POST /rpc`).
 * - Decode 24-byte little-endian `MediaFrame` binary envelopes.
 * - Shut down cleanly via stdin EOF (with 1.5s force-kill fallback).
 */

const { spawn } = require('node:child_process');
const crypto = require('node:crypto');
const http = require('node:http');
const path = require('node:path');

const MEDIA_HEADER_SIZE = 24;
const MEDIA_MAGIC = 'SM';
const DEFAULT_STARTUP_TIMEOUT_MS = 8000;
const DEFAULT_RPC_TIMEOUT_MS = 15000;
const STOP_KILL_DELAY_MS = 1500;
const DEFAULT_TASK_EVENTS_INTERVAL_MS = 2000;

/**
 * Convert supported binary inputs (Buffer, ArrayBufferView, ArrayBuffer) to a Buffer
 * without copying the underlying bytes.
 *
 * @param {Buffer | Uint8Array | ArrayBuffer} input
 * @returns {Buffer}
 */
function toBuffer(input) {
  if (Buffer.isBuffer(input)) return input;
  if (input instanceof ArrayBuffer) return Buffer.from(input);
  if (ArrayBuffer.isView(input)) {
    return Buffer.from(input.buffer, input.byteOffset, input.byteLength);
  }
  throw new TypeError('parseMediaFrame expects a Buffer, Uint8Array, or ArrayBuffer');
}

/**
 * Decode a `daemon_v1` binary media frame:
 * 24-byte little-endian header (`<2sBBBBHHIQH`) + UTF-8 JSON meta + raw payload bytes.
 *
 * @param {Buffer | Uint8Array | ArrayBuffer} input
 * @returns {import('./daemon_types').MediaFrame}
 */
function parseMediaFrame(input) {
  const buf = toBuffer(input);
  if (buf.byteLength < MEDIA_HEADER_SIZE) {
    throw new RangeError(
      `MediaFrame truncated: expected at least ${MEDIA_HEADER_SIZE} bytes, got ${buf.byteLength}`,
    );
  }

  const magic = buf.toString('ascii', 0, 2);
  if (magic !== MEDIA_MAGIC) {
    throw new Error(`Invalid MediaFrame magic: expected "${MEDIA_MAGIC}", got "${magic}"`);
  }

  const version = buf.readUInt8(2);
  const streamId = buf.readUInt8(3);
  const codec = buf.readUInt8(4);
  const flags = buf.readUInt8(5);
  const width = buf.readUInt16LE(6);
  const height = buf.readUInt16LE(8);
  const seq = buf.readUInt32LE(10);
  const timestampUs = Number(buf.readBigUInt64LE(14));
  const metaLen = buf.readUInt16LE(22);

  const payloadOffset = MEDIA_HEADER_SIZE + metaLen;
  if (buf.byteLength < payloadOffset) {
    throw new RangeError(
      `MediaFrame meta truncated: expected ${payloadOffset} bytes, got ${buf.byteLength}`,
    );
  }

  let meta = {};
  if (metaLen > 0) {
    const metaJson = buf.toString('utf8', MEDIA_HEADER_SIZE, payloadOffset);
    try {
      const parsed = JSON.parse(metaJson);
      meta = parsed && typeof parsed === 'object' ? parsed : { value: parsed };
    } catch (err) {
      throw new Error(`Invalid MediaFrame meta JSON: ${err.message}`);
    }
  }

  const payload = new Uint8Array(
    buf.buffer,
    buf.byteOffset + payloadOffset,
    buf.byteLength - payloadOffset,
  );

  return {
    header: {
      magic: MEDIA_MAGIC,
      version,
      streamId,
      codec,
      flags,
      width,
      height,
      seq,
      timestampUs,
      metaLen,
    },
    meta,
    payload,
  };
}

class DaemonClient {
  /**
   * @param {object} options
   * @param {string} options.root Repository root directory.
   * @param {() => string} options.getPython Callback returning the registered Python executable path.
   * @param {(msg: string) => void} [options.trace] Optional diagnostic logger.
   * @param {number} [options.startupTimeoutMs] Handshake timeout in milliseconds (default 8000).
   */
  constructor(options) {
    if (!options || !options.root || typeof options.getPython !== 'function') {
      throw new TypeError('DaemonClient requires { root, getPython }');
    }
    this.root = options.root;
    this.getPython = options.getPython;
    this.trace = typeof options.trace === 'function' ? options.trace : () => {};
    this.startupTimeoutMs = options.startupTimeoutMs || DEFAULT_STARTUP_TIMEOUT_MS;
    this.scriptPath = path.join(this.root, 'apps', 'daemon', 'server.py');

    this._child = null;
    this._token = null;
    this._handshake = null;
    this._startedAt = null;
    this._lastError = null;
    this._starting = null;
  }

  /** @returns {import('./daemon_types').DaemonInfo} */
  info() {
    const running = Boolean(this._child && this._handshake && this._child.exitCode === null);
    return {
      running,
      protocol: running ? this._handshake.protocol : null,
      port: running ? this._handshake.port : null,
      pid: running ? this._handshake.pid : null,
      startedAt: running ? this._startedAt : null,
      lastError: this._lastError,
    };
  }

  /**
   * Start the daemon process if not already running.
   * Concurrent callers share the same startup promise.
   *
   * @returns {Promise<import('./daemon_types').DaemonHandshake>}
   */
  async start() {
    if (this._child && this._handshake && this._child.exitCode === null) {
      return this._handshake;
    }
    if (this._starting) {
      return this._starting;
    }
    this._starting = this._spawnAndHandshake().finally(() => {
      this._starting = null;
    });
    return this._starting;
  }

  /**
   * @private
   * @returns {Promise<import('./daemon_types').DaemonHandshake>}
   */
  _spawnAndHandshake() {
    const exe = this.getPython();
    if (!exe) {
      const msg = 'Python not registered (config/python_env.txt)';
      this._lastError = msg;
      return Promise.reject(new Error(msg));
    }

    const token = crypto.randomBytes(32).toString('hex');
    const child = spawn(exe, ['-B', this.scriptPath, '--watch-stdin'], {
      cwd: this.root,
      windowsHide: true,
      stdio: ['pipe', 'pipe', 'pipe'],
      env: {
        ...process.env,
        SM_DAEMON_TOKEN: token,
        ELECTRON_RUN_AS_NODE: '',
        NODE_OPTIONS: '',
      },
    });

    this._child = child;
    this._token = token;
    this._handshake = null;
    this._lastError = null;
    this.trace(`daemon spawn pid=${child.pid}`);

    return new Promise((resolve, reject) => {
      let settled = false;
      let stdoutBuf = '';
      let stderrTail = '';

      const fail = (message) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        this._lastError = message;
        this.trace(`daemon startup failed: ${message}`);
        if (this._child === child) {
          this.stop();
        }
        reject(new Error(message));
      };

      const succeed = (handshake) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        this._handshake = handshake;
        this._startedAt = new Date().toISOString();
        this._lastError = null;
        this.trace(
          `daemon ready protocol=${handshake.protocol} port=${handshake.port} pid=${handshake.pid}`,
        );
        resolve(handshake);
      };

      const timer = setTimeout(() => {
        fail(`daemon startup timeout after ${this.startupTimeoutMs / 1000}s`);
      }, this.startupTimeoutMs);

      child.stdout.setEncoding('utf8');
      child.stdout.on('data', (chunk) => {
        if (settled) return;
        stdoutBuf += chunk;
        let nl = stdoutBuf.indexOf('\n');
        while (nl >= 0) {
          const line = stdoutBuf.slice(0, nl).trim();
          stdoutBuf = stdoutBuf.slice(nl + 1);
          nl = stdoutBuf.indexOf('\n');
          if (!line) continue;
          let parsed;
          try {
            parsed = JSON.parse(line);
          } catch {
            continue;
          }
          if (
            parsed &&
            parsed.ok === true &&
            typeof parsed.port === 'number' &&
            parsed.port > 0
          ) {
            succeed({
              ok: true,
              protocol: Number(parsed.protocol || 1),
              port: parsed.port,
              pid: Number(parsed.pid || child.pid || 0),
            });
            return;
          }
          if (parsed && parsed.ok === false) {
            fail(`daemon handshake error: ${parsed.error || line}`);
            return;
          }
        }
      });

      child.stderr.on('data', (chunk) => {
        stderrTail += chunk.toString('utf8');
        if (stderrTail.length > 4000) stderrTail = stderrTail.slice(-4000);
      });

      child.on('error', (err) => {
        fail(`daemon spawn error: ${err.message}`);
      });

      child.on('exit', (code, signal) => {
        if (this._child === child) {
          this._child = null;
          this._handshake = null;
          this._token = null;
        }
        const detail = stderrTail.trim().slice(-300);
        this.trace(`daemon exited code=${code} signal=${signal || ''}`);
        if (!settled) {
          fail(
            `daemon exited before handshake (code=${code}${signal ? `, signal=${signal}` : ''})${
              detail ? `: ${detail}` : ''
            }`,
          );
        }
      });
    });
  }

  /**
   * Perform an authenticated JSON-RPC call against `POST http://127.0.0.1:<port>/rpc`.
   * Lazily starts the daemon if it is not yet running.
   *
   * @param {string} method
   * @param {Record<string, unknown>} [params]
   * @param {{ timeoutMs?: number }} [options]
   * @returns {Promise<import('./daemon_types').DaemonResponse>}
   */
  async call(method, params = {}, options = {}) {
    if (typeof method !== 'string' || !method.trim()) {
      return {
        ok: false,
        error: { code: 'INVALID_REQUEST', message: 'method must be a non-empty string' },
      };
    }

    let handshake;
    try {
      handshake = await this.start();
    } catch (err) {
      return {
        ok: false,
        error: { code: 'DAEMON_UNAVAILABLE', message: err.message },
      };
    }

    const token = this._token;
    const timeoutMs = Number(options.timeoutMs) > 0 ? Number(options.timeoutMs) : DEFAULT_RPC_TIMEOUT_MS;
    const body = JSON.stringify({
      method: method.trim(),
      params: params && typeof params === 'object' ? params : {},
    });

    return new Promise((resolve) => {
      let settled = false;
      const finish = (value) => {
        if (settled) return;
        settled = true;
        resolve(value);
      };

      const req = http.request(
        {
          hostname: '127.0.0.1',
          port: handshake.port,
          path: '/rpc',
          method: 'POST',
          headers: {
            'Content-Type': 'application/json; charset=utf-8',
            'Content-Length': Buffer.byteLength(body, 'utf8'),
            Authorization: `Bearer ${token}`,
          },
          timeout: timeoutMs,
        },
        (res) => {
          let raw = '';
          res.setEncoding('utf8');
          res.on('data', (chunk) => {
            raw += chunk;
          });
          res.on('end', () => {
            try {
              const payload = JSON.parse(raw);
              if (payload && typeof payload === 'object' && 'ok' in payload) {
                finish(payload);
              } else {
                finish({
                  ok: res.statusCode >= 200 && res.statusCode < 300,
                  data: payload,
                });
              }
            } catch {
              finish({
                ok: false,
                error: {
                  code: 'INTERNAL_ERROR',
                  message: `Invalid JSON response from daemon (HTTP ${res.statusCode}): ${raw.slice(0, 200)}`,
                },
              });
            }
          });
        },
      );

      req.on('timeout', () => {
        req.destroy(new Error(`RPC timeout after ${timeoutMs / 1000}s`));
      });

      req.on('error', (err) => {
        const isTimeout = /timeout/i.test(err.message);
        finish({
          ok: false,
          error: {
            code: isTimeout ? 'TIMEOUT' : 'DAEMON_UNAVAILABLE',
            message: err.message,
          },
        });
      });

      req.write(body, 'utf8');
      req.end();
    });
  }

  /**
   * Stop the daemon cleanly by closing stdin (triggering `--watch-stdin` parent-EOF watchdog),
   * force-killing the process if it has not exited after 1.5s.
   */
  stop() {
    const child = this._child;
    this._child = null;
    this._handshake = null;
    this._token = null;
    this._startedAt = null;
    if (!child) return false;

    this.trace(`daemon stop pid=${child.pid}`);
    try {
      if (child.stdin && !child.stdin.destroyed) {
        child.stdin.end();
      }
    } catch {
      // stdin already closed
    }

    if (child.exitCode === null && !child.killed) {
      const timer = setTimeout(() => {
        if (child.exitCode === null && !child.killed) {
          this.trace(`daemon force-kill pid=${child.pid}`);
          try {
            child.kill();
          } catch {
            // already exited
          }
        }
      }, STOP_KILL_DELAY_MS);
      if (typeof timer.unref === 'function') timer.unref();
      child.once('exit', () => clearTimeout(timer));
    }
    return true;
  }

  /**
   * Subscribe to task-ledger deltas via `task.events`.
   *
   * - Auto-deduplicates by `stamp`: unchanged polls never invoke the callback,
   *   so an idle console performs no DOM work at all.
   * - Returns a clean unsubscribe function (idempotent).
   * - If the daemon restarts/reconnects, the stamp cache is discarded and a
   *   fresh full snapshot is requested. If the daemon is unavailable, the
   *   callback is invoked once with `null` so the caller can use its own
   *   legacy fallback.
   *
   * @param {(event: import('./daemon_types').TaskEventsResult | null) => void} callback
   * @param {number} [intervalMs] Poll interval (default 2000 ms).
   * @returns {() => void} Unsubscribe function.
   */
  subscribeTaskEvents(callback, intervalMs = DEFAULT_TASK_EVENTS_INTERVAL_MS) {
    if (typeof callback !== 'function') {
      throw new TypeError('subscribeTaskEvents requires a callback function');
    }
    const interval = Number(intervalMs) > 0 ? Number(intervalMs) : DEFAULT_TASK_EVENTS_INTERVAL_MS;
    let active = true;
    let timer = null;
    let inFlight = false;
    let lastStamp = '';
    let lastChild = this._child;
    let unavailableNotified = false;

    const schedule = () => {
      if (!active) return;
      timer = setTimeout(tick, interval);
    };

    const tick = async () => {
      if (!active || inFlight) return;
      inFlight = true;
      try {
        // 守护进程换过（重启/重连）就丢掉旧 stamp，重新拉全量。
        const child = this._child;
        if (child !== lastChild) {
          lastChild = child;
          lastStamp = '';
        }
        const res = await this.call(
          'task.events', lastStamp ? { since_stamp: lastStamp } : {},
        );
        if (!active) return;
        if (!res || !res.ok || !res.data) {
          if (!unavailableNotified) {
            unavailableNotified = true;
            callback(null);
          }
          return;
        }
        unavailableNotified = false;
        const data = res.data;
        if (typeof data.stamp === 'string' && data.stamp) lastStamp = data.stamp;
        // stamp 去重：没变化就不打扰调用方。
        if (data.changed !== false) callback(data);
      } catch {
        if (active && !unavailableNotified) {
          unavailableNotified = true;
          callback(null);
        }
      } finally {
        inFlight = false;
        if (active) schedule();
      }
    };

    void tick();
    return () => {
      active = false;
      if (timer) clearTimeout(timer);
      timer = null;
    };
  }

  /**
   * Instance alias for `parseMediaFrame`.
   * @param {Buffer | Uint8Array | ArrayBuffer} input
   * @returns {import('./daemon_types').MediaFrame}
   */
  parseMediaFrame(input) {
    return parseMediaFrame(input);
  }
}

DaemonClient.parseMediaFrame = parseMediaFrame;
DaemonClient.MEDIA_HEADER_SIZE = MEDIA_HEADER_SIZE;
DaemonClient.MEDIA_MAGIC = MEDIA_MAGIC;

module.exports = {
  DaemonClient,
  parseMediaFrame,
  MEDIA_HEADER_SIZE,
  MEDIA_MAGIC,
};
