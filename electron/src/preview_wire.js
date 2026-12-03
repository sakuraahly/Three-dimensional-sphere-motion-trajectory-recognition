'use strict';

const { parseMediaFrame } = require('./daemon_client');

const HEADER_BYTES = 5;
const CONTROL = 1;
const MEDIA = 2;
const MAX_CONTROL_BYTES = 64 * 1024;
const MAX_MEDIA_BYTES = 8 * 1024 * 1024;
const utf8 = new TextDecoder('utf-8', { fatal: true });

function decodeRecord(kind, body) {
  if (kind === CONTROL) {
    const control = JSON.parse(utf8.decode(body));
    if (!control || !['ready', 'error', 'end'].includes(control.type)) {
      throw new Error('Invalid preview control record');
    }
    return control;
  }
  const { header, payload } = parseMediaFrame(body);
  if (header.version !== 1 || header.streamId !== 0 || header.codec !== 1 ||
      !header.width || !header.height || !payload.byteLength) {
    throw new Error('Invalid preview JPEG media frame');
  }
  return {
    type: 'frame', w: header.width, h: header.height, seq: header.seq,
    timestampUs: header.timestampUs, jpegBytes: payload,
  };
}

class PreviewWireDecoder {
  constructor() {
    this.header = Buffer.alloc(HEADER_BYTES);
    this.headerOffset = 0;
    this.body = null;
    this.bodyOffset = 0;
    this.kind = 0;
  }

  push(chunk, onRecord) {
    let offset = 0;
    while (offset < chunk.length) {
      if (this.body === null) {
        const count = Math.min(HEADER_BYTES - this.headerOffset, chunk.length - offset);
        chunk.copy(this.header, this.headerOffset, offset, offset + count);
        this.headerOffset += count;
        offset += count;
        if (this.headerOffset !== HEADER_BYTES) continue;

        const length = this.header.readUInt32LE(0);
        this.kind = this.header[4];
        const maximum = this.kind === CONTROL ? MAX_CONTROL_BYTES :
          this.kind === MEDIA ? MAX_MEDIA_BYTES : 0;
        if (length === 0 || length > maximum) {
          throw new Error('Invalid preview record length or kind');
        }
        this.body = Buffer.alloc(length);
      }

      const count = Math.min(this.body.length - this.bodyOffset, chunk.length - offset);
      chunk.copy(this.body, this.bodyOffset, offset, offset + count);
      this.bodyOffset += count;
      offset += count;
      if (this.bodyOffset === this.body.length) {
        const event = decodeRecord(this.kind, this.body);
        this.body = null;
        this.bodyOffset = 0;
        this.headerOffset = 0;
        onRecord(event);
      }
    }
  }

  finish() {
    if (this.headerOffset !== 0 || this.body !== null) {
      throw new Error('Truncated preview record at EOF');
    }
  }
}

module.exports = { PreviewWireDecoder };
