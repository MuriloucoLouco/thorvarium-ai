'use strict';

const net = require('node:net');
const tls = require('node:tls');
const crypto = require('node:crypto');
const { EventEmitter } = require('node:events');
const builder = require('xmlbuilder');
const { create_socket_framer, safe_write } = require('./framing.js');
const { parse_xml_message } = require('../engine/js/xml.js');
const { encode_text, decode_hex } = require('../engine/js/tools.js');

const DEFAULT_RECONNECT_BASE_MS = 1000;
const DEFAULT_RECONNECT_MAX_MS = 15000;

function build_masked_ws_frame(opcode, payload) {
  const data = Buffer.isBuffer(payload) ? payload : Buffer.from(payload || '');
  const len = data.length;
  const mask = crypto.randomBytes(4);
  let header;
  if (len < 126) {
    header = Buffer.allocUnsafe(2);
    header[0] = 0x80 | (opcode & 0x0f);
    header[1] = 0x80 | len;
  } else if (len < 65536) {
    header = Buffer.allocUnsafe(4);
    header[0] = 0x80 | (opcode & 0x0f);
    header[1] = 0x80 | 126;
    header.writeUInt16BE(len, 2);
  } else {
    header = Buffer.allocUnsafe(10);
    header[0] = 0x80 | (opcode & 0x0f);
    header[1] = 0x80 | 127;
    header.writeBigUInt64BE(BigInt(len), 2);
  }
  const masked = Buffer.allocUnsafe(len);
  for (let i = 0; i < len; i += 1) {
    masked[i] = data[i] ^ mask[i & 3];
  }
  return Buffer.concat([header, mask, masked]);
}

function extract_text(node_arr) {
  if (!Array.isArray(node_arr) || node_arr.length === 0) return null;
  const first = node_arr[0];
  if (typeof first === 'string') return first;
  if (first && typeof first._ === 'string') return first._;
  return null;
}

class FfdkClient extends EventEmitter {
  constructor(options = {}) {
    super();
    this.host = options.host || '127.0.0.1';
    this.port = options.port || 9000;
    this.ws_url = options.ws_url || null;
    this.username = options.username || 'ThorBot';
    this.room_id = options.room_id || 'Thorvarium2';
    this.reconnect = options.reconnect !== false;
    this.reconnect_base_ms = options.reconnect_base_ms ?? DEFAULT_RECONNECT_BASE_MS;
    this.reconnect_max_ms = options.reconnect_max_ms ?? DEFAULT_RECONNECT_MAX_MS;

    this.socket = null;
    this.ws_ready = false;
    this.client_id = null;
    this.participants = new Set();
    this.msg_seq = 1;
    this.pending = new Map();
    this.closed = false;
    this.reconnect_attempts = 0;
    this.reconnect_timer = null;
  }

  next_msg_id() {
    const id = String(this.msg_seq);
    this.msg_seq += 1;
    return id;
  }

  connect() {
    this.closed = false;
    this._clear_reconnect_timer();
    this._open_socket();
  }

  _open_socket() {
    if (this.closed) return;
    if (this.ws_url) {
      this._open_ws_socket();
      return;
    }

    const socket = net.createConnection({ host: this.host, port: this.port });
    this.socket = socket;
    this.ws_ready = false;

    const framer = create_socket_framer({
      max_packet_bytes: 128 * 1024,
      on_message: (raw) => this._handle_raw_message(raw),
      on_overflow: () => {
        socket.destroy();
      },
    });

    socket.on('connect', () => {
      this.reconnect_attempts = 0;
      this.emit('connected');
      this._send_login();
    });

    socket.on('data', (chunk) => framer.push(chunk));

    socket.on('error', (err) => {
      this.emit('socket_error', err);
    });

    socket.on('close', () => {
      if (this.socket !== socket) return;
      this.socket = null;
      this.client_id = null;
      this.participants.clear();
      this.pending.clear();
      this.emit('disconnected');

      if (!this.closed && this.reconnect) {
        this._schedule_reconnect();
      }
    });
  }

  _open_ws_socket() {
    const parsed = new URL(this.ws_url);
    const is_tls = parsed.protocol === 'wss:';
    const port = parsed.port ? Number.parseInt(parsed.port, 10) : is_tls ? 443 : 80;
    const path_qs = `${parsed.pathname || '/'}${parsed.search || ''}`;
    const ws_key = crypto.randomBytes(16).toString('base64');

    const socket = is_tls
      ? tls.connect({ host: parsed.hostname, port, servername: parsed.hostname })
      : net.createConnection({ host: parsed.hostname, port });
    this.socket = socket;
    this.ws_ready = false;

    const framer = create_socket_framer({
      max_packet_bytes: 128 * 1024,
      on_message: (raw) => this._handle_raw_message(raw),
      on_overflow: () => socket.destroy(),
    });

    let handshake_done = false;
    let rx_buf = Buffer.alloc(0);

    const process_ws_frames = () => {
      while (rx_buf.length >= 2) {
        const b0 = rx_buf[0];
        const b1 = rx_buf[1];
        const opcode = b0 & 0x0f;
        const masked = (b1 & 0x80) !== 0;
        let len = b1 & 0x7f;
        let off = 2;
        if (len === 126) {
          if (rx_buf.length < 4) return;
          len = rx_buf.readUInt16BE(2);
          off = 4;
        } else if (len === 127) {
          if (rx_buf.length < 10) return;
          len = Number(rx_buf.readBigUInt64BE(2));
          off = 10;
        }
        const total = off + (masked ? 4 : 0) + len;
        if (rx_buf.length < total) return;

        let payload = rx_buf.subarray(off + (masked ? 4 : 0), total);
        if (masked) {
          const m = rx_buf.subarray(off, off + 4);
          const unmasked = Buffer.allocUnsafe(len);
          for (let i = 0; i < len; i += 1) unmasked[i] = payload[i] ^ m[i & 3];
          payload = unmasked;
        }
        rx_buf = rx_buf.subarray(total);

        if (opcode === 0x08) {
          socket.end();
          return;
        }
        if (opcode === 0x09) {
          if (!socket.destroyed && socket.writable) {
            socket.write(build_masked_ws_frame(0x0a, payload));
          }
          continue;
        }
        if (opcode === 0x01 || opcode === 0x02 || opcode === 0x00) {
          framer.push(payload);
        }
      }
    };

    const on_connect = () => {
      const req =
        `GET ${path_qs} HTTP/1.1\r\n` +
        `Host: ${parsed.host}\r\n` +
        `Upgrade: websocket\r\n` +
        `Connection: Upgrade\r\n` +
        `Sec-WebSocket-Key: ${ws_key}\r\n` +
        `Sec-WebSocket-Version: 13\r\n\r\n`;
      socket.write(req);
    };

    socket.on(is_tls ? 'secureConnect' : 'connect', on_connect);

    socket.on('data', (chunk) => {
      rx_buf = rx_buf.length === 0 ? chunk : Buffer.concat([rx_buf, chunk]);
      if (!handshake_done) {
        const hdr_end = rx_buf.indexOf('\r\n\r\n');
        if (hdr_end === -1) return;
        const hdr = rx_buf.subarray(0, hdr_end).toString('latin1');
        rx_buf = rx_buf.subarray(hdr_end + 4);
        if (!hdr.startsWith('HTTP/1.1 101')) {
          this.emit('socket_error', new Error(`WebSocket upgrade recusado: ${hdr.split('\r\n')[0]}`));
          socket.destroy();
          return;
        }
        handshake_done = true;
        this.ws_ready = true;
        this.reconnect_attempts = 0;
        this.emit('connected');
        this._send_login();
      }
      process_ws_frames();
    });

    socket.on('error', (err) => {
      this.emit('socket_error', err);
    });

    socket.on('close', () => {
      if (this.socket !== socket) return;
      this.socket = null;
      this.ws_ready = false;
      this.client_id = null;
      this.participants.clear();
      this.pending.clear();
      this.emit('disconnected');
      if (!this.closed && this.reconnect) {
        this._schedule_reconnect();
      }
    });
  }

  _schedule_reconnect() {
    this._clear_reconnect_timer();
    const delay = Math.min(
      this.reconnect_base_ms * Math.pow(2, this.reconnect_attempts),
      this.reconnect_max_ms
    );
    this.reconnect_attempts += 1;
    this.emit('reconnecting', { delay, attempt: this.reconnect_attempts });
    this.reconnect_timer = setTimeout(() => {
      this.reconnect_timer = null;
      this._open_socket();
    }, delay);
    if (this.reconnect_timer.unref) this.reconnect_timer.unref();
  }

  _clear_reconnect_timer() {
    if (this.reconnect_timer) {
      clearTimeout(this.reconnect_timer);
      this.reconnect_timer = null;
    }
  }

  _send_xml(xml_str) {
    if (!this.socket || this.socket.destroyed || !this.socket.writable) {
      return false;
    }
    if (this.ws_url) {
      if (!this.ws_ready) return false;
      const payload = Buffer.from(`${xml_str}\0`, 'latin1');
      return this.socket.write(build_masked_ws_frame(0x02, payload));
    }
    return safe_write(this.socket, xml_str, 256 * 1024);
  }

  _send_login() {
    const msg_id = this.next_msg_id();
    this.pending.set(msg_id, 'login');
    const root = builder.create('System.Login', { headless: true });
    root.att('msgID', msg_id);
    root.ele('Username').att('encoding', 'text/binhex').txt(encode_text(this.username));
    this._send_xml(root.end());
  }

  _send_room_enter() {
    if (!this.client_id) return;
    const msg_id = this.next_msg_id();
    this.pending.set(msg_id, 'room_enter');
    const root = builder.create('Room.Enter', { headless: true });
    root.att('msgID', msg_id);
    root.att('roomID', this.room_id);
    root.att('clientID', this.client_id);
    this._send_xml(root.end());
  }

  send_chat(message, recipients = null) {
    if (!this.client_id || !message) return false;
    const encoded = encode_text(message);
    if (!encoded) return false;

    const root = builder.create('Room.Action', { headless: true });
    root.att('roomID', this.room_id);
    root.att('clientID', this.client_id);

    if (Array.isArray(recipients) && recipients.length > 0) {
      const rl = root.ele('RecipientList');
      recipients.forEach((name, idx) => {
        const enc_name = encode_text(name);
        if (enc_name) rl.att(`user${idx}`, enc_name);
      });
    }

    root.ele('Chat').att('encoding', 'text/binhex').txt(encoded);
    return this._send_xml(root.end());
  }

  send_heartbeat() {
    return this._send_xml('<System.Heartbeat/>');
  }

  close() {
    this.closed = true;
    this._clear_reconnect_timer();
    if (this.socket && !this.socket.destroyed) {
      if (this.client_id) {
        const msg_id = this.next_msg_id();
        const root = builder.create('System.Logout', { headless: true });
        root.att('msgID', msg_id);
        root.att('clientID', this.client_id);
        this._send_xml(root.end());
      }
      this.socket.end();
      this.socket.destroy();
    }
    this.socket = null;
    this.client_id = null;
    this.participants.clear();
  }

  _handle_raw_message(raw) {
    const parsed = parse_xml_message(raw);
    if (!parsed.ok) return;
    const root = parsed.root;

    if ('System.Heartbeat' in root) {
      this.send_heartbeat();
      return;
    }

    if ('Accepted' in root) {
      this._handle_accepted(root.Accepted[0]);
      return;
    }

    if ('Rejected' in root) {
      const node = root.Rejected[0];
      const attrs = (node && node.$) || {};
      const kind = this.pending.get(attrs.msgID);
      this.pending.delete(attrs.msgID);
      this.emit('rejected', { kind, reasonID: attrs.reasonID, reason: attrs.reason });
      return;
    }

    if ('Exception' in root) {
      const node = root.Exception[0];
      const attrs = (node && node.$) || {};
      this.emit('protocol_exception', attrs);
      return;
    }

    if ('Room.ParticipantEntered' in root) {
      const attrs = (root['Room.ParticipantEntered'][0] && root['Room.ParticipantEntered'][0].$) || {};
      if (attrs.username) {
        this.participants.add(attrs.username);
        this.emit('participant_entered', attrs.username);
      }
      return;
    }

    if ('Room.ParticipantExited' in root) {
      const attrs = (root['Room.ParticipantExited'][0] && root['Room.ParticipantExited'][0].$) || {};
      if (attrs.username) {
        this.participants.delete(attrs.username);
        this.emit('participant_exited', attrs.username);
      }
      return;
    }

    if ('Room.Action' in root) {
      const node = root['Room.Action'][0];
      const attrs = (node && node.$) || {};
      const hex = extract_text(node && node.Chat);
      const message = decode_hex(hex);
      if (message !== null) {
        this.emit('room_action', {
          sender: attrs.username || '',
          room_id: attrs.roomID || this.room_id,
          message,
        });
      }
    }
  }

  _handle_accepted(node) {
    const attrs = (node && node.$) || {};
    const kind = this.pending.get(attrs.msgID);
    this.pending.delete(attrs.msgID);

    if (kind === 'login') {
      const ticket = extract_text(node && node.Ticket);
      if (ticket) {
        this.client_id = ticket;
        this.emit('logged_in', { client_id: ticket, username: this.username });
        this._send_room_enter();
      }
      return;
    }

    if (kind === 'room_enter') {
      this.participants.clear();
      const plist = node && node.ParticipantList && node.ParticipantList[0];
      const list = (plist && plist.Participant) || [];
      for (const p of list) {
        const name = p && p.$ && p.$.username;
        if (name) this.participants.add(name);
      }
      this.emit('ready', {
        client_id: this.client_id,
        room_id: this.room_id,
        participants: [...this.participants],
      });
    }
  }
}

module.exports = { FfdkClient };
