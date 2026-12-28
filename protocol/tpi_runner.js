'use strict';

const { spawn } = require('node:child_process');
const readline = require('node:readline');
const { serialize_state } = require('../engine/js/index.js');

/**
 * Executa um agente externo que implementa o protocolo TPI (JSON-Lines via stdin/stdout).
 * Permite plugar bots escritos em Python, Rust, C++, Go ou Node.js na Arena e na ponte FFDK.
 */
class TpiProcessAgent {
  constructor({ command, args = [], cwd = process.cwd(), env = process.env, name = 'tpi-agent', default_timeout_ms = 5000 }) {
    this.command = command;
    this.args = args;
    this.cwd = cwd;
    this.env = env;
    this.name = name;
    this.paradigm = 'external-tpi';
    this.default_timeout_ms = default_timeout_ms;
    this.proc = null;
    this.rl = null;
    this.next_id = 1;
    this.pending = new Map();
    this.ready_promise = null;
  }

  async init() {
    if (this.ready_promise) return this.ready_promise;
    this.ready_promise = (async () => {
      this.proc = spawn(this.command, this.args, {
        cwd: this.cwd,
        env: this.env,
        stdio: ['pipe', 'pipe', 'pipe'],
      });

      this.rl = readline.createInterface({ input: this.proc.stdout });
      this.rl.on('line', (line) => {
        const trimmed = line.trim();
        if (!trimmed) return;
        let msg;
        try {
          msg = JSON.parse(trimmed);
        } catch (_) {
          return;
        }
        const entry = this.pending.get(msg.id);
        if (entry) {
          clearTimeout(entry.timer);
          this.pending.delete(msg.id);
          entry.resolve(msg);
        }
      });

      this.proc.on('exit', (code) => {
        for (const [, entry] of this.pending) {
          clearTimeout(entry.timer);
          entry.reject(new Error(`Agente TPI ${this.name} encerrou inesperadamente (exit=${code})`));
        }
        this.pending.clear();
      });

      const hello = await this._request({ type: 'handshake', protocol_version: 1, engine_version: 'v2' }, 5000);
      if (hello && hello.name) this.name = hello.name;
      if (hello && hello.paradigm) this.paradigm = hello.paradigm;
      return hello;
    })();
    return this.ready_promise;
  }

  _request(payload, timeout_ms = this.default_timeout_ms) {
    return new Promise((resolve, reject) => {
      if (!this.proc || this.proc.killed || !this.proc.stdin.writable) {
        reject(new Error(`Agente TPI ${this.name} não está ativo`));
        return;
      }
      const id = this.next_id++;
      const msg = { ...payload, id };
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`Timeout (${timeout_ms}ms) aguardando resposta de ${this.name} (${payload.type})`));
      }, timeout_ms);
      if (timer.unref) timer.unref();
      this.pending.set(id, { resolve, reject, timer });
      this.proc.stdin.write(`${JSON.stringify(msg)}\n`);
    });
  }

  async choose_loadout({ equipe, seed, time_budget_ms = 500 }) {
    await this.init();
    const res = await this._request(
      { type: 'choose_loadout', equipe, seed, time_budget_ms },
      Math.max(time_budget_ms * 4, 2000)
    );
    return res.loadout;
  }

  async plan_turn(eng, team, { time_budget_ms = 250, seed = 1 } = {}) {
    await this.init();
    const state = serialize_state(eng, team);
    const res = await this._request(
      { type: 'plan_turn', team, state, time_budget_ms, seed },
      Math.max(time_budget_ms * 4, 2000)
    );
    return res.moves || [];
  }

  async on_game_over(summary) {
    if (!this.proc || this.proc.killed) return;
    try {
      await this._request({ type: 'game_over', ...summary }, 1000);
    } catch (_) {
      // ignora erro no encerramento
    }
  }

  close() {
    if (this.rl) {
      this.rl.close();
      this.rl = null;
    }
    if (this.proc && !this.proc.killed) {
      this.proc.kill();
      this.proc = null;
    }
    this.ready_promise = null;
  }
}

module.exports = { TpiProcessAgent };
