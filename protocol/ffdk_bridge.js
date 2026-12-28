'use strict';

const { FfdkClient } = require('./ffdk_client.js');
const {
  BattleEngine,
  build_choices_xml,
  parse_choices_xml,
  build_moves_xml,
  parse_moves_xml,
  generate_black_hole_destinations,
  sanitize_moves,
} = require('../engine/js/index.js');

/**
 * Ponte FFDK: conecta qualquer agente do thorvarium-ai (in-process ou TPI externo)
 * diretamente a um servidor Thorvarium real (local ou remoto/Northflank) via TCP.
 */
class FfdkAgentBridge {
  constructor({
    agent,
    username,
    host = '127.0.0.1',
    port = 9000,
    ws_url = null,
    room_id = 'Thorvarium2',
    time_budget_ms = 250,
    logger = console.log,
  }) {
    this.agent = agent;
    this.username = username || `[AI]${agent.name || 'Bot'}`;
    this.host = host;
    this.port = port;
    this.ws_url = ws_url;
    this.room_id = room_id;
    this.time_budget_ms = time_budget_ms;
    this.logger = logger;

    this.state = 'IDLE';
    this.opponent = null;
    this.equipe = null;
    this.engine = null;
    this.my_choices = null;
    this.enemy_choices = null;
    this.my_moves = null;
    this.enemy_moves = null;
    this.pending_bh_dests = null;

    this.client = new FfdkClient({
      host: this.host,
      port: this.port,
      ws_url: this.ws_url,
      username: this.username,
      room_id: this.room_id,
      reconnect: true,
    });
    this._bind();
  }

  _reset() {
    this.state = 'IDLE';
    this.opponent = null;
    this.equipe = null;
    this.engine = null;
    this.my_choices = null;
    this.enemy_choices = null;
    this.my_moves = null;
    this.enemy_moves = null;
    this.pending_bh_dests = null;
  }

  _bind() {
    this.client.on('ready', (info) => {
      this._reset();
      this.logger(`[bridge:${this.username}] Online na sala ${info.room_id} (clientID=${info.client_id})`);
    });
    this.client.on('socket_error', (err) => {
      this.logger(`[bridge:${this.username}] Erro de socket: ${err.message}`);
    });
    this.client.on('rejected', (info) => {
      this.logger(`[bridge:${this.username}] Rejeitado: ${JSON.stringify(info)}`);
    });
    this.client.on('participant_exited', (name) => {
      if (this.opponent && name === this.opponent) {
        const was_playing = this.state === 'IN_BATTLE' || this.state === 'CHOOSING';
        this._reset();
        if (was_playing) {
          this.client.send_chat(`<font color="#ffffff" size="12">${this.username} voltou para a sala.</font>\n`);
        }
      }
    });
    this.client.on('room_action', ({ sender, message }) => {
      if (!sender || sender === this.username) return;
      this._on_room_action(sender, message).catch((err) => {
        this.logger(`[bridge:${this.username}] Erro: ${err.message}`);
      });
    });
  }

  async _on_room_action(sender, message) {
    if (message.startsWith('/system/')) {
      const colon = message.indexOf(':');
      if (colon === -1) return;
      const cmd = message.slice(8, colon);
      const params = message.slice(colon + 1);

      if (cmd === 'desafio') {
        if (this.state === 'IDLE') {
          this.opponent = sender;
          this.equipe = 2;
          this.state = 'WAITING_START';
          const msg = `<font color="#ffff00" size="12">O jogador <font size="12" color="#ffffff">${this.username}</font> aceitou seu desafio. Clique <a href="asfunction:jogar,${this.username}"><u>aqui</u></a> para jogar.</font>\n`;
          this.client.send_chat(msg, [sender]);
        } else if (this.opponent && sender !== this.opponent) {
          const msg = `<font color="#33ff00">O jogador <font size="12" color="#ffffff">${this.username}</font> est\xe1 numa batalha com <font size="12" color="#ffffff">${this.opponent}</font> e n\xe3o pode aceitar seu desafio.</font>\n`;
          this.client.send_chat(msg, [sender]);
        }
      } else if (cmd === 'gamestart' && sender === this.opponent) {
        this.state = 'CHOOSING';
        this.my_choices = await this.agent.choose_loadout({
          equipe: this.equipe,
          seed: Date.now() & 0xffffffff,
          time_budget_ms: this.time_budget_ms,
        });
        this.client.send_chat(`/system/sendchoices:${build_choices_xml(this.my_choices)}`, [this.opponent]);
        this._try_start_battle();
      } else if (cmd === 'sendchoices' && sender === this.opponent) {
        const parsed = parse_choices_xml(params);
        if (parsed) {
          this.enemy_choices = parsed;
          this._try_start_battle();
        }
      } else if (cmd === 'sendmoves' && sender === this.opponent && this.engine) {
        const parsed = parse_moves_xml(params);
        if (!parsed) return;
        this.enemy_moves = parsed.moves;
        if (parsed.black_hole_destinations) {
          this.pending_bh_dests = parsed.black_hole_destinations;
        }
        if (!this.my_moves) {
          await this._submit_my_turn();
        }
        this._try_resolve_turn();
      } else if (cmd === 'afinou' && sender === this.opponent) {
        this._reset();
        this.client.send_chat(`<font color="#ffffff" size="12">${this.username} voltou para a sala.</font>\n`);
      }
      return;
    }

    if (
      this.opponent &&
      sender === this.opponent &&
      (this.state === 'IN_BATTLE' || this.state === 'CHOOSING') &&
      (message.includes('Batalha encerrada:') || message.includes('voltou para a sala.'))
    ) {
      this._reset();
      this.client.send_chat(`<font color="#ffffff" size="12">${this.username} voltou para a sala.</font>\n`);
    }
  }

  _try_start_battle() {
    if (!this.my_choices || !this.enemy_choices || this.engine) return;
    const t1 = this.equipe === 1 ? this.my_choices : this.enemy_choices;
    const t2 = this.equipe === 1 ? this.enemy_choices : this.my_choices;
    this.engine = new BattleEngine({ team1_choices: t1, team2_choices: t2, version: 'v2' });
    this.state = 'IN_BATTLE';
  }

  async _submit_my_turn() {
    const raw = await this.agent.plan_turn(this.engine, this.equipe, {
      time_budget_ms: this.time_budget_ms,
      seed: (Date.now() ^ (this.engine.round * 2654435761)) >>> 0,
    });
    this.my_moves = sanitize_moves(this.engine, this.equipe, raw);
    const bh =
      this.equipe === 1 && this.engine.scenario && this.engine.scenario.cenario === 2
        ? generate_black_hole_destinations()
        : null;
    if (bh) this.pending_bh_dests = bh;
    const xml = build_moves_xml({
      player: this.equipe,
      moves: this.my_moves,
      black_hole_destinations: bh,
    });
    this.client.send_chat(`/system/sendmoves:${xml}`, [this.opponent]);
  }

  _try_resolve_turn() {
    if (!this.my_moves || !this.enemy_moves || !this.engine) return;
    const t1 = this.equipe === 1 ? this.my_moves : this.enemy_moves;
    const t2 = this.equipe === 1 ? this.enemy_moves : this.my_moves;
    const bh = this.pending_bh_dests;
    this.my_moves = null;
    this.enemy_moves = null;
    this.pending_bh_dests = null;
    this.engine.resolve_turn(t1, t2, bh);
  }

  start() {
    this.client.connect();
  }

  stop() {
    this.client.close();
  }
}

if (require.main === module) {
  const { create_agent } = require('../agents/registry.js');
  const args = process.argv.slice(2);
  const get_arg = (flag, fallback) => {
    const idx = args.indexOf(flag);
    return idx !== -1 && args[idx + 1] ? args[idx + 1] : fallback;
  };

  const agent_id = get_arg('--agent', process.env.AI_AGENT || 'rhea-do-native');
  const username = get_arg('--name', process.env.AI_USERNAME || `[AI]${agent_id}`);
  const ws_url = get_arg('--ws-url', process.env.WS_URL || null);
  const host = get_arg('--host', process.env.GAME_HOST || '127.0.0.1');
  const port = Number.parseInt(get_arg('--port', process.env.GAME_PORT || '9000'), 10);
  const room_id = get_arg('--room', process.env.ROOM_ID || 'Thorvarium2');
  const time_budget_ms = Number.parseInt(get_arg('--budget', process.env.AI_BUDGET_MS || '120'), 10);
  const threads = Number.parseInt(get_arg('--threads', process.env.AI_THREADS || '1'), 10);

  const agent = create_agent(agent_id, { threads });
  const bridge = new FfdkAgentBridge({
    agent,
    username,
    host,
    port,
    ws_url,
    room_id,
    time_budget_ms,
  });

  bridge.start();
  const shutdown = () => {
    bridge.stop();
    process.exit(0);
  };
  process.on('SIGINT', shutdown);
  process.on('SIGTERM', shutdown);
}

module.exports = { FfdkAgentBridge };
