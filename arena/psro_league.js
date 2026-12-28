'use strict';

const os = require('node:os');
const { run_parallel_tournament, format_markdown_report } = require('./tournament.js');
const { list_available_agents } = require('../agents/registry.js');

/**
 * Detecta ciclos intransitivos (A vence B, B vence C, C vence A) na matriz de winrate.
 */
function detect_intransitive_cycles(agent_names, matrix, threshold = 0.55) {
  const cycles = [];
  const n = agent_names.length;
  for (let i = 0; i < n; i += 1) {
    for (let j = i + 1; j < n; j += 1) {
      for (let k = j + 1; k < n; k += 1) {
        if (matrix[i][j] >= threshold && matrix[j][k] >= threshold && matrix[k][i] >= threshold) {
          cycles.push([agent_names[i], agent_names[j], agent_names[k]]);
        } else if (matrix[i][k] >= threshold && matrix[k][j] >= threshold && matrix[j][i] >= threshold) {
          cycles.push([agent_names[i], agent_names[k], agent_names[j]]);
        }
      }
    }
  }
  return cycles;
}

/**
 * Família C2: Liga PSRO (Policy-Space Response Oracles) — análise meta-game sobre todos os agentes.
 * Calcula a distribuição de Meta-Nash, a winrate esperada de cada política contra o equilíbrio
 * e detecta ciclos intransitivos na liga.
 */
async function evaluate_psro_league({
  agents = list_available_agents(),
  pairs_per_matchup = 4,
  time_budget_ms = 50,
  workers = Math.min(os.cpus().length, 16),
  base_seed = 4000,
} = {}) {
  const tournament = await run_parallel_tournament({
    agents,
    pairs_per_matchup,
    time_budget_ms,
    workers,
    base_seed,
  });

  const names = tournament.agent_names;
  const nash_by_name = new Map(tournament.leaderboard.map((r) => [r.name, r.nash_weight]));
  const nash_vec = names.map((nm) => nash_by_name.get(nm) || 0);

  const vs_nash = names.map((name, i) => {
    let expected = 0;
    for (let j = 0; j < names.length; j += 1) {
      expected += nash_vec[j] * tournament.winrate_matrix[i][j];
    }
    return {
      name,
      nash_weight: nash_vec[i],
      expected_winrate_vs_nash: Number(expected.toFixed(4)),
    };
  });
  vs_nash.sort((a, b) => b.expected_winrate_vs_nash - a.expected_winrate_vs_nash);

  const cycles = detect_intransitive_cycles(names, tournament.winrate_matrix, 0.55);

  return {
    tournament,
    meta_nash_support: vs_nash.filter((x) => x.nash_weight >= 0.01),
    vs_nash,
    cycles,
  };
}

function format_psro_report(league) {
  const lines = [format_markdown_report(league.tournament)];
  lines.push('\n## Análise PSRO (Meta-Nash & Intransitividade)\n');
  lines.push('| Agente | Peso Meta-Nash | Winrate Esperada vs Meta-Nash |');
  lines.push('| :--- | ---: | ---: |');
  for (const row of league.vs_nash) {
    lines.push(
      `| \`${row.name}\` | ${(row.nash_weight * 100).toFixed(1)}% | ${(row.expected_winrate_vs_nash * 100).toFixed(1)}% |`
    );
  }
  if (league.cycles.length > 0) {
    lines.push(`\n**Ciclos intransitivos detectados (${league.cycles.length}):**`);
    for (const c of league.cycles.slice(0, 6)) {
      lines.push(`- \`${c[0]}\` > \`${c[1]}\` > \`${c[2]}\` > \`${c[0]}\``);
    }
  } else {
    lines.push('\n**Ciclos intransitivos (>= 55%):** nenhum detectado nesta rodada.');
  }
  return lines.join('\n');
}

if (require.main === module) {
  const args = process.argv.slice(2);
  const get_arg = (flag, fallback) => {
    const idx = args.indexOf(flag);
    return idx !== -1 && args[idx + 1] ? args[idx + 1] : fallback;
  };
  evaluate_psro_league({
    pairs_per_matchup: Number.parseInt(get_arg('--pairs', '4'), 10),
    time_budget_ms: Number.parseInt(get_arg('--budget', '50'), 10),
    workers: Number.parseInt(get_arg('--workers', String(Math.min(os.cpus().length, 16))), 10),
  })
    .then((league) => {
      console.log(format_psro_report(league));
    })
    .catch((err) => {
      console.error(err);
      process.exit(1);
    });
}

module.exports = {
  evaluate_psro_league,
  detect_intransitive_cycles,
  format_psro_report,
};
