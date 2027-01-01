'use strict';

const { run_match } = require('../../arena/match.js');
const { create_agent } = require('../../agents/registry.js');

/**
 * Mede a curva de escalonamento de força (Winrate) vs Tempo de Pensamento (50ms -> 1000ms)
 * usando o motor C++17 com OpenMP (4 threads).
 */
async function main() {
  const baseline = create_agent('rhea-do-native', { threads: 1 });
  const challenger = create_agent('nnue-v3-native', { threads: 4, pop_size: 32 });
  const budgets = [50, 150, 500, 1500];
  const pairs = 6;

  console.log('# Curva de Escalonamento: nnue-v3-native (4T OpenMP) vs rhea-do-native (50ms 1T)\n');
  console.log('| Budget/turno | Partidas | V-E-D | Winrate | ms médios reais |');
  console.log('| ---: | ---: | :---: | ---: | ---: |');

  for (const budget of budgets) {
    let w = 0, d = 0, l = 0, ms_sum = 0, turns = 0;
    for (let p = 0; p < pairs; p += 1) {
      const seed = 9500 + budget + p;
      const m1 = await run_match(challenger, baseline, { seed, time_budget_ms: budget, max_rounds: 35 });
      const m2 = await run_match(baseline, challenger, { seed, time_budget_ms: budget, max_rounds: 35 });
      ms_sum += m1.p1_ms_sum + m2.p2_ms_sum;
      turns += m1.p1_turns + m2.p2_turns;
      if (m1.winner === 'team1' || m1.winner === 'team1_win') w += 1;
      else if (m1.winner === 'draw') d += 1;
      else l += 1;
      if (m2.winner === 'team2' || m2.winner === 'team2_win') w += 1;
      else if (m2.winner === 'draw') d += 1;
      else l += 1;
    }
    const wr = (((w + 0.5 * d) / (pairs * 2)) * 100).toFixed(1);
    const avg_ms = (ms_sum / Math.max(1, turns)).toFixed(1);
    console.log(`| ${budget} ms | ${pairs * 2} | ${w}-${d}-${l} | **${wr}%** | ${avg_ms} ms |`);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
