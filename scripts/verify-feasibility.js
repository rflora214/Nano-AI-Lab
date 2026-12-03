// Verify that difficulty presets produce solvable levels, using the feasibility oracle.
//
//   node scripts/verify-feasibility.js [seedCount=10] [pipes=30] [firstSeed=1]
//
// "feasible" = a concrete flap sequence exists that passes `pipes` pipes (a proof).
// "infeasible" = the search found none (strong evidence; grid merging can drop paths).

import { createConfig, applyDifficulty, DIFFICULTY_PRESETS } from '../src/core/config.js';
import { checkFeasibility } from '../src/game/feasibility.js';

const seedCount = Number(process.argv[2] ?? 10);
const pipes = Number(process.argv[3] ?? 30);
const firstSeed = Number(process.argv[4] ?? 1);

console.log(`Feasibility oracle: seeds ${firstSeed}..${firstSeed + seedCount - 1}, ${pipes} pipes each\n`);
let anyFailure = false;
for (const name of Object.keys(DIFFICULTY_PRESETS)) {
  for (const mode of ['controlled', 'dynamic']) {
    const cfg = applyDifficulty(createConfig({ environment: { mode } }), name);
    const t0 = performance.now();
    const failures = [];
    for (let seed = firstSeed; seed < firstSeed + seedCount; seed++) {
      const r = checkFeasibility(cfg, seed, { pipes });
      if (!r.feasible) failures.push(`seed ${seed} (stuck at pipe ${r.pipesReached})`);
    }
    anyFailure ||= failures.length > 0;
    const ms = ((performance.now() - t0) / seedCount).toFixed(0);
    const result = failures.length ? `${failures.length} infeasible: ${failures.join(', ')}` : 'all feasible';
    console.log(`${name.padEnd(8)} ${mode.padEnd(10)} ${result}  (${ms} ms/seed)`);
  }
}
process.exitCode = anyFailure ? 1 : 0;
