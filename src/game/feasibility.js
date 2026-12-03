// Feasibility oracle: can ANY flap sequence pass N pipes for a given (config, seed)?
//
// Breadth-first search over bird states, one simulation step at a time. Every reachable state
// is expanded with both actions (flap / no flap) by running the real physics `step()` on a
// world whose bird slots hold the frontier. States are de-duplicated by rounding (y, vy) to a
// grid, but the representative kept is an exact, really-reachable state.
//
// Soundness: "feasible" is a proof: some concrete action sequence survives. "Infeasible" is
// evidence but not proof, because merging states into grid cells can drop paths. A coarser
// grid is faster but more likely to report false "infeasible" results. Truncating the frontier
// (maxStates) is far more destructive than coarsening the grid; it is off by default.
//
// Cost: roughly 0.1-1 s per seed for 30 pipes with the default grid.
//
// Purpose: verify that difficulty presets and evaluation seeds are solvable, so evaluation
// scores are limited by the agent and not by impossible pipe sequences. This is a planning
// tool with full knowledge of the future; it is NOT an agent and never appears in benchmarks
// as a learned model.

import { mergeConfig } from '../core/config.js';
import { createWorld, step } from './physics.js';

/**
 * @returns {{ feasible: boolean, pipesReached: number, steps: number, peakStates: number }}
 */
export function checkFeasibility(config, seed, options = {}) {
  const { pipes = 30, yResolution = 4, vyResolution = 50, maxStates = Infinity } = options;
  const cfg = mergeConfig(config, { limits: { maxScore: pipes } });
  const world = createWorld(cfg, { seed, birdCount: 1 });

  let frontier = [{ y: world.birds[0].y, vy: world.birds[0].vy }];
  let pipesReached = 0;
  let peakStates = 1;

  for (;;) {
    const birds = new Array(frontier.length * 2);
    const actions = new Uint8Array(frontier.length * 2);
    for (let i = 0; i < frontier.length; i++) {
      const s = frontier[i];
      for (let a = 0; a < 2; a++) {
        birds[2 * i + a] = { y: s.y, vy: s.vy, alive: true, score: 0, deathStep: -1, flaps: 0, flapped: false };
        actions[2 * i + a] = a;
      }
    }
    world.birds = birds;
    world.aliveCount = birds.length;
    step(world, actions);

    const next = new Map();
    for (const b of world.birds) {
      if (!b.alive) continue;
      const key = Math.round(b.y / yResolution) * 4096 + Math.round(b.vy / vyResolution);
      if (!next.has(key)) next.set(key, { y: b.y, vy: b.vy });
    }
    if (next.size === 0) return { feasible: false, pipesReached, steps: world.step, peakStates };
    pipesReached = world.pipesPassed;
    if (world.done) return { feasible: true, pipesReached, steps: world.step, peakStates };

    frontier = [...next.values()];
    if (frontier.length > maxStates) {
      // Keep an evenly spread subset (sorted by height) to stay bounded.
      frontier.sort((a, b) => a.y - b.y || a.vy - b.vy);
      const stride = frontier.length / maxStates;
      frontier = Array.from({ length: maxStates }, (_, k) => frontier[Math.floor(k * stride)]);
    }
    peakStates = Math.max(peakStates, frontier.length);
  }
}
