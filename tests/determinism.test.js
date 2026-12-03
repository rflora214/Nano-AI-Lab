import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createConfig, applyDifficulty, DIFFICULTY_PRESETS } from '../src/core/config.js';
import { createWorld, step, runEpisode, nextPipe } from '../src/game/physics.js';
import { resolveEpisodeParams } from '../src/game/environment.js';
import { checkFeasibility } from '../src/game/feasibility.js';

// Bit-exact fingerprint of the world state (hashes the raw IEEE-754 bits of every float).
function fingerprint(world) {
  const f64 = new Float64Array(1);
  const u32 = new Uint32Array(f64.buffer);
  let h = 0x811c9dc5;
  const mix = (x) => {
    f64[0] = x;
    for (const word of u32) {
      h ^= word;
      h = Math.imul(h, 0x01000193);
    }
  };
  mix(world.step);
  for (const b of world.birds) {
    mix(b.y);
    mix(b.vy);
    mix(b.score);
    mix(b.alive ? 1 : 0);
  }
  for (const p of world.pipes) {
    mix(p.id);
    mix(p.x);
    mix(p.gapTop);
    mix(p.gapBottom);
  }
  return h >>> 0;
}

// Deterministic scripted policy that depends on the state (exercises the full loop).
const scripted = (world, i) => world.birds[i].y > (nextPipe(world)?.gapCenter ?? world.floorY / 2) + 20;

function trace(config, seed, steps) {
  const w = createWorld(config, { seed, birdCount: 4 });
  const prints = [];
  for (let s = 0; s < steps && !w.done; s++) {
    step(w, w.birds.map((_, i) => (i === 0 ? scripted(w, i) : (s + i) % (7 + i) === 0)));
    prints.push(fingerprint(w));
  }
  return prints;
}

for (const mode of ['controlled', 'dynamic']) {
  test(`${mode}: same seed reproduces the identical simulation, bit for bit`, () => {
    const cfg = createConfig({ environment: { mode } });
    assert.deepEqual(trace(cfg, 31337, 3000), trace(cfg, 31337, 3000));
  });

  test(`${mode}: different seeds produce different pipe sequences`, () => {
    const cfg = createConfig({ environment: { mode } });
    const a = createWorld(cfg, { seed: 1 }).pipes.map((p) => p.gapCenter);
    const b = createWorld(cfg, { seed: 2 }).pipes.map((p) => p.gapCenter);
    assert.notDeepEqual(a, b);
  });
}

test('pipe sequence does not depend on what the birds do', () => {
  const cfg = createConfig({ collision: { pipes: false, ceilingKills: false } });
  const collect = (policy) => {
    const w = createWorld(cfg, { seed: 77 });
    const seen = new Map();
    for (let s = 0; s < 2000; s++) {
      step(w, [policy(w, s)]);
      for (const p of w.pipes) seen.set(p.id, p.gapCenter);
    }
    return [...seen.entries()];
  };
  assert.deepEqual(collect((w) => w.birds[0].y > 270), collect((w, s) => s % 9 === 0));
});

test('controlled environment uses the configured values exactly', () => {
  const cfg = createConfig();
  const p = resolveEpisodeParams(cfg, 123);
  assert.equal(p.gravity, cfg.physics.gravity);
  assert.equal(p.pipeSpeed, cfg.pipes.speed);
  assert.equal(p.gapMin, cfg.pipes.gap);
  assert.equal(p.gapMax, cfg.pipes.gap);
});

test('dynamic environment samples within the configured ranges and varies by seed', () => {
  const cfg = createConfig({ environment: { mode: 'dynamic' } });
  const d = cfg.environment.dynamic;
  const gravities = new Set();
  for (let seed = 0; seed < 200; seed++) {
    const p = resolveEpisodeParams(cfg, seed);
    assert.ok(p.gravity >= cfg.physics.gravity * d.gravityScale[0] && p.gravity < cfg.physics.gravity * d.gravityScale[1]);
    assert.ok(p.pipeSpeed >= cfg.pipes.speed * d.speedScale[0] && p.pipeSpeed < cfg.pipes.speed * d.speedScale[1]);
    gravities.add(p.gravity);
  }
  assert.equal(gravities.size, 200);
  assert.deepEqual(resolveEpisodeParams(cfg, 5), resolveEpisodeParams(cfg, 5));
});

test('runEpisode is reproducible', () => {
  const cfg = createConfig();
  const policy = (w) => scripted(w, 0);
  assert.deepEqual(runEpisode(cfg, 4242, policy), runEpisode(cfg, 4242, policy));
});

// Feasibility of the game itself (not an AI result). If a preset produced impossible pipe
// sequences, evaluation scores would be capped by the level rather than by the agent.
// The oracle searches over all flap sequences; "feasible" is a constructive proof.
// Full sweep over more seeds: node scripts/verify-feasibility.js
for (const name of Object.keys(DIFFICULTY_PRESETS)) {
  for (const mode of ['controlled', 'dynamic']) {
    test(`feasibility oracle: ${name}/${mode} is solvable on sample seeds`, () => {
      const cfg = applyDifficulty(createConfig({ environment: { mode } }), name);
      for (const seed of [1, 2, 3]) {
        const r = checkFeasibility(cfg, seed, { pipes: 20 });
        assert.equal(r.feasible, true, `seed ${seed} stuck at pipe ${r.pipesReached}`);
      }
    });
  }
}

test('feasibility oracle reports an impossible level as infeasible', () => {
  // Gap barely wider than the bird, with a flap hop far larger than the clearance.
  const cfg = createConfig({ pipes: { gap: 26, maxGapShift: 0 }, physics: { gravity: 600 } });
  assert.equal(checkFeasibility(cfg, 1, { pipes: 5 }).feasible, false);
});

// Sanity check that the game is playable by a simple hand-written rule on the easier presets.
// (A hardcoded controller, not AI; Phase 2 benchmarks it as the labeled rule-based agent.)
const ruleController = (w) => {
  const pipe = nextPipe(w);
  return pipe ? w.birds[0].y > pipe.gapBottom - w.radius - 12 : w.birds[0].y > w.floorY / 2;
};

for (const name of ['easy', 'normal']) {
  for (const mode of ['controlled', 'dynamic']) {
    test(`hand-written rule passes many pipes on ${name}/${mode}`, () => {
      const cfg = applyDifficulty(createConfig({ environment: { mode }, limits: { maxScore: 200 } }), name);
      const scores = [];
      for (let seed = 1; seed <= 20; seed++) scores.push(runEpisode(cfg, seed, ruleController).score);
      const mean = scores.reduce((a, b) => a + b, 0) / scores.length;
      assert.ok(mean >= 50, `mean ${mean.toFixed(1)} scores=${scores.join(',')}`);
    });
  }
}
