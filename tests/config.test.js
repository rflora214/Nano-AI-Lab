import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  defaultConfig,
  createConfig,
  mergeConfig,
  applyDifficulty,
  validateConfig,
  DIFFICULTY_PRESETS,
} from '../src/core/config.js';

test('default config is valid', () => {
  assert.deepEqual(validateConfig(defaultConfig()), []);
});

test('every difficulty preset is valid in both environments', () => {
  for (const name of Object.keys(DIFFICULTY_PRESETS)) {
    for (const mode of ['controlled', 'dynamic']) {
      const cfg = applyDifficulty(createConfig({ environment: { mode } }), name);
      assert.deepEqual(validateConfig(cfg), [], `${name}/${mode}`);
      assert.equal(cfg.pipes.gap, DIFFICULTY_PRESETS[name].gap);
      assert.equal(cfg.difficulty, name);
    }
  }
});

test('mergeConfig deep-merges objects and replaces arrays without mutating inputs', () => {
  const base = defaultConfig();
  const snapshot = JSON.stringify(base);
  const merged = mergeConfig(base, { physics: { gravity: 999 }, perception: { featureMask: [true, false, true, false, true] } });
  assert.equal(merged.physics.gravity, 999);
  assert.equal(merged.physics.timestep, base.physics.timestep);
  assert.deepEqual(merged.perception.featureMask, [true, false, true, false, true]);
  assert.equal(JSON.stringify(base), snapshot);
});

test('validation catches invalid values', () => {
  const bad = [
    { physics: { gravity: -1 } },
    { physics: { flapVelocity: 100 } },
    { physics: { timestep: 0 } },
    { pipes: { gap: 10 } },
    { pipes: { gap: 500 } },
    { pipes: { spacing: 30 } },
    { environment: { mode: 'chaos' } },
    { environment: { dynamic: { gravityScale: [1.2, 0.8] } } },
    { perception: { featureMask: [true, true] } },
    { limits: { maxSteps: 1.5 } },
    { seed: -3 },
  ];
  for (const override of bad) {
    assert.ok(validateConfig(createConfig(override)).length > 0, JSON.stringify(override));
  }
});

test('dynamic gap range is validated at its maximum', () => {
  // gap 300 * 1.15 + 2*60 = 465 < 540 is fine; 380 * 1.15 + 120 = 557 is not.
  assert.deepEqual(validateConfig(createConfig({ pipes: { gap: 300 }, environment: { mode: 'dynamic' } })), []);
  assert.ok(validateConfig(createConfig({ pipes: { gap: 380 }, environment: { mode: 'dynamic' } })).length > 0);
});

test('a score cap is never cut short by the step limit, in either environment', async () => {
  const { withScoreCap, stepsToReachScore, DIFFICULTY_PRESETS } = await import('../src/core/config.js');
  const { runEpisode } = await import('../src/game/physics.js');
  for (const mode of ['controlled', 'dynamic']) {
    for (const name of Object.keys(DIFFICULTY_PRESETS)) {
      // A bird that cannot die: no pipe collisions, ceiling clamped, hovers at mid-height.
      const base = applyDifficulty(createConfig({ environment: { mode }, collision: { pipes: false, ceilingKills: false } }), name);
      const cfg = withScoreCap(base, 1500);
      assert.ok(cfg.limits.maxSteps >= stepsToReachScore(base, 1500));
      for (const seed of [1, 2, 3]) {
        const r = runEpisode(cfg, seed, (world, i) => world.birds[i].y > world.floorY / 2);
        assert.equal(r.score, 1500, `${mode}/${name} seed ${seed}`);
        assert.equal(r.endReason, 'max-score');
      }
    }
  }
  // Without the raised step limit, 1500 pipes on easy would be cut short (the bug this prevents).
  const easy = applyDifficulty(createConfig({ collision: { pipes: false, ceilingKills: false } }), 'easy');
  const cut = runEpisode({ ...easy, limits: { ...easy.limits, maxScore: 1500 } }, 1, (world, i) => world.birds[i].y > world.floorY / 2);
  assert.equal(cut.endReason, 'max-steps');
  assert.ok(cut.score < 1500);
  // Small caps keep the default step limit, so earlier results are unchanged.
  assert.equal(withScoreCap(createConfig(), 200).limits.maxSteps, createConfig().limits.maxSteps);
  assert.ok(withScoreCap(createConfig(), 6000).limits.maxSteps > 60000);
});
