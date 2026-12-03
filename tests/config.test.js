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
