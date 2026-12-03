import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createConfig } from '../src/core/config.js';
import { createWorld, step, nextPipe } from '../src/game/physics.js';
import { FEATURES, computeFeatures, perceive, activeFeatureCount } from '../src/game/perception.js';

const close = (a, b, eps = 1e-12) => assert.ok(Math.abs(a - b) <= eps, `${a} != ${b}`);

test('five features are defined', () => {
  assert.equal(FEATURES.length, 5);
  assert.deepEqual(FEATURES.map((f) => f.key), ['birdY', 'birdVy', 'pipeDx', 'gapTopDy', 'gapBottomDy']);
});

test('features match their documented formulas', () => {
  const cfg = createConfig();
  const w = createWorld(cfg);
  for (let i = 0; i < 30; i++) step(w, [i % 10 === 0]);
  const b = w.birds[0];
  const p = nextPipe(w);
  const f = computeFeatures(w, 0);
  close(f[0], (2 * b.y) / w.floorY - 1);
  close(f[1], b.vy / cfg.physics.maxFallSpeed);
  close(f[2], (p.x - w.birdX) / w.width);
  close(f[3], (b.y - p.gapTop) / w.floorY);
  close(f[4], (p.gapBottom - b.y) / w.floorY);
});

test('gap features are both positive exactly when the bird is inside the gap', () => {
  const w = createWorld(createConfig());
  const p = nextPipe(w);
  w.birds[0].y = p.gapCenter;
  let f = computeFeatures(w, 0);
  assert.ok(f[3] > 0 && f[4] > 0);
  w.birds[0].y = p.gapTop - 5;
  f = computeFeatures(w, 0);
  assert.ok(f[3] < 0 && f[4] > 0);
  w.birds[0].y = p.gapBottom + 5;
  f = computeFeatures(w, 0);
  assert.ok(f[3] > 0 && f[4] < 0);
});

test('all features stay within [-1, 1] over a long episode', () => {
  const cfg = createConfig({ collision: { pipes: false, ceilingKills: false }, limits: { maxSteps: 5000 } });
  const w = createWorld(cfg);
  let s = 0;
  while (!w.done) {
    step(w, [s++ % 17 === 0 || w.birds[0].y > 450]);
    for (const v of computeFeatures(w, 0)) assert.ok(v >= -1 && v <= 1 && Number.isFinite(v));
  }
});

test('feature mask packs only enabled features, in order', () => {
  const w = createWorld(createConfig());
  const all = computeFeatures(w, 0);
  const mask = [false, true, false, false, true];
  assert.equal(activeFeatureCount(mask), 2);
  const v = perceive(w, 0, mask);
  assert.equal(v.length, 2);
  assert.equal(v[0], all[1]);
  assert.equal(v[1], all[4]);
  const out = new Float32Array(2);
  assert.equal(perceive(w, 0, mask, out), out);
  assert.equal(activeFeatureCount([false, false, false, false, false]), 0);
});

test('normalization ignores per-episode dynamic values (no hidden-parameter leak)', () => {
  const cfg = createConfig({ environment: { mode: 'dynamic' } });
  const a = createWorld(cfg, { seed: 1 });
  const b = createWorld(cfg, { seed: 2 });
  assert.notEqual(a.params.gravity, b.params.gravity);
  // Same bird state -> same velocity / position features regardless of the sampled gravity.
  for (const w of [a, b]) {
    w.birds[0].y = 200;
    w.birds[0].vy = 300;
  }
  const fa = computeFeatures(a, 0);
  const fb = computeFeatures(b, 0);
  assert.equal(fa[0], fb[0]);
  assert.equal(fa[1], fb[1]);
});
