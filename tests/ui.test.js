import { test } from 'node:test';
import assert from 'node:assert/strict';
import { ROUTES, inspectorHref } from '../src/ui/routes.js';
import { resolveHash } from '../src/ui/router.js';
import { inspectableModels, initialModelId } from '../src/ui/views/inspector.js';
import { niceTicks } from '../src/ui/charts/lineChart.js';
import { fmtDuration, fmtBytesHuman, fmtRatio, fmtPct, fmtInt, slug } from '../src/ui/dom.js';
import { Rng } from '../src/core/rng.js';
import { createConfig } from '../src/core/config.js';
import { testSeeds } from '../src/core/seeds.js';
import { Network, parseArchitecture, initializeNetwork } from '../src/nn/network.js';
import { quantizeNetwork } from '../src/compress/quantize.js';
import { measureModel, compareMeasurements } from '../src/compress/report.js';

// ------------------------------------------------------------------ routes and router

test('every navigation entry loads a view module with render()', async () => {
  assert.equal(ROUTES.length, 10, 'the ten pages of the specification');
  assert.equal(new Set(ROUTES.map((r) => r.id)).size, ROUTES.length);
  for (const r of ROUTES) {
    const mod = await r.load(); // imports must not touch the DOM at module load time
    assert.equal(typeof mod.render, 'function', `${r.id} exports render()`);
  }
});

test('resolveHash: path, query parameters and fallback', () => {
  const fb = 'overview';
  assert.equal(resolveHash('#/benchmarking', ROUTES, fb).route.id, 'benchmarking');
  const r = resolveHash('#/inspector?model=model-1%2Fa&x=2', ROUTES, fb);
  assert.equal(r.route.id, 'inspector');
  assert.deepEqual(r.params, { model: 'model-1/a', x: '2' });
  assert.equal(resolveHash('', ROUTES, fb).route.id, 'overview');
  assert.equal(resolveHash('#/nope?model=1', ROUTES, fb).route.id, 'overview');
  assert.deepEqual(resolveHash('#/history', ROUTES, fb).params, {});
});

test('model links: the Inspect link resolves to the inspector and selects that model', () => {
  const rec = (id, outputs = 1) => ({ id, model: { architecture: { layers: [{ size: 5 }, { size: outputs }] } } });
  const stored = [rec('model-1'), rec('model 2/ä?&=#', 1), rec('multi', 2)];
  const models = inspectableModels(stored);
  assert.deepEqual(models.map((m) => m.id), ['model-1', 'model 2/ä?&=#'], 'only single-output networks');
  for (const m of models) {
    const { route, params } = resolveHash(inspectorHref(m.id), ROUTES, 'overview');
    assert.equal(route.id, 'inspector');
    assert.equal(params.model, m.id, 'ids with reserved characters survive the round trip');
    assert.equal(initialModelId(models, params.model), m.id);
  }
  // A link to a deleted or non-inspectable model falls back to the first model; none -> null.
  assert.equal(initialModelId(models, 'deleted'), 'model-1');
  assert.equal(initialModelId(models, 'multi'), 'model-1');
  assert.equal(initialModelId(models, undefined), 'model-1');
  assert.equal(initialModelId([], 'model-1'), null);
});

// ------------------------------------------------------------------ chart scales and formatting

test('niceTicks: start at 0, cover the maximum, round steps', () => {
  for (const max of [0.3, 1, 7, 19.8, 64.6, 200, 1000, 12345]) {
    const t = niceTicks(max);
    assert.equal(t[0], 0);
    assert.ok(t.at(-1) >= max, `covers ${max}`);
    const step = t[1] - t[0];
    assert.ok(t.every((v, i) => i === 0 || Math.abs(v - t[i - 1] - step) < 1e-9 * Math.max(1, step)), `even steps for ${max}`);
    assert.ok(t.length <= 7);
  }
  assert.deepEqual(niceTicks(0), [0, 1]);
  assert.deepEqual(niceTicks(NaN), [0, 1]);
});

test('formatters', () => {
  assert.equal(fmtDuration(450), '450 ms');
  assert.equal(fmtDuration(2500), '2.5 s');
  assert.equal(fmtDuration(150000), '2.5 min');
  assert.equal(fmtDuration(NaN), '—');
  assert.equal(fmtBytesHuman(2048), '2.0 KB');
  assert.equal(fmtRatio(28.5), '28.5×');
  assert.equal(fmtRatio(null), '—');
  assert.equal(fmtPct(0.953), '95.3%');
  assert.equal(fmtInt(2497), '2,497');
  assert.equal(slug('5-64-32-1 · dynamic/extreme v1'), '5-64-32-1-dynamic-extreme-v1');
});

// ------------------------------------------------------------------ compression report

test('measureModel: identical conditions; quantization changes bytes, never counts', () => {
  const net = initializeNetwork(new Network(parseArchitecture('5-8-1')), new Rng(5));
  const opts = { config: createConfig(), seeds: testSeeds(5), cap: 10 };
  const before = measureModel(net, opts);
  assert.equal(before.counts.trainable, 57);
  assert.equal(before.scores.length, 5);
  assert.equal(before.seeds.first, 20000);
  assert.equal(before.latencyUs, null, 'no latency states -> no latency');
  const q = quantizeNetwork(net, 'int8').net;
  const after = measureModel(q, { ...opts, scheme: 'int8' });
  assert.deepEqual(after.counts, { ...before.counts, nonzero: after.counts.nonzero });
  assert.ok(after.bytes.binary < before.bytes.binary);
  assert.ok(after.bytes.payload < before.bytes.payload);

  const c = compareMeasurements(before, after);
  assert.equal(c.trainableRatio, 1, 'quantization removes no parameters');
  assert.equal(c.parametersRemoved, 0);
  assert.equal(c.binaryRatio, before.bytes.binary / after.bytes.binary);
  if (before.score.mean > 0) {
    assert.equal(c.retention, after.score.mean / before.score.mean);
    assert.equal(c.passes95, after.score.mean >= 0.95 * before.score.mean);
  } else {
    assert.equal(c.retention, null);
    assert.equal(c.passes95, null);
  }
});
