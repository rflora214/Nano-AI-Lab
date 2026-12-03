import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Rng } from '../src/core/rng.js';
import { Network, parseArchitecture, initializeNetwork } from '../src/nn/network.js';
import { serializeModel, deserializeModel } from '../src/nn/serialize.js';
import { networkGraph, setSlotValue, traceForward, slotInfo } from '../src/nn/graph.js';
import { defaultLabSettings, validateLabSettings, loadLabSettings, saveLabSettings } from '../src/core/labSettings.js';

const net = (spec, seed = 1, opts) => initializeNetwork(new Network(parseArchitecture(spec, opts)), new Rng(seed));

test('network graph: one node per neuron, one edge per weight slot, biases on neurons', () => {
  const n = net('5-4-1');
  const g = networkGraph(n);
  assert.deepEqual(g.layers.map((l) => l.neurons.length), [5, 4, 1]);
  assert.equal(g.edges.length, 5 * 4 + 4 * 1);
  assert.equal(g.edges.length + g.layers.slice(1).flatMap((l) => l.neurons).filter((x) => x.bias).length, n.totalParams);
  assert.deepEqual(g.layers[0].neurons.map((x) => x.label), ['birdY', 'birdVy', 'pipeDx', 'gapTopDy', 'gapBottomDy']);
  for (const e of g.edges) assert.equal(e.value, n.effective[e.slot]);
  // Every slot appears exactly once.
  const slots = [...g.edges.map((e) => e.slot), ...g.layers.flatMap((l) => l.neurons).filter((x) => x.bias).map((x) => x.bias.slot)];
  assert.equal(new Set(slots).size, n.totalParams);
  // Inputs follow the feature mask.
  const masked = new Network(parseArchitecture('2-1'), { featureMask: [false, true, false, false, true] });
  assert.deepEqual(networkGraph(masked).layers[0].neurons.map((x) => x.label), ['birdVy', 'gapBottomDy']);
});

test('setSlotValue changes the forward pass exactly and keeps the trainable count', () => {
  const n = net('5-1');
  const before = n.counts().trainable;
  const x = Float64Array.from([0.1, -0.2, 0.3, 0.4, -0.5]);
  const r = setSlotValue(n, 5, 2.5); // the bias
  assert.equal(r.to, 2.5);
  n.forward(x);
  let z = 2.5;
  for (let i = 0; i < 5; i++) z += n.params[i] * x[i];
  assert.ok(Math.abs(n.z[0][0] - z) < 1e-12);
  assert.equal(n.counts().trainable, before);
  // Stored as float32, and the edit survives serialization.
  setSlotValue(n, 0, 0.1);
  assert.equal(n.params[0], Math.fround(0.1));
  assert.equal(deserializeModel(serializeModel(n)).net.params[0], Math.fround(0.1));
  assert.throws(() => setSlotValue(n, 0, NaN), /finite/);
  assert.throws(() => setSlotValue(n, 99, 1), RangeError);
});

test('editing a shared slot changes every tied slot; pruned slots cannot be edited', () => {
  const n = net('5-1');
  n.setSharing([0, 0, 0, 3, 4, 5]); // slots 1 and 2 use slot 0's value
  assert.equal(slotInfo(n, 1).sharedWith, 2);
  const r = setSlotValue(n, 2, 1.5);
  assert.equal(r.representative, 0);
  assert.equal(r.affectedSlots, 3);
  assert.deepEqual([n.effective[0], n.effective[1], n.effective[2]], [1.5, 1.5, 1.5]);
  n.setSharing(null);
  n.setMask([1, 1, 1, 0, 1, 1]);
  assert.equal(slotInfo(n, 3).pruned, true);
  assert.throws(() => setSlotValue(n, 3, 1), /pruned/);
  assert.equal(networkGraph(n).edges.find((e) => e.slot === 3).pruned, true);
});

test('traceForward matches the decision rule', () => {
  const n = net('5-8-1', 4);
  const rng = new Rng(9);
  for (let k = 0; k < 50; k++) {
    const x = Float64Array.from({ length: 5 }, () => rng.range(-1, 1));
    const t = traceForward(n, x);
    assert.equal(t.flap, n.decide(x));
    assert.equal(t.layers.length, 2);
    assert.equal(t.layers[0].a.length, 8);
  }
});

// ------------------------------------------------------------------ lab settings

function memoryStore() {
  const m = new Map();
  return { getItem: (k) => m.get(k) ?? null, setItem: (k, v) => m.set(k, String(v)) };
}

test('lab settings: spec defaults, validation, persistence, invalid data falls back to defaults', () => {
  const d = defaultLabSettings();
  assert.equal(d.evalEpisodes, 100);
  assert.equal(d.tolerancePct, 5);
  assert.deepEqual(validateLabSettings(d), []);
  assert.equal(validateLabSettings({ ...d, evalEpisodes: 0, cap: 2.5, environments: [], workers: 0 }).length, 4);

  const store = memoryStore();
  assert.deepEqual(loadLabSettings(store), d);
  saveLabSettings({ ...d, cap: 1000, scoreTarget: 500 }, store);
  assert.equal(loadLabSettings(store).cap, 1000);
  assert.throws(() => saveLabSettings({ ...d, tolerancePct: 150 }, store), /degradation/);
  store.setItem('nanoai.labSettings.v1', '{"evalEpisodes": -3}');
  assert.deepEqual(loadLabSettings(store), d);
  store.setItem('nanoai.labSettings.v1', 'not json');
  assert.deepEqual(loadLabSettings(store), d);
});
