import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  Network, parseArchitecture, countParameters, PRESET_ARCHITECTURES, presetArchitecture, architectureToString,
} from '../src/nn/network.js';

test('parameter counts of the specification table (weights + biases)', () => {
  const expected = { baseline: 2497, small: 241, micro: 57, nano: 29, ultraNano: 15, minimal: 6 };
  for (const p of PRESET_ARCHITECTURES) {
    const arch = presetArchitecture(p.id);
    assert.equal(countParameters(arch), expected[p.id], p.id);
    const net = new Network(arch);
    assert.equal(net.totalParams, expected[p.id]);
    assert.deepEqual(net.counts(), { total: expected[p.id], trainable: expected[p.id], nonzero: 0, pruned: 0, sharedSlots: 0 });
  }
});

test('counts are derived from the actual architecture, including bias settings', () => {
  assert.equal(countParameters(parseArchitecture('5-1', { bias: false })), 5);
  assert.equal(countParameters(parseArchitecture('3-7-2')), 3 * 7 + 7 + 7 * 2 + 2);
  assert.equal(countParameters(parseArchitecture('5-3-3-1', { bias: false })), 15 + 9 + 3);
  assert.equal(architectureToString(parseArchitecture('5-64-32-1')), '5-64-32-1');
});

test('invalid architectures are rejected', () => {
  for (const bad of ['5', '5-0-1', '5-x-1', '', '5--1']) assert.throws(() => parseArchitecture(bad), bad);
  assert.throws(() => parseArchitecture('5-1', { hidden: 'nope', output: 'nope' }));
});

test('pruning reduces trainable and nonzero counts but not total', () => {
  const net = new Network(parseArchitecture('5-2-1'));
  net.setGenome(new Float32Array(15).fill(0.5));
  const mask = new Uint8Array(15).fill(1);
  mask[0] = 0;
  mask[3] = 0;
  mask[12] = 0;
  net.setMask(mask);
  assert.deepEqual(net.counts(), { total: 15, trainable: 12, nonzero: 12, pruned: 3, sharedSlots: 0 });
  assert.equal(net.effective[0], 0);
  assert.equal(net.params[0], 0.5); // value retained, just inactive
});

test('nonzero counts only trainable parameters that are not zero', () => {
  const net = new Network(parseArchitecture('5-1'));
  net.setGenome(Float32Array.from([0, 1, 0, 2, 0, 3]));
  assert.equal(net.counts().nonzero, 3);
  assert.equal(net.counts().trainable, 6);
});

test('parameter sharing: a shared group counts as one trainable parameter', () => {
  const net = new Network(parseArchitecture('5-1'));
  const shared = Int32Array.from([0, 0, 0, 3, 3, 5]); // w0=w1=w2, w3=w4, bias alone
  net.setSharing(shared);
  assert.equal(net.counts().trainable, 3);
  assert.equal(net.counts().sharedSlots, 3);
  net.setGenome(Float32Array.from([2, -1, 0.5]));
  assert.deepEqual(Array.from(net.effective), [2, 2, 2, -1, -1, 0.5]);
});

test('one-trainable-parameter models', () => {
  // (a) 1 input, no bias: a single weight.
  const a = new Network(parseArchitecture('1-1', { bias: false }), { featureMask: [false, false, false, false, true] });
  assert.equal(a.counts().trainable, 1);
  assert.equal(a.totalParams, 1);
  // (b) 5 inputs, no bias, all weights tied: 5 slots, 1 trainable value.
  const b = new Network(parseArchitecture('5-1', { bias: false }));
  b.setSharing(new Int32Array(5).fill(0));
  assert.equal(b.counts().total, 5);
  assert.equal(b.counts().trainable, 1);
  assert.equal(b.getGenome().length, 1);
});

test('feature mask must match the input size', () => {
  assert.throws(() => new Network(parseArchitecture('3-1')));
  assert.throws(() => new Network(parseArchitecture('3-1'), { featureMask: [true, true, false, false, false] }));
  assert.doesNotThrow(() => new Network(parseArchitecture('3-1'), { featureMask: [true, false, true, false, true] }));
});

test('sharing must point to representatives with matching mask state', () => {
  const net = new Network(parseArchitecture('5-1'));
  assert.throws(() => net.setSharing([1, 2, 2, 3, 4, 5])); // 0 -> 1, but 1 is not a representative
  assert.equal(net.shared, null, 'a rejected sharing must not be applied');
  net.setMask([1, 0, 1, 1, 1, 1]);
  assert.throws(() => net.setSharing([0, 0, 2, 3, 4, 5])); // slot 1 pruned, slot 0 not
  assert.throws(() => net.setMask([1, 2, 3])); // wrong length
  assert.deepEqual(Array.from(net.mask), [1, 0, 1, 1, 1, 1], 'a rejected mask must not be applied');
});

test('operation count follows unpruned slots', () => {
  const net = new Network(parseArchitecture('5-4-1'));
  assert.deepEqual(net.opCount(), { multiplies: 24, adds: 29, activations: 5, total: 58 });
  const mask = new Uint8Array(29).fill(1);
  mask[0] = 0; // one weight
  mask[20] = 0; // one hidden bias (slots 20..23 are layer-0 biases)
  net.setMask(mask);
  assert.deepEqual(net.opCount(), { multiplies: 23, adds: 27, activations: 5, total: 55 });
});

test('describeSlot maps slots back to layer, kind and neuron indices', () => {
  const net = new Network(parseArchitecture('5-4-1'));
  assert.deepEqual(net.describeSlot(0), { layer: 0, kind: 'weight', to: 0, from: 0 });
  assert.deepEqual(net.describeSlot(7), { layer: 0, kind: 'weight', to: 1, from: 2 });
  assert.deepEqual(net.describeSlot(20), { layer: 0, kind: 'bias', to: 0 });
  assert.deepEqual(net.describeSlot(24), { layer: 1, kind: 'weight', to: 0, from: 0 });
  assert.deepEqual(net.describeSlot(28), { layer: 1, kind: 'bias', to: 0 });
});
