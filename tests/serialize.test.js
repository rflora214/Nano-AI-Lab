import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Network, parseArchitecture, initializeNetwork } from '../src/nn/network.js';
import {
  serializeModel, deserializeModel, modelToJSON, modelFromJSON, serializedByteSize, parameterBytes, MODEL_FORMAT,
} from '../src/nn/serialize.js';
import { Rng } from '../src/core/rng.js';

function sameBits(a, b) {
  assert.equal(a.length, b.length);
  const ua = new Uint32Array(Float32Array.from(a).buffer);
  const ub = new Uint32Array(Float32Array.from(b).buffer);
  assert.deepEqual(ua, ub);
}

test('JSON round trip is lossless (bit-exact params, identical outputs)', () => {
  const net = initializeNetwork(new Network(parseArchitecture('5-64-32-1')), new Rng(1));
  const { net: back, metadata } = modelFromJSON(modelToJSON(net, { note: 'x' }));
  sameBits(net.params, back.params);
  assert.deepEqual(metadata, { note: 'x' });
  assert.deepEqual(back.architecture, net.architecture);
  const rng = new Rng(2);
  for (let i = 0; i < 50; i++) {
    const x = Float64Array.from({ length: 5 }, () => rng.range(-1, 1));
    assert.equal(back.forward(x)[0], net.forward(x)[0]);
  }
});

test('round trip preserves mask, sharing, feature mask and activations', () => {
  const arch = parseArchitecture('3-2-1', { hidden: 'relu', output: 'sigmoid', bias: false });
  const net = new Network(arch, { featureMask: [false, true, true, false, true] });
  net.setMask([1, 0, 1, 1, 1, 1, 1, 1]);
  net.setSharing([0, 1, 0, 3, 4, 5, 6, 6]);
  initializeNetwork(net, new Rng(3));
  const { net: back } = deserializeModel(JSON.parse(JSON.stringify(serializeModel(net))));
  assert.deepEqual(Array.from(back.mask), Array.from(net.mask));
  assert.deepEqual(Array.from(back.shared), Array.from(net.shared));
  assert.deepEqual(back.featureMask, net.featureMask);
  assert.deepEqual(back.counts(), net.counts());
  sameBits(back.effective, net.effective);
});

test('serialized model records its parameter counts', () => {
  const net = new Network(parseArchitecture('5-4-1'));
  const obj = serializeModel(net);
  assert.equal(obj.format, MODEL_FORMAT);
  assert.equal(obj.architectureString, '5-4-1');
  assert.equal(obj.counts.total, 29);
  assert.equal(obj.counts.trainable, 29);
});

test('invalid model files are rejected', () => {
  const good = serializeModel(new Network(parseArchitecture('5-1')));
  assert.throws(() => deserializeModel({ ...good, format: 'other' }));
  assert.throws(() => deserializeModel({ ...good, version: 99 }));
  assert.throws(() => deserializeModel({ ...good, params: [1, 2] }));
  assert.throws(() => deserializeModel({ ...good, params: [1, 2, 3, 4, 5, 'x'] }));
  assert.throws(() => modelFromJSON('{not json'));
});

test('byte sizes: serialized JSON length and raw Float32 parameter payload', () => {
  const net = initializeNetwork(new Network(parseArchitecture('5-8-1')), new Rng(4));
  assert.equal(serializedByteSize(net), Buffer.byteLength(modelToJSON(net), 'utf8'));
  assert.equal(parameterBytes(net), 57 * 4);
  net.setMask(Array.from({ length: 57 }, (_, i) => (i < 10 ? 0 : 1)));
  assert.equal(parameterBytes(net), 47 * 4);
});
