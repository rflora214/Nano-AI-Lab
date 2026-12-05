import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Network, parseArchitecture, initializeNetwork, initScales, randomGenome } from '../src/nn/network.js';
import { ACTIVATIONS, activate } from '../src/nn/activations.js';
import { Rng } from '../src/core/rng.js';

const close = (a, b, eps = 1e-12) => assert.ok(Math.abs(a - b) <= eps, `${a} != ${b}`);
const TWO = [true, true, false, false, false];

test('forward pass matches a hand computation (2-2-1, tanh hidden, sigmoid output)', () => {
  const net = new Network(parseArchitecture('2-2-1'), { featureMask: TWO });
  // Values chosen to be exact in float32.
  //   layer 0 weights [[0.5, -0.25], [1, 0.75]], biases [0.125, -0.25]
  //   layer 1 weights [[2, -1]], bias 0.375
  net.setGenome(Float32Array.from([0.5, -0.25, 1, 0.75, 0.125, -0.25, 2, -1, 0.375]));
  const x = [1, 2];
  const h0 = Math.tanh(0.125 + 0.5 * 1 - 0.25 * 2);
  const h1 = Math.tanh(-0.25 + 1 * 1 + 0.75 * 2);
  const zOut = 0.375 + 2 * h0 - 1 * h1;
  const out = net.forward(x);
  close(net.a[0][0], h0);
  close(net.a[0][1], h1);
  close(net.z[1][0], zOut);
  close(out[0], 1 / (1 + Math.exp(-zOut)));
  assert.equal(net.decide(x), zOut > 0);
});

test('decision rule: flap iff output pre-activation > 0 (sigmoid > 0.5)', () => {
  const net = new Network(parseArchitecture('1-1'), { featureMask: [true, false, false, false, false] });
  net.setGenome(Float32Array.from([1, 0])); // z = x
  assert.equal(net.decide([0.3]), true);
  assert.equal(net.decide([-0.3]), false);
  assert.equal(net.decide([0]), false);
  net.forward([0.3]);
  assert.ok(net.a[0][0] > 0.5);
});

test('activation functions and derivatives agree with numeric differentiation', () => {
  for (const [name, act] of Object.entries(ACTIVATIONS)) {
    for (const z of [-2.3, -0.7, 0.4, 1.9]) {
      const a = act.f(z);
      assert.equal(activate(act.code, z), a, `${name} inline vs f`);
      if (name === 'step') {
        assert.equal(act.df(z, a), 0);
        continue;
      }
      const h = 1e-6;
      const numeric = (act.f(z + h) - act.f(z - h)) / (2 * h);
      close(act.df(z, a), numeric, 1e-6);
    }
  }
});

test('pruned slots contribute nothing to the output', () => {
  const net = new Network(parseArchitecture('2-1'), { featureMask: TWO });
  net.setGenome(Float32Array.from([1, 1, 0]));
  net.setMask([1, 0, 1]);
  net.forward([0.5, 100]);
  close(net.z[0][0], 0.5);
});

test('clone is independent', () => {
  const net = new Network(parseArchitecture('5-4-1'));
  initializeNetwork(net, new Rng(1));
  const copy = net.clone();
  copy.params[0] += 1;
  copy.updateEffective();
  assert.notEqual(copy.params[0], net.params[0]);
  const x = [0.1, -0.2, 0.3, 0.4, -0.5];
  net.forward(x);
  assert.ok(Number.isFinite(net.a[1][0]));
});

test('initialization is deterministic and within Xavier / He ranges', () => {
  const net = new Network(parseArchitecture('5-64-32-1'));
  const g1 = randomGenome(net, new Rng(7));
  const g2 = randomGenome(net, new Rng(7));
  assert.deepEqual(g1, g2);
  const scales = initScales(net);
  for (let k = 0; k < g1.length; k++) assert.ok(Math.abs(g1[k]) <= scales[net.freeIndices[k]]);
  close(scales[0], Math.sqrt(6 / (5 + 64)), 1e-7);

  const relu = new Network(parseArchitecture('5-8-1', { hidden: 'relu' }));
  close(initScales(relu)[0], Math.sqrt(6 / 5), 1e-7);
});

test('effective weights alias params when there is no pruning or sharing', () => {
  const net = new Network(parseArchitecture('5-2-1'));
  assert.equal(net.effective, net.params);
  net.setMask(new Uint8Array(15).fill(1));
  assert.notEqual(net.effective, net.params);
  net.setMask(null);
  assert.equal(net.effective, net.params);
});

// ------------------------------------------------------------------ forward-pass fast path

/** Reference forward pass: the plain definition, one neuron at a time. */
function referenceForward(net, input) {
  let prev = Array.from(input);
  return net.layout.map((l) => {
    const out = [];
    for (let o = 0; o < l.outSize; o++) {
      let s = l.bOffset >= 0 ? net.effective[l.bOffset + o] : 0;
      for (let i = 0; i < l.inSize; i++) s += net.effective[l.wOffset + o * l.inSize + i] * prev[i];
      out.push({ z: s, a: activate(l.act, s) });
    }
    prev = out.map((x) => x.a);
    return out;
  });
}

test('forward(): the wide-tanh fast path is bit-identical to the plain definition', async () => {
  const { SPLIT_TANH_MIN_WIDTH } = await import('../src/nn/network.js');
  const rng = new Rng(11);
  const w = SPLIT_TANH_MIN_WIDTH;
  for (const spec of [`5-${w - 1}-1`, `5-${w}-1`, `5-${w + 1}-${w}-1`, '5-64-32-1', '5-16-8-1']) {
    for (const hidden of ['tanh', 'relu']) {
      const net = initializeNetwork(new Network(parseArchitecture(spec, { hidden })), new Rng(rng.int(0, 1e6)));
      assert.equal(net.layout[0].splitTanh, hidden === 'tanh' && net.layout[0].outSize >= w);
      // Prune some slots too, so the effective-weight path is covered.
      if (spec === '5-64-32-1') net.setMask(Array.from({ length: net.totalParams }, (_, i) => (i % 7 === 3 ? 0 : 1)));
      for (let k = 0; k < 40; k++) {
        const x = Float64Array.from({ length: 5 }, () => rng.range(-1, 1));
        const ref = referenceForward(net, x);
        net.forward(x);
        ref.forEach((layer, l) => layer.forEach(({ z, a }, o) => {
          assert.ok(Object.is(net.z[l][o], z), `${spec}/${hidden} z[${l}][${o}]`);
          assert.ok(Object.is(net.a[l][o], a), `${spec}/${hidden} a[${l}][${o}]`);
        }));
      }
    }
  }
});
