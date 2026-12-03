import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Network, parseArchitecture, normalizeArchitecture, initializeNetwork } from '../src/nn/network.js';
import { lossAndGradient, trainSupervised } from '../src/nn/backprop.js';
import { Rng } from '../src/core/rng.js';

const THREE = [true, false, true, false, true];

function dataset(rng, n, inputSize, outputSize) {
  const inputs = [];
  const targets = [];
  for (let i = 0; i < n; i++) {
    inputs.push(Float64Array.from({ length: inputSize }, () => rng.range(-1, 1)));
    targets.push(Float64Array.from({ length: outputSize }, () => rng.float()));
  }
  return { inputs, targets };
}

/** Central-difference gradient on the genome, using the float32 values actually stored. */
function numericGradient(net, inputs, targets, loss) {
  const genome = net.getGenome();
  const g = new Float64Array(genome.length);
  const eps = 1e-3;
  for (let k = 0; k < genome.length; k++) {
    const orig = genome[k];
    const plus = Math.fround(orig + eps);
    const minus = Math.fround(orig - eps);
    genome[k] = plus;
    net.setGenome(genome);
    const lp = lossAndGradient(net, inputs, targets, loss).loss;
    genome[k] = minus;
    net.setGenome(genome);
    const lm = lossAndGradient(net, inputs, targets, loss).loss;
    genome[k] = orig;
    net.setGenome(genome);
    g[k] = (lp - lm) / (plus - minus);
  }
  return g;
}

function assertGradientsMatch(net, inputs, targets, loss) {
  const analytic = lossAndGradient(net, inputs, targets, loss).gradient;
  const numeric = numericGradient(net, inputs, targets, loss);
  assert.equal(analytic.length, net.trainableCount);
  for (let k = 0; k < analytic.length; k++) {
    const tol = 2e-4 + 1e-3 * (Math.abs(analytic[k]) + Math.abs(numeric[k]));
    assert.ok(Math.abs(analytic[k] - numeric[k]) <= tol, `gene ${k}: analytic ${analytic[k]} numeric ${numeric[k]}`);
  }
}

test('gradient check: mixed activations, multiple outputs, MSE', () => {
  const arch = normalizeArchitecture({
    inputSize: 3,
    layers: [
      { size: 4, activation: 'tanh', bias: true },
      { size: 3, activation: 'softsign', bias: true },
      { size: 2, activation: 'sigmoid', bias: true },
    ],
  });
  const net = initializeNetwork(new Network(arch, { featureMask: THREE }), new Rng(3));
  const { inputs, targets } = dataset(new Rng(4), 6, 3, 2);
  assertGradientsMatch(net, inputs, targets, 'mse');
});

test('gradient check: logit matching (loss on the output pre-activation)', () => {
  const net = initializeNetwork(new Network(parseArchitecture('5-4-3-1')), new Rng(7));
  const { inputs, targets } = dataset(new Rng(8), 8, 5, 1);
  assertGradientsMatch(net, inputs, targets.map((t) => [4 * t[0] - 2]), 'logit');
});

test('gradient check: sigmoid output with binary cross-entropy', () => {
  const net = initializeNetwork(new Network(parseArchitecture('5-4-1')), new Rng(5));
  const { inputs, targets } = dataset(new Rng(6), 8, 5, 1);
  assertGradientsMatch(net, inputs, targets, 'bce');
});

test('gradient check: leaky ReLU hidden layer without biases', () => {
  const net = initializeNetwork(new Network(parseArchitecture('5-6-1', { hidden: 'leakyRelu', bias: false })), new Rng(8));
  const { inputs, targets } = dataset(new Rng(9), 8, 5, 1);
  assertGradientsMatch(net, inputs, targets, 'bce');
});

test('gradient check with pruning and parameter sharing', () => {
  const net = initializeNetwork(new Network(parseArchitecture('5-3-1')), new Rng(10));
  const n = net.totalParams; // 15 + 3 + 3 + 1 = 22
  const mask = new Uint8Array(n).fill(1);
  mask[1] = 0;
  mask[7] = 0;
  const shared = Int32Array.from({ length: n }, (_, i) => i);
  shared[2] = 0;
  shared[3] = 0;
  shared[19] = 18; // two output weights tied
  net.setMask(mask);
  net.setSharing(shared);
  initializeNetwork(net, new Rng(11));
  assert.equal(net.trainableCount, n - 2 - 3);
  const { inputs, targets } = dataset(new Rng(12), 8, 5, 1);
  assertGradientsMatch(net, inputs, targets, 'bce');
});

test('bce requires a sigmoid output', () => {
  const net = new Network(parseArchitecture('5-1', { output: 'tanh' }));
  assert.throws(() => lossAndGradient(net, [new Float64Array(5)], [[1]], 'bce'));
});

test('supervised training learns a linearly separable rule and lowers the loss', () => {
  const rng = new Rng(21);
  const inputs = [];
  const targets = [];
  for (let i = 0; i < 400; i++) {
    const x = Float64Array.from({ length: 2 }, () => rng.range(-1, 1));
    inputs.push(x);
    targets.push([x[0] + 0.5 * x[1] > 0.1 ? 1 : 0]);
  }
  const net = initializeNetwork(new Network(parseArchitecture('2-1'), { featureMask: [true, true, false, false, false] }), new Rng(22));
  const history = trainSupervised(net, inputs, targets, { epochs: 60, learningRate: 0.05, seed: 1 });
  assert.ok(history.at(-1).loss < history[0].loss);
  let correct = 0;
  for (let i = 0; i < inputs.length; i++) if (net.decide(inputs[i]) === (targets[i][0] === 1)) correct++;
  assert.ok(correct / inputs.length > 0.95, `accuracy ${correct / inputs.length}`);
});

test('supervised training never changes pruned slots', () => {
  const net = initializeNetwork(new Network(parseArchitecture('2-1'), { featureMask: [true, true, false, false, false] }), new Rng(1));
  net.setMask([1, 0, 1]);
  const before = net.params[1];
  const inputs = [Float64Array.from([0.5, 0.5]), Float64Array.from([-0.5, 0.2])];
  trainSupervised(net, inputs, [[1], [0]], { epochs: 20, batchSize: 2 });
  assert.equal(net.params[1], before);
  assert.equal(net.effective[1], 0);
});
