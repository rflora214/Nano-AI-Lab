import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createConfig, applyDifficulty } from '../src/core/config.js';
import { Rng } from '../src/core/rng.js';
import { Network, parseArchitecture, initializeNetwork } from '../src/nn/network.js';
import { serializeModel } from '../src/nn/serialize.js';
import { neuralAgent, ruleBasedAgent } from '../src/eval/agents.js';
import { evaluateAgent } from '../src/eval/evaluator.js';
import {
  toFloat16Bits, fromFloat16Bits, quantizeGenome, quantizeNetwork, packCodes, unpackCodes, payloadBytes, QUANT_SCHEMES,
} from '../src/compress/quantize.js';
import { encodeBinary, decodeBinary, canonicalSharing } from '../src/compress/binary.js';
import { magnitudePrune, neuronPrune, removeInput, compactDead, restructure } from '../src/compress/prune.js';
import { shareWeights, kmeans1d } from '../src/compress/share.js';
import { distill, collectStates, distillationSeeds, fitStudent, agreement } from '../src/compress/distill.js';
import { runCompressionJob, layerReducedSpec } from '../src/compress/jobs.js';
import { InProcessPool } from '../src/workers/pool.js';

const easy = applyDifficulty(createConfig(), 'easy');

function randomNet(spec, seed = 1, options = {}) {
  return initializeNetwork(new Network(parseArchitecture(spec), options), new Rng(seed, 'test'));
}

function sameOutputs(a, b, inputsA, inputsB = inputsA) {
  inputsA.forEach((x, j) => {
    a.forward(x);
    b.forward(inputsB[j]);
    assert.equal(a.z.at(-1)[0], b.z.at(-1)[0]);
  });
}

function randomInputs(n, size, seed = 3) {
  const rng = new Rng(seed, 'inputs');
  return Array.from({ length: n }, () => Float64Array.from({ length: size }, () => rng.range(-1, 1)));
}

/**
 * Hand-built teacher (5-4-1): hidden neuron 0 encodes the rule "flap when the bird is within
 * ~24 px of the lower gap edge"; the other neurons are weak noise.
 */
function teacher() {
  const net = new Network(parseArchitecture('5-4-1'));
  const p = new Float32Array(net.totalParams);
  const rng = new Rng(9, 'teacher');
  for (let i = 0; i < p.length; i++) p[i] = rng.range(-0.05, 0.05);
  const [h, o] = net.layout;
  p[h.wOffset + 0 * 5 + 4] = -40; // neuron 0 <- gapBottomDy
  p[h.bOffset + 0] = 40 * (24 / 540);
  p[o.wOffset + 0] = 6;
  p[o.bOffset] = 0;
  net.params.set(p);
  net.updateEffective();
  return net;
}

// ---------------------------------------------------------------- float16 / quantization

test('float16 conversion: exact values, rounding to nearest even, error bound', () => {
  assert.equal(toFloat16Bits(1), 0x3c00);
  assert.equal(toFloat16Bits(-2), 0xc000);
  assert.equal(toFloat16Bits(65504), 0x7bff);
  assert.equal(toFloat16Bits(70000), 0x7c00); // overflow -> Inf
  assert.equal(toFloat16Bits(2 ** -24), 0x0001); // smallest subnormal
  assert.equal(toFloat16Bits(0.1), 0x2e66);
  assert.equal(fromFloat16Bits(0x3555), 0.333251953125);
  // 1 + 2^-11 is exactly halfway between 1 and 1 + 2^-10: ties to even (1).
  assert.equal(toFloat16Bits(1 + 2 ** -11), 0x3c00);
  assert.equal(toFloat16Bits(1 + 3 * 2 ** -11), 0x3c02);
  const rng = new Rng(5, 'f16');
  for (let i = 0; i < 2000; i++) {
    const v = rng.range(-8, 8);
    const back = fromFloat16Bits(toFloat16Bits(v));
    assert.ok(Math.abs(back - v) <= Math.abs(v) * 2 ** -11 + 2 ** -25, `${v} -> ${back}`);
  }
});

test('integer quantization: per-tensor error bound, levels, counts unchanged', () => {
  const net = randomNet('5-8-4-1');
  for (const id of ['int8', 'int4', 'int2']) {
    const q = quantizeGenome(net, id);
    const { qmax } = QUANT_SCHEMES[id];
    assert.equal(q.scales.length, q.tensors.length);
    const genome = net.getGenome();
    q.tensors.forEach((t, j) => {
      for (const k of t.genes) {
        assert.ok(Math.abs(q.codes[k]) <= qmax);
        assert.ok(Math.abs(q.dequantized[k] - genome[k]) <= q.scales[j] / 2 + 1e-6, id);
      }
    });
    const { net: qnet } = quantizeNetwork(net, id);
    assert.deepEqual(qnet.counts().total, net.counts().total);
    assert.equal(qnet.trainableCount, net.trainableCount, 'quantization never removes parameters');
  }
  const ternary = quantizeGenome(net, 'int2');
  assert.ok([...ternary.codes].every((c) => c === -1 || c === 0 || c === 1));
  assert.equal(quantizeGenome(net, 'float32').maxAbsError, 0);
});

test('code packing round trip, including negative codes and odd counts', () => {
  const net = randomNet('5-3-1', 2);
  for (const id of ['float16', 'int8', 'int4', 'int2']) {
    const q = quantizeGenome(net, id);
    const bytes = packCodes(q);
    assert.equal(bytes.length, Math.ceil((q.codes.length * QUANT_SCHEMES[id].bits) / 8));
    assert.deepEqual(Array.from(unpackCodes(bytes, id, q.codes.length)), Array.from(q.codes), id);
  }
  assert.equal(payloadBytes(22, 'int4', 4), 11 + 16);
  assert.equal(payloadBytes(22, 'float32', 4), 88);
});

test('binary format: round trip for every scheme, with pruning and sharing; sizes shrink', () => {
  const base = randomNet('5-6-3-1', 4);
  const pruned = magnitudePrune(base, { fraction: 0.4 });
  const sharedNet = shareWeights(pruned, { clusters: 5 }).net;
  const inputs = randomInputs(50, 5);
  for (const net of [base, pruned, sharedNet]) {
    const sizes = {};
    for (const id of Object.keys(QUANT_SCHEMES)) {
      const bytes = encodeBinary(net, id);
      sizes[id] = bytes.length;
      const { net: decoded, scheme } = decodeBinary(bytes);
      assert.equal(scheme, id);
      assert.equal(decoded.trainableCount, net.trainableCount);
      assert.deepEqual(decoded.counts().total, net.counts().total);
      const expected = quantizeNetwork(canonicalSharing(net), id).net;
      assert.deepEqual(Array.from(decoded.effective), Array.from(expected.effective), id);
      sameOutputs(decoded, expected, inputs);
    }
    assert.ok(sizes.float32 > sizes.float16 && sizes.int8 < sizes.float32 && sizes.int4 <= sizes.int8 && sizes.int2 <= sizes.int4, JSON.stringify(sizes));
    if (net !== sharedNet) assert.ok(sizes.float16 > sizes.int8, 'with many values per tensor, INT8 beats Float16');
  }
  // Exact size of an unpruned, unshared float32 model: 8-byte head + 4 bytes per layer + flags + values.
  assert.equal(encodeBinary(base, 'float32').length, 8 + 4 * 3 + 1 + 4 * base.trainableCount);
  // float32 binary is lossless.
  const exact = decodeBinary(encodeBinary(base, 'float32')).net;
  assert.deepEqual(Array.from(exact.params), Array.from(base.params));
  assert.throws(() => decodeBinary(new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8])));
});

// ---------------------------------------------------------------- pruning

test('magnitude pruning masks the smallest weights and reduces trainable, not total, counts', () => {
  const net = randomNet('5-8-1', 6);
  const weights = 5 * 8 + 8;
  const pruned = magnitudePrune(net, { fraction: 0.5 });
  const c = pruned.counts();
  assert.equal(c.total, net.counts().total);
  assert.equal(c.pruned, Math.floor(0.5 * weights));
  assert.equal(c.trainable, net.trainableCount - c.pruned);
  const kept = [];
  const removed = [];
  for (let i = 0; i < net.totalParams; i++) {
    if (net.describeSlot(i).kind !== 'weight') continue;
    (pruned.mask[i] ? kept : removed).push(Math.abs(net.params[i]));
    if (!pruned.mask[i]) assert.equal(pruned.effective[i], 0);
  }
  assert.ok(Math.max(...removed) <= Math.min(...kept));
  assert.throws(() => magnitudePrune(net, { fraction: 1 }));
  assert.throws(() => magnitudePrune(shareWeights(net, { clusters: 3 }).net, { fraction: 0.1 }), /sharing/);
});

test('restructure keeping everything is the identity; removing a zero-weight input changes nothing', () => {
  const net = randomNet('5-6-3-1', 7);
  const same = restructure(net, {});
  const inputs = randomInputs(40, 5);
  sameOutputs(net, same, inputs);

  // Zero every weight leaving input 2, then remove it.
  const p = Float32Array.from(net.params);
  for (let o = 0; o < 6; o++) p[o * 5 + 2] = 0;
  const z = new Network(net.architecture, { params: p });
  const smaller = removeInput(z, 2);
  assert.equal(smaller.architecture.inputSize, 4);
  assert.deepEqual(smaller.featureMask, [true, true, false, true, true]);
  sameOutputs(z, smaller, inputs, inputs.map((x) => Float64Array.from([x[0], x[1], x[3], x[4]])));
});

test('compactDead removes neurons and inputs that cannot affect the output, exactly', () => {
  const net = randomNet('5-6-3-1', 8);
  const mask = new Uint8Array(net.totalParams).fill(1);
  const [l0, l1] = net.layout;
  for (let o = 0; o < 3; o++) mask[l1.wOffset + o * 6 + 4] = 0; // hidden-1 neuron 4: no outgoing weights
  for (let o = 0; o < 6; o++) mask[l0.wOffset + o * 5 + 0] = 0; // input 0: no outgoing weights
  const masked = new Network(net.architecture, { params: net.params, mask });
  const compact = compactDead(masked);
  assert.equal(compact.architecture.inputSize, 4);
  assert.equal(compact.layout[0].outSize, 5);
  assert.ok(compact.totalParams < masked.totalParams);
  const inputs = randomInputs(60, 5);
  sameOutputs(masked, compact, inputs, inputs.map((x) => x.slice(1)));
});

test('neuron pruning shrinks hidden layers and keeps at least one neuron', () => {
  const net = randomNet('5-8-4-1', 9);
  const inputs = randomInputs(100, 5);
  const { net: small } = neuronPrune(net, { fraction: 0.5, inputs });
  assert.equal(small.layout[0].outSize, 4);
  assert.equal(small.layout[1].outSize, 2);
  const { net: tiny } = neuronPrune(randomNet('5-2-1', 1), { fraction: 0.9, inputs });
  assert.equal(tiny.layout[0].outSize, 1);
});

// ---------------------------------------------------------------- sharing

test('k-means and weight sharing: trainable count = clusters (+ biases); ties survive training', () => {
  const { centroids, assignment } = kmeans1d([0, 0.1, 5, 5.2, 10], 3);
  assert.deepEqual(Array.from(assignment), [0, 0, 1, 1, 2]);
  assert.equal(centroids.length, 3);

  const net = randomNet('5-8-1', 10);
  const biases = 8 + 1;
  const { net: s } = shareWeights(net, { clusters: 4 });
  assert.equal(s.trainableCount, 4 + biases);
  const { net: all } = shareWeights(net, { clusters: 4, includeBiases: true });
  assert.equal(all.trainableCount, 4);
  const { net: perLayer } = shareWeights(net, { clusters: 3, scope: 'layer' });
  assert.equal(perLayer.trainableCount, 3 * 2 + biases);

  // Fine-tuning moves shared values together.
  const data = collectStates({ policyNet: teacher(), labelNet: teacher(), config: easy, seeds: distillationSeeds(0, 2), maxStates: 300 });
  const tuned = s.clone();
  fitStudent(tuned, data, { epochs: 2 });
  for (let i = 0; i < tuned.totalParams; i++) {
    assert.equal(tuned.effective[i], tuned.effective[tuned.shared[i]]);
  }
  assert.notDeepEqual(Array.from(tuned.getGenome()), Array.from(s.getGenome()));
});

// ---------------------------------------------------------------- distillation

test('the hand-built teacher plays well, and distillation transfers it to a smaller student', () => {
  const cfg = easy;
  const t = teacher();
  const seeds = [20000, 20001, 20002, 20003, 20004];
  const teacherScore = evaluateAgent(neuralAgent(t), cfg, seeds, { maxScore: 30 }).score.mean;
  assert.ok(teacherScore >= 25, `teacher ${teacherScore}`);

  const student = randomNet('5-2-1', 3);
  const r = distill(t, student, { config: cfg, episodes: 4, maxStates: 4000, stride: 1, epochs: 40, learningRate: 0.02, daggerRounds: 1, daggerEpochs: 10 });
  assert.equal(r.log.length, 2);
  assert.ok(r.agreement > 0.97, `agreement ${r.agreement}`);
  const studentScore = evaluateAgent(neuralAgent(student), cfg, seeds, { maxScore: 30 }).score.mean;
  assert.ok(studentScore >= 0.8 * teacherScore, `student ${studentScore} vs teacher ${teacherScore}`);
  assert.equal(agreement(student, { features: [], logits: [] }), null);
});

test('distillation seeds come from disjoint windows of the training range', () => {
  const a = distillationSeeds(0, 500);
  const b = distillationSeeds(1, 500);
  assert.ok(a.every((s) => s >= 5000 && s < 10000));
  assert.equal(new Set([...a, ...b]).size, 1000);
  assert.throws(() => distillationSeeds(0, 501));
});

// ---------------------------------------------------------------- jobs

const jobBase = () => ({
  model: serializeModel(teacher(), { gameConfig: easy }),
  cap: 15,
  options: { evalEpisodes: 8, dataEpisodes: 3, maxStates: 1500, epochs: 8, finetuneEpochs: 3, validationEpisodes: 4 },
});

test('every compression method runs and reports honest before/after numbers', () => {
  const cases = [
    ['quantize', { scheme: 'int8' }],
    ['quantize', { scheme: 'int2' }],
    ['magnitudePrune', { fraction: 0.8 }],
    ['neuronPrune', { fraction: 0.5 }],
    ['share', { clusters: 3 }],
    ['distill', { architecture: '5-2-1' }],
    ['layerReduction', {}],
    ['inputElimination', { tolerance: 0.05 }],
  ];
  for (const [method, options] of cases) {
    const job = jobBase();
    job.method = method;
    job.options = { ...job.options, ...options };
    const progress = [];
    const r = runCompressionJob(job, (p) => progress.push(p));
    assert.ok(progress.length > 0, method);
    assert.equal(r.before.score.n, 8, method);
    assert.equal(r.after.seeds.first, r.before.seeds.first, `${method}: same test seeds`);
    assert.ok(r.before.score.mean > 0, method);
    assert.equal(typeof r.comparison.retention, 'number', method);
    assert.equal(r.model.metadata.compression.method, method);
    if (method === 'quantize') {
      assert.equal(r.after.counts.trainable, r.before.counts.trainable, 'quantization keeps parameter counts');
      assert.equal(r.after.counts.total, r.before.counts.total);
      assert.ok(r.after.bytes.binary < r.before.bytes.binary);
      assert.equal(r.after.scheme, options.scheme);
      assert.equal(r.comparison.parametersRemoved, 0);
    } else if (method !== 'inputElimination') {
      assert.ok(r.after.counts.trainable < r.before.counts.trainable, `${method} removes parameters`);
    }
  }
});

test('compression jobs are deterministic (apart from timing)', () => {
  const job = { ...jobBase(), method: 'magnitudePrune', options: { ...jobBase().options, fraction: 0.6 } };
  const a = runCompressionJob(job);
  const b = runCompressionJob(job);
  assert.deepEqual(a.model.params, b.model.params);
  assert.deepEqual(a.after.score, b.after.score);
});

test('layer reduction drops the last hidden layer; bad inputs are rejected', () => {
  assert.equal(layerReducedSpec(randomNet('5-64-32-1')), '5-64-1');
  assert.equal(layerReducedSpec(randomNet('5-4-1')), '5-1');
  assert.throws(() => layerReducedSpec(randomNet('5-1')), /no hidden layer/);
  assert.throws(() => runCompressionJob({ ...jobBase(), method: 'nope' }), /Unknown/);
  assert.throws(() => runCompressionJob({ ...jobBase(), method: 'distill', options: { architecture: '4-2-1' } }), /5 inputs/);
  assert.throws(() => runCompressionJob({ ...jobBase(), cap: 0, method: 'quantize' }), /cap/);
});

test('compress task through the pool reports progress', async () => {
  const pool = new InProcessPool();
  const seen = [];
  const r = await pool.run('compress', { ...jobBase(), method: 'quantize', options: { ...jobBase().options, scheme: 'float16' } }, [], { onProgress: (p) => seen.push(p.stage) });
  assert.ok(seen.includes('evaluate'));
  assert.equal(r.after.scheme, 'float16');
  // The rule-based agent is a sanity reference for the teacher's environment.
  assert.ok(evaluateAgent(ruleBasedAgent(), easy, [20000], { maxScore: 15 }).score.mean === 15);
});

test('balanced recipes oversample the teacher flap states; recipe selection is validated', async () => {
  const { balancedIndices, RECIPES } = await import('../src/compress/distill.js');
  const dataset = { features: Array.from({ length: 100 }, () => new Float64Array(5)), logits: Array.from({ length: 100 }, (_, i) => (i < 5 ? 1 : -1)) };
  const idx = balancedIndices(dataset, 0.25);
  const flaps = idx.filter((i) => dataset.logits[i] > 0).length;
  assert.ok(Math.abs(flaps / idx.length - 0.25) < 0.02, `${flaps}/${idx.length}`);
  assert.equal(balancedIndices(dataset, 0).length, 100);
  assert.equal(Object.keys(RECIPES).length, 4);

  const job = { ...jobBase(), method: 'magnitudePrune', options: { ...jobBase().options, fraction: 0.5 } };
  const auto = runCompressionJob(job);
  assert.ok(['none', ...Object.keys(RECIPES)].includes(auto.details.recipe));
  assert.ok(auto.log.some((l) => /Validation means/.test(l.message)));
  const fixed = runCompressionJob({ ...job, options: { ...job.options, recipe: 'logit' } });
  // A fixed recipe still competes with "no fine-tuning" on validation seeds.
  assert.ok(['none', 'logit'].includes(fixed.details.recipe));
  assert.ok(fixed.log.some((l) => /logit matching/.test(l.message) && !/soft labels/.test(l.message)));
  assert.throws(() => runCompressionJob({ ...job, options: { ...job.options, recipe: 'nope' } }), /recipe/);
});
