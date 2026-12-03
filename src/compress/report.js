// Before / after measurements for compression.
//
// Every model is measured the same way: the same game config, the same episode cap and the
// same unseen TEST seeds. Parameter counts, bytes, operations and latency are reported as
// separate quantities:
//   counts.total      every slot the architecture defines
//   counts.trainable  values training can change (the real parameter count)
//   counts.nonzero    trainable values that are not 0
//   bytes.json        the JSON model file (structure + float32 values as text)
//   bytes.binary      the compact binary encoding under the model's quantization scheme
//   bytes.payload     the packed trainable values (+ scales) only
// Quantization changes bytes only; it never changes any parameter count.

import { neuralAgent } from '../eval/agents.js';
import { evaluateAgent } from '../eval/evaluator.js';
import { serializedByteSize } from '../nn/serialize.js';
import { encodeBinary } from './binary.js';
import { payloadBytes, geneTensors } from './quantize.js';
import { architectureToString } from '../nn/network.js';
import { selectFeatures } from './distill.js';

/**
 * Median time of one decision in microseconds, over `states` (full feature vectors).
 * Measured on the thread that calls it; values depend on the machine and its load.
 */
export function measureLatency(net, states, { repeats = 5, minDecisions = 20000 } = {}) {
  if (!states.length) return null;
  const inputs = states.map((s) => selectFeatures(s, net.featureMask));
  const n = Math.max(minDecisions, inputs.length);
  let sink = 0;
  for (let i = 0; i < Math.min(n, 2000); i++) sink += net.decide(inputs[i % inputs.length]) ? 1 : 0; // warm-up
  const times = [];
  for (let r = 0; r < repeats; r++) {
    const t0 = performance.now();
    for (let i = 0; i < n; i++) sink += net.decide(inputs[i % inputs.length]) ? 1 : 0;
    times.push(((performance.now() - t0) * 1000) / n);
  }
  times.sort((a, b) => a - b);
  return { microseconds: times[Math.floor(times.length / 2)], decisions: n, repeats, sink };
}

/**
 * Full measurement of one model.
 * @param {{ config: object, seeds: number[], cap: number, scoreTarget?: number,
 *           scheme?: string, latencyStates?: Float64Array[] }} options
 */
export function measureModel(net, { config, seeds, cap, scoreTarget, scheme = 'float32', latencyStates = [] }) {
  const evaluation = evaluateAgent(neuralAgent(net), config, seeds, { maxScore: cap, scoreTarget });
  const s = evaluation.score;
  const latency = measureLatency(net, latencyStates);
  return {
    architecture: architectureToString(net.architecture),
    featureMask: [...net.featureMask],
    counts: net.counts(),
    ops: net.opCount(),
    scheme,
    bytes: {
      json: serializedByteSize(net),
      binary: encodeBinary(net, scheme).length,
      payload: payloadBytes(net.trainableCount, scheme, geneTensors(net).length),
    },
    latencyUs: latency ? latency.microseconds : null,
    score: {
      mean: s.mean, median: s.median, std: s.std, min: s.min, max: s.max, n: s.n,
      ci95: s.ci95Bootstrap,
    },
    successRate: evaluation.successRate,
    scoreTarget: evaluation.scoreTarget,
    survivalSteps: evaluation.survivalSteps.mean,
    episodeCap: evaluation.episodeCap,
    seeds: { first: seeds[0], count: seeds.length },
    scores: evaluation.episodes.map((e) => e.score), // one per seed, in seed order (for paired comparisons)
  };
}

const ratio = (a, b) => (b > 0 ? a / b : null);

/** Retention and compression ratios of `after` relative to `before`. */
export function compareMeasurements(before, after) {
  return {
    retention: ratio(after.score.mean, before.score.mean), // performance kept (1 = same mean score)
    passes95: before.score.mean > 0 ? after.score.mean >= 0.95 * before.score.mean : null,
    trainableRatio: ratio(before.counts.trainable, after.counts.trainable), // x fewer trainable parameters
    totalRatio: ratio(before.counts.total, after.counts.total),
    binaryRatio: ratio(before.bytes.binary, after.bytes.binary), // x smaller binary file
    jsonRatio: ratio(before.bytes.json, after.bytes.json),
    opsRatio: ratio(before.ops.total, after.ops.total),
    latencyRatio: before.latencyUs && after.latencyUs ? before.latencyUs / after.latencyUs : null,
    parametersRemoved: before.counts.trainable - after.counts.trainable,
  };
}
