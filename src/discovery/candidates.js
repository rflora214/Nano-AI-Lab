// Candidate architectures for autonomous discovery, grouped into levels by trainable parameter
// count (largest first).
//
//   preset       the specification's architectures below the baseline: 5-16-8-1 (241),
//                5-8-1 (57), 5-4-1 (29), 5-2-1 (15), 5-1 (6). All five inputs, tanh hidden
//                layers, sigmoid output, biases.
//   perceptron   the "experimental 1-5 parameter" family: a single output neuron reading k
//                inputs, with or without a bias. p trainable parameters can be spent as
//                p inputs without a bias, or p - 1 inputs with a bias. Every subset of the five
//                features is a separate candidate, so the search, not a human, decides which
//                inputs a tiny network should read.
//   custom       any extra architecture specs (all five inputs).
//
// Counts are taken from the constructed network (trainableCount), never assumed.

import { FEATURE_COUNT } from '../core/config.js';
import { FEATURES } from '../game/perception.js';
import { Network, parseArchitecture, PRESET_ARCHITECTURES } from '../nn/network.js';

export const DEFAULT_PRESETS = Object.freeze(['small', 'micro', 'nano', 'ultraNano', 'minimal']);

const maskString = (mask) => mask.map((v) => (v ? '1' : '0')).join('');

/** All feature masks with exactly k features enabled, in a fixed order (11000 before 10100 ...). */
export function featureSubsets(k) {
  const out = [];
  for (let bits = (1 << FEATURE_COUNT) - 1; bits >= 0; bits--) {
    const mask = Array.from({ length: FEATURE_COUNT }, (_, i) => Boolean(bits & (1 << (FEATURE_COUNT - 1 - i))));
    if (mask.filter(Boolean).length === k) out.push(mask);
  }
  return out;
}

/** Network template of a candidate (random-free: all parameters 0). */
export function candidateTemplate(c) {
  const arch = parseArchitecture(c.spec, { hidden: c.hiddenActivation ?? 'tanh', output: 'sigmoid', bias: c.bias });
  return new Network(arch, { featureMask: c.featureMask });
}

function makeCandidate({ family, spec, featureMask, bias, hiddenActivation }) {
  const c = { family, spec, featureMask: [...featureMask], bias, hiddenActivation };
  const net = candidateTemplate(c);
  const features = FEATURES.filter((_, i) => featureMask[i]).map((f) => f.key);
  return {
    ...c,
    id: `${spec}${bias ? '' : '-nobias'}@${maskString(featureMask)}`,
    params: net.trainableCount,
    label: family === 'perceptron'
      ? `${spec}${bias ? ' + bias' : ', no bias'} · ${features.join(', ')}`
      : `${spec}${bias ? '' : ', no bias'}`,
    features,
  };
}

/**
 * @param {{ presets?: string[], perceptronMaxParams?: number, perceptronMinParams?: number,
 *           custom?: string[], hiddenActivation?: string, excludeParams?: number }} [options]
 *   excludeParams drops candidates with at least this many parameters (the baseline's count).
 * @returns {{ params: number, candidates: object[] }[]} levels, largest parameter count first
 */
export function candidateLadder({
  presets = DEFAULT_PRESETS, perceptronMaxParams = 5, perceptronMinParams = 1, custom = [], hiddenActivation = 'tanh',
  excludeParams = Infinity,
} = {}) {
  const all = [];
  const full = new Array(FEATURE_COUNT).fill(true);
  for (const id of presets) {
    const p = PRESET_ARCHITECTURES.find((a) => a.id === id);
    if (!p) throw new Error(`Unknown preset architecture "${id}"`);
    all.push(makeCandidate({ family: 'preset', spec: p.spec, featureMask: full, bias: true, hiddenActivation }));
  }
  for (const spec of custom) {
    parseArchitecture(spec); // validates
    if (Number(String(spec).split('-')[0]) !== FEATURE_COUNT) throw new Error(`custom architecture ${spec} must have ${FEATURE_COUNT} inputs`);
    all.push(makeCandidate({ family: 'custom', spec: String(spec).trim(), featureMask: full, bias: true, hiddenActivation }));
  }
  const lo = Math.max(1, perceptronMinParams);
  const hi = Math.min(FEATURE_COUNT + 1, perceptronMaxParams);
  for (let p = hi; p >= lo; p--) {
    // p inputs, no bias
    if (p <= FEATURE_COUNT) {
      for (const mask of featureSubsets(p)) all.push(makeCandidate({ family: 'perceptron', spec: `${p}-1`, featureMask: mask, bias: false, hiddenActivation }));
    }
    // p - 1 inputs + bias
    if (p - 1 >= 1) {
      for (const mask of featureSubsets(p - 1)) all.push(makeCandidate({ family: 'perceptron', spec: `${p - 1}-1`, featureMask: mask, bias: true, hiddenActivation }));
    }
  }

  const seen = new Set();
  const levels = new Map();
  for (const c of all) {
    if (seen.has(c.id) || c.params >= excludeParams) continue;
    seen.add(c.id);
    if (!levels.has(c.params)) levels.set(c.params, []);
    levels.get(c.params).push(c);
  }
  return [...levels.entries()].sort((a, b) => b[0] - a[0]).map(([params, candidates]) => ({ params, candidates }));
}
