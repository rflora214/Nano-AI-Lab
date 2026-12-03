// Pruning: remove weights, neurons and inputs.
//
//   magnitudePrune  masks the smallest-magnitude weights. The slots still exist in the
//                   architecture (total count unchanged), but they are no longer trainable and
//                   are fixed at 0, so the trainable and nonzero counts drop.
//   neuronPrune     physically removes the least important hidden neurons (smaller architecture).
//   removeInput     physically removes one input feature and its weights.
//   compactDead     physically removes neurons and inputs that provably cannot affect the output
//                   (every outgoing weight is 0). The result computes exactly the same function.
//
// Structural changes are only supported on networks without parameter sharing: apply sharing
// after pruning.

import { Network } from '../nn/network.js';
import { FEATURE_COUNT } from '../core/config.js';

function assertNoSharing(net, what) {
  if (net.shared) throw new Error(`${what} is not supported on a network with parameter sharing; apply sharing last`);
}

/**
 * Keep a subset of inputs and hidden neurons. Output neurons are always kept.
 * @param {Network} net
 * @param {{ keepInputs?: number[], keepHidden?: number[][] }} keep positions to keep (sorted)
 */
export function restructure(net, { keepInputs = null, keepHidden = null } = {}) {
  assertNoSharing(net, 'Restructuring');
  const L = net.layout.length;
  const inputs = keepInputs ?? Array.from({ length: net.architecture.inputSize }, (_, i) => i);
  const hidden = Array.from({ length: L - 1 }, (_, l) => keepHidden?.[l] ?? Array.from({ length: net.layout[l].outSize }, (_, i) => i));
  hidden.forEach((h, l) => {
    if (h.length < 1) throw new Error(`hidden layer ${l + 1} must keep at least one neuron`);
  });

  // Feature mask: the active features at the kept input positions.
  const active = [];
  for (let f = 0; f < FEATURE_COUNT; f++) if (net.featureMask[f]) active.push(f);
  const featureMask = new Array(FEATURE_COUNT).fill(false);
  for (const p of inputs) featureMask[active[p]] = true;

  const architecture = {
    inputSize: inputs.length,
    layers: net.architecture.layers.map((layer, l) => ({ ...layer, size: l < L - 1 ? hidden[l].length : layer.size })),
  };
  const out = new Network(architecture, { featureMask });
  const params = new Float32Array(out.totalParams);
  const mask = net.mask ? new Uint8Array(out.totalParams) : null;

  for (let l = 0; l < L; l++) {
    const src = net.layout[l];
    const dst = out.layout[l];
    const ins = l === 0 ? inputs : hidden[l - 1];
    const outs = l < L - 1 ? hidden[l] : Array.from({ length: src.outSize }, (_, i) => i);
    outs.forEach((o, oNew) => {
      ins.forEach((i, iNew) => {
        const s = src.wOffset + o * src.inSize + i;
        const d = dst.wOffset + oNew * dst.inSize + iNew;
        params[d] = net.params[s];
        if (mask) mask[d] = net.mask[s];
      });
      if (src.bOffset >= 0) {
        params[dst.bOffset + oNew] = net.params[src.bOffset + o];
        if (mask) mask[dst.bOffset + oNew] = net.mask[src.bOffset + o];
      }
    });
  }
  return new Network(architecture, { params, mask, featureMask });
}

/**
 * Mask the `fraction` of currently active weights with the smallest magnitude (biases are kept
 * unless includeBiases). Ties are broken by slot index, so the result is deterministic.
 */
export function magnitudePrune(net, { fraction, includeBiases = false }) {
  assertNoSharing(net, 'Magnitude pruning');
  if (!(fraction >= 0 && fraction < 1)) throw new Error('fraction must be in [0, 1)');
  const candidates = [];
  for (let i = 0; i < net.totalParams; i++) {
    if (net.mask && !net.mask[i]) continue;
    if (!includeBiases && net.describeSlot(i).kind === 'bias') continue;
    candidates.push(i);
  }
  const count = Math.floor(fraction * candidates.length);
  candidates.sort((a, b) => Math.abs(net.params[a]) - Math.abs(net.params[b]) || a - b);
  const mask = net.mask ? Uint8Array.from(net.mask) : new Uint8Array(net.totalParams).fill(1);
  const params = Float32Array.from(net.params);
  for (const i of candidates.slice(0, count)) {
    mask[i] = 0;
    params[i] = 0;
  }
  return new Network(net.architecture, { params, mask, featureMask: net.featureMask });
}

/** Run the network on each input and return mean |activation| per hidden neuron. */
export function meanAbsActivations(net, inputs) {
  const sums = net.layout.slice(0, -1).map((l) => new Float64Array(l.outSize));
  for (const x of inputs) {
    net.forward(x);
    sums.forEach((s, l) => {
      const a = net.a[l];
      for (let j = 0; j < s.length; j++) s[j] += Math.abs(a[j]);
    });
  }
  return sums.map((s) => s.map((v) => v / Math.max(1, inputs.length)));
}

/** Sum of |effective outgoing weight| for each neuron of hidden layer `l` (or the inputs if l = -1). */
export function outgoingWeight(net, l) {
  const next = net.layout[l + 1];
  const out = new Float64Array(next.inSize);
  for (let o = 0; o < next.outSize; o++) {
    for (let i = 0; i < next.inSize; i++) out[i] += Math.abs(net.effective[next.wOffset + o * next.inSize + i]);
  }
  return out;
}

/**
 * Importance of each hidden neuron: mean |activation| on the given inputs x total |outgoing weight|.
 * A neuron that is quiet or barely connected contributes little to the next layer.
 */
export function neuronImportance(net, inputs) {
  const act = meanAbsActivations(net, inputs);
  return act.map((a, l) => {
    const w = outgoingWeight(net, l);
    return Array.from(a, (v, j) => v * w[j]);
  });
}

/**
 * Remove the `fraction` least important neurons of every hidden layer (at least one is kept).
 * @param {ArrayLike<number>[]} inputs network input vectors used to measure activations
 */
export function neuronPrune(net, { fraction, inputs }) {
  if (!(fraction >= 0 && fraction < 1)) throw new Error('fraction must be in [0, 1)');
  if (!inputs?.length) throw new Error('neuron pruning needs input states to measure activations');
  const importance = neuronImportance(net, inputs);
  const keepHidden = importance.map((imp) => {
    const order = imp.map((v, j) => j).sort((a, b) => imp[a] - imp[b] || a - b);
    const remove = Math.min(Math.floor(fraction * imp.length), imp.length - 1);
    const removed = new Set(order.slice(0, remove));
    return imp.map((_, j) => j).filter((j) => !removed.has(j));
  });
  return { net: restructure(net, { keepHidden }), importance };
}

/** Importance of each input: mean |input value| x total |outgoing first-layer weight|. */
export function inputImportance(net, inputs) {
  const n = net.architecture.inputSize;
  const meanAbs = new Float64Array(n);
  for (const x of inputs) for (let i = 0; i < n; i++) meanAbs[i] += Math.abs(x[i]);
  const w = outgoingWeight(net, -1);
  return Array.from(meanAbs, (v, i) => (v / Math.max(1, inputs.length)) * w[i]);
}

/** Remove the input at position `position` (0-based, among the network's active inputs). */
export function removeInput(net, position) {
  const n = net.architecture.inputSize;
  if (!(position >= 0 && position < n)) throw new RangeError(`input position ${position} out of range`);
  return restructure(net, { keepInputs: Array.from({ length: n }, (_, i) => i).filter((i) => i !== position) });
}

/**
 * Remove hidden neurons and inputs whose outgoing weights are all exactly 0 (pruned or zero),
 * repeating until nothing changes. The network computes exactly the same function.
 */
export function compactDead(net) {
  let current = net;
  for (;;) {
    const L = current.layout.length;
    const keepInputs = [];
    const inW = outgoingWeight(current, -1);
    inW.forEach((w, i) => w > 0 && keepInputs.push(i));
    const keepHidden = [];
    for (let l = 0; l < L - 1; l++) {
      const w = outgoingWeight(current, l);
      let keep = [];
      w.forEach((v, j) => v > 0 && keep.push(j));
      if (!keep.length) keep = [0]; // a layer must keep one neuron; its output is ignored anyway
      keepHidden.push(keep);
    }
    const unchanged = keepInputs.length === current.architecture.inputSize && keepHidden.every((k, l) => k.length === current.layout[l].outSize);
    if (unchanged) return current;
    current = restructure(current, { keepInputs, keepHidden });
  }
}
