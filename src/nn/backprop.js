// Backpropagation and supervised training (used for knowledge distillation in Phase 4).
//
// Gradients are computed with respect to effective weights and then folded into the genome:
// a shared parameter receives the sum of the gradients of all slots that use it; pruned slots
// receive nothing. Training therefore only ever changes trainable parameters.

import { Rng } from '../core/rng.js';
import { getActivation as activationOf } from './activations.js';

const LOSSES = new Set(['bce', 'mse', 'logit']);

/**
 * Loss of the network's current output (call net.forward first) and dL/dz of the output layer.
 *   bce: binary cross-entropy on a sigmoid output, computed from the logit for stability.
 *   mse: 0.5 * sum((a - t)^2)
 *   logit: 0.5 * sum((z - t)^2) on the output PRE-activation (logit matching, for distillation)
 * @returns {number} loss; writes dL/dz into `dzOut`
 */
export function outputLossAndDelta(net, targets, loss, dzOut) {
  const L = net.layout.length - 1;
  const z = net.z[L];
  const a = net.a[L];
  const layer = net.layout[L];
  let total = 0;
  if (loss === 'bce') {
    if (layer.activation !== 'sigmoid') throw new Error('bce loss requires a sigmoid output layer');
    for (let o = 0; o < layer.outSize; o++) {
      const t = targets[o];
      // log(1 + e^-|z|) form avoids overflow
      total += Math.max(z[o], 0) - z[o] * t + Math.log1p(Math.exp(-Math.abs(z[o])));
      dzOut[o] = a[o] - t;
    }
  } else if (loss === 'logit') {
    for (let o = 0; o < layer.outSize; o++) {
      const d = z[o] - targets[o];
      total += 0.5 * d * d;
      dzOut[o] = d;
    }
  } else if (loss === 'mse') {
    const { df } = activationOf(layer.activation);
    for (let o = 0; o < layer.outSize; o++) {
      const d = a[o] - targets[o];
      total += 0.5 * d * d;
      dzOut[o] = d * df(z[o], a[o]);
    }
  } else {
    throw new Error(`Unknown loss "${loss}"`);
  }
  return total;
}

/**
 * Backpropagate from the output-layer delta (dL/dz). Requires the forward pass for the same
 * input to have just run. Accumulates dL/d(effective slot) into `grad` (length totalParams).
 */
export function backward(net, input, dzOut, grad, scratch = makeScratch(net)) {
  const w = net.effective;
  const layers = net.layout;
  let dz = scratch.dz[layers.length - 1];
  dz.set(dzOut);
  for (let l = layers.length - 1; l >= 0; l--) {
    const { inSize, outSize, wOffset, bOffset } = layers[l];
    const prevA = l > 0 ? net.a[l - 1] : input;
    for (let o = 0; o < outSize; o++) {
      const d = dz[o];
      if (bOffset >= 0) grad[bOffset + o] += d;
      const row = wOffset + o * inSize;
      for (let i = 0; i < inSize; i++) grad[row + i] += d * prevA[i];
    }
    if (l === 0) break;
    // dL/da of the previous layer, then dL/dz through its activation.
    const prev = layers[l - 1];
    const { df } = activationOf(prev.activation);
    const dzPrev = scratch.dz[l - 1];
    for (let i = 0; i < inSize; i++) {
      let s = 0;
      for (let o = 0; o < outSize; o++) s += w[wOffset + o * inSize + i] * dz[o];
      dzPrev[i] = s * df(net.z[l - 1][i], net.a[l - 1][i]);
    }
    dz = dzPrev;
  }
}

export function makeScratch(net) {
  return { dz: net.layout.map((l) => new Float64Array(l.outSize)) };
}

/** Fold slot gradients into genome gradients (sum over shared slots, skip pruned). */
export function genomeGradient(net, grad, out = new Float64Array(net.trainableCount)) {
  out.fill(0);
  for (let i = 0; i < net.totalParams; i++) {
    const k = net.slotToGene[i];
    if (k >= 0) out[k] += grad[i];
  }
  return out;
}

/**
 * Mean loss and genome gradient over a dataset.
 * @param {ArrayLike<number>[]} inputs
 * @param {ArrayLike<number>[]} targets one target vector per input
 */
export function lossAndGradient(net, inputs, targets, loss = 'bce', indices = null) {
  if (!LOSSES.has(loss)) throw new Error(`Unknown loss "${loss}"`);
  const grad = new Float64Array(net.totalParams);
  const dz = new Float64Array(net.outputSize);
  const scratch = makeScratch(net);
  const idx = indices ?? inputs.map((_, i) => i);
  let total = 0;
  for (const j of idx) {
    net.forward(inputs[j]);
    total += outputLossAndDelta(net, targets[j], loss, dz);
    backward(net, inputs[j], dz, grad, scratch);
  }
  const n = idx.length;
  for (let i = 0; i < grad.length; i++) grad[i] /= n;
  return { loss: total / n, gradient: genomeGradient(net, grad) };
}

/**
 * Mini-batch gradient descent with Adam on the trainable parameters.
 * @returns {{ epoch: number, loss: number }[]} loss after each epoch (on the full dataset)
 */
export function trainSupervised(net, inputs, targets, options = {}) {
  const {
    epochs = 50, batchSize = 32, learningRate = 0.01, loss = 'bce', seed = 0,
    beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8, l2 = 0, onEpoch = null,
  } = options;
  const rng = new Rng(seed, 'supervised');
  const n = inputs.length;
  const genome = Float64Array.from(net.getGenome());
  const m = new Float64Array(genome.length);
  const v = new Float64Array(genome.length);
  const order = Array.from({ length: n }, (_, i) => i);
  const history = [];
  let t = 0;

  for (let epoch = 1; epoch <= epochs; epoch++) {
    for (let i = n - 1; i > 0; i--) {
      const j = rng.int(0, i + 1);
      [order[i], order[j]] = [order[j], order[i]];
    }
    for (let start = 0; start < n; start += batchSize) {
      const batch = order.slice(start, start + batchSize);
      const { gradient } = lossAndGradient(net, inputs, targets, loss, batch);
      t++;
      for (let k = 0; k < genome.length; k++) {
        const g = gradient[k] + l2 * genome[k];
        m[k] = beta1 * m[k] + (1 - beta1) * g;
        v[k] = beta2 * v[k] + (1 - beta2) * g * g;
        const mHat = m[k] / (1 - beta1 ** t);
        const vHat = v[k] / (1 - beta2 ** t);
        genome[k] -= (learningRate * mHat) / (Math.sqrt(vHat) + epsilon);
      }
      net.setGenome(genome);
    }
    const { loss: epochLoss } = lossAndGradient(net, inputs, targets, loss);
    history.push({ epoch, loss: epochLoss });
    onEpoch?.(epoch, epochLoss);
  }
  return history;
}
