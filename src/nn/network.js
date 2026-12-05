// Feedforward neural network implemented from scratch.
//
// PARAMETER LAYOUT
//   All parameters live in one flat Float32Array `params`. For each layer, in order:
//     weights: outSize x inSize, row-major by output neuron (w[o * inSize + i])
//     biases:  outSize (only if the layer has biases)
//
// PRUNING AND SHARING
//   mask[i]   = 0 removes slot i (its effective value is 0 and it is not trainable).
//   shared[i] = index of the slot whose value slot i uses. A representative r has shared[r] = r.
//   effective[i] = mask[i] ? params[shared[i]] : 0     <- what the forward pass uses
//
// PARAMETER COUNTS
//   total      every slot defined by the architecture (weights + biases)
//   trainable  free values: unmasked representatives (= genome length = what training searches)
//   nonzero    trainable parameters whose value is not 0
//   Model byte size is reported separately (serialize.js); quantization changes bytes, not counts.
//
// DECISION RULE (disclosed)
//   The bird flaps iff the pre-activation of the single output neuron is > 0.
//   For a sigmoid output this is exactly "output > 0.5".

import { getActivation, activate } from './activations.js';
import { FEATURE_COUNT } from '../core/config.js';

// ---------------------------------------------------------------- architecture

/**
 * Parse "5-64-32-1" into an architecture.
 * @param {string} spec
 * @param {{ hidden?: string, output?: string, bias?: boolean }} [opts]
 */
export function parseArchitecture(spec, { hidden = 'tanh', output = 'sigmoid', bias = true } = {}) {
  const sizes = String(spec).split('-').map((s) => Number(s.trim()));
  if (sizes.length < 2 || sizes.some((n) => !Number.isInteger(n) || n < 1)) {
    throw new Error(`Invalid architecture "${spec}": expected sizes like 5-8-1`);
  }
  return normalizeArchitecture({
    inputSize: sizes[0],
    layers: sizes.slice(1).map((size, i, arr) => ({ size, activation: i === arr.length - 1 ? output : hidden, bias })),
  });
}

export function normalizeArchitecture(arch) {
  if (!arch || !Number.isInteger(arch.inputSize) || arch.inputSize < 0) throw new Error('architecture.inputSize must be an integer >= 0');
  if (!Array.isArray(arch.layers) || arch.layers.length === 0) throw new Error('architecture.layers must be a non-empty array');
  return {
    inputSize: arch.inputSize,
    layers: arch.layers.map((l, i) => {
      if (!Number.isInteger(l.size) || l.size < 1) throw new Error(`layer ${i}: size must be a positive integer`);
      getActivation(l.activation);
      return { size: l.size, activation: l.activation, bias: l.bias !== false };
    }),
  };
}

export function architectureToString(arch) {
  return [arch.inputSize, ...arch.layers.map((l) => l.size)].join('-');
}

/** Total parameter slots of an architecture (weights + biases). */
export function countParameters(arch) {
  let n = 0;
  let inSize = arch.inputSize;
  for (const l of arch.layers) {
    n += inSize * l.size + (l.bias === false ? 0 : l.size);
    inSize = l.size;
  }
  return n;
}

/** The architectures listed in the specification (hidden: tanh, output: sigmoid, with biases). */
export const PRESET_ARCHITECTURES = Object.freeze([
  { id: 'baseline', name: 'Baseline', spec: '5-64-32-1' },
  { id: 'small', name: 'Small', spec: '5-16-8-1' },
  { id: 'micro', name: 'Micro', spec: '5-8-1' },
  { id: 'nano', name: 'Nano', spec: '5-4-1' },
  { id: 'ultraNano', name: 'Ultra-Nano', spec: '5-2-1' },
  { id: 'minimal', name: 'Minimal', spec: '5-1' },
]);

export function presetArchitecture(id) {
  const p = PRESET_ARCHITECTURES.find((a) => a.id === id);
  if (!p) throw new Error(`Unknown preset architecture "${id}"`);
  return parseArchitecture(p.spec);
}

// ---------------------------------------------------------------- network

/** Tanh layers at least this wide apply the activation in a separate loop (see forward()). */
export const SPLIT_TANH_MIN_WIDTH = 8;

/**
 * One wide tanh layer: all sums first, then Math.tanh in its own tight loop. Same arithmetic,
 * same order as the fused loop in forward(), so results are bit-identical; about 20% faster for
 * the 5-64-32-1 baseline in V8. Kept out of forward() so forward() stays small enough to inline
 * into decide(), which keeps tiny networks as fast as before.
 */
function wideTanhLayer(w, prev, z, a, inSize, outSize, wOffset, bOffset) {
  for (let o = 0; o < outSize; o++) {
    let s = bOffset >= 0 ? w[bOffset + o] : 0;
    const row = wOffset + o * inSize;
    for (let i = 0; i < inSize; i++) s += w[row + i] * prev[i];
    z[o] = s;
  }
  for (let o = 0; o < outSize; o++) a[o] = Math.tanh(z[o]);
}

function toMask(mask, n) {
  if (!mask) return null;
  if (mask.length !== n) throw new Error(`mask length ${mask.length} != ${n}`);
  return Uint8Array.from(mask, (v) => (v ? 1 : 0));
}

/** Every slot must point to a representative (shared[r] === r) with the same mask state. */
function validateSharing(shared, mask, n) {
  if (!shared) return;
  if (shared.length !== n) throw new Error(`shared length ${shared.length} != ${n}`);
  for (let i = 0; i < n; i++) {
    const r = shared[i];
    if (!(r >= 0 && r < n) || shared[r] !== r) throw new Error(`shared[${i}] must point to a representative slot`);
    if (mask && mask[i] !== mask[r]) throw new Error(`slot ${i} and its representative ${r} must have the same mask state`);
  }
}

function defaultFeatureMask(inputSize) {
  if (inputSize === FEATURE_COUNT) return new Array(FEATURE_COUNT).fill(true);
  throw new Error(`A network with ${inputSize} inputs needs an explicit featureMask selecting ${inputSize} of ${FEATURE_COUNT} features`);
}

export class Network {
  /**
   * @param {object} architecture see normalizeArchitecture
   * @param {{ params?: ArrayLike<number>, mask?: ArrayLike<number>|null, shared?: ArrayLike<number>|null,
   *           featureMask?: boolean[] }} [options]
   */
  constructor(architecture, options = {}) {
    this.architecture = normalizeArchitecture(architecture);
    const arch = this.architecture;

    this.featureMask = options.featureMask ? [...options.featureMask] : defaultFeatureMask(arch.inputSize);
    if (this.featureMask.length !== FEATURE_COUNT || this.featureMask.filter(Boolean).length !== arch.inputSize) {
      throw new Error(`featureMask must enable exactly ${arch.inputSize} of ${FEATURE_COUNT} features`);
    }

    this.layout = [];
    let offset = 0;
    let inSize = arch.inputSize;
    for (const l of arch.layers) {
      const wOffset = offset;
      offset += inSize * l.size;
      const bOffset = l.bias ? offset : -1;
      if (l.bias) offset += l.size;
      const act = getActivation(l.activation).code;
      const splitTanh = act === 1 && l.size >= SPLIT_TANH_MIN_WIDTH; // see forward()
      this.layout.push({ inSize, outSize: l.size, wOffset, bOffset, act, activation: l.activation, splitTanh });
      inSize = l.size;
    }
    this.totalParams = offset;
    this.outputSize = inSize;

    this.params = new Float32Array(this.totalParams);
    if (options.params) {
      if (options.params.length !== this.totalParams) throw new Error(`params length ${options.params.length} != ${this.totalParams}`);
      this.params.set(options.params);
    }
    this.mask = toMask(options.mask, this.totalParams);
    this.shared = options.shared ? Int32Array.from(options.shared) : null;
    validateSharing(this.shared, this.mask, this.totalParams);

    // Activation buffers (float64) for forward and backward passes.
    this.z = this.layout.map((l) => new Float64Array(l.outSize));
    this.a = this.layout.map((l) => new Float64Array(l.outSize));
    this.refresh();
  }

  /** Recompute derived structures after changing mask / shared. */
  refresh() {
    const n = this.totalParams;
    const free = [];
    const slotToGene = new Int32Array(n).fill(-1);
    for (let i = 0; i < n; i++) {
      if (this.mask && !this.mask[i]) continue;
      const r = this.shared ? this.shared[i] : i;
      if (r === i) free.push(i);
    }
    this.freeIndices = Int32Array.from(free);
    const geneOf = new Map(free.map((slot, k) => [slot, k]));
    for (let i = 0; i < n; i++) {
      if (this.mask && !this.mask[i]) continue;
      slotToGene[i] = geneOf.get(this.shared ? this.shared[i] : i);
    }
    this.slotToGene = slotToGene;
    // Without pruning or sharing, effective weights are the params themselves (no copy).
    this.effective = this.mask || this.shared ? new Float32Array(n) : this.params;
    this.updateEffective();
  }

  /** Recompute effective weights after changing params. */
  updateEffective() {
    if (this.effective === this.params) return;
    const { params, effective, slotToGene, freeIndices } = this;
    for (let i = 0; i < this.totalParams; i++) {
      const k = slotToGene[i];
      effective[i] = k < 0 ? 0 : params[freeIndices[k]];
    }
  }

  /** Set the pruning mask (null = nothing pruned). Validated before it is applied. */
  setMask(mask) {
    const next = toMask(mask, this.totalParams);
    validateSharing(this.shared, next, this.totalParams);
    this.mask = next;
    this.refresh();
  }

  /** Set parameter sharing (null = none). Validated before it is applied. */
  setSharing(shared) {
    const next = shared ? Int32Array.from(shared) : null;
    validateSharing(next, this.mask, this.totalParams);
    this.shared = next;
    this.refresh();
  }

  get trainableCount() {
    return this.freeIndices.length;
  }

  /** Trainable parameter values (length = trainableCount). */
  getGenome(out = new Float32Array(this.freeIndices.length)) {
    for (let k = 0; k < this.freeIndices.length; k++) out[k] = this.params[this.freeIndices[k]];
    return out;
  }

  setGenome(genome) {
    if (genome.length !== this.freeIndices.length) throw new Error(`genome length ${genome.length} != ${this.freeIndices.length}`);
    for (let k = 0; k < this.freeIndices.length; k++) this.params[this.freeIndices[k]] = genome[k];
    this.updateEffective();
  }

  /**
   * Forward propagation. Returns the output activations (a view into an internal buffer).
   * @param {ArrayLike<number>} input length = architecture.inputSize
   */
  forward(input) {
    // z[o] = bias[o] + sum_i w[o][i] * prev[i] (i ascending), a[o] = f(z[o]). Both paths do exactly
    // this arithmetic in this order, so results are bit-identical between them.
    const w = this.effective;
    let prev = input;
    for (let l = 0; l < this.layout.length; l++) {
      const { inSize, outSize, wOffset, bOffset, act, splitTanh } = this.layout[l];
      const z = this.z[l];
      const a = this.a[l];
      if (splitTanh) {
        wideTanhLayer(w, prev, z, a, inSize, outSize, wOffset, bOffset);
      } else {
        for (let o = 0; o < outSize; o++) {
          let s = bOffset >= 0 ? w[bOffset + o] : 0;
          const row = wOffset + o * inSize;
          for (let i = 0; i < inSize; i++) s += w[row + i] * prev[i];
          z[o] = s;
          a[o] = activate(act, s);
        }
      }
      prev = a;
    }
    return prev;
  }

  /** Flap decision: output pre-activation > 0 (see header). */
  decide(input) {
    this.forward(input);
    return this.z[this.layout.length - 1][0] > 0;
  }

  /** Parameter counts (see header for definitions). */
  counts() {
    let nonzero = 0;
    for (const slot of this.freeIndices) if (this.params[slot] !== 0) nonzero++;
    let pruned = 0;
    let sharedSlots = 0;
    for (let i = 0; i < this.totalParams; i++) {
      if (this.mask && !this.mask[i]) pruned++;
      else if (this.shared && this.shared[i] !== i) sharedSlots++;
    }
    return { total: this.totalParams, trainable: this.freeIndices.length, nonzero, pruned, sharedSlots };
  }

  /**
   * Estimated arithmetic per forward pass, counting only unpruned slots:
   *   multiplies = active weights, adds = active weights + active biases, activations = neurons.
   * (Shared weights are still counted per connection; factoring them out is not assumed.)
   */
  opCount() {
    let multiplies = 0;
    let adds = 0;
    let activations = 0;
    for (const l of this.layout) {
      for (let i = l.wOffset; i < l.wOffset + l.inSize * l.outSize; i++) {
        if (!this.mask || this.mask[i]) multiplies++;
      }
      if (l.bOffset >= 0) for (let i = l.bOffset; i < l.bOffset + l.outSize; i++) if (!this.mask || this.mask[i]) adds++;
      activations += l.outSize;
    }
    adds += multiplies;
    return { multiplies, adds, activations, total: multiplies + adds + activations };
  }

  /** Which layer / role a parameter slot belongs to (for inspectors and pruning). */
  describeSlot(i) {
    for (let l = 0; l < this.layout.length; l++) {
      const { inSize, outSize, wOffset, bOffset } = this.layout[l];
      if (i >= wOffset && i < wOffset + inSize * outSize) {
        const k = i - wOffset;
        return { layer: l, kind: 'weight', to: Math.floor(k / inSize), from: k % inSize };
      }
      if (bOffset >= 0 && i >= bOffset && i < bOffset + outSize) return { layer: l, kind: 'bias', to: i - bOffset };
    }
    throw new RangeError(`slot ${i} out of range`);
  }

  clone() {
    return new Network(this.architecture, {
      params: this.params,
      mask: this.mask,
      shared: this.shared,
      featureMask: this.featureMask,
    });
  }
}

// ---------------------------------------------------------------- initialization

/**
 * Per-slot initialization half-range. Weights: Xavier/Glorot uniform sqrt(6 / (in + out)) for
 * saturating activations, He uniform sqrt(6 / in) for ReLU-family. Biases use the same range as
 * the layer's weights (non-zero biases give evolution more initial behavioral diversity).
 */
export function initScales(net) {
  const scales = new Float32Array(net.totalParams);
  for (const l of net.layout) {
    const relu = l.activation === 'relu' || l.activation === 'leakyRelu';
    const fanIn = Math.max(1, l.inSize);
    const s = relu ? Math.sqrt(6 / fanIn) : Math.sqrt(6 / (fanIn + l.outSize));
    scales.fill(s, l.wOffset, l.wOffset + l.inSize * l.outSize);
    if (l.bOffset >= 0) scales.fill(s, l.bOffset, l.bOffset + l.outSize);
  }
  return scales;
}

/** Random genome for `net` (deterministic for a given rng state). */
export function randomGenome(net, rng, scales = initScales(net)) {
  const g = new Float32Array(net.trainableCount);
  for (let k = 0; k < g.length; k++) {
    const s = scales[net.freeIndices[k]];
    g[k] = rng.range(-s, s);
  }
  return g;
}

export function initializeNetwork(net, rng) {
  net.setGenome(randomGenome(net, rng));
  return net;
}
