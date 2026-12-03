// Deterministic pseudo-random number generation.
//
// sfc32 generator seeded through splitmix32. Only 32-bit integer arithmetic is used, so a
// given (seed, stream) produces the identical sequence in every JavaScript engine.
//
// Named streams keep independent sources of randomness from interfering: e.g. the pipe
// sequence ('pipes') never changes because some other component drew extra numbers.

function fnv1a(str) {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

function splitmix32(state) {
  let a = state | 0;
  return function next() {
    a = (a + 0x9e3779b9) | 0;
    let t = a ^ (a >>> 16);
    t = Math.imul(t, 0x21f0aaad);
    t ^= t >>> 15;
    t = Math.imul(t, 0x735a2d97);
    t ^= t >>> 15;
    return t >>> 0;
  };
}

export const MAX_SEED = 0xffffffff;

export function isValidSeed(seed) {
  return Number.isInteger(seed) && seed >= 0 && seed <= MAX_SEED;
}

export class Rng {
  /**
   * @param {number} seed   integer in [0, 2^32 - 1]
   * @param {string} stream name of an independent stream derived from the same seed
   */
  constructor(seed, stream = '') {
    if (!isValidSeed(seed)) throw new RangeError(`Invalid seed: ${seed}`);
    const sm = splitmix32((seed ^ fnv1a(stream)) >>> 0);
    this.a = sm();
    this.b = sm();
    this.c = sm();
    this.d = sm();
    for (let i = 0; i < 12; i++) this.nextUint32(); // warm-up
  }

  /** Next unsigned 32-bit integer (sfc32). */
  nextUint32() {
    let { a, b, c, d } = this;
    const t = (((a + b) | 0) + d) | 0;
    d = (d + 1) | 0;
    a = b ^ (b >>> 9);
    b = (c + (c << 3)) | 0;
    c = (c << 21) | (c >>> 11);
    c = (c + t) | 0;
    this.a = a;
    this.b = b;
    this.c = c;
    this.d = d;
    return t >>> 0;
  }

  /** Uniform float in [0, 1). */
  float() {
    return this.nextUint32() / 4294967296;
  }

  /** Uniform float in [min, max). */
  range(min, max) {
    return min + (max - min) * this.float();
  }

  /** Uniform integer in [min, maxExclusive). */
  int(min, maxExclusive) {
    return min + Math.floor(this.float() * (maxExclusive - min));
  }

  /**
   * Approximately standard-normal sample (Irwin-Hall: sum of 12 uniforms - 6).
   * Mean 0, variance 1, bounded to [-6, 6]. Uses only exact IEEE-754 additions, so unlike
   * Box-Muller (log / cos) it is bit-identical across JavaScript engines.
   */
  normal() {
    let s = 0;
    for (let i = 0; i < 12; i++) s += this.float();
    return s - 6;
  }

  /** Snapshot of the internal state (for checkpoints). */
  getState() {
    return [this.a, this.b, this.c, this.d];
  }

  setState(state) {
    [this.a, this.b, this.c, this.d] = state.map((v) => v | 0);
  }
}

/** Seed from a non-deterministic source (for "new random seed" buttons only). */
export function randomSeed() {
  if (globalThis.crypto?.getRandomValues) {
    return globalThis.crypto.getRandomValues(new Uint32Array(1))[0];
  }
  return Math.floor(Math.random() * MAX_SEED);
}
