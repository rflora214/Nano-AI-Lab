// Quantization: store each trainable parameter in fewer bits.
//
// Quantization changes how many BYTES a model needs, never how many PARAMETERS it has. Every
// report built on this module keeps the parameter counts unchanged and states the bytes
// separately.
//
// Schemes:
//   float32  4 bytes per value, lossless (reference)
//   float16  IEEE 754 half precision, round to nearest even
//   int8     symmetric linear, one float32 scale per tensor, q in [-127, 127]
//   int4     symmetric linear, q in [-7, 7]                         (experimental)
//   int2     symmetric linear, q in [-1, 1], i.e. ternary weights  (experimental)
//
// A "tensor" is one layer's weights or one layer's biases. Only trainable values (one per
// gene) are stored; pruned slots are 0 and shared slots reuse their gene's value.

export const QUANT_SCHEMES = Object.freeze({
  float32: { id: 'float32', label: 'Float32', bits: 32, kind: 'float', code: 0 },
  float16: { id: 'float16', label: 'Float16', bits: 16, kind: 'float', code: 1 },
  int8: { id: 'int8', label: 'INT8', bits: 8, kind: 'int', qmax: 127, code: 2 },
  int4: { id: 'int4', label: 'INT4 (experimental)', bits: 4, kind: 'int', qmax: 7, code: 3 },
  int2: { id: 'int2', label: 'INT2 ternary (experimental)', bits: 2, kind: 'int', qmax: 1, code: 4 },
});

export function getScheme(id) {
  const s = QUANT_SCHEMES[id];
  if (!s) throw new Error(`Unknown quantization scheme "${id}"`);
  return s;
}

export function schemeByCode(code) {
  const s = Object.values(QUANT_SCHEMES).find((x) => x.code === code);
  if (!s) throw new Error(`Unknown quantization scheme code ${code}`);
  return s;
}

// ---------------------------------------------------------------- float16

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

/** IEEE 754 binary16 bits of `value` (rounded to float32 first), round to nearest even. */
export function toFloat16Bits(value) {
  f32[0] = value;
  const x = u32[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = (x >>> 23) & 0xff;
  let mant = x & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0); // Inf / NaN
  const e = exp - 127 + 15;
  if (e >= 0x1f) return sign | 0x7c00; // overflow -> Inf
  if (e <= 0) {
    // Subnormal half (or zero).
    if (e < -10) return sign;
    mant |= 0x800000;
    const shift = 14 - e;
    let half = mant >>> shift;
    const rem = mant & ((1 << shift) - 1);
    const halfway = 1 << (shift - 1);
    if (rem > halfway || (rem === halfway && (half & 1))) half++;
    return sign | half;
  }
  let half = (e << 10) | (mant >>> 13);
  const rem = mant & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && (half & 1))) half++; // a carry correctly bumps the exponent
  return sign | half;
}

export function fromFloat16Bits(h) {
  const sign = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const m = h & 0x3ff;
  if (e === 0) return sign * m * 2 ** -24;
  if (e === 31) return m ? NaN : sign * Infinity;
  return sign * (1 + m / 1024) * 2 ** (e - 15);
}

// ---------------------------------------------------------------- tensors

/**
 * Group the network's genes into tensors (layer x weights/biases), in gene order.
 * @returns {{ layer: number, kind: 'weight'|'bias', genes: number[] }[]}
 */
export function geneTensors(net) {
  const byKey = new Map();
  for (let k = 0; k < net.freeIndices.length; k++) {
    const { layer, kind } = net.describeSlot(net.freeIndices[k]);
    const key = `${layer}:${kind}`;
    if (!byKey.has(key)) byKey.set(key, { layer, kind, genes: [] });
    byKey.get(key).genes.push(k);
  }
  return [...byKey.values()];
}

const roundHalfAway = (x) => (x < 0 ? -Math.round(-x) : Math.round(x));

/**
 * Quantize a genome. Returns the integer codes / half bits, the per-tensor scales and the
 * dequantized genome (the values the quantized model actually computes with).
 */
export function quantizeGenome(net, schemeId) {
  const scheme = getScheme(schemeId);
  const genome = net.getGenome();
  const n = genome.length;
  const dequantized = new Float32Array(n);
  const codes = new Int32Array(n);
  const tensors = geneTensors(net);
  const scales = [];
  if (scheme.id === 'float32') {
    dequantized.set(genome);
  } else if (scheme.id === 'float16') {
    for (let k = 0; k < n; k++) {
      codes[k] = toFloat16Bits(genome[k]);
      dequantized[k] = fromFloat16Bits(codes[k]);
    }
  } else {
    for (const t of tensors) {
      let maxAbs = 0;
      for (const k of t.genes) maxAbs = Math.max(maxAbs, Math.abs(genome[k]));
      const scale = maxAbs > 0 ? Math.fround(maxAbs / scheme.qmax) : 1;
      scales.push(scale);
      for (const k of t.genes) {
        // "+ 0" turns -0 into +0, so values decoded from the packed codes match exactly.
        const q = Math.max(-scheme.qmax, Math.min(scheme.qmax, roundHalfAway(genome[k] / scale))) + 0;
        codes[k] = q;
        dequantized[k] = Math.fround(q * scale);
      }
    }
  }
  let maxAbsError = 0;
  let sumAbsError = 0;
  for (let k = 0; k < n; k++) {
    const e = Math.abs(dequantized[k] - genome[k]);
    maxAbsError = Math.max(maxAbsError, e);
    sumAbsError += e;
  }
  return {
    scheme: scheme.id,
    codes,
    scales,
    tensors,
    dequantized,
    maxAbsError,
    meanAbsError: n ? sumAbsError / n : 0,
  };
}

/** A copy of `net` whose trainable values are replaced by their quantized values. */
export function quantizeNetwork(net, schemeId) {
  const q = quantizeGenome(net, schemeId);
  const out = net.clone();
  out.setGenome(q.dequantized);
  return { net: out, quantization: q };
}

// ---------------------------------------------------------------- packing

/** Bytes of the packed values plus the float32 scales (no structure). */
export function payloadBytes(trainable, schemeId, tensorCount) {
  const s = getScheme(schemeId);
  return Math.ceil((trainable * s.bits) / 8) + (s.kind === 'int' ? 4 * tensorCount : 0);
}

/** Pack codes into bytes (little-endian, two's complement for ints, LSB-first bit packing). */
export function packCodes(q) {
  const s = getScheme(q.scheme);
  const n = q.codes.length;
  if (s.id === 'float32') {
    const out = new Uint8Array(n * 4);
    const view = new DataView(out.buffer);
    for (let k = 0; k < n; k++) view.setFloat32(k * 4, q.dequantized[k], true);
    return out;
  }
  if (s.id === 'float16') {
    const out = new Uint8Array(n * 2);
    const view = new DataView(out.buffer);
    for (let k = 0; k < n; k++) view.setUint16(k * 2, q.codes[k], true);
    return out;
  }
  const out = new Uint8Array(Math.ceil((n * s.bits) / 8));
  const mask = (1 << s.bits) - 1;
  for (let k = 0; k < n; k++) {
    const bits = q.codes[k] & mask;
    const pos = k * s.bits;
    // bits never straddle a byte: 8, 4 and 2 all divide 8
    out[pos >> 3] |= bits << (pos & 7);
  }
  return out;
}

/** Inverse of packCodes for integer and float16 schemes: returns codes (Int32Array). */
export function unpackCodes(bytes, schemeId, n) {
  const s = getScheme(schemeId);
  const codes = new Int32Array(n);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (s.id === 'float32') throw new Error('float32 values are read directly, not as codes');
  if (s.id === 'float16') {
    for (let k = 0; k < n; k++) codes[k] = view.getUint16(k * 2, true);
    return codes;
  }
  const mask = (1 << s.bits) - 1;
  const signBit = 1 << (s.bits - 1);
  for (let k = 0; k < n; k++) {
    const pos = k * s.bits;
    const raw = (bytes[pos >> 3] >> (pos & 7)) & mask;
    codes[k] = raw & signBit ? raw - (1 << s.bits) : raw;
  }
  return codes;
}
