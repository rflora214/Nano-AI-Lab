// Compact binary model format, used to measure the ACTUAL serialized size of a model under a
// quantization scheme. It round-trips: decodeBinary(encodeBinary(net, s)) computes exactly what
// quantizeNetwork(net, s) computes.
//
// Layout (little-endian):
//   "NANO"                     4 bytes  magic
//   version                    u8       1
//   scheme code                u8       see QUANT_SCHEMES
//   feature mask               u8       bit f set = perception feature f is an input
//   layer count                u8
//   per layer                  u16 size, u8 activation code, u8 bias flag
//   flags                      u8       bit 0: pruning mask present, bit 1: sharing present
//   [mask bitmap]              ceil(totalSlots / 8) bytes, bit set = slot active
//   [gene index per active slot]  u16 each (sharing only)
//   [tensor count + scales]    u16 + float32 each (integer schemes only)
//   values                     one per trainable parameter, packed at the scheme's bit width

import { Network, normalizeArchitecture } from '../nn/network.js';
import { ACTIVATIONS } from '../nn/activations.js';
import { FEATURE_COUNT } from '../core/config.js';
import { getScheme, schemeByCode, quantizeGenome, packCodes, unpackCodes, geneTensors, fromFloat16Bits } from './quantize.js';

const MAGIC = [0x4e, 0x41, 0x4e, 0x4f]; // "NANO"
const VERSION = 1;

/**
 * Same network with every sharing group represented by its lowest-index slot, so the gene
 * order is the order in which groups first appear. Behavior is unchanged.
 */
export function canonicalSharing(net) {
  if (!net.shared) return net;
  const n = net.totalParams;
  const repOfGene = new Map();
  const shared = new Int32Array(n);
  const params = Float32Array.from(net.params);
  for (let i = 0; i < n; i++) {
    const g = net.slotToGene[i];
    if (g < 0) {
      shared[i] = i;
      params[i] = 0;
      continue;
    }
    if (!repOfGene.has(g)) repOfGene.set(g, i);
    shared[i] = repOfGene.get(g);
    params[i] = net.effective[i];
  }
  return new Network(net.architecture, { params, mask: net.mask, shared, featureMask: net.featureMask });
}

export function encodeBinary(input, schemeId = 'float32') {
  const scheme = getScheme(schemeId);
  const net = canonicalSharing(input);
  const q = quantizeGenome(net, scheme.id);
  if (net.trainableCount > 0xffff) throw new Error('binary format supports at most 65,535 trainable parameters');
  const layers = net.architecture.layers;
  if (layers.length > 0xff) throw new Error('too many layers');

  const parts = [];
  const head = new Uint8Array(8 + 4 * layers.length);
  const hv = new DataView(head.buffer);
  head.set(MAGIC, 0);
  head[4] = VERSION;
  head[5] = scheme.code;
  head[6] = net.featureMask.reduce((bits, on, f) => bits | (on ? 1 << f : 0), 0);
  head[7] = layers.length;
  layers.forEach((l, j) => {
    if (l.size > 0xffff) throw new Error('layer too large');
    hv.setUint16(8 + 4 * j, l.size, true);
    head[10 + 4 * j] = ACTIVATIONS[l.activation].code;
    head[11 + 4 * j] = l.bias ? 1 : 0;
  });
  parts.push(head);
  parts.push(Uint8Array.of((net.mask ? 1 : 0) | (net.shared ? 2 : 0)));

  if (net.mask) {
    const bitmap = new Uint8Array(Math.ceil(net.totalParams / 8));
    for (let i = 0; i < net.totalParams; i++) if (net.mask[i]) bitmap[i >> 3] |= 1 << (i & 7);
    parts.push(bitmap);
  }
  if (net.shared) {
    const genes = [];
    for (let i = 0; i < net.totalParams; i++) if (net.slotToGene[i] >= 0) genes.push(net.slotToGene[i]);
    const buf = new Uint8Array(genes.length * 2);
    const view = new DataView(buf.buffer);
    genes.forEach((g, j) => view.setUint16(j * 2, g, true));
    parts.push(buf);
  }
  if (scheme.kind === 'int') {
    const buf = new Uint8Array(2 + 4 * q.scales.length);
    const view = new DataView(buf.buffer);
    view.setUint16(0, q.scales.length, true);
    q.scales.forEach((s, j) => view.setFloat32(2 + 4 * j, s, true));
    parts.push(buf);
  }
  parts.push(packCodes(q));

  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let offset = 0;
  for (const p of parts) {
    out.set(p, offset);
    offset += p.length;
  }
  return out;
}

export function decodeBinary(bytes) {
  if (!MAGIC.every((b, i) => bytes[i] === b)) throw new Error('Not a Nano AI Lab binary model');
  if (bytes[4] !== VERSION) throw new Error(`Unsupported binary model version ${bytes[4]}`);
  const scheme = schemeByCode(bytes[5]);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const featureMask = Array.from({ length: FEATURE_COUNT }, (_, f) => Boolean(bytes[6] & (1 << f)));
  const layerCount = bytes[7];
  const codeToName = new Map(Object.entries(ACTIVATIONS).map(([name, a]) => [a.code, name]));
  const layers = Array.from({ length: layerCount }, (_, j) => ({
    size: view.getUint16(8 + 4 * j, true),
    activation: codeToName.get(bytes[10 + 4 * j]),
    bias: bytes[11 + 4 * j] === 1,
  }));
  let offset = 8 + 4 * layerCount;
  const flags = bytes[offset++];
  const header = { architecture: { inputSize: featureMask.filter(Boolean).length, layers }, featureMask };

  const probe = new Network(normalizeArchitecture(header.architecture), { featureMask });
  const n = probe.totalParams;
  let mask = null;
  if (flags & 1) {
    mask = new Uint8Array(n);
    for (let i = 0; i < n; i++) mask[i] = (bytes[offset + (i >> 3)] >> (i & 7)) & 1;
    offset += Math.ceil(n / 8);
  }
  let shared = null;
  if (flags & 2) {
    shared = new Int32Array(n);
    const firstSlot = new Map();
    for (let i = 0; i < n; i++) {
      if (mask && !mask[i]) {
        shared[i] = i;
        continue;
      }
      const g = view.getUint16(offset, true);
      offset += 2;
      if (!firstSlot.has(g)) firstSlot.set(g, i);
      shared[i] = firstSlot.get(g);
    }
  }
  const net = new Network(probe.architecture, { mask, shared, featureMask: header.featureMask });
  const count = net.trainableCount;

  let scales = [];
  if (scheme.kind === 'int') {
    const t = view.getUint16(offset, true);
    offset += 2;
    for (let j = 0; j < t; j++) scales.push(view.getFloat32(offset + 4 * j, true));
    offset += 4 * t;
  }
  const genome = new Float32Array(count);
  if (scheme.id === 'float32') {
    for (let k = 0; k < count; k++) genome[k] = view.getFloat32(offset + 4 * k, true);
  } else {
    const codes = unpackCodes(bytes.subarray(offset), scheme.id, count);
    if (scheme.id === 'float16') {
      for (let k = 0; k < count; k++) genome[k] = fromFloat16Bits(codes[k]);
    } else {
      geneTensors(net).forEach((t, j) => {
        for (const k of t.genes) genome[k] = Math.fround(codes[k] * scales[j]);
      });
    }
  }
  net.setGenome(genome);
  return { net, scheme: scheme.id };
}
