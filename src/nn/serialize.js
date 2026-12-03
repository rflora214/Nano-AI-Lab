// Model serialization (JSON). Lossless: Float32 values survive a JSON round trip exactly,
// because every float32 is exactly representable as a double and JSON prints doubles in
// shortest round-trip form.

import { Network, architectureToString, normalizeArchitecture } from './network.js';

export const MODEL_FORMAT = 'nano-ai-lab/model';
export const MODEL_VERSION = 1;

/** Plain-object form of a model. `metadata` is free-form (training history, benchmarks, ...). */
export function serializeModel(net, metadata = {}) {
  return {
    format: MODEL_FORMAT,
    version: MODEL_VERSION,
    architecture: net.architecture,
    architectureString: architectureToString(net.architecture),
    featureMask: [...net.featureMask],
    params: Array.from(net.params),
    mask: net.mask ? Array.from(net.mask) : null,
    shared: net.shared ? Array.from(net.shared) : null,
    counts: net.counts(),
    metadata,
  };
}

export function deserializeModel(obj) {
  if (!obj || obj.format !== MODEL_FORMAT) throw new Error('Not a Nano AI Lab model (missing or wrong "format")');
  if (obj.version !== MODEL_VERSION) throw new Error(`Unsupported model version ${obj.version}`);
  if (!Array.isArray(obj.params) || !obj.params.every((v) => typeof v === 'number' && Number.isFinite(v))) {
    throw new Error('Model params must be an array of finite numbers');
  }
  const net = new Network(normalizeArchitecture(obj.architecture), {
    params: obj.params,
    mask: obj.mask,
    shared: obj.shared,
    featureMask: obj.featureMask,
  });
  return { net, metadata: obj.metadata ?? {} };
}

export function modelToJSON(net, metadata = {}, space = 0) {
  return JSON.stringify(serializeModel(net, metadata), null, space);
}

export function modelFromJSON(text) {
  return deserializeModel(JSON.parse(text));
}

/** Actual size in bytes of the serialized JSON model (UTF-8). */
export function serializedByteSize(net, metadata = {}) {
  return new TextEncoder().encode(modelToJSON(net, metadata)).length;
}

/** Raw parameter payload: trainable values at 4 bytes each (Float32), excluding structure. */
export function parameterBytes(net, bytesPerParam = 4) {
  return net.trainableCount * bytesPerParam;
}
