// Graph view of a network for the inspector: neurons, connections and biases, each tied to its
// parameter slot, plus manual editing that respects pruning and sharing.
//
// Editing a slot writes its REPRESENTATIVE value (shared[slot]), so every slot tied to it changes
// too; pruned slots cannot be edited (they are not parameters). The trainable count never changes.

import { FEATURES } from '../game/perception.js';

/**
 * @param {import('./network.js').Network} net
 * @returns {{ layers: { label: string, neurons: object[] }[], edges: object[] }}
 *   neurons: { id, layer, index, label, activation?, bias: slotInfo|null }   (layer 0 = inputs)
 *   edges:   { layer, from, to, slot, value, pruned, sharedWith, gene }      (layer = target layer, 1-based)
 */
export function networkGraph(net) {
  const inputNames = FEATURES.filter((_, i) => net.featureMask[i]).map((f) => f.key);
  const layers = [{
    label: 'Inputs',
    neurons: inputNames.map((name, i) => ({ id: `0:${i}`, layer: 0, index: i, label: name, activation: null, bias: null })),
  }];
  const edges = [];
  net.layout.forEach((l, li) => {
    const last = li === net.layout.length - 1;
    layers.push({
      label: last ? 'Output' : `Hidden ${li + 1}`,
      neurons: Array.from({ length: l.outSize }, (_, o) => ({
        id: `${li + 1}:${o}`, layer: li + 1, index: o, label: last ? 'flap' : `h${li + 1}.${o}`, activation: l.activation,
        bias: l.bOffset >= 0 ? slotInfo(net, l.bOffset + o) : null,
      })),
    });
    for (let o = 0; o < l.outSize; o++) {
      for (let i = 0; i < l.inSize; i++) {
        const slot = l.wOffset + o * l.inSize + i;
        edges.push({ layer: li + 1, from: i, to: o, ...slotInfo(net, slot) });
      }
    }
  });
  return { layers, edges };
}

/** Active slots per representative (cached per network instance; sharing is fixed while inspecting). */
const groupCache = new WeakMap();
function groupSizes(net) {
  let sizes = groupCache.get(net);
  if (!sizes || sizes.shared !== net.shared || sizes.mask !== net.mask) {
    const counts = new Int32Array(net.totalParams);
    for (let i = 0; i < net.totalParams; i++) if (!(net.mask && !net.mask[i])) counts[net.shared ? net.shared[i] : i]++;
    sizes = { counts, shared: net.shared, mask: net.mask };
    groupCache.set(net, sizes);
  }
  return sizes.counts;
}

/** Value and status of one parameter slot. sharedWith = other active slots tied to the same value. */
export function slotInfo(net, slot) {
  const pruned = Boolean(net.mask && !net.mask[slot]);
  const rep = net.shared ? net.shared[slot] : slot;
  const sharedWith = pruned ? 0 : groupSizes(net)[rep] - 1;
  return { slot, value: net.effective[slot], pruned, representative: rep, sharedWith, gene: net.slotToGene[slot] };
}

/**
 * Set the value a slot uses. Shared slots change their representative (and so every tied slot).
 * @returns {{ slot: number, representative: number, from: number, to: number, affectedSlots: number }}
 */
export function setSlotValue(net, slot, value) {
  if (!(slot >= 0 && slot < net.totalParams)) throw new RangeError(`slot ${slot} out of range`);
  if (net.mask && !net.mask[slot]) throw new Error('This connection is pruned: it is not a parameter and cannot be edited.');
  if (!Number.isFinite(value)) throw new Error('Value must be a finite number.');
  const rep = net.shared ? net.shared[slot] : slot;
  const from = net.params[rep];
  net.params[rep] = value; // stored as float32, like every parameter
  net.updateEffective();
  return { slot, representative: rep, from, to: net.params[rep], affectedSlots: groupSizes(net)[rep] };
}

/**
 * Activations of every layer for one input vector: { inputs, layers: [{ z, a }] } (copies).
 * The decision is z of the output neuron > 0.
 */
export function traceForward(net, input) {
  net.forward(input);
  return {
    inputs: Array.from(input),
    layers: net.layout.map((_, l) => ({ z: Array.from(net.z[l]), a: Array.from(net.a[l]) })),
    flap: net.z[net.layout.length - 1][0] > 0,
  };
}
