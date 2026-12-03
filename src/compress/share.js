// Parameter sharing by weight clustering.
//
// Active weights are grouped into k clusters by value (1-D k-means, deterministic quantile
// initialization). Every weight in a cluster is tied to one shared value, the cluster centroid,
// so the trainable count becomes the number of clusters (+ biases, which stay independent unless
// includeBiases). The architecture and the total slot count do not change.

import { Network } from '../nn/network.js';

/**
 * Deterministic 1-D k-means.
 * @param {number[]} values
 * @param {number} k
 * @returns {{ centroids: number[], assignment: Int32Array }}
 */
export function kmeans1d(values, k, maxIterations = 100) {
  const n = values.length;
  if (n === 0) return { centroids: [], assignment: new Int32Array(0) };
  k = Math.max(1, Math.min(k, n));
  const sorted = [...values].sort((a, b) => a - b);
  let centroids = Array.from({ length: k }, (_, c) => sorted[Math.min(n - 1, Math.floor(((c + 0.5) * n) / k))]);
  const assignment = new Int32Array(n);
  for (let iter = 0; iter < maxIterations; iter++) {
    let changed = iter === 0;
    for (let i = 0; i < n; i++) {
      let best = 0;
      let bestD = Infinity;
      for (let c = 0; c < centroids.length; c++) {
        const d = Math.abs(values[i] - centroids[c]);
        if (d < bestD) {
          bestD = d;
          best = c;
        }
      }
      if (assignment[i] !== best) changed = true;
      assignment[i] = best;
    }
    const sums = new Float64Array(centroids.length);
    const counts = new Int32Array(centroids.length);
    for (let i = 0; i < n; i++) {
      sums[assignment[i]] += values[i];
      counts[assignment[i]]++;
    }
    centroids = centroids.map((c, j) => (counts[j] ? sums[j] / counts[j] : c));
    if (!changed) break;
  }
  // Drop empty clusters and renumber in centroid order.
  const used = [...new Set(assignment)].sort((a, b) => centroids[a] - centroids[b]);
  const remap = new Map(used.map((c, j) => [c, j]));
  return { centroids: used.map((c) => centroids[c]), assignment: assignment.map((c) => remap.get(c)) };
}

/**
 * Tie the network's active weights into `clusters` shared values.
 * @param {{ clusters: number, includeBiases?: boolean, scope?: 'global'|'layer' }} options
 *   scope 'layer' clusters each layer separately (clusters per layer).
 */
export function shareWeights(net, { clusters, includeBiases = false, scope = 'global' }) {
  if (!Number.isInteger(clusters) || clusters < 1) throw new Error('clusters must be a positive integer');
  const groups = new Map(); // group key -> slots
  for (let i = 0; i < net.totalParams; i++) {
    if (net.mask && !net.mask[i]) continue;
    const d = net.describeSlot(i);
    if (d.kind === 'bias' && !includeBiases) continue;
    const key = scope === 'layer' ? `L${d.layer}` : 'all';
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(i);
  }
  const n = net.totalParams;
  const shared = Int32Array.from({ length: n }, (_, i) => i);
  const params = Float32Array.from({ length: n }, (_, i) => net.effective[i]);
  const centroids = [];
  for (const slots of groups.values()) {
    const { centroids: c, assignment } = kmeans1d(slots.map((i) => net.effective[i]), clusters);
    const rep = new Array(c.length).fill(-1);
    slots.forEach((slot, j) => {
      const cl = assignment[j];
      if (rep[cl] < 0) {
        rep[cl] = slot; // lowest slot of the cluster (slots are in ascending order)
        params[slot] = Math.fround(c[cl]);
      }
      shared[slot] = rep[cl];
      if (slot !== rep[cl]) params[slot] = 0;
    });
    centroids.push(...c);
  }
  const out = new Network(net.architecture, { params, mask: net.mask, shared, featureMask: net.featureMask });
  return { net: out, centroids };
}
