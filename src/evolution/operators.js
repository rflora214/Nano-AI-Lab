// Genetic operators on genomes (Float32Array of trainable parameter values).
// All randomness comes from the passed Rng, so the whole search is reproducible.

/** Tournament selection: best of k uniformly drawn individuals (ties -> lower index). */
export function tournamentSelect(rng, fitness, k) {
  let best = rng.int(0, fitness.length);
  for (let i = 1; i < k; i++) {
    const c = rng.int(0, fitness.length);
    if (fitness[c] > fitness[best] || (fitness[c] === fitness[best] && c < best)) best = c;
  }
  return best;
}

export const CROSSOVER_TYPES = Object.freeze(['uniform', 'blend', 'onePoint']);

/**
 * Crossover, writing into `child` (which starts as a copy of parent A).
 *   uniform:  each gene from A or B with probability 1/2
 *   blend:    BLX-0.25: gene = a + u * (b - a), u ~ U(-0.25, 1.25)
 *   onePoint: genes after a random cut point come from B
 */
export function crossover(rng, child, a, b, type = 'uniform') {
  const n = child.length;
  switch (type) {
    case 'uniform':
      for (let i = 0; i < n; i++) child[i] = rng.float() < 0.5 ? a[i] : b[i];
      break;
    case 'blend':
      for (let i = 0; i < n; i++) child[i] = a[i] + rng.range(-0.25, 1.25) * (b[i] - a[i]);
      break;
    case 'onePoint': {
      const cut = rng.int(0, n + 1);
      for (let i = 0; i < n; i++) child[i] = i < cut ? a[i] : b[i];
      break;
    }
    default:
      throw new Error(`Unknown crossover type "${type}"`);
  }
  return child;
}

/**
 * Gaussian mutation: each gene, with probability `rate`, gets + sigma * N(0, 1).
 * At least one gene is mutated, so tiny genomes (1-2 parameters) still explore.
 * Values are clamped to [-limit, limit] when limit > 0.
 * @returns {number} number of mutated genes
 */
export function mutate(rng, genome, { rate, sigma, limit = 0 }) {
  const n = genome.length;
  if (n === 0) return 0;
  let mutated = 0;
  for (let i = 0; i < n; i++) {
    if (rng.float() < rate) {
      genome[i] += sigma * rng.normal();
      mutated++;
    }
  }
  if (mutated === 0) {
    const i = rng.int(0, n);
    genome[i] += sigma * rng.normal();
    mutated = 1;
  }
  if (limit > 0) {
    for (let i = 0; i < n; i++) {
      if (genome[i] > limit) genome[i] = limit;
      else if (genome[i] < -limit) genome[i] = -limit;
    }
  }
  return mutated;
}
