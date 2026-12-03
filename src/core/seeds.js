// Disjoint seed ranges for training, validation and final testing.
//
// A model never sees a validation or test seed during training, and test seeds are used only
// for final reporting. Ranges never overlap, so "unseen" is guaranteed by construction.

export const SEED_RANGES = Object.freeze({
  training: Object.freeze({ start: 0, size: 10000 }),
  validation: Object.freeze({ start: 10000, size: 10000 }),
  test: Object.freeze({ start: 20000, size: 1000000 }),
});

function take(range, offset, count) {
  const out = new Array(count);
  for (let i = 0; i < count; i++) out[i] = range.start + ((offset + i) % range.size);
  return out;
}

/** Training seeds for one generation: a fresh window per generation, cycling through the range. */
export function trainingSeeds(generation, count) {
  return take(SEED_RANGES.training, generation * count, count);
}

export function validationSeeds(count, offset = 0) {
  return take(SEED_RANGES.validation, offset, count);
}

export function testSeeds(count, offset = 0) {
  return take(SEED_RANGES.test, offset, count);
}

export function seedSplit(seed) {
  for (const [name, r] of Object.entries(SEED_RANGES)) {
    if (seed >= r.start && seed < r.start + r.size) return name;
  }
  return 'other';
}
