// Lab-wide evaluation defaults (Settings page). They seed new Benchmarking, Compression and
// Discovery forms; they never change a stored result. Seed RANGES are fixed (core/seeds.js):
// letting them move would break the guarantee that test seeds are never trained on.

import { DIFFICULTY_PRESETS } from './config.js';

const KEY = 'nanoai.labSettings.v1';

export function defaultLabSettings() {
  return {
    evalEpisodes: 100, // test episodes per agent / candidate
    cap: 200, // pipes per episode
    tolerancePct: 5, // pass rule: score >= (100 - tolerance)% of the baseline
    scoreTarget: null, // success-rate threshold in pipes (null = the cap)
    benchmarkSeedOffset: 0, // first benchmark test seed = 20,000 + offset
    difficulty: 'normal', // benchmark difficulty
    environments: ['controlled', 'dynamic'], // benchmark environments
    workers: null, // parallel workers (null = cores - 1, at most 16)
  };
}

/** @returns {string[]} problems; empty when valid */
export function validateLabSettings(s) {
  const e = [];
  const int = (v, lo, hi) => Number.isInteger(v) && v >= lo && v <= hi;
  if (!int(s.evalEpisodes, 1, 10000)) e.push('Evaluation episodes must be a whole number in 1–10,000.');
  if (!int(s.cap, 1, 100000)) e.push('Episode cap must be a whole number in 1–100,000.');
  if (!(typeof s.tolerancePct === 'number' && s.tolerancePct >= 0 && s.tolerancePct < 100)) e.push('Allowed degradation must be in 0–99%.');
  if (s.scoreTarget !== null && !int(s.scoreTarget, 1, 100000)) e.push('Score target must be a positive whole number or empty.');
  if (!int(s.benchmarkSeedOffset, 0, 900000)) e.push('Seed offset must be a whole number in 0–900,000.');
  if (!DIFFICULTY_PRESETS[s.difficulty]) e.push('Unknown difficulty.');
  if (!Array.isArray(s.environments) || !s.environments.length || s.environments.some((m) => m !== 'controlled' && m !== 'dynamic')) {
    e.push('Choose at least one environment.');
  }
  if (s.workers !== null && !int(s.workers, 1, 64)) e.push('Workers must be a whole number in 1–64, or empty for automatic.');
  return e;
}

const storage = () => (typeof localStorage !== 'undefined' ? localStorage : null);

export function loadLabSettings(store = storage()) {
  try {
    const merged = { ...defaultLabSettings(), ...JSON.parse(store?.getItem(KEY) ?? '{}') };
    return validateLabSettings(merged).length ? defaultLabSettings() : merged;
  } catch {
    return defaultLabSettings();
  }
}

export function saveLabSettings(settings, store = storage()) {
  const errors = validateLabSettings(settings);
  if (errors.length) throw new Error(errors.join(' '));
  store?.setItem(KEY, JSON.stringify(settings));
}
