// UI preferences persisted in localStorage. (Experiments and models go to IndexedDB in Phase 3+.)

import { defaultConfig, mergeConfig, validateConfig } from '../core/config.js';

const KEYS = {
  gameConfig: 'nanoai.gameConfig.v1',
  uiPrefs: 'nanoai.uiPrefs.v1',
  humanBest: 'nanoai.humanBest.v1',
};

function read(key, fallback) {
  try {
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : fallback;
  } catch {
    return fallback;
  }
}

function write(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch (err) {
    console.warn('[store] could not persist', key, err);
  }
}

/** Saved config merged over current defaults (so new settings get default values). */
export function loadGameConfig() {
  const saved = read(KEYS.gameConfig, null);
  if (!saved) return defaultConfig();
  const merged = mergeConfig(defaultConfig(), saved);
  if (validateConfig(merged).length) {
    console.warn('[store] saved game config is invalid; using defaults');
    return defaultConfig();
  }
  return merged;
}

export function saveGameConfig(config) {
  write(KEYS.gameConfig, config);
}

export function loadUiPrefs() {
  return { showSensors: true, newSeedEachGame: true, soundEnabled: true, musicEnabled: true, ...read(KEYS.uiPrefs, {}) };
}

export function saveUiPrefs(prefs) {
  write(KEYS.uiPrefs, prefs);
}

/** Human best scores are kept per difficulty + environment, since they aren't comparable. */
export function humanBestKey(config) {
  return `${config.difficulty}/${config.environment.mode}`;
}

export function loadHumanBest(config) {
  return read(KEYS.humanBest, {})[humanBestKey(config)] ?? 0;
}

export function saveHumanBest(config, score) {
  const all = read(KEYS.humanBest, {});
  all[humanBestKey(config)] = score;
  write(KEYS.humanBest, all);
}
