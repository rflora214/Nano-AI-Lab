// Game configuration: defaults, difficulty presets, merging and validation.
//
// Units: distances in world pixels, velocities in px/s, accelerations in px/s^2,
// timestep in seconds. The world is a fixed logical size; the renderer scales it.

import { isValidSeed } from './rng.js';

export const FEATURE_COUNT = 5;

/**
 * Upper bound on the steps a bird that never dies needs to score `score` pipes, for the
 * slowest pipes and widest spacing the config allows (dynamic mode included). Used so an
 * episode cap in pipes is never cut short by `limits.maxSteps`.
 */
export function stepsToReachScore(config, score) {
  const dynamic = config.environment.mode === 'dynamic' ? config.environment.dynamic : null;
  const speedMin = config.pipes.speed * (dynamic ? dynamic.speedScale[0] : 1);
  const spacingMax = config.pipes.spacing * (dynamic ? dynamic.spacingScale[1] : 1);
  const distance = config.pipes.firstPipeOffset + score * spacingMax + config.pipes.width;
  return Math.ceil(distance / (speedMin * config.physics.timestep)) + 60;
}

/** Config whose episodes end at `maxScore` pipes, with a step limit that cannot end them first. */
export function withScoreCap(config, maxScore) {
  const maxSteps = Math.max(config.limits.maxSteps, stepsToReachScore(config, maxScore));
  return mergeConfig(config, { limits: { maxScore, maxSteps } });
}

export const DIFFICULTY_PRESETS = Object.freeze({
  easy: Object.freeze({ speed: 140, gap: 180, spacing: 240, maxGapShift: 220 }),
  normal: Object.freeze({ speed: 160, gap: 150, spacing: 220, maxGapShift: 200 }),
  hard: Object.freeze({ speed: 200, gap: 125, spacing: 210, maxGapShift: 170 }),
  extreme: Object.freeze({ speed: 240, gap: 110, spacing: 200, maxGapShift: 140 }),
});

export function defaultConfig() {
  return {
    world: { width: 400, height: 600, groundHeight: 60 },
    bird: { x: 100, radius: 12 },
    physics: {
      gravity: 1800, // px/s^2, downward
      flapVelocity: -500, // px/s, vertical velocity set by a flap (negative = up)
      maxFallSpeed: 800, // px/s, terminal velocity
      timestep: 1 / 60, // s, fixed simulation step
    },
    collision: {
      pipes: true, // false = bird passes through pipes (debug / practice)
      ceilingKills: true, // false = bird is clamped at the top edge
    },
    difficulty: 'normal',
    pipes: {
      speed: DIFFICULTY_PRESETS.normal.speed, // px/s, horizontal scroll speed
      gap: DIFFICULTY_PRESETS.normal.gap, // px, vertical opening
      spacing: DIFFICULTY_PRESETS.normal.spacing, // px, leading edge to leading edge
      maxGapShift: DIFFICULTY_PRESETS.normal.maxGapShift, // px, max gap-center change between consecutive pipes (0 = unlimited)
      width: 64, // px
      margin: 60, // px, minimum distance between a gap and the ceiling / floor
      firstPipeOffset: 300, // px, distance from the bird to the first pipe
    },
    environment: {
      mode: 'controlled', // 'controlled' | 'dynamic'
      // Dynamic mode: multipliers applied to the base values above.
      // Gravity and speed are sampled once per episode; gap and spacing per pipe.
      dynamic: {
        gravityScale: [0.8, 1.2],
        speedScale: [0.85, 1.2],
        gapScale: [0.85, 1.15],
        spacingScale: [0.9, 1.2],
      },
    },
    perception: {
      // Order: birdY, birdVy, pipeDx, gapTopDy, gapBottomDy (see src/game/perception.js)
      featureMask: [true, true, true, true, true],
    },
    limits: {
      maxSteps: 60000, // episode ends after this many simulation steps (1000 s at 60 Hz)
      maxScore: 1000, // episode ends after this many pipes passed
    },
    seed: 1,
    // Wall-clock speed multiplier for real-time play. Does not affect physics results.
    gameSpeed: 1,
  };
}

function isPlainObject(v) {
  return v !== null && typeof v === 'object' && !Array.isArray(v);
}

/** Deep merge; arrays and primitives in `overrides` replace those in `base`. */
export function mergeConfig(base, overrides) {
  const out = Array.isArray(base) ? [...base] : { ...base };
  if (!overrides) return out;
  for (const [key, value] of Object.entries(overrides)) {
    if (isPlainObject(value) && isPlainObject(base[key])) out[key] = mergeConfig(base[key], value);
    else out[key] = Array.isArray(value) ? [...value] : value;
  }
  return out;
}

export function createConfig(overrides) {
  return mergeConfig(defaultConfig(), overrides);
}

export function cloneConfig(config) {
  return JSON.parse(JSON.stringify(config));
}

/** Return a copy of `config` with the pipe settings of a difficulty preset. */
export function applyDifficulty(config, name) {
  const preset = DIFFICULTY_PRESETS[name];
  if (!preset) throw new Error(`Unknown difficulty: ${name}`);
  return mergeConfig(config, { difficulty: name, pipes: { ...preset } });
}

/** Floor of the playable area (top of the ground band). */
export function floorY(config) {
  return config.world.height - config.world.groundHeight;
}

const isNum = (v) => typeof v === 'number' && Number.isFinite(v);

function checkRange(errors, name, r) {
  if (!Array.isArray(r) || r.length !== 2 || !isNum(r[0]) || !isNum(r[1]) || r[0] <= 0 || r[0] > r[1]) {
    errors.push(`environment.dynamic.${name} must be [lo, hi] with 0 < lo <= hi`);
  }
}

/** @returns {string[]} list of problems; empty when the config is valid. */
export function validateConfig(c) {
  const e = [];
  const need = (cond, msg) => {
    if (!cond) e.push(msg);
  };
  need(isNum(c.world?.width) && c.world.width > 0, 'world.width must be > 0');
  need(isNum(c.world?.height) && c.world.height > 0, 'world.height must be > 0');
  need(isNum(c.world?.groundHeight) && c.world.groundHeight >= 0 && c.world.groundHeight < c.world.height,
    'world.groundHeight must be in [0, height)');
  need(isNum(c.bird?.x) && c.bird.x > 0 && c.bird.x < c.world?.width, 'bird.x must be inside the world');
  need(isNum(c.bird?.radius) && c.bird.radius > 0, 'bird.radius must be > 0');

  const p = c.physics ?? {};
  need(isNum(p.gravity) && p.gravity > 0, 'physics.gravity must be > 0');
  need(isNum(p.flapVelocity) && p.flapVelocity < 0, 'physics.flapVelocity must be < 0 (upward)');
  need(isNum(p.maxFallSpeed) && p.maxFallSpeed > 0, 'physics.maxFallSpeed must be > 0');
  need(isNum(p.timestep) && p.timestep > 0 && p.timestep <= 0.1, 'physics.timestep must be in (0, 0.1]');

  need(typeof c.collision?.pipes === 'boolean', 'collision.pipes must be boolean');
  need(typeof c.collision?.ceilingKills === 'boolean', 'collision.ceilingKills must be boolean');

  const pp = c.pipes ?? {};
  need(isNum(pp.speed) && pp.speed > 0, 'pipes.speed must be > 0');
  need(isNum(pp.width) && pp.width > 0, 'pipes.width must be > 0');
  need(isNum(pp.gap) && pp.gap > 2 * (c.bird?.radius ?? 0), 'pipes.gap must exceed the bird diameter');
  need(isNum(pp.spacing) && pp.spacing > pp.width, 'pipes.spacing must exceed pipes.width');
  need(isNum(pp.maxGapShift) && pp.maxGapShift >= 0, 'pipes.maxGapShift must be >= 0');
  need(isNum(pp.margin) && pp.margin >= 0, 'pipes.margin must be >= 0');
  need(isNum(pp.firstPipeOffset) && pp.firstPipeOffset > 0, 'pipes.firstPipeOffset must be > 0');

  const env = c.environment ?? {};
  need(env.mode === 'controlled' || env.mode === 'dynamic', "environment.mode must be 'controlled' or 'dynamic'");
  const d = env.dynamic ?? {};
  for (const k of ['gravityScale', 'speedScale', 'gapScale', 'spacingScale']) checkRange(e, k, d[k]);

  if (c.world && isNum(pp.gap) && isNum(pp.margin)) {
    const maxGap = env.mode === 'dynamic' && Array.isArray(d.gapScale) ? pp.gap * d.gapScale[1] : pp.gap;
    need(maxGap + 2 * pp.margin < floorY(c), 'pipes.gap (at its maximum) + 2 * margin must fit above the floor');
  }
  if (env.mode === 'dynamic' && Array.isArray(d.spacingScale) && isNum(pp.spacing)) {
    need(pp.spacing * d.spacingScale[0] > pp.width, 'minimum dynamic spacing must exceed pipes.width');
  }

  const mask = c.perception?.featureMask;
  need(Array.isArray(mask) && mask.length === FEATURE_COUNT && mask.every((v) => typeof v === 'boolean'),
    `perception.featureMask must be ${FEATURE_COUNT} booleans`);

  need(Number.isInteger(c.limits?.maxSteps) && c.limits.maxSteps > 0, 'limits.maxSteps must be a positive integer');
  need(Number.isInteger(c.limits?.maxScore) && c.limits.maxScore > 0, 'limits.maxScore must be a positive integer');
  need(isValidSeed(c.seed), 'seed must be an integer in [0, 2^32 - 1]');
  need(isNum(c.gameSpeed) && c.gameSpeed > 0, 'gameSpeed must be > 0');
  return e;
}

export function assertValidConfig(config) {
  const errors = validateConfig(config);
  if (errors.length) throw new Error(`Invalid config: ${errors.join('; ')}`);
}
