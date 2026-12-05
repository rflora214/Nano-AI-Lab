// Headless game physics. No DOM access: runs identically in the page, in Web Workers and in Node.
//
// One world holds a shared pipe sequence and any number of birds, so a whole population can
// be evaluated on exactly the same obstacles. All birds share the same x position.
//
// Integration (semi-implicit Euler, fixed timestep dt), per step and per living bird:
//   if flap: vy = flapVelocity
//   vy = min(vy + gravity * dt, maxFallSpeed)
//   y  = y + vy * dt
// Then pipes scroll left by pipeSpeed * dt, collisions are resolved, and pipes whose right
// edge the bird's center has passed are scored.
//
// The pipe sequence depends only on (config, seed), never on the birds' actions.

import { Rng } from '../core/rng.js';
import { assertValidConfig, floorY as getFloorY } from '../core/config.js';
import { resolveEpisodeParams } from './environment.js';

export const END_REASONS = Object.freeze({
  allDead: 'all-dead',
  maxSteps: 'max-steps',
  maxScore: 'max-score',
});

function createBird(y) {
  return { y, vy: 0, alive: true, score: 0, deathStep: -1, flaps: 0, flapped: false, lastFlapStep: -1 };
}

/**
 * @param {object} config validated game config
 * @param {{ seed?: number, birdCount?: number }} [options]
 */
export function createWorld(config, options = {}) {
  assertValidConfig(config);
  const seed = options.seed ?? config.seed;
  const birdCount = options.birdCount ?? 1;
  if (!Number.isInteger(birdCount) || birdCount < 1) throw new RangeError('birdCount must be a positive integer');

  const floorY = getFloorY(config);
  const birds = [];
  for (let i = 0; i < birdCount; i++) birds.push(createBird(floorY / 2));

  const world = {
    config,
    seed,
    params: resolveEpisodeParams(config, seed),
    width: config.world.width,
    height: config.world.height,
    floorY,
    birdX: config.bird.x,
    radius: config.bird.radius,
    dt: config.physics.timestep,
    maxSteps: config.limits.maxSteps,
    maxScore: config.limits.maxScore,
    step: 0,
    time: 0,
    distance: 0,
    birds,
    aliveCount: birdCount,
    pipes: [],
    pipesPassed: 0,
    nextPipeX: config.bird.x + config.pipes.firstPipeOffset,
    nextPipeId: 0,
    lastGapCenter: null,
    pipeRng: new Rng(seed, 'pipes'),
    done: false,
    endReason: null,
  };
  spawnPipes(world);
  return world;
}

function spawnPipes(world) {
  const p = world.params;
  const horizon = world.width + p.pipeWidth + p.spacingMax;
  while (world.nextPipeX <= horizon) {
    // Always draw exactly three numbers per pipe so the stream stays aligned across modes.
    const uCenter = world.pipeRng.float();
    const uGap = world.pipeRng.float();
    const uSpacing = world.pipeRng.float();

    const gap = p.gapMin + (p.gapMax - p.gapMin) * uGap;
    const minC = p.margin + gap / 2;
    const maxC = world.floorY - p.margin - gap / 2;
    let lo = minC;
    let hi = maxC;
    if (world.lastGapCenter !== null && p.maxGapShift > 0) {
      lo = Math.max(minC, world.lastGapCenter - p.maxGapShift);
      hi = Math.min(maxC, world.lastGapCenter + p.maxGapShift);
      if (lo > hi) lo = hi = Math.min(maxC, Math.max(minC, world.lastGapCenter));
    }
    const center = lo + (hi - lo) * uCenter;

    world.pipes.push({
      id: world.nextPipeId++,
      x: world.nextPipeX,
      width: p.pipeWidth,
      gapCenter: center,
      gapTop: center - gap / 2,
      gapBottom: center + gap / 2,
      scored: false,
    });
    world.lastGapCenter = center;
    world.nextPipeX += p.spacingMin + (p.spacingMax - p.spacingMin) * uSpacing;
  }
}

/** True when a circle overlaps an axis-aligned rectangle (touching counts as no overlap). */
export function circleIntersectsRect(cx, cy, r, x0, y0, x1, y1) {
  const nx = cx < x0 ? x0 : cx > x1 ? x1 : cx;
  const ny = cy < y0 ? y0 : cy > y1 ? y1 : cy;
  const dx = cx - nx;
  const dy = cy - ny;
  return dx * dx + dy * dy < r * r;
}

function hitsPipe(world, y) {
  const { birdX, radius: r } = world;
  for (const pipe of world.pipes) {
    if (pipe.x > birdX + r) break; // pipes are ordered by x; the rest are further right
    const x1 = pipe.x + pipe.width;
    if (x1 < birdX - r) continue;
    if (circleIntersectsRect(birdX, y, r, pipe.x, -1e9, x1, pipe.gapTop)) return true;
    if (circleIntersectsRect(birdX, y, r, pipe.x, pipe.gapBottom, x1, 1e9)) return true;
  }
  return false;
}

/**
 * Advance the world by one fixed timestep.
 * @param {object} world
 * @param {ArrayLike<number|boolean>} actions truthy at index i = bird i flaps this step
 */
export function step(world, actions) {
  if (world.done) return world;
  const { params, dt, birds, floorY, radius } = world;
  const stepIndex = world.step + 1;

  // 1. Birds
  for (let i = 0; i < birds.length; i++) {
    const b = birds[i];
    if (!b.alive) continue;
    b.flapped = false;
    if (actions && actions[i]) {
      b.vy = params.flapVelocity;
      b.flaps++;
      b.flapped = true;
      b.lastFlapStep = stepIndex;
    }
    b.vy += params.gravity * dt;
    if (b.vy > params.maxFallSpeed) b.vy = params.maxFallSpeed;
    b.y += b.vy * dt;
  }

  // 2. Pipes
  const dx = params.pipeSpeed * dt;
  for (const pipe of world.pipes) pipe.x -= dx;
  world.nextPipeX -= dx;
  world.distance += dx;
  while (world.pipes.length && world.pipes[0].x + world.pipes[0].width < 0) world.pipes.shift();
  spawnPipes(world);

  // 3. Collisions
  for (const b of birds) {
    if (!b.alive) continue;
    let dead = b.y + radius >= floorY;
    if (b.y - radius <= 0) {
      if (params.ceilingKills) dead = true;
      else {
        b.y = radius;
        if (b.vy < 0) b.vy = 0;
      }
    }
    if (!dead && params.pipeCollision) dead = hitsPipe(world, b.y);
    if (dead) {
      b.alive = false;
      b.deathStep = stepIndex;
      world.aliveCount--;
    }
  }

  // 4. Scoring: a pipe counts once the bird's center is past its right edge.
  for (const pipe of world.pipes) {
    if (pipe.scored || pipe.x + pipe.width >= world.birdX) continue;
    pipe.scored = true;
    world.pipesPassed++;
    for (const b of birds) if (b.alive) b.score++;
  }

  world.step = stepIndex;
  world.time = stepIndex * dt;

  // 5. Termination
  if (world.aliveCount === 0) endEpisode(world, END_REASONS.allDead);
  else if (world.pipesPassed >= world.maxScore) endEpisode(world, END_REASONS.maxScore);
  else if (stepIndex >= world.maxSteps) endEpisode(world, END_REASONS.maxSteps);
  return world;
}

function endEpisode(world, reason) {
  world.done = true;
  world.endReason = reason;
}

/**
 * The pipe the bird still has to clear: the first pipe whose right edge is not yet behind
 * the bird's back edge. Used by perception.
 */
export function nextPipe(world) {
  const back = world.birdX - world.radius;
  for (const pipe of world.pipes) if (pipe.x + pipe.width >= back) return pipe;
  return null;
}

/** Number of steps a bird survived (so far, if still alive). */
export function survivalSteps(world, birdIndex) {
  const b = world.birds[birdIndex];
  return b.alive ? world.step : b.deathStep;
}

/**
 * Run one complete headless episode.
 * @param {object} config
 * @param {number} seed
 * @param {(world: object, birdIndex: number) => boolean} policy
 */
export function runEpisode(config, seed, policy) {
  const world = createWorld(config, { seed, birdCount: 1 });
  const actions = [0];
  while (!world.done) {
    actions[0] = policy(world, 0) ? 1 : 0;
    step(world, actions);
  }
  const b = world.birds[0];
  return {
    seed,
    score: b.score,
    steps: survivalSteps(world, 0),
    time: survivalSteps(world, 0) * world.dt,
    flaps: b.flaps,
    endReason: world.endReason,
  };
}
