// AI perception: normalized state features (no pixels).
//
// DISCLOSED PREPROCESSING (research integrity): every feature below is computed here, outside
// the neural network, using only the fixed constants listed in PERCEPTION_CONSTANTS. Features
// 4 and 5 are relative distances; they already encode where the gap is with respect to the
// bird, which makes the control problem easier for small networks. Phase 5 adds a raw-position
// control so that this effect can be measured.
//
// All features are clamped to [-1, 1].
//
//   1 birdY       = 2 * y / floorY - 1                  (-1 = ceiling, +1 = floor)
//   2 birdVy      = vy / maxFallSpeed                   (negative = moving up)
//   3 pipeDx      = (pipe.x - birdX) / worldWidth       (leading edge of next pipe; < 0 while inside it)
//   4 gapTopDy    = (y - gapTop) / floorY               (> 0 = bird is below the upper gap edge)
//   5 gapBottomDy = (gapBottom - y) / floorY            (> 0 = bird is above the lower gap edge)
//
// Normalizers come from the base config (world size, configured maxFallSpeed), never from the
// per-episode dynamic values, so the inputs don't leak hidden environment parameters.

import { nextPipe } from './physics.js';

export const FEATURES = Object.freeze([
  { key: 'birdY', label: 'Bird vertical position', formula: '2·y / floorY − 1' },
  { key: 'birdVy', label: 'Bird vertical velocity', formula: 'vy / maxFallSpeed' },
  { key: 'pipeDx', label: 'Horizontal distance to next pipe', formula: '(pipe.x − birdX) / worldWidth' },
  { key: 'gapTopDy', label: 'Distance to upper gap boundary', formula: '(y − gapTop) / floorY' },
  { key: 'gapBottomDy', label: 'Distance to lower gap boundary', formula: '(gapBottom − y) / floorY' },
]);

export const PERCEPTION_CONSTANTS = Object.freeze({
  clampRange: [-1, 1],
  noPipeDefaults: 'pipeDx = 1, gap edges = floorY / 2 ± default gap / 2 (never occurs with default spawn horizon)',
});

const clamp = (v) => (v < -1 ? -1 : v > 1 ? 1 : v);

export function activeFeatureCount(mask) {
  let n = 0;
  for (const on of mask) if (on) n++;
  return n;
}

/** All five features for one bird, regardless of the mask. */
export function computeFeatures(world, birdIndex, out = new Float64Array(FEATURES.length)) {
  const b = world.birds[birdIndex];
  const { floorY, width, birdX } = world;
  const maxFall = world.config.physics.maxFallSpeed;
  const pipe = nextPipe(world);
  const defaultGap = world.config.pipes.gap;
  const px = pipe ? pipe.x : birdX + width;
  const top = pipe ? pipe.gapTop : floorY / 2 - defaultGap / 2;
  const bottom = pipe ? pipe.gapBottom : floorY / 2 + defaultGap / 2;

  out[0] = clamp((2 * b.y) / floorY - 1);
  out[1] = clamp(b.vy / maxFall);
  out[2] = clamp((px - birdX) / width);
  out[3] = clamp((b.y - top) / floorY);
  out[4] = clamp((bottom - b.y) / floorY);
  return out;
}

const scratch = new Float64Array(FEATURES.length);

/**
 * Features enabled by `mask`, packed in order. This is the network input vector.
 * @param {boolean[]} mask
 * @param {Float32Array|Float64Array|number[]} [out] length >= activeFeatureCount(mask)
 */
export function perceive(world, birdIndex, mask, out) {
  computeFeatures(world, birdIndex, scratch);
  const target = out ?? new Float64Array(activeFeatureCount(mask));
  let j = 0;
  for (let i = 0; i < FEATURES.length; i++) if (mask[i]) target[j++] = scratch[i];
  return target;
}
