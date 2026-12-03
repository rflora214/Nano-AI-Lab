// Environment resolution: turns a config + seed into the concrete parameters of one episode.
//
// Controlled: every value equals the config; the pipe sequence is reproducible from the seed.
// Dynamic:    gravity and pipe speed are sampled once per episode, and gap size and spacing
//             are sampled per pipe, all from the seed's 'environment' / 'pipes' streams.
//             Unseen seeds therefore give unfamiliar physics and obstacle sequences.

import { Rng } from '../core/rng.js';

export const ENVIRONMENTS = Object.freeze({
  controlled: 'Controlled',
  dynamic: 'Dynamic',
});

/**
 * @returns {{
 *   mode: string, gravity: number, flapVelocity: number, maxFallSpeed: number,
 *   pipeSpeed: number, gapMin: number, gapMax: number, spacingMin: number, spacingMax: number,
 *   pipeWidth: number, margin: number, maxGapShift: number,
 *   pipeCollision: boolean, ceilingKills: boolean, scales: object|null
 * }}
 */
export function resolveEpisodeParams(config, seed) {
  const ph = config.physics;
  const pp = config.pipes;
  const params = {
    mode: config.environment.mode,
    gravity: ph.gravity,
    flapVelocity: ph.flapVelocity,
    maxFallSpeed: ph.maxFallSpeed,
    pipeSpeed: pp.speed,
    gapMin: pp.gap,
    gapMax: pp.gap,
    spacingMin: pp.spacing,
    spacingMax: pp.spacing,
    pipeWidth: pp.width,
    margin: pp.margin,
    maxGapShift: pp.maxGapShift,
    pipeCollision: config.collision.pipes,
    ceilingKills: config.collision.ceilingKills,
    scales: null,
  };
  if (config.environment.mode !== 'dynamic') return params;

  const d = config.environment.dynamic;
  const rng = new Rng(seed, 'environment');
  const gravityScale = rng.range(d.gravityScale[0], d.gravityScale[1]);
  const speedScale = rng.range(d.speedScale[0], d.speedScale[1]);
  params.gravity = ph.gravity * gravityScale;
  params.pipeSpeed = pp.speed * speedScale;
  params.gapMin = pp.gap * d.gapScale[0];
  params.gapMax = pp.gap * d.gapScale[1];
  params.spacingMin = pp.spacing * d.spacingScale[0];
  params.spacingMax = pp.spacing * d.spacingScale[1];
  params.scales = { gravity: gravityScale, speed: speedScale };
  return params;
}
