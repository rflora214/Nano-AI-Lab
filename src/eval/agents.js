// Agents: anything that decides "flap or not" each simulation step.
//
// Every agent states whether its behavior is LEARNED (parameters found by training) or
// HARDCODED (decision logic written by a human). Benchmarks always show this distinction.
//
// Interface:
//   { id, label, kind, learned, hardcoded, trainableParams, description,
//     createPolicy(seed) => (world, birdIndex) => boolean }

import { Rng } from '../core/rng.js';
import { computeFeatures, perceive } from '../game/perception.js';

/**
 * Flaps with a fixed probability each step. The default 1/33 roughly matches the flap rate
 * needed to hover (one hop lasts 2 * 500 / 1800 s, about 33 steps at 60 Hz).
 * Its random stream is derived from the episode seed, so runs are reproducible.
 */
export function randomAgent({ flapProbability = 1 / 33 } = {}) {
  return {
    id: 'random',
    label: 'Random agent',
    kind: 'random',
    learned: false,
    hardcoded: false,
    trainableParams: 0,
    description: `Flaps with probability ${flapProbability.toFixed(4)} per step, independent of the state.`,
    createPolicy(seed) {
      const rng = new Rng(seed, 'random-agent');
      return () => rng.float() < flapProbability;
    },
  };
}

/**
 * HARDCODED rule: flap when the bird is within `margin` px (plus its radius) of the lower gap
 * edge, or below it. Uses only perception feature 5, the same input the networks receive.
 * It is a reference point for what a single hand-chosen threshold can do; it is not AI.
 */
export function ruleBasedAgent({ margin = 12 } = {}) {
  return {
    id: 'rule',
    label: 'Rule-based agent',
    kind: 'rule',
    learned: false,
    hardcoded: true,
    trainableParams: 0,
    description: `Hand-written: flap iff (gapBottom − y) < radius + ${margin}px. Uses feature 5 only.`,
    createPolicy() {
      const f = new Float64Array(5);
      return (world, i) => {
        computeFeatures(world, i, f);
        return f[4] * world.floorY < world.radius + margin;
      };
    },
  };
}

/** LEARNED: a neural network deciding from its enabled perception features. */
export function neuralAgent(net, { id = 'neural', label = 'Neural network' } = {}) {
  if (net.outputSize !== 1) throw new Error('A neural agent needs exactly one output neuron');
  const counts = net.counts();
  return {
    id,
    label,
    kind: 'neural',
    learned: true,
    hardcoded: false,
    trainableParams: counts.trainable,
    description: `Feedforward network, ${counts.trainable} trainable parameters. Flaps iff output pre-activation > 0.`,
    createPolicy() {
      const input = new Float64Array(net.architecture.inputSize);
      return (world, i) => {
        perceive(world, i, net.featureMask, input);
        return net.decide(input);
      };
    },
  };
}
