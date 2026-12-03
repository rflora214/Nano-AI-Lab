// Pure evaluation functions shared by the trainer (main thread) and the Web Workers.
//
// Birds never interact, and the pipe sequence depends only on the seed, so evaluating any
// subset of a population in its own world gives bit-identical per-bird results. This is what
// makes chunked parallel evaluation exactly equal to single-threaded evaluation.

import { createWorld, step, survivalSteps } from '../game/physics.js';
import { perceive } from '../game/perception.js';
import { neuralAgent } from '../eval/agents.js';
import { evaluateAgent } from '../eval/evaluator.js';
import { summarize } from '../core/stats.js';

/** Fitness contribution of one bird in one finished episode. */
export function episodeFitness(world, i) {
  return 1000 * world.birds[i].score + survivalSteps(world, i);
}

/** Empty accumulator for `count` genomes. */
export function emptyEvaluation(count) {
  return { fitnessSum: new Float64Array(count), scoreSum: new Float64Array(count), birdSteps: 0 };
}

/** Add one finished episode's results for birds [0, count) into `acc` at `offset`. */
export function accumulateEpisode(acc, world, offset = 0) {
  for (let i = 0; i < world.birds.length; i++) {
    acc.fitnessSum[offset + i] += episodeFitness(world, i);
    acc.scoreSum[offset + i] += world.birds[i].score;
    acc.birdSteps += survivalSteps(world, i);
  }
}

/**
 * Evaluate genomes on every seed. Each seed is one shared world holding all the genomes' birds.
 * @param {import('../nn/network.js').Network} template genome layout
 * @param {object} episodeConfig game config including the episode cap
 * @param {number[]} seeds
 * @param {ArrayLike<number>[]} genomes
 */
export function evaluateGenomes(template, episodeConfig, seeds, genomes) {
  const n = genomes.length;
  const nets = genomes.map((g) => {
    const net = template.clone();
    net.setGenome(g);
    return net;
  });
  const input = new Float64Array(template.architecture.inputSize);
  const actions = new Uint8Array(n);
  const acc = emptyEvaluation(n);
  for (const seed of seeds) {
    const world = createWorld(episodeConfig, { seed, birdCount: n });
    while (!world.done) {
      for (let i = 0; i < n; i++) {
        if (!world.birds[i].alive) continue;
        perceive(world, i, template.featureMask, input);
        actions[i] = nets[i].decide(input) ? 1 : 0;
      }
      step(world, actions);
    }
    accumulateEpisode(acc, world);
  }
  return acc;
}

/** Validation scores (pipes) of one genome, one per seed, in seed order. */
export function validationScores(template, episodeConfig, seeds, genome) {
  const net = template.clone();
  net.setGenome(genome);
  return evaluateAgent(neuralAgent(net), episodeConfig, seeds).episodes.map((e) => e.score);
}

/** Summary used for champion selection. Scores must be in validation-seed order. */
export function summarizeValidation(scores) {
  const s = summarize(scores);
  return { mean: s.mean, median: s.median, min: s.min, max: s.max, episodes: s.n };
}

/** Validation summary of one genome on the given seeds. */
export function validateGenome(template, episodeConfig, seeds, genome) {
  return summarizeValidation(validationScores(template, episodeConfig, seeds, genome));
}
