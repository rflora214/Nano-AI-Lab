// One unit of discovery work, run inside a Web Worker (or in-process): produce a trained network
// for one candidate architecture by one approach, then screen it on validation seeds.
//
//   independent  neuroevolution from random weights (the same trainer as AI Training)
//   distilled    knowledge distillation from the baseline network into the candidate
//                architecture (+ DAgger rounds); one student per training recipe, the best kept
//                on recipe-selection validation seeds
//
// Seeds (all ranges disjoint, see core/seeds.js):
//   evolution fitness                   training seeds 0+
//   distillation / DAgger data          training seeds 5,000+
//   champion selection (trainer)        validation seeds 10,000-10,004 (default 5 episodes)
//   recipe selection (distillation)     validation seeds 10,000+ (default 30 episodes)
//   SCREENING (choose a level's model)  validation seeds 15,000+ (default 100 episodes)
//   final report                        test seeds 20,000+ (see testModel)

import { Rng } from '../core/rng.js';
import { withScoreCap } from '../core/config.js';
import { validationSeeds, testSeeds } from '../core/seeds.js';
import { initializeNetwork } from '../nn/network.js';
import { serializeModel, deserializeModel } from '../nn/serialize.js';
import { NeuroevolutionTrainer } from '../evolution/trainer.js';
import { neuralAgent, randomAgent, ruleBasedAgent } from '../eval/agents.js';
import { evaluateAgent } from '../eval/evaluator.js';
import { distill, collectStates, distillationSeeds, RECIPES } from '../compress/distill.js';
import { measureModel } from '../compress/report.js';
import { candidateTemplate } from './candidates.js';

export const SCREENING_SEED_OFFSET = 5000;

export function screeningSeeds(count) {
  return validationSeeds(count, SCREENING_SEED_OFFSET);
}

function screen(net, config, cap, episodes) {
  const r = evaluateAgent(neuralAgent(net), config, screeningSeeds(episodes), { maxScore: cap });
  const s = r.score;
  return { mean: s.mean, median: s.median, std: s.std, min: s.min, max: s.max, n: s.n, ci95: s.ci95Bootstrap, firstSeed: screeningSeeds(1)[0] };
}

/**
 * @param {{ candidate: object, approach: 'independent'|'distilled', run?: number, gameConfig: object,
 *           cap: number, trainer: object, distill: object, screeningEpisodes: number,
 *           baselineModel?: object }} job
 * @param {(p: object) => void} [progress]
 */
export function runCandidate(job, progress = () => {}) {
  const t0 = performance.now();
  const { candidate, approach, run = 0, gameConfig, cap } = job;
  const template = candidateTemplate(candidate);
  let net;
  let training;

  if (approach === 'independent') {
    const trainer = new NeuroevolutionTrainer({
      template,
      gameConfig,
      trainerConfig: { ...job.trainer, maxScorePerEpisode: cap, seed: (job.trainer.seed ?? 1) + run },
    });
    trainer.train({
      onGeneration: (s) => progress({ stage: 'generation', generation: s.generation + 1, of: trainer.config.maxGenerations, championValidation: s.championValidation }),
    });
    net = trainer.championNetwork();
    training = {
      method: 'neuroevolution',
      seed: trainer.config.seed,
      generations: trainer.generation,
      stopReason: trainer.stopReason() ?? 'max-generations',
      championGeneration: trainer.champion.generation,
      championValidation: trainer.champion.validation,
      birdSteps: trainer.history.reduce((s, h) => s + h.birdSteps, 0),
      history: trainer.history.map((h) => ({ g: h.generation, best: h.bestScore, mean: h.meanScore, champ: h.championValidation })),
    };
  } else if (approach === 'distilled') {
    if (!job.baselineModel) throw new Error('the distilled approach needs the baseline model');
    const teacher = deserializeModel(job.baselineModel).net;
    const o = job.distill;
    const config = withScoreCap(gameConfig, cap);
    progress({ stage: 'data', message: 'collecting baseline states' });
    const dataset = collectStates({ policyNet: teacher, labelNet: teacher, config, seeds: distillationSeeds(0, o.dataEpisodes), maxStates: o.maxStates, stride: o.stride });
    const recipeNames = o.recipe === 'auto' ? Object.keys(RECIPES) : [o.recipe];
    const vSeeds = validationSeeds(o.recipeValidationEpisodes);
    const candidates = recipeNames.map((name) => {
      const student = initializeNetwork(template.clone(), new Rng(o.seed, 'distill-init'));
      progress({ stage: 'recipe', message: RECIPES[name].label });
      const r = distill(teacher, student, {
        config, dataset, epochs: o.epochs, learningRate: o.learningRate, batchSize: o.batchSize, temperature: o.temperature,
        daggerRounds: o.daggerRounds, daggerEpochs: o.daggerEpochs, seed: o.seed, episodes: o.dataEpisodes, maxStates: o.maxStates,
        stride: o.stride, loss: RECIPES[name].loss, oversample: RECIPES[name].oversample,
      });
      const validation = recipeNames.length > 1 ? evaluateAgent(neuralAgent(student), config, vSeeds).score.mean : null;
      return { name, student, validation, decisions: r.decisions };
    });
    const best = candidates.reduce((a, c) => (c.validation > a.validation ? c : a));
    net = best.student;
    training = {
      method: 'distillation',
      recipe: best.name,
      recipes: candidates.map((c) => ({ name: c.name, validation: c.validation })),
      decisions: best.decisions,
      teacherStates: dataset.features.length,
      daggerRounds: o.daggerRounds,
      epochs: o.epochs,
    };
  } else {
    throw new Error(`Unknown approach "${approach}"`);
  }

  const trainingMs = performance.now() - t0;
  progress({ stage: 'screen', message: `screening on ${job.screeningEpisodes} validation episodes` });
  const screening = screen(net, gameConfig, cap, job.screeningEpisodes);
  const elapsedMs = performance.now() - t0;
  return {
    candidateId: candidate.id,
    approach,
    run,
    params: net.trainableCount,
    screening,
    training,
    elapsedMs,
    model: serializeModel(net, {
      createdAt: new Date().toISOString(),
      source: 'discovery',
      gameConfig,
      trainerConfig: { maxScorePerEpisode: cap },
      trainingMs,
      discovery: { candidate: candidate.id, label: candidate.label, approach, run, training: { ...training, history: undefined }, screening },
    }),
  };
}

/** Fixed latency inputs (uniform in [-1, 1]^5), identical for every model. */
export function latencyStates(count = 2000) {
  const rng = new Rng(7, 'latency-states');
  return Array.from({ length: count }, () => Float64Array.from({ length: 5 }, () => rng.range(-1, 1)));
}

/**
 * Final measurement of a model on unseen TEST seeds (the same seeds, config and cap for every
 * model, including the baseline). Latency is measured on the calling thread.
 */
export function testModel({ model, gameConfig, cap, episodes, scoreTarget }) {
  const { net } = deserializeModel(model);
  return measureModel(net, { config: gameConfig, seeds: testSeeds(episodes), cap, scoreTarget, latencyStates: latencyStates() });
}

/** The random and HARDCODED rule-based reference agents on the same test seeds (context only). */
export function referenceAgents({ gameConfig, cap, episodes, scoreTarget }) {
  const seeds = testSeeds(episodes);
  const one = (agent) => {
    const r = evaluateAgent(agent, gameConfig, seeds, { maxScore: cap, scoreTarget });
    const s = r.score;
    return { label: agent.label, hardcoded: agent.hardcoded, learned: agent.learned, description: agent.description,
      score: { mean: s.mean, median: s.median, std: s.std, min: s.min, max: s.max, n: s.n, ci95: s.ci95Bootstrap }, successRate: r.successRate };
  };
  return { rule: one(ruleBasedAgent()), random: one(randomAgent()) };
}
