// Neuroevolution trainer.
//
// ONE GENERATION
//   1. Every genome plays `episodesPerGeneration` episodes. All genomes share each episode's
//      world (same pipes), so they are compared under identical conditions. Training seeds come
//      from the training range and change every generation (no memorizing one pipe sequence).
//   2. Fitness = mean over episodes of (1000 * pipes passed + steps survived).
//   3. The generation's best genome is re-evaluated on fixed VALIDATION seeds. The all-time
//      champion is the genome with the highest validation mean score (never training fitness).
//   4. Adaptive mutation: if the champion has not improved for `patience` generations, sigma is
//      multiplied by `increase` (more exploration); on improvement it is multiplied by `decrease`.
//   5. Next population: `eliteCount` best genomes copied unchanged, the rest are children of
//      tournament-selected parents (crossover with probability crossoverRate, then mutation).
//
// Two ways to run a generation, with bit-identical results:
//   (a) steppable, on one thread: startGeneration() / advance(maxSteps) / finishGeneration(),
//       so a renderer can watch the shared world live. runGeneration() does all three.
//   (b) external evaluation (e.g. Web Workers): prepareGeneration() -> evaluate the genomes
//       elsewhere with evaluate.js -> bestIndex() -> validate the best genome elsewhere ->
//       completeGeneration(evaluation, validation).
// Checkpoints can be taken between generations and resume to a bit-identical run.

import { Rng } from '../core/rng.js';
import { mergeConfig, cloneConfig } from '../core/config.js';
import { trainingSeeds, validationSeeds } from '../core/seeds.js';
import { median, mean } from '../core/stats.js';
import { createWorld, step } from '../game/physics.js';
import { perceive } from '../game/perception.js';
import { randomGenome, initScales } from '../nn/network.js';
import { serializeModel, deserializeModel } from '../nn/serialize.js';
import { tournamentSelect, crossover, mutate, CROSSOVER_TYPES } from './operators.js';
import { emptyEvaluation, accumulateEpisode, validateGenome } from './evaluate.js';

export const CHECKPOINT_FORMAT = 'nano-ai-lab/checkpoint';

export function defaultTrainerConfig() {
  return {
    populationSize: 200,
    eliteCount: 10,
    tournamentSize: 3,
    crossoverRate: 0.7,
    crossoverType: 'uniform',
    mutationRate: 0.1, // per-gene probability
    mutationSigma: 0.4,
    adaptiveMutation: { enabled: true, patience: 5, increase: 1.3, decrease: 0.95, minSigma: 0.02, maxSigma: 2 },
    weightLimit: 10, // genes are clamped to [-limit, limit]; 0 disables
    episodesPerGeneration: 3,
    maxScorePerEpisode: 200, // training and validation episodes end after this many pipes
    validationEpisodes: 5,
    maxGenerations: 300,
    targetValidationScore: null, // stop when champion validation mean >= this (null = maxScorePerEpisode)
    seed: 1,
  };
}

export function validateTrainerConfig(c) {
  const e = [];
  const posInt = (v) => Number.isInteger(v) && v > 0;
  if (!posInt(c.populationSize) || c.populationSize < 2) e.push('populationSize must be an integer >= 2');
  if (!Number.isInteger(c.eliteCount) || c.eliteCount < 0 || c.eliteCount >= c.populationSize) e.push('eliteCount must be in [0, populationSize)');
  if (!posInt(c.tournamentSize)) e.push('tournamentSize must be a positive integer');
  if (!(c.crossoverRate >= 0 && c.crossoverRate <= 1)) e.push('crossoverRate must be in [0, 1]');
  if (!CROSSOVER_TYPES.includes(c.crossoverType)) e.push(`crossoverType must be one of ${CROSSOVER_TYPES.join(', ')}`);
  if (!(c.mutationRate >= 0 && c.mutationRate <= 1)) e.push('mutationRate must be in [0, 1]');
  if (!(c.mutationSigma > 0)) e.push('mutationSigma must be > 0');
  if (!posInt(c.episodesPerGeneration)) e.push('episodesPerGeneration must be a positive integer');
  if (!posInt(c.maxScorePerEpisode)) e.push('maxScorePerEpisode must be a positive integer');
  if (!posInt(c.validationEpisodes)) e.push('validationEpisodes must be a positive integer');
  if (!posInt(c.maxGenerations)) e.push('maxGenerations must be a positive integer');
  return e;
}

export class NeuroevolutionTrainer {
  /**
   * @param {{ template: import('../nn/network.js').Network, gameConfig: object,
   *           trainerConfig?: object, initialPopulation?: Float32Array[] }} options
   *   template defines architecture, feature mask, pruning mask and sharing (the genome layout).
   */
  constructor({ template, gameConfig, trainerConfig = {}, initialPopulation = null }) {
    this.config = mergeConfig(defaultTrainerConfig(), trainerConfig);
    const errors = validateTrainerConfig(this.config);
    if (errors.length) throw new Error(`Invalid trainer config: ${errors.join('; ')}`);
    if (template.outputSize !== 1) throw new Error('Template network must have exactly one output');

    this.template = template.clone();
    this.gameConfig = cloneConfig(gameConfig);
    this.episodeConfig = mergeConfig(this.gameConfig, { limits: { maxScore: this.config.maxScorePerEpisode } });
    this.genomeLength = this.template.trainableCount;
    this.target = this.config.targetValidationScore ?? this.config.maxScorePerEpisode;
    this.validationSeedList = validationSeeds(this.config.validationEpisodes);

    const N = this.config.populationSize;
    this.nets = Array.from({ length: N }, () => this.template.clone());
    this.input = new Float64Array(this.template.architecture.inputSize);
    this.actions = new Uint8Array(N);

    this.rng = new Rng(this.config.seed, 'evolution');
    this.generation = 0;
    this.sigma = this.config.mutationSigma;
    this.stagnation = 0;
    this.champion = null; // { genome, validation, generation }
    this.history = [];
    this.run = null; // in-progress generation

    if (initialPopulation) {
      if (initialPopulation.length !== N) throw new Error('initialPopulation size mismatch');
      this.population = initialPopulation.map((g) => Float32Array.from(g));
    } else {
      const scales = initScales(this.template);
      this.population = Array.from({ length: N }, () => randomGenome(this.template, this.rng, scales));
    }
    for (const g of this.population) {
      if (g.length !== this.genomeLength) throw new Error('genome length mismatch');
    }
  }

  get populationSize() {
    return this.config.populationSize;
  }

  get finished() {
    return this.stopReason() !== null;
  }

  stopReason() {
    if (this.champion && this.champion.validation.mean >= this.target) return 'target-reached';
    if (this.generation >= this.config.maxGenerations) return 'max-generations';
    return null;
  }

  // ------------------------------------------------------------ generation, steppable

  /** Training seeds of the current generation. */
  generationSeeds() {
    return trainingSeeds(this.generation, this.config.episodesPerGeneration);
  }

  /** Inputs for evaluating the current generation elsewhere. Does not change trainer state. */
  prepareGeneration() {
    if (this.run) throw new Error('A generation is already in progress');
    return {
      generation: this.generation,
      seeds: this.generationSeeds(),
      population: this.population,
      episodeConfig: this.episodeConfig,
      validationSeeds: this.validationSeedList,
    };
  }

  startGeneration() {
    if (this.run) throw new Error('A generation is already in progress');
    const N = this.populationSize;
    for (let i = 0; i < N; i++) this.nets[i].setGenome(this.population[i]);
    const seeds = this.generationSeeds();
    this.run = {
      seeds,
      episode: 0,
      world: createWorld(this.episodeConfig, { seed: seeds[0], birdCount: N }),
      evaluation: emptyEvaluation(N),
      worldSteps: 0,
      startedAt: performance.now(),
      done: false,
    };
    return this.run;
  }

  /** Abandon the in-progress steppable generation (trainer state is unchanged). */
  abortGeneration() {
    this.run = null;
  }

  /** The world currently being simulated (for live rendering), or null. */
  get world() {
    return this.run ? this.run.world : null;
  }

  /**
   * Advance the current generation by up to `maxSteps` simulation steps.
   * @returns {boolean} true when every episode of the generation has finished
   */
  advance(maxSteps = Infinity) {
    const run = this.run;
    if (!run) throw new Error('No generation in progress');
    const N = this.populationSize;
    const { input, actions, nets } = this;
    let budget = maxSteps;
    while (!run.done && budget-- > 0) {
      const world = run.world;
      const birds = world.birds;
      for (let i = 0; i < N; i++) {
        if (!birds[i].alive) continue;
        perceive(world, i, this.template.featureMask, input);
        actions[i] = nets[i].decide(input) ? 1 : 0;
      }
      step(world, actions);
      run.worldSteps++;
      if (world.done) this.endEpisode();
    }
    return run.done;
  }

  endEpisode() {
    const run = this.run;
    accumulateEpisode(run.evaluation, run.world);
    run.episode++;
    if (run.episode >= run.seeds.length) {
      run.done = true;
      return;
    }
    run.world = createWorld(this.episodeConfig, { seed: run.seeds[run.episode], birdCount: this.populationSize });
  }

  /** Finish the steppable generation: validate locally, then completeGeneration(). */
  finishGeneration() {
    const run = this.run;
    if (!run || !run.done) throw new Error('Generation not complete');
    const best = this.bestIndex(run.evaluation);
    const validation = validateGenome(this.template, this.episodeConfig, this.validationSeedList, this.population[best]);
    const elapsedMs = performance.now() - run.startedAt;
    this.run = null;
    return this.completeGeneration(run.evaluation, validation, { elapsedMs });
  }

  /** Mean fitness per genome and the ranking (best first; ties -> lower index). */
  rank(evaluation) {
    const N = this.populationSize;
    const E = this.config.episodesPerGeneration;
    if (evaluation.fitnessSum.length !== N) throw new Error('evaluation size mismatch');
    const fitness = Array.from(evaluation.fitnessSum, (f) => f / E);
    const order = Array.from({ length: N }, (_, i) => i).sort((a, b) => fitness[b] - fitness[a] || a - b);
    return { fitness, order };
  }

  bestIndex(evaluation) {
    return this.rank(evaluation).order[0];
  }

  /**
   * Score, update champion and mutation strength, breed. Returns this generation's statistics.
   * @param {{ fitnessSum: ArrayLike<number>, scoreSum: ArrayLike<number>, birdSteps: number }} evaluation
   * @param {{ mean: number }} validation of the genome at bestIndex(evaluation)
   */
  completeGeneration(evaluation, validation, { elapsedMs = NaN } = {}) {
    if (this.run) throw new Error('A steppable generation is in progress');
    const E = this.config.episodesPerGeneration;
    const { fitness, order } = this.rank(evaluation);
    const scores = Array.from(evaluation.scoreSum, (s) => s / E);
    const best = order[0];

    const improved = !this.champion || validation.mean > this.champion.validation.mean;
    if (improved) {
      this.champion = { genome: Float32Array.from(this.population[best]), validation, generation: this.generation };
    }

    const am = this.config.adaptiveMutation;
    if (am.enabled) {
      if (improved) {
        this.stagnation = 0;
        this.sigma = Math.max(am.minSigma, this.sigma * am.decrease);
      } else if (++this.stagnation >= am.patience) {
        this.stagnation = 0;
        this.sigma = Math.min(am.maxSigma, this.sigma * am.increase);
      }
    }

    const stats = {
      generation: this.generation,
      trainingSeeds: this.generationSeeds(),
      bestFitness: fitness[best],
      meanFitness: mean(fitness),
      bestScore: scores[best],
      meanScore: mean(scores),
      medianScore: median(scores),
      maxScore: Math.max(...scores),
      generationBestValidation: validation.mean,
      championValidation: this.champion.validation.mean,
      championGeneration: this.champion.generation,
      sigma: this.sigma,
      birdSteps: evaluation.birdSteps, // total simulated bird-steps (sum of survival over birds and episodes)
      elapsedMs,
    };
    this.history.push(stats);

    this.population = this.breed(order, fitness);
    this.generation++;
    return stats;
  }

  breed(order, fitness) {
    const c = this.config;
    const N = c.populationSize;
    const next = [];
    for (let e = 0; e < c.eliteCount; e++) next.push(Float32Array.from(this.population[order[e]]));
    while (next.length < N) {
      const a = this.population[tournamentSelect(this.rng, fitness, c.tournamentSize)];
      const child = Float32Array.from(a);
      if (this.rng.float() < c.crossoverRate) {
        const b = this.population[tournamentSelect(this.rng, fitness, c.tournamentSize)];
        crossover(this.rng, child, a, b, c.crossoverType);
      }
      mutate(this.rng, child, { rate: c.mutationRate, sigma: this.sigma, limit: c.weightLimit });
      next.push(child);
    }
    return next;
  }

  runGeneration() {
    this.startGeneration();
    this.advance(Infinity);
    return this.finishGeneration();
  }

  /** Run until a stop condition. `onGeneration(stats)` returning false stops early. */
  train({ onGeneration = null, maxGenerations = Infinity } = {}) {
    let n = 0;
    while (!this.finished && n++ < maxGenerations) {
      const stats = this.runGeneration();
      if (onGeneration && onGeneration(stats, this) === false) break;
    }
    return this.history;
  }

  // ------------------------------------------------------------ results

  /** Network carrying the champion genome (validation-selected). */
  championNetwork() {
    if (!this.champion) return null;
    const net = this.template.clone();
    net.setGenome(this.champion.genome);
    return net;
  }

  // ------------------------------------------------------------ checkpoints

  checkpoint() {
    if (this.run) throw new Error('Checkpoints can only be taken between generations');
    return {
      format: CHECKPOINT_FORMAT,
      version: 1,
      template: serializeModel(this.template),
      gameConfig: cloneConfig(this.gameConfig),
      trainerConfig: cloneConfig(this.config),
      generation: this.generation,
      sigma: this.sigma,
      stagnation: this.stagnation,
      rngState: this.rng.getState(),
      population: this.population.map((g) => Array.from(g)),
      champion: this.champion && {
        genome: Array.from(this.champion.genome),
        validation: this.champion.validation,
        generation: this.champion.generation,
      },
      history: this.history,
    };
  }

  static fromCheckpoint(cp) {
    if (!cp || cp.format !== CHECKPOINT_FORMAT || cp.version !== 1) throw new Error('Not a Nano AI Lab checkpoint');
    const { net } = deserializeModel(cp.template);
    const t = new NeuroevolutionTrainer({
      template: net,
      gameConfig: cp.gameConfig,
      trainerConfig: cp.trainerConfig,
      initialPopulation: cp.population,
    });
    t.generation = cp.generation;
    t.sigma = cp.sigma;
    t.stagnation = cp.stagnation;
    t.rng.setState(cp.rngState);
    t.champion = cp.champion && {
      genome: Float32Array.from(cp.champion.genome),
      validation: cp.champion.validation,
      generation: cp.champion.generation,
    };
    t.history = cp.history.map((h) => ({ ...h }));
    return t;
  }
}
