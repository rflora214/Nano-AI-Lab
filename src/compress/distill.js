// Knowledge distillation: train a student network to copy a teacher network's decisions.
//
// Data: game states the teacher actually visits (its own rollouts on TRAINING seeds), labeled
// with the teacher's output logit. DAgger rounds add the states the STUDENT visits when it plays
// (still labeled by the teacher), which teaches the student to recover from its own mistakes.
//
// Targets: soft labels sigmoid(z_teacher / T) for temperature T > 0, or hard labels
// (teacher flaps = 1) for T = 0. Loss: binary cross-entropy on the student's sigmoid output.
// The student's flap rule is the same as every network's: output pre-activation > 0.
//
// States are stored as all five perception features, so students with fewer inputs (input
// elimination) can be trained from the same dataset.

import { createWorld, step } from '../game/physics.js';
import { computeFeatures } from '../game/perception.js';
import { SEED_RANGES } from '../core/seeds.js';
import { Rng } from '../core/rng.js';
import { trainSupervised } from '../nn/backprop.js';

/** The network's input vector from the five full features. */
export function selectFeatures(full, featureMask, out = new Float64Array(featureMask.filter(Boolean).length)) {
  let j = 0;
  for (let i = 0; i < featureMask.length; i++) if (featureMask[i]) out[j++] = full[i];
  return out;
}

/** Teacher's output pre-activation for a full feature vector. */
export function logitOf(net, full, scratch = new Float64Array(net.architecture.inputSize)) {
  net.forward(selectFeatures(full, net.featureMask, scratch));
  return net.z[net.layout.length - 1][0];
}

/**
 * Play one episode per seed with `policyNet` and keep a uniform sample of every `stride`-th
 * state, labeled by `labelNet`. Each episode contributes at most maxStates / seeds states
 * (reservoir sampling over the whole episode, seeded), so long episodes cannot crowd out the
 * others. Episodes end at the config's caps: pass a capped config (withScoreCap).
 * @returns {{ features: Float64Array[], logits: number[], episodes: number, steps: number }}
 */
export function collectStates({ policyNet, labelNet, config, seeds, maxStates = 20000, stride = 1 }) {
  const features = [];
  const logits = [];
  const full = new Float64Array(5);
  const policyIn = new Float64Array(policyNet.architecture.inputSize);
  const labelIn = new Float64Array(labelNet.architecture.inputSize);
  const actions = new Uint8Array(1);
  const perEpisode = Math.max(1, Math.floor(maxStates / Math.max(1, seeds.length)));
  let steps = 0;
  for (const seed of seeds) {
    const world = createWorld(config, { seed, birdCount: 1 });
    const rng = new Rng(seed, 'distill-sample');
    const sample = [];
    let seen = 0;
    while (!world.done) {
      computeFeatures(world, 0, full);
      if (world.step % stride === 0) {
        // Reservoir sampling: every recorded state of the episode is kept with equal probability.
        seen++;
        if (sample.length < perEpisode) sample.push(Float64Array.from(full));
        else {
          const j = rng.int(0, seen);
          if (j < perEpisode) sample[j] = Float64Array.from(full);
        }
      }
      policyNet.forward(selectFeatures(full, policyNet.featureMask, policyIn));
      actions[0] = policyNet.z[policyNet.layout.length - 1][0] > 0 ? 1 : 0;
      step(world, actions);
      steps++;
    }
    for (const f of sample) {
      features.push(f);
      logits.push(logitOf(labelNet, f, labelIn));
    }
  }
  return { features, logits, episodes: seeds.length, steps };
}

const sigmoid = (z) => 1 / (1 + Math.exp(-z));

export function targetsFromLogits(logits, temperature) {
  return logits.map((z) => [temperature > 0 ? sigmoid(z / temperature) : z > 0 ? 1 : 0]);
}

/** Fraction of states on which the student makes the teacher's decision. */
export function agreement(student, dataset) {
  return decisionStats(student, dataset).agreement;
}

/**
 * How well the student copies the teacher's decisions on a dataset.
 *   agreement   same decision (flap / no flap)
 *   flapRecall  share of the teacher's flaps the student also makes (flaps are rare, ~3% of
 *               states, so agreement alone can look high while most flaps are missed)
 *   extraFlaps  share of the teacher's no-flap states where the student flaps
 */
export function decisionStats(student, dataset) {
  const n = dataset.features.length;
  if (!n) return { agreement: null, flapRecall: null, extraFlaps: null, teacherFlapRate: null };
  const scratch = new Float64Array(student.architecture.inputSize);
  let same = 0;
  let flaps = 0;
  let caught = 0;
  let extra = 0;
  dataset.features.forEach((full, j) => {
    const t = dataset.logits[j] > 0;
    const s = logitOf(student, full, scratch) > 0;
    if (t === s) same++;
    if (t) {
      flaps++;
      if (s) caught++;
    } else if (s) extra++;
  });
  return {
    agreement: same / n,
    flapRecall: flaps ? caught / flaps : null,
    extraFlaps: n - flaps ? extra / (n - flaps) : null,
    teacherFlapRate: flaps / n,
  };
}

/**
 * Training recipes for students. Flaps are rare (about 3% of states), so a student can reach a
 * low loss by never flapping; "balanced" recipes repeat the teacher's flap states until they
 * make up `oversample` of the training set. Which recipe works best differs from model to model,
 * so jobs try them and keep the best on VALIDATION seeds.
 *   soft    binary cross-entropy against sigmoid(teacher logit / T)
 *   logit   squared error between student and teacher logits (output pre-activations)
 */
export const RECIPES = Object.freeze({
  soft: { loss: 'bce', oversample: 0, label: 'soft labels' },
  'soft-balanced': { loss: 'bce', oversample: 0.25, label: 'soft labels, flaps oversampled to 25%' },
  logit: { loss: 'logit', oversample: 0, label: 'logit matching' },
  'logit-balanced': { loss: 'logit', oversample: 0.25, label: 'logit matching, flaps oversampled to 25%' },
});

/** Dataset indices with the teacher's flap states repeated until they are ~`oversample` of the total. */
export function balancedIndices(dataset, oversample) {
  const idx = dataset.features.map((_, i) => i);
  if (!(oversample > 0)) return idx;
  const pos = idx.filter((i) => dataset.logits[i] > 0);
  if (!pos.length) return idx;
  const copies = Math.max(0, Math.round((oversample * (idx.length - pos.length)) / ((1 - oversample) * pos.length)) - 1);
  for (let r = 0; r < copies; r++) idx.push(...pos);
  return idx;
}

/**
 * Supervised training of `student` on a labeled dataset. Mutates and returns the history.
 * @param {{ loss?: 'bce'|'logit', oversample?: number }} options see RECIPES
 */
export function fitStudent(student, dataset, {
  epochs = 30, learningRate = 0.005, batchSize = 64, temperature = 1, seed = 0, onEpoch = null, loss = 'bce', oversample = 0,
} = {}) {
  if (loss === 'bce' && student.layout.at(-1).activation !== 'sigmoid') throw new Error('soft-label distillation needs a student with a sigmoid output');
  const idx = balancedIndices(dataset, oversample);
  const inputs = idx.map((i) => selectFeatures(dataset.features[i], student.featureMask));
  const targets = loss === 'logit' ? idx.map((i) => [dataset.logits[i]]) : targetsFromLogits(idx.map((i) => dataset.logits[i]), temperature);
  return trainSupervised(student, inputs, targets, { epochs, learningRate, batchSize, loss, seed, onEpoch });
}

/**
 * Distillation data seeds: disjoint windows of 500 in the upper half of the TRAINING range
 * (5,000+), one window per round. Never validation or test seeds.
 */
export function distillationSeeds(round, count) {
  if (count > 500) throw new Error('at most 500 distillation episodes per round');
  const start = SEED_RANGES.training.start + 5000 + (round % 10) * 500;
  return Array.from({ length: count }, (_, i) => start + i);
}

/**
 * Distill `teacher` into `student` (mutated in place).
 * @param {{ config: object, episodes?: number, maxStates?: number, stride?: number,
 *           epochs?: number, learningRate?: number, batchSize?: number, temperature?: number,
 *           daggerRounds?: number, daggerEpochs?: number, seed?: number, loss?: string, oversample?: number,
 *           dataset?: object, progress?: Function }} options
 *   Pass `dataset` to reuse teacher states (e.g. for fine-tuning after pruning).
 */
export function distill(teacher, student, options) {
  const {
    config, episodes = 20, maxStates = 20000, stride = 2, epochs = 30, learningRate = 0.005,
    batchSize = 64, temperature = 1, daggerRounds = 0, daggerEpochs = 10, seed = 0, progress = null,
    loss = 'bce', oversample = 0,
  } = options;
  const data = options.dataset ?? collectStates({ policyNet: teacher, labelNet: teacher, config, seeds: distillationSeeds(0, episodes), maxStates, stride });
  const dataset = { features: [...data.features], logits: [...data.logits] };
  const log = [{ round: 0, source: 'teacher rollouts', states: dataset.features.length }];
  progress?.({ stage: 'distill', round: 0, states: dataset.features.length });

  const history = fitStudent(student, dataset, {
    epochs, learningRate, batchSize, temperature, seed, loss, oversample,
    onEpoch: (epoch, value) => progress?.({ stage: 'distill', round: 0, epoch, epochs, loss: value }),
  });
  for (let r = 1; r <= daggerRounds; r++) {
    const visited = collectStates({
      policyNet: student, labelNet: teacher, config,
      seeds: distillationSeeds(r, Math.max(1, Math.ceil(episodes / 2))), maxStates: Math.ceil(maxStates / 2), stride,
    });
    dataset.features.push(...visited.features);
    dataset.logits.push(...visited.logits);
    log.push({ round: r, source: 'student rollouts labeled by teacher', states: visited.features.length });
    const h = fitStudent(student, dataset, {
      epochs: daggerEpochs, learningRate, batchSize, temperature, seed: seed + r, loss, oversample,
      onEpoch: (epoch, value) => progress?.({ stage: 'dagger', round: r, epoch, epochs: daggerEpochs, loss: value }),
    });
    history.push(...h.map((e) => ({ ...e, round: r })));
  }
  return { history, log, dataset, agreement: agreement(student, dataset), decisions: decisionStats(student, dataset) };
}
