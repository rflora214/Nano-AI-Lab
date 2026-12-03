// Compression jobs: run one method on a model and measure it before and after under identical
// conditions. Pure and DOM-free; runs in a Web Worker (task 'compress'), in Node and in tests.
//
// Seeds:
//   teacher / student rollouts for distillation and fine-tuning  -> TRAINING seeds (5,000+)
//   decisions inside a method (input elimination)                -> VALIDATION seeds
//   before / after report                                        -> TEST seeds (unseen)

import { Rng } from '../core/rng.js';
import { createConfig, withScoreCap } from '../core/config.js';
import { testSeeds, validationSeeds } from '../core/seeds.js';
import { Network, parseArchitecture, architectureToString, initializeNetwork } from '../nn/network.js';
import { serializeModel, deserializeModel } from '../nn/serialize.js';
import { neuralAgent } from '../eval/agents.js';
import { evaluateAgent } from '../eval/evaluator.js';
import { quantizeNetwork, QUANT_SCHEMES } from './quantize.js';
import { magnitudePrune, neuronPrune, removeInput, compactDead, inputImportance } from './prune.js';
import { shareWeights } from './share.js';
import { distill, fitStudent, collectStates, distillationSeeds, selectFeatures, decisionStats, RECIPES } from './distill.js';
import { measureModel, compareMeasurements } from './report.js';
import { FEATURES } from '../game/perception.js';

export const METHODS = Object.freeze({
  distill: { label: 'Knowledge distillation', removes: 'architecture of your choice, trained to copy the source' },
  layerReduction: { label: 'Layer reduction', removes: 'the last hidden layer (distilled)' },
  magnitudePrune: { label: 'Weight pruning', removes: 'smallest-magnitude weights' },
  neuronPrune: { label: 'Neuron pruning', removes: 'least important hidden neurons' },
  inputElimination: { label: 'Input feature elimination', removes: 'inputs whose removal keeps the score' },
  share: { label: 'Parameter sharing', removes: 'distinct weight values (weights tied into clusters)' },
  quantize: { label: 'Quantization', removes: 'bytes per value only (no parameters removed)' },
});

const DEFAULTS = {
  // evaluation
  evalEpisodes: 100,
  // teacher data
  dataEpisodes: 20, maxStates: 20000, stride: 2,
  // distillation / fine-tuning
  epochs: 30, learningRate: 0.005, batchSize: 64, temperature: 1, daggerRounds: 0, daggerEpochs: 10,
  finetune: true, finetuneEpochs: 30, finetuneLearningRate: 0.005,
  recipe: 'auto', // 'auto' = try every recipe (and no fine-tuning) and keep the best on validation seeds
  seed: 1,
  // methods
  architecture: null, hiddenActivation: 'tanh',
  fraction: 0.5,
  clusters: 8, scope: 'global', includeBiases: false,
  scheme: 'int8',
  tolerance: 0.05, validationEpisodes: 30,
};

function studentFor(teacher, spec, hiddenActivation, seed) {
  const arch = parseArchitecture(spec, { hidden: hiddenActivation, output: 'sigmoid', bias: true });
  if (arch.inputSize !== teacher.architecture.inputSize) {
    throw new Error(`student must have ${teacher.architecture.inputSize} inputs like the source (got ${arch.inputSize})`);
  }
  return initializeNetwork(new Network(arch, { featureMask: teacher.featureMask }), new Rng(seed, 'distill-init'));
}

/** Source architecture without its last hidden layer, e.g. 5-64-32-1 -> 5-64-1. */
export function layerReducedSpec(net) {
  const sizes = [net.architecture.inputSize, ...net.architecture.layers.map((l) => l.size)];
  if (sizes.length < 3) throw new Error('the source has no hidden layer to remove');
  sizes.splice(sizes.length - 2, 1);
  return sizes.join('-');
}

/**
 * @param {{ model: object, method: string, options?: object, gameConfig?: object, cap: number,
 *           scoreTarget?: number }} job  model = serialized model (serializeModel output)
 * @param {(p: object) => void} [progress]
 */
export function runCompressionJob(job, progress = () => {}) {
  const t0 = performance.now();
  if (!METHODS[job.method]) throw new Error(`Unknown compression method "${job.method}"`);
  const o = { ...DEFAULTS, ...(job.options ?? {}) };
  if (!(Number.isInteger(job.cap) && job.cap > 0)) throw new Error('cap must be a positive integer (pipes)');
  if (o.daggerRounds > 9) throw new Error('at most 9 DAgger rounds');
  if (o.recipe !== 'auto' && !RECIPES[o.recipe]) throw new Error(`Unknown training recipe "${o.recipe}"`);
  const { net: source, metadata } = deserializeModel(job.model);
  const config = job.gameConfig ?? metadata.gameConfig ?? createConfig();
  const sourceScheme = metadata.quantization?.scheme ?? 'float32';
  const log = [];
  const note = (message, extra = {}) => {
    log.push({ message, ...extra });
    progress({ stage: 'log', message });
  };

  // Teacher states: training data for distillation / fine-tuning and inputs for latency.
  progress({ stage: 'data', message: 'Collecting source-model states on training seeds' });
  const cappedConfig = withScoreCap(config, job.cap);
  const dataset = collectStates({
    policyNet: source, labelNet: source, config: cappedConfig,
    seeds: distillationSeeds(0, o.dataEpisodes), maxStates: o.maxStates, stride: o.stride,
  });
  const flapShare = dataset.logits.filter((z) => z > 0).length / Math.max(1, dataset.logits.length);
  note(`Collected ${dataset.features.length.toLocaleString('en-US')} source-model states from ${dataset.episodes} training episodes (the source flaps in ${(flapShare * 100).toFixed(1)}% of them).`);
  const latencyStates = dataset.features.slice(0, 2000);

  const seeds = testSeeds(o.evalEpisodes);
  const measure = (net, scheme) => measureModel(net, { config, seeds, cap: job.cap, scoreTarget: job.scoreTarget, scheme, latencyStates });
  progress({ stage: 'evaluate', message: `Measuring the source on ${seeds.length} test episodes` });
  const before = measure(source, sourceScheme);

  // Candidate selection on VALIDATION seeds (never the test seeds used for the report).
  const vSeeds = validationSeeds(o.validationEpisodes);
  const validate = (net) => evaluateAgent(neuralAgent(net), config, vSeeds, { maxScore: job.cap }).score.mean;
  const recipeNames = o.recipe === 'auto' ? Object.keys(RECIPES) : [o.recipe];

  /**
   * Train one candidate per recipe (plus, optionally, the untrained network) and keep the one
   * with the best validation mean. `train(net, recipe, name)` mutates `net`.
   */
  const selectBest = (make, train, { includeUntrained = false, label = 'candidate' } = {}) => {
    const candidates = [];
    if (includeUntrained) candidates.push({ name: 'none', net: make() });
    for (const name of recipeNames) {
      const net = make();
      progress({ stage: 'train', message: `${label}: ${RECIPES[name].label}` });
      const extra = train(net, RECIPES[name], name);
      candidates.push({ name, net, extra });
    }
    if (candidates.length === 1) return { ...candidates[0], validation: null };
    progress({ stage: 'select', message: `Comparing ${candidates.length} candidates on ${vSeeds.length} validation episodes` });
    for (const c of candidates) c.validation = validate(c.net);
    const best = candidates.reduce((a, c) => (c.validation > a.validation ? c : a));
    note(`Validation means (${vSeeds.length} episodes): ${candidates.map((c) => `${c.name === 'none' ? 'no fine-tuning' : RECIPES[c.name].label} ${c.validation.toFixed(2)}`).join('; ')}. Kept: ${best.name === 'none' ? 'no fine-tuning' : RECIPES[best.name].label}.`);
    return best;
  };

  /** Fine-tune a copy of `net` by distillation from the source; returns the best candidate network. */
  const finetune = (net, label) => {
    if (!o.finetune || net.trainableCount === 0) return net;
    const best = selectBest(() => net.clone(), (candidate, recipe) => fitStudent(candidate, dataset, {
      epochs: o.finetuneEpochs, learningRate: o.finetuneLearningRate, batchSize: o.batchSize, temperature: o.temperature, seed: o.seed,
      loss: recipe.loss, oversample: recipe.oversample,
      onEpoch: (epoch, loss) => progress({ stage: 'finetune', epoch, epochs: o.finetuneEpochs, loss }),
    }), { includeUntrained: true, label: `Fine-tuning ${label}` });
    note(`Fine-tuned ${label} (${o.finetuneEpochs} epochs); ${describeDecisions(decisionStats(best.net, dataset))}.`);
    details.recipe = best.name;
    return best.net;
  };

  let after;
  let scheme = 'float32';
  let quantization = null;
  const details = {};
  const methodStart = performance.now(); // method time (incl. fine-tuning), without the before/after evaluation

  switch (job.method) {
    case 'distill':
    case 'layerReduction': {
      const spec = job.method === 'layerReduction' ? layerReducedSpec(source) : o.architecture;
      if (!spec) throw new Error('choose a student architecture, e.g. 5-8-1');
      const template = studentFor(source, spec, o.hiddenActivation, o.seed);
      note(`Student ${spec} (${template.trainableCount} trainable parameters), random initialization.`);
      const best = selectBest(() => template.clone(), (student, recipe) => distill(source, student, {
        config: cappedConfig, dataset, epochs: o.epochs, learningRate: o.learningRate, batchSize: o.batchSize,
        temperature: o.temperature, daggerRounds: o.daggerRounds, daggerEpochs: o.daggerEpochs, seed: o.seed,
        episodes: o.dataEpisodes, maxStates: o.maxStates, stride: o.stride, progress, loss: recipe.loss, oversample: recipe.oversample,
      }), { label: `Distilling into ${spec}` });
      after = best.net;
      best.extra.log.slice(1).forEach((l) => note(`DAgger round ${l.round}: +${l.states} student-visited states.`));
      note(`On training states: ${describeDecisions(best.extra.decisions)}.`);
      details.studentSpec = spec;
      details.recipe = best.name;
      details.decisions = best.extra.decisions;
      details.finalLoss = best.extra.history.at(-1)?.loss ?? null;
      break;
    }
    case 'magnitudePrune': {
      after = magnitudePrune(source, { fraction: o.fraction, includeBiases: o.includeBiases });
      note(`Masked ${(o.fraction * 100).toFixed(0)}% of the active weights (smallest magnitude).`);
      const compact = compactDead(after);
      if (compact.totalParams < after.totalParams) {
        note(`Removed dead neurons/inputs: ${architectureToString(after.architecture)} -> ${architectureToString(compact.architecture)} (exactly the same function).`);
      }
      after = finetune(compact, 'the pruned network');
      break;
    }
    case 'neuronPrune': {
      const inputs = dataset.features.map((f) => selectFeatures(f, source.featureMask));
      const r = neuronPrune(source, { fraction: o.fraction, inputs });
      note(`Removed ${(o.fraction * 100).toFixed(0)}% of each hidden layer by importance: ${architectureToString(source.architecture)} -> ${architectureToString(r.net.architecture)}.`);
      after = finetune(r.net, 'the smaller network');
      break;
    }
    case 'inputElimination': {
      const reference = validate(source);
      const floor = (1 - o.tolerance) * reference;
      note(`Validation reference: ${reference.toFixed(2)} pipes on ${vSeeds.length} validation episodes; keep a removal if the score stays >= ${floor.toFixed(2)}.`);
      let current = source;
      const attempts = [];
      for (;;) {
        const inputs = dataset.features.map((f) => selectFeatures(f, current.featureMask));
        const importance = inputImportance(current, inputs);
        const order = importance.map((_, i) => i).sort((a, b) => importance[a] - importance[b] || a - b);
        let accepted = null;
        for (const pos of order) {
          const feature = featureAt(current, pos);
          progress({ stage: 'inputs', message: `Trying without input "${feature}"` });
          const candidate = finetune(removeInput(current, pos), `the network without "${feature}"`);
          const score = validate(candidate);
          const keep = score >= floor;
          attempts.push({ feature, inputsBefore: current.architecture.inputSize, validationMean: score, kept: keep });
          note(`Without "${feature}": validation ${score.toFixed(2)} pipes -> ${keep ? 'removed' : 'kept'}.`);
          if (keep) {
            accepted = candidate;
            break;
          }
        }
        if (!accepted) break;
        current = accepted;
        if (current.architecture.inputSize === 0) break;
      }
      after = current;
      details.attempts = attempts;
      details.validationReference = reference;
      break;
    }
    case 'share': {
      const r = shareWeights(source, { clusters: o.clusters, scope: o.scope, includeBiases: o.includeBiases });
      note(`Tied ${o.includeBiases ? 'weights and biases' : 'weights'} into ${r.centroids.length} shared values (${o.scope}).`);
      after = finetune(r.net, 'the shared network');
      break;
    }
    case 'quantize': {
      if (!QUANT_SCHEMES[o.scheme]) throw new Error(`Unknown scheme "${o.scheme}"`);
      const r = quantizeNetwork(source, o.scheme);
      after = r.net;
      scheme = o.scheme;
      quantization = { scheme: o.scheme, maxAbsError: r.quantization.maxAbsError, meanAbsError: r.quantization.meanAbsError, tensors: r.quantization.tensors.length };
      note(`Quantized to ${QUANT_SCHEMES[o.scheme].label}: max |error| ${r.quantization.maxAbsError.toExponential(2)}, mean |error| ${r.quantization.meanAbsError.toExponential(2)}. Parameter counts are unchanged.`);
      break;
    }
    default:
      throw new Error(`Unhandled method ${job.method}`);
  }

  const methodMs = performance.now() - methodStart;
  progress({ stage: 'evaluate', message: `Measuring the result on the same ${seeds.length} test episodes` });
  const afterMeasure = measure(after, scheme);
  const comparison = compareMeasurements(before, afterMeasure);
  const elapsedMs = performance.now() - t0;
  const resultMetadata = {
    createdAt: new Date().toISOString(),
    source: 'compression',
    gameConfig: config,
    trainerConfig: { maxScorePerEpisode: job.cap },
    trainingMs: methodMs, // this compression step only (the parent's training is not included)
    compression: {
      method: job.method,
      options: job.options ?? {},
      parent: { architecture: before.architecture, counts: before.counts, scheme: sourceScheme, name: job.parentName ?? null, id: job.parentId ?? null },
      details,
      before: summaryOf(before),
      after: summaryOf(afterMeasure),
      comparison,
    },
    lineage: [...(metadata.lineage ?? []), { method: job.method, options: job.options ?? {}, from: before.architecture, to: afterMeasure.architecture }],
    ...(quantization ? { quantization } : {}),
  };
  return {
    method: job.method,
    options: o,
    before,
    after: afterMeasure,
    comparison,
    log,
    details,
    elapsedMs,
    methodMs,
    model: serializeModel(after, resultMetadata),
  };
}

function featureAt(net, position) {
  const names = FEATURES.map((f) => f.key);
  let j = 0;
  for (let f = 0; f < net.featureMask.length; f++) {
    if (!net.featureMask[f]) continue;
    if (j === position) return names[f];
    j++;
  }
  return `#${position}`;
}

function describeDecisions(d) {
  if (d.agreement === null) return 'no states';
  return `same decision as the source on ${(d.agreement * 100).toFixed(1)}% of states, ` +
    `catches ${d.flapRecall === null ? '—' : (d.flapRecall * 100).toFixed(1)}% of its flaps, ` +
    `extra flaps on ${d.extraFlaps === null ? '—' : (d.extraFlaps * 100).toFixed(1)}% of its no-flap states`;
}

function summaryOf(m) {
  return { architecture: m.architecture, counts: m.counts, bytes: m.bytes, scheme: m.scheme, score: m.score, latencyUs: m.latencyUs };
}
