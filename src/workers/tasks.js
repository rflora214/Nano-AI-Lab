// Task handlers executed inside Web Workers (or in-process as a fallback / in tests).
//
// Messages carry plain data only: serialized models, game configs, seeds, and genomes packed
// into one Float32Array (transferable, so no copy is made when it is posted).

import { deserializeModel } from '../nn/serialize.js';
import { evaluateGenomes, validateGenome, validationScores } from '../evolution/evaluate.js';
import { runCompressionJob } from '../compress/jobs.js';
import { runCandidate, testModel, referenceAgents } from '../discovery/candidate.js';
import { runBenchmarkTask } from '../bench/benchmark.js';

// Deserialized templates are cached by their JSON text, so a template is parsed once per worker.
const templateCache = new Map();

function templateFrom(serialized) {
  const key = typeof serialized === 'string' ? serialized : JSON.stringify(serialized);
  let net = templateCache.get(key);
  if (!net) {
    net = deserializeModel(typeof serialized === 'string' ? JSON.parse(serialized) : serialized).net;
    if (templateCache.size > 8) templateCache.clear();
    templateCache.set(key, net);
  }
  return net;
}

/** Pack genomes into one Float32Array (row-major). */
export function packGenomes(genomes, length) {
  const packed = new Float32Array(genomes.length * length);
  genomes.forEach((g, i) => packed.set(g, i * length));
  return packed;
}

export function unpackGenomes(packed, count) {
  const length = count ? packed.length / count : 0;
  return Array.from({ length: count }, (_, i) => packed.subarray(i * length, (i + 1) * length));
}

export const TASKS = {
  ping: () => ({ pong: true }),

  /** { template, episodeConfig, seeds, genomes: Float32Array, count } -> evaluation */
  evaluate({ template, episodeConfig, seeds, genomes, count }) {
    const net = templateFrom(template);
    const result = evaluateGenomes(net, episodeConfig, seeds, unpackGenomes(genomes, count));
    return { result, transfer: [result.fitnessSum.buffer, result.scoreSum.buffer] };
  },

  /** { template, episodeConfig, seeds, genome } -> validation summary */
  validate({ template, episodeConfig, seeds, genome }) {
    return { result: validateGenome(templateFrom(template), episodeConfig, seeds, genome) };
  },

  /** { template, episodeConfig, seeds, genome } -> scores (one per seed, in order) */
  validationScores({ template, episodeConfig, seeds, genome }) {
    return { result: validationScores(templateFrom(template), episodeConfig, seeds, genome) };
  },

  /** Compression job (see compress/jobs.js); reports progress while it runs. */
  compress(job, { progress }) {
    return { result: runCompressionJob(job, progress) };
  },

  /** Discovery: train (or distill) one candidate and screen it (see discovery/candidate.js). */
  discoveryCandidate(job, { progress }) {
    return { result: runCandidate(job, progress) };
  },

  /** Discovery: measure one model on the test seeds. */
  discoveryTest(job) {
    return { result: testModel(job) };
  },

  /** Discovery: random and rule-based reference agents on the test seeds. */
  discoveryReferences(job) {
    return { result: referenceAgents(job) };
  },

  /** Benchmarking: one agent in one environment (see bench/benchmark.js). */
  benchmarkAgent(job) {
    return { result: runBenchmarkTask(job) };
  },
};

/**
 * @param {string} type
 * @param {object} payload
 * @param {{ progress?: (p: object) => void }} [context]
 */
export function runTask(type, payload, { progress = () => {} } = {}) {
  const handler = TASKS[type];
  if (!handler) throw new Error(`Unknown task "${type}"`);
  const out = handler(payload, { progress });
  return out && 'result' in out ? out : { result: out };
}
