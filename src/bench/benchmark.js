// Benchmarking: every agent (random, HARDCODED rule, saved neural networks) is measured under
// identical conditions: the same game config per environment, the same episode cap and the same
// unseen TEST seeds. Pure and DOM-free; one task per (agent, environment) runs in a worker.
//
// Measured per agent and environment:
//   score summary (mean, median, std, min, max, bootstrap 95% CI), success rate, survival steps,
//   decision latency (policy call incl. perception, same world states for every agent),
//   and for networks: parameter counts, bytes, operations per decision, network-only latency.
// Derived (summarizeBenchmark), relative to a chosen reference network:
//   performance retention (+ paired bootstrap CI), compression ratios, generalization
//   (score in environments the model was not trained on / score in its training environment),
//   and the Pareto frontier of trainable parameters vs mean score.
//
// Nothing here is estimated or simulated: every number comes from running the game.

import { createConfig, applyDifficulty, withScoreCap, DIFFICULTY_PRESETS } from '../core/config.js';
import { testSeeds, validationSeeds } from '../core/seeds.js';
import { pairedRatioBootstrapCI95 } from '../core/stats.js';
import { createWorld, step } from '../game/physics.js';
import { randomAgent, ruleBasedAgent, neuralAgent } from '../eval/agents.js';
import { evaluateAgent } from '../eval/evaluator.js';
import { deserializeModel } from '../nn/serialize.js';
import { measureModel } from '../compress/report.js';
import { latencyStates } from '../discovery/candidate.js';

export const ENVIRONMENTS = Object.freeze(['controlled', 'dynamic']);

export function defaultBenchmarkOptions() {
  return {
    difficulty: 'normal',
    environments: ['controlled', 'dynamic'],
    episodes: 100,
    cap: 200,
    scoreTarget: null, // success threshold in pipes (null = cap)
    seedOffset: 0, // first test seed = 20,000 + offset
    split: 'test', // 'test' for reports; 'validation' for quick checks (e.g. after manual edits)
    referenceId: null, // entry id used for retention and compression ratios
  };
}

export function validateBenchmarkOptions(o) {
  const e = [];
  if (!DIFFICULTY_PRESETS[o.difficulty]) e.push(`unknown difficulty "${o.difficulty}"`);
  if (!Array.isArray(o.environments) || !o.environments.length || o.environments.some((m) => !ENVIRONMENTS.includes(m))) {
    e.push('choose at least one environment (controlled, dynamic)');
  }
  if (!(Number.isInteger(o.episodes) && o.episodes >= 1 && o.episodes <= 10000)) e.push('episodes must be a whole number in 1-10,000');
  if (!(Number.isInteger(o.cap) && o.cap >= 1)) e.push('cap must be a positive whole number (pipes)');
  if (o.scoreTarget !== null && !(Number.isInteger(o.scoreTarget) && o.scoreTarget >= 1)) e.push('score target must be a positive whole number or empty');
  if (!(Number.isInteger(o.seedOffset) && o.seedOffset >= 0)) e.push('seed offset must be a whole number >= 0');
  if (!['test', 'validation'].includes(o.split)) e.push('split must be "test" or "validation"');
  return e;
}

/** The game config of one benchmark environment (base defaults + difficulty preset + mode). */
export function environmentConfig(mode, difficulty) {
  return applyDifficulty(createConfig({ environment: { mode } }), difficulty);
}

export function benchmarkSeeds(o) {
  return o.split === 'validation' ? validationSeeds(o.episodes, o.seedOffset) : testSeeds(o.episodes, o.seedOffset);
}

/**
 * Median time of one policy call (perception + decision) in microseconds. Every agent is timed
 * on the same world states: a world driven by the rule-based agent, so the states never depend
 * on the agent being measured. Depends on the machine and its load.
 */
export function measurePolicyLatency(agent, config, { seed = 7, steps = 300, callsPerStep = 40, repeats = 3 } = {}) {
  const runs = [];
  let sink = 0;
  for (let r = 0; r < repeats; r++) {
    const world = createWorld(config, { seed, birdCount: 1 });
    const driver = ruleBasedAgent().createPolicy(seed);
    const policy = agent.createPolicy(seed);
    const actions = [0];
    let time = 0;
    let calls = 0;
    for (let s = 0; s < steps && !world.done; s++) {
      const t0 = performance.now();
      for (let k = 0; k < callsPerStep; k++) sink += policy(world, 0) ? 1 : 0;
      time += performance.now() - t0;
      calls += callsPerStep;
      actions[0] = driver(world, 0) ? 1 : 0;
      step(world, actions);
    }
    runs.push((time * 1000) / Math.max(1, calls));
  }
  runs.sort((a, b) => a - b);
  return { microseconds: runs[Math.floor(runs.length / 2)], sink };
}

function agentFor(entry) {
  if (entry.kind === 'random') return { agent: randomAgent(), net: null, metadata: {} };
  if (entry.kind === 'rule') return { agent: ruleBasedAgent(), net: null, metadata: {} };
  if (entry.kind === 'model') {
    const { net, metadata } = deserializeModel(entry.model);
    return { agent: neuralAgent(net, { label: entry.label }), net, metadata };
  }
  throw new Error(`Unknown benchmark entry kind "${entry.kind}"`);
}

/** Wall-clock training time recorded in a model's metadata, or null when it was not recorded. */
export function trainingDuration(metadata = {}) {
  if (Number.isFinite(metadata.trainingMs)) return { ms: metadata.trainingMs, what: metadata.source ?? 'training' };
  const h = metadata.history;
  if (Array.isArray(h) && h.length && h.every((g) => Number.isFinite(g.elapsedMs))) {
    return { ms: h.reduce((s, g) => s + g.elapsedMs, 0), what: `neuroevolution, ${h.length} generations` };
  }
  return null;
}

/** The (environment, difficulty) a model was trained on, from its metadata. */
export function trainingSetting(metadata = {}) {
  const gc = metadata.gameConfig;
  return gc ? { environment: gc.environment?.mode ?? null, difficulty: gc.difficulty ?? null } : null;
}

/**
 * One benchmark task: one agent in one environment.
 * @param {{ entry: object, environment: string, options: object }} job
 */
export function runBenchmarkTask({ entry, environment, options }) {
  const o = { ...defaultBenchmarkOptions(), ...options };
  const config = environmentConfig(environment, o.difficulty);
  const seeds = benchmarkSeeds(o);
  const scoreTarget = o.scoreTarget ?? o.cap;
  const { agent, net, metadata } = agentFor(entry);
  const t0 = performance.now();
  const latency = measurePolicyLatency(agent, withScoreCap(config, o.cap));

  let m;
  if (net) {
    m = measureModel(net, { config, seeds, cap: o.cap, scoreTarget, scheme: metadata.quantization?.scheme ?? 'float32', latencyStates: latencyStates() });
  } else {
    const r = evaluateAgent(agent, config, seeds, { maxScore: o.cap, scoreTarget });
    const s = r.score;
    m = {
      architecture: null, counts: null, ops: null, bytes: null, scheme: null, latencyUs: null,
      score: { mean: s.mean, median: s.median, std: s.std, min: s.min, max: s.max, n: s.n, ci95: s.ci95Bootstrap },
      successRate: r.successRate, scoreTarget: r.scoreTarget, survivalSteps: r.survivalSteps.mean, episodeCap: r.episodeCap,
      seeds: { first: seeds[0], count: seeds.length }, scores: r.episodes.map((e) => e.score),
    };
  }
  const setting = trainingSetting(metadata);
  return {
    entryId: entry.id,
    environment,
    difficulty: o.difficulty,
    split: o.split,
    agent: { kind: entry.kind, label: entry.label ?? agent.label, learned: agent.learned, hardcoded: agent.hardcoded, description: agent.description },
    ...m,
    networkLatencyUs: m.latencyUs, // network forward pass only, fixed inputs (as in Compression / Discovery)
    latencyUs: latency.microseconds, // policy call incl. perception, identical world states for every agent
    seen: setting ? setting.environment === environment && setting.difficulty === o.difficulty : null,
    trainedOn: setting,
    training: trainingDuration(metadata),
    elapsedMs: performance.now() - t0,
  };
}

export const taskKey = (entryId, environment) => `${entryId}@${environment}`;

/** Tasks of a benchmark: every entry in every environment. */
export function planBenchmark(entries, options) {
  const tasks = [];
  for (const entry of entries) for (const environment of options.environments) tasks.push({ key: taskKey(entry.id, environment), entry, environment });
  return tasks;
}

/**
 * Run a benchmark on a worker pool (pool.run(type, payload, transfer, { signal })).
 * Results do not depend on the number of workers or on the order tasks finish in.
 * @returns {Promise<Record<string, object>>} results keyed by taskKey
 */
export async function runBenchmark({ entries, options, pool, onEvent = () => {}, signal = null }) {
  const o = { ...defaultBenchmarkOptions(), ...options };
  const errors = validateBenchmarkOptions(o);
  if (!entries.length) errors.push('choose at least one agent');
  if (new Set(entries.map((e) => e.id)).size !== entries.length) errors.push('entry ids must be unique');
  if (errors.length) throw new Error(errors.join('; '));
  const tasks = planBenchmark(entries, o);
  const results = {};
  let done = 0;
  onEvent({ type: 'start', total: tasks.length });
  await Promise.all(tasks.map(async (t) => {
    const r = await pool.run('benchmarkAgent', { entry: t.entry, environment: t.environment, options: o }, [], { signal });
    results[t.key] = r;
    done++;
    onEvent({ type: 'result', key: t.key, result: r, done, total: tasks.length });
  }));
  return results;
}

/**
 * Non-dominated points: no other point has <= params and >= mean with one strictly better.
 * Returns the frontier sorted by params (ascending). Points: { params, mean, ... }.
 */
export function paretoFrontier(points) {
  const sorted = [...points].sort((a, b) => a.params - b.params || b.mean - a.mean);
  const frontier = [];
  let best = -Infinity;
  for (const p of sorted) {
    if (p.mean > best) {
      frontier.push(p);
      best = p.mean;
    }
  }
  return frontier;
}

const ratio = (a, b) => (Number.isFinite(a) && Number.isFinite(b) && b > 0 ? a / b : null);

/**
 * Derived comparisons. Pure function of the stored results, so it can be recomputed at any time.
 * @returns {{ rows: object[], pareto: Record<string, string[]>, reference: object|null }}
 */
export function summarizeBenchmark(entries, results, options) {
  const o = { ...defaultBenchmarkOptions(), ...options };
  const reference = entries.find((e) => e.id === o.referenceId && e.kind === 'model') ?? null;
  const rows = [];
  for (const entry of entries) {
    for (const env of o.environments) {
      const r = results[taskKey(entry.id, env)];
      if (!r) continue;
      const ref = reference ? results[taskKey(reference.id, env)] : null;
      const row = { key: taskKey(entry.id, env), entry, env, r, retention: null, retentionCI: null, trainableRatio: null, binaryRatio: null, generalization: null };
      if (ref && ref !== r) {
        row.retention = ratio(r.score.mean, ref.score.mean);
        row.retentionCI = pairedRatioBootstrapCI95(r.scores, ref.scores);
        if (r.counts) {
          row.trainableRatio = ratio(ref.counts.trainable, r.counts.trainable);
          row.binaryRatio = ratio(ref.bytes.binary, r.bytes.binary);
        }
      } else if (ref === r) {
        row.retention = 1;
        row.trainableRatio = 1;
        row.binaryRatio = 1;
      }
      // Generalization: unseen environment relative to the training environment, same agent.
      if (r.seen === false && r.trainedOn) {
        const home = o.environments.map((e) => results[taskKey(entry.id, e)]).find((x) => x?.seen === true);
        if (home) row.generalization = ratio(r.score.mean, home.score.mean);
      }
      rows.push(row);
    }
  }
  const pareto = {};
  for (const env of o.environments) {
    const pts = rows.filter((row) => row.env === env && row.r.counts).map((row) => ({ params: row.r.counts.trainable, mean: row.r.score.mean, key: row.key }));
    pareto[env] = paretoFrontier(pts).map((p) => p.key);
  }
  for (const row of rows) row.pareto = pareto[row.env].includes(row.key);
  return { rows, pareto, reference };
}

// ---------------------------------------------------------------- champions

/**
 * Champion per benchmark setting (environment / difficulty / cap / episodes): the network with the
 * highest mean in the most recent finished benchmark of that setting; ties go to fewer parameters.
 * @returns {Map<string, { setting: string, modelId: string, label: string, mean: number, ci: number[], params: number, benchmark: object }>}
 */
export function findChampions(benchmarks) {
  const champions = new Map();
  for (const b of [...benchmarks].filter((x) => x.status === 'finished').sort((p, q) => q.createdAt - p.createdAt)) {
    for (const env of b.options.environments) {
      const setting = `${env} / ${b.options.difficulty} · cap ${b.options.cap} · ${b.options.episodes} episodes`;
      if (champions.has(setting)) continue; // a newer benchmark already decided this setting
      let best = null;
      for (const e of b.entries) {
        const r = b.results[taskKey(e.id, env)];
        if (e.kind !== 'model' || !r) continue;
        if (!best || r.score.mean > best.r.score.mean || (r.score.mean === best.r.score.mean && r.counts.trainable < best.r.counts.trainable)) best = { e, r };
      }
      if (best) champions.set(setting, { setting, modelId: best.e.modelId, label: best.e.label, mean: best.r.score.mean, ci: best.r.score.ci95, params: best.r.counts.trainable, benchmark: b });
    }
  }
  return champions;
}

// ---------------------------------------------------------------- export

const COLUMNS = [
  'agent', 'kind', 'learned', 'hardcoded', 'model_id', 'architecture', 'environment', 'difficulty', 'split', 'seen_in_training',
  'episodes', 'first_seed', 'cap', 'mean', 'ci_lo', 'ci_hi', 'median', 'std', 'min', 'max',
  'score_target', 'success_rate', 'survival_steps', 'total_params', 'trainable_params', 'nonzero_params',
  'scheme', 'binary_bytes', 'json_bytes', 'ops_per_decision', 'latency_us', 'network_latency_us', 'training_ms',
  'retention', 'retention_ci_lo', 'retention_ci_hi', 'trainable_ratio', 'binary_ratio', 'generalization', 'pareto',
];

export function csvCell(v) {
  if (v === null || v === undefined || (typeof v === 'number' && !Number.isFinite(v))) return '';
  const s = typeof v === 'number' ? String(Number(v.toPrecision(10))) : String(v);
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

export function benchmarkRows(summary) {
  return summary.rows.map(({ entry, env, r, ...d }) => ({
    agent: entry.label, kind: entry.kind, learned: r.agent.learned, hardcoded: r.agent.hardcoded, model_id: entry.modelId ?? '',
    architecture: r.architecture ?? '', environment: env, difficulty: r.difficulty, split: r.split, seen_in_training: r.seen ?? '',
    episodes: r.score.n, first_seed: r.seeds.first, cap: r.episodeCap,
    mean: r.score.mean, ci_lo: r.score.ci95[0], ci_hi: r.score.ci95[1], median: r.score.median, std: r.score.std, min: r.score.min, max: r.score.max,
    score_target: r.scoreTarget, success_rate: r.successRate, survival_steps: r.survivalSteps,
    total_params: r.counts?.total, trainable_params: r.counts?.trainable ?? (r.agent.learned ? null : 0), nonzero_params: r.counts?.nonzero,
    scheme: r.scheme, binary_bytes: r.bytes?.binary, json_bytes: r.bytes?.json, ops_per_decision: r.ops?.total,
    latency_us: r.latencyUs, network_latency_us: r.networkLatencyUs, training_ms: r.training?.ms,
    retention: d.retention, retention_ci_lo: d.retentionCI?.[0], retention_ci_hi: d.retentionCI?.[1],
    trainable_ratio: d.trainableRatio, binary_ratio: d.binaryRatio, generalization: d.generalization, pareto: r.counts ? d.pareto : '',
  }));
}

export function benchmarkCSV(summary) {
  const lines = [COLUMNS.join(',')];
  for (const row of benchmarkRows(summary)) lines.push(COLUMNS.map((c) => csvCell(row[c])).join(','));
  return `${lines.join('\n')}\n`;
}

/** Everything needed to audit the run. Model weights are left out (they live in the repository). */
export function benchmarkJSON({ options, entries, results, createdAt = null, finishedAt = null, status = 'finished' }) {
  const lean = entries.map(({ model, ...e }) => ({ ...e, architecture: model?.architectureString ?? null }));
  return JSON.stringify({ format: 'nano-ai-lab/benchmark', version: 1, createdAt, finishedAt, status, options, entries: lean, results });
}
