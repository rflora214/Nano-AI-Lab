import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Rng } from '../src/core/rng.js';
import { applyDifficulty, createConfig } from '../src/core/config.js';
import { testSeeds, validationSeeds } from '../src/core/seeds.js';
import { Network, parseArchitecture, initializeNetwork } from '../src/nn/network.js';
import { serializeModel } from '../src/nn/serialize.js';
import { ruleBasedAgent, neuralAgent } from '../src/eval/agents.js';
import { evaluateAgent } from '../src/eval/evaluator.js';
import {
  paretoFrontier, runBenchmarkTask, runBenchmark, summarizeBenchmark, benchmarkCSV, benchmarkRows, validateBenchmarkOptions,
  defaultBenchmarkOptions, environmentConfig, trainingDuration, findChampions, taskKey, planBenchmark,
} from '../src/bench/benchmark.js';
import { InProcessPool } from '../src/workers/pool.js';
import { createNodePool } from '../scripts/lib/node-pool.js';
import { runTask } from '../src/workers/tasks.js';

// A 2-parameter network that solves controlled / normal: flap iff 0.5*vy - 5*gapBottomDy > 0
// (the form discovery finds, see README). Hand-set here only as a test fixture.
function twoParamModel(gameConfig) {
  const net = new Network(parseArchitecture('2-1', { bias: false }), { featureMask: [false, true, false, false, true], params: [0.5, -5] });
  return serializeModel(net, { source: 'neuroevolution', gameConfig, trainerConfig: { maxScorePerEpisode: 20 } });
}
function randomModel(spec, seed) {
  return serializeModel(initializeNetwork(new Network(parseArchitecture(spec)), new Rng(seed)), { source: 'import' });
}

const small = { ...defaultBenchmarkOptions(), episodes: 6, cap: 20 };
const controlledNormal = environmentConfig('controlled', 'normal');

// ------------------------------------------------------------------ pareto

test('pareto frontier: non-dominated points, sorted by params; ties keep the smaller model', () => {
  const pts = [
    { params: 241, mean: 90 }, { params: 57, mean: 95 }, { params: 29, mean: 95 }, { params: 15, mean: 60 },
    { params: 2, mean: 70 }, { params: 1, mean: 0.2 }, { params: 2497, mean: 80 },
  ];
  assert.deepEqual(paretoFrontier(pts).map((p) => p.params), [1, 2, 29]);
  assert.deepEqual(paretoFrontier([]), []);
  // Equal params: only the better one can be on the frontier.
  assert.deepEqual(paretoFrontier([{ params: 5, mean: 3 }, { params: 5, mean: 4 }]).map((p) => p.mean), [4]);
});

// ------------------------------------------------------------------ tasks

test('benchmark task: identical conditions to a direct evaluation on test seeds', () => {
  const r = runBenchmarkTask({ entry: { id: 'rule', kind: 'rule', label: 'rule' }, environment: 'controlled', options: small });
  const direct = evaluateAgent(ruleBasedAgent(), controlledNormal, testSeeds(6), { maxScore: 20 });
  assert.deepEqual(r.scores, direct.episodes.map((e) => e.score));
  assert.equal(r.score.mean, direct.score.mean);
  assert.equal(r.seeds.first, 20000);
  assert.equal(r.counts, null, 'reference agents have no parameter counts');
  assert.equal(r.agent.hardcoded, true);
  assert.ok(r.latencyUs > 0);
});

test('benchmark task: networks get counts, bytes, ops; seed offset and validation split move the seeds', () => {
  const model = twoParamModel(applyDifficulty(createConfig(), 'normal'));
  const r = runBenchmarkTask({ entry: { id: 'm', kind: 'model', label: 'm', model }, environment: 'controlled', options: small });
  assert.equal(r.counts.trainable, 2);
  assert.ok(r.bytes.binary > 0 && r.bytes.json > r.bytes.binary);
  assert.equal(r.ops.total, 2 + 2 + 1);
  assert.equal(r.seen, true, 'trained on controlled / normal');
  assert.ok(r.networkLatencyUs > 0);
  assert.equal(r.score.mean, 20, 'the 2-parameter network reaches the cap on these seeds');

  const shifted = runBenchmarkTask({ entry: { id: 'm', kind: 'model', label: 'm', model }, environment: 'dynamic', options: { ...small, seedOffset: 100 } });
  assert.equal(shifted.seeds.first, 20100);
  assert.equal(shifted.seen, false, 'dynamic was not the training environment');
  const net = new Network(parseArchitecture('2-1', { bias: false }), { featureMask: [false, true, false, false, true], params: [0.5, -5] });
  const direct = evaluateAgent(neuralAgent(net), environmentConfig('dynamic', 'normal'), testSeeds(6, 100), { maxScore: 20 });
  assert.deepEqual(shifted.scores, direct.episodes.map((e) => e.score));

  const val = runBenchmarkTask({ entry: { id: 'rule', kind: 'rule', label: 'rule' }, environment: 'controlled', options: { ...small, split: 'validation' } });
  assert.equal(val.seeds.first, validationSeeds(1)[0]);
});

test('benchmark options are validated', () => {
  assert.deepEqual(validateBenchmarkOptions(defaultBenchmarkOptions()), []);
  const bad = validateBenchmarkOptions({ ...defaultBenchmarkOptions(), environments: [], episodes: 0, cap: 1.5, difficulty: 'x', scoreTarget: -1, seedOffset: -1, split: 'train' });
  assert.equal(bad.length, 7);
});

// ------------------------------------------------------------------ full runs

const entries = () => [
  { id: 'random', kind: 'random', label: 'Random' },
  { id: 'rule', kind: 'rule', label: 'Rule' },
  { id: 'two', kind: 'model', label: 'Two', model: twoParamModel(applyDifficulty(createConfig(), 'normal')) },
  { id: 'big', kind: 'model', label: 'Big', model: randomModel('5-8-1', 3) },
];
const stripTiming = (results) => JSON.parse(JSON.stringify(results, (k, v) => (['latencyUs', 'networkLatencyUs', 'elapsedMs', 'sink'].includes(k) ? undefined : v)));

test('runBenchmark: every entry in every environment; results do not depend on the pool', async () => {
  const options = { ...small, environments: ['controlled', 'dynamic'] };
  assert.equal(planBenchmark(entries(), options).length, 8);
  const events = [];
  const a = await runBenchmark({ entries: entries(), options, pool: new InProcessPool(), onEvent: (e) => events.push(e.type) });
  assert.equal(Object.keys(a).length, 8);
  assert.equal(events.filter((t) => t === 'result').length, 8);
  const pool = createNodePool(3);
  try {
    const b = await runBenchmark({ entries: entries(), options, pool });
    assert.deepEqual(stripTiming(b), stripTiming(a));
  } finally {
    pool.terminate();
  }
  await assert.rejects(runBenchmark({ entries: [], options, pool: new InProcessPool() }), /at least one agent/);
});

test('summarizeBenchmark: retention, paired CI, compression ratios, generalization and pareto', async () => {
  const options = { ...small, environments: ['controlled', 'dynamic'], referenceId: 'big' };
  const list = entries();
  const results = await runBenchmark({ entries: list, options, pool: new InProcessPool() });
  const s = summarizeBenchmark(list, results, options);
  assert.equal(s.rows.length, 8);
  const row = (id, env) => s.rows.find((r) => r.key === taskKey(id, env));
  const big = row('big', 'controlled');
  const two = row('two', 'controlled');
  assert.equal(big.retention, 1);
  if (big.r.score.mean > 0) assert.equal(two.retention, two.r.score.mean / big.r.score.mean);
  assert.equal(two.trainableRatio, 57 / 2);
  assert.equal(two.binaryRatio, big.r.bytes.binary / two.r.bytes.binary);
  // The 2-param model was trained on controlled / normal: dynamic is its generalization cell.
  const twoDyn = row('two', 'dynamic');
  assert.equal(twoDyn.generalization, twoDyn.r.score.mean / two.r.score.mean);
  assert.equal(two.generalization, null);
  assert.equal(row('big', 'dynamic').generalization, null, 'unknown training setting -> no generalization ratio');
  // Pareto: only networks; the 2-param model (cap on every seed) dominates the random 5-8-1.
  assert.equal(two.pareto, true);
  assert.equal(big.pareto, big.r.score.mean > two.r.score.mean);
  const rule = row('rule', 'controlled');
  assert.equal(rule.retention, big.r.score.mean > 0 ? rule.r.score.mean / big.r.score.mean : null, 'no ratio against a zero mean');
  assert.equal(rule.trainableRatio, null, 'reference agents have no parameters to compress');

  const csv = benchmarkCSV(s);
  const lines = csv.trim().split('\n');
  assert.equal(lines.length, 9);
  assert.equal(lines[0].split(',').length, lines[1].split(',').length);
  assert.equal(benchmarkRows(s)[0].kind, 'random');
});

test('csv escaping and champions from stored benchmarks', () => {
  const mk = (createdAt, means, env = 'controlled') => ({
    status: 'finished', createdAt, options: { environments: [env], difficulty: 'normal', cap: 200, episodes: 100 },
    entries: Object.keys(means).map((id) => ({ id, kind: 'model', label: `M "${id}", v1`, modelId: id })),
    results: Object.fromEntries(Object.entries(means).map(([id, [mean, params]]) => [taskKey(id, env), { score: { mean, ci95: [mean, mean] }, counts: { trainable: params } }])),
  });
  const older = mk(1, { a: [200, 241] });
  const newer = mk(2, { a: [150, 241], b: [150, 2], c: [120, 1] });
  const champions = findChampions([older, newer, { ...mk(3, { z: [999, 1] }), status: 'stopped' }]);
  assert.equal(champions.size, 1);
  const c = [...champions.values()][0];
  assert.equal(c.modelId, 'b', 'newest finished benchmark wins; ties go to fewer parameters');

  const s = { rows: [{ key: 'x', entry: { label: 'M "q", v1', kind: 'model', modelId: 'q' }, env: 'controlled', r: {
    agent: { learned: true, hardcoded: false }, architecture: '2-1', difficulty: 'normal', split: 'test', seen: null,
    score: { n: 1, mean: 1, ci95: [1, 1], median: 1, std: 0, min: 1, max: 1 }, seeds: { first: 20000 }, episodeCap: 5, scoreTarget: 5, successRate: 0, survivalSteps: 3,
    counts: { total: 2, trainable: 2, nonzero: 2 }, scheme: 'float32', bytes: { binary: 1, json: 2 }, ops: { total: 5 }, latencyUs: 1, networkLatencyUs: 1, training: null,
  }, retention: null, retentionCI: null, trainableRatio: null, binaryRatio: null, generalization: null, pareto: true }] };
  assert.match(benchmarkCSV(s), /^.*\n"M ""q"", v1",model,/);
});

test('trainingDuration reads recorded time only', () => {
  assert.equal(trainingDuration({}), null);
  assert.equal(trainingDuration({ trainingMs: 1200 }).ms, 1200);
  assert.equal(trainingDuration({ history: [{ elapsedMs: 10 }, { elapsedMs: 5 }] }).ms, 15);
  assert.equal(trainingDuration({ history: [{ elapsedMs: 10 }, { elapsedMs: NaN }] }), null, 'partial timing is not reported');
});

test('worker task "benchmarkAgent" is registered', () => {
  const { result } = runTask('benchmarkAgent', { entry: { id: 'random', kind: 'random', label: 'r' }, environment: 'controlled', options: { ...small, episodes: 2 } });
  assert.equal(result.score.n, 2);
});
