import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createConfig, applyDifficulty } from '../src/core/config.js';
import { pairedRatioBootstrapCI95 } from '../src/core/stats.js';
import { candidateLadder, featureSubsets, candidateTemplate } from '../src/discovery/candidates.js';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { runDiscovery, planDiscovery, verdict, summarizeDiscovery, taskKey, testKey, validateDiscoveryOptions, resolveOptions } from '../src/discovery/pipeline.js';
import { discoveryCSV, discoveryRows } from '../src/discovery/export.js';
import { InProcessPool, WorkerPool } from '../src/workers/pool.js';
import { runTask } from '../src/workers/tasks.js';

// ------------------------------------------------------------------ candidates

test('feature subsets: C(5, k) distinct masks with k features', () => {
  const binom = [1, 5, 10, 10, 5, 1];
  for (let k = 0; k <= 5; k++) {
    const subsets = featureSubsets(k);
    assert.equal(subsets.length, binom[k]);
    assert.ok(subsets.every((m) => m.filter(Boolean).length === k));
    assert.equal(new Set(subsets.map((m) => m.join())).size, binom[k]);
  }
});

test('default ladder: spec presets, then every 1-5 parameter perceptron; counts come from the network', () => {
  const ladder = candidateLadder();
  assert.deepEqual(ladder.map((l) => [l.params, l.candidates.length]), [
    [241, 1], [57, 1], [29, 1], [15, 1], [6, 1], [5, 6], [4, 15], [3, 20], [2, 15], [1, 5],
  ]);
  const ids = ladder.flatMap((l) => l.candidates.map((c) => c.id));
  assert.equal(new Set(ids).size, ids.length);
  for (const level of ladder) {
    for (const c of level.candidates) assert.equal(candidateTemplate(c).trainableCount, level.params, c.id);
  }
  // One parameter: a single input with no bias, one candidate per feature.
  assert.ok(ladder.at(-1).candidates.every((c) => c.spec === '1-1' && !c.bias));
  // Two parameters: two inputs without bias (10) or one input with a bias (5).
  const two = ladder.find((l) => l.params === 2).candidates;
  assert.equal(two.filter((c) => c.bias).length, 5);
});

test('ladder options: presets, custom architectures, range and the baseline exclusion', () => {
  const ladder = candidateLadder({ presets: ['micro'], custom: ['5-3-1'], perceptronMaxParams: 2, perceptronMinParams: 2, excludeParams: 57 });
  assert.deepEqual(ladder.map((l) => l.params), [22, 2]);
  assert.equal(ladder[0].candidates[0].family, 'custom');
  assert.throws(() => candidateLadder({ presets: ['nope'] }), /Unknown preset/);
  assert.throws(() => candidateLadder({ custom: ['3-2-1'] }), /5 inputs/);
});

// ------------------------------------------------------------------ statistics and verdicts

test('paired ratio bootstrap: deterministic, brackets the ratio of means, exact for identical samples', () => {
  const a = [10, 12, 0, 30, 25, 8, 9, 40, 2, 15];
  const b = [11, 10, 3, 28, 30, 9, 9, 35, 4, 20];
  const ci = pairedRatioBootstrapCI95(a, b);
  assert.deepEqual(ci, pairedRatioBootstrapCI95(a, b));
  const ratio = a.reduce((s, x) => s + x, 0) / b.reduce((s, x) => s + x, 0);
  assert.ok(ci[0] <= ratio && ratio <= ci[1]);
  assert.deepEqual(pairedRatioBootstrapCI95(a, a), [1, 1]);
  assert.throws(() => pairedRatioBootstrapCI95([1], [1, 2]), /same length/);
});

const measured = (scores) => ({ score: { mean: scores.reduce((s, x) => s + x, 0) / scores.length }, scores });

test('verdict: pass at >= 95% of the baseline mean; clarity from the paired CI', () => {
  const base = measured([100, 100, 100, 100]);
  assert.equal(verdict(measured([95, 95, 95, 95]), base, 0.05).pass, true);
  assert.equal(verdict(measured([94, 94, 94, 94]), base, 0.05).pass, false);
  assert.equal(verdict(measured([94, 94, 94, 94]), base, 0.05).clarity, 'clear fail');
  assert.equal(verdict(measured([200, 200, 200, 200]), base, 0.05).clarity, 'clear pass');
  assert.equal(verdict(measured([0, 200, 0, 200]), base, 0.05).clarity, 'uncertain');
  assert.equal(verdict(measured([95, 95, 95, 95]), base, 0.05).threshold, 95);
});

// ------------------------------------------------------------------ pipeline with real tasks

const tiny = {
  baseline: { spec: '5-4-1', generations: 4 },
  gameConfig: applyDifficulty(createConfig(), 'easy'),
  cap: 10,
  testEpisodes: 8,
  screeningEpisodes: 6,
  independentRuns: 2,
  ladder: { presets: ['ultraNano'], perceptronMaxParams: 2, perceptronMinParams: 2 },
  trainer: { populationSize: 16, eliteCount: 2, maxGenerations: 3, validationEpisodes: 3 },
  distill: { dataEpisodes: 3, maxStates: 600, epochs: 2, daggerRounds: 1, daggerEpochs: 1, recipeValidationEpisodes: 3 },
};

/** Remove values that depend on timing (elapsed time, latency, timestamps). */
function stable(value) {
  if (Array.isArray(value)) return value.map(stable);
  if (value && typeof value === 'object') {
    return Object.fromEntries(Object.entries(value)
      .filter(([k]) => !['elapsedMs', 'trainingMs', 'latencyUs', 'createdAt'].includes(k))
      .map(([k, v]) => [k, stable(v)]));
  }
  return value;
}

/** In-process pool that runs queued tasks in a scrambled order and counts calls per type. */
class ScramblingPool {
  constructor(seed = 1) {
    this.size = 4;
    this.queue = [];
    this.calls = [];
    this.state = seed;
    this.timer = null;
  }

  run(type, payload, transfer, { signal, onProgress } = {}) {
    return new Promise((resolve, reject) => {
      this.queue.push({ type, payload, resolve, reject, signal, onProgress });
      this.timer ??= setTimeout(() => this.drain(), 0);
    });
  }

  drain() {
    this.timer = null;
    while (this.queue.length) {
      this.state = (this.state * 1103515245 + 12345) % 2147483648;
      const [t] = this.queue.splice(this.state % this.queue.length, 1);
      if (t.signal?.aborted) {
        t.reject(Object.assign(new Error('Task aborted'), { name: 'AbortError' }));
        continue;
      }
      this.calls.push(t.type);
      try {
        t.resolve(runTask(t.type, t.payload, { progress: t.onProgress ?? (() => {}) }).result);
      } catch (err) {
        t.reject(err);
      }
      // Let the pipeline react (and submit more tasks) between tasks.
      if (this.queue.length) {
        this.timer = setTimeout(() => this.drain(), 0);
        return;
      }
    }
  }

  terminate() {}
}

let reference = null;
async function referenceRun() {
  reference ??= await runDiscovery({ options: tiny, pool: new InProcessPool() });
  return reference;
}

test('pipeline: baseline, levels, representatives, test verdicts and the smallest viable level', async () => {
  const r = await referenceRun();
  assert.equal(r.status, 'finished');
  const plan = planDiscovery(tiny);
  assert.equal(Object.keys(r.results).length, plan.taskCount);
  const s = r.summary;
  assert.equal(s.complete, true);
  assert.equal(s.baseline.params, 29);
  assert.equal(s.threshold, 0.95 * s.baseline.test.score.mean);
  assert.deepEqual(s.levels.map((l) => l.params), [15, 2]);
  for (const level of s.levels) {
    assert.equal(level.status, 'done');
    for (const approach of ['independent', 'distilled']) {
      const rep = level.reps[approach];
      // The representative is the best-SCREENING network of its approach (validation seeds), never chosen on test seeds.
      const best = Math.max(...level.entries.filter((e) => e.approach === approach).map((e) => e.screening.mean));
      assert.equal(rep.screening.mean, best);
      assert.equal(rep.test.scores.length, tiny.testEpisodes);
      assert.equal(rep.test.seeds.first, s.baseline.test.seeds.first, 'same test seeds as the baseline');
      assert.equal(rep.verdict.pass, rep.test.score.mean >= s.threshold);
    }
    assert.equal(level.viable, level.reps.independent.verdict.pass || level.reps.distilled.verdict.pass);
  }
  const viable = s.levels.filter((l) => l.viable).map((l) => l.params);
  assert.equal(s.smallestViable.overall?.params ?? null, viable.length ? Math.min(...viable) : null);
  assert.ok(s.references.rule.hardcoded);
});

test('pipeline: results do not depend on the order tasks run in', async () => {
  const r = await referenceRun();
  const scrambled = await runDiscovery({ options: tiny, pool: new ScramblingPool(7) });
  assert.deepEqual(stable(scrambled.results), stable(r.results));
  assert.deepEqual(stable(scrambled.summary), stable(r.summary));
});

test('pipeline: resuming from finished tasks reruns only the rest and gives the same results', async () => {
  const r = await referenceRun();
  const keys = Object.keys(r.results).filter((k) => k.startsWith('train:')).slice(0, 5);
  const completed = Object.fromEntries([...keys, 'baseline:train'].map((k) => [k, r.results[k]]));
  const pool = new ScramblingPool(3);
  const resumed = await runDiscovery({ options: tiny, pool, completed });
  assert.equal(pool.calls.length, Object.keys(r.results).length - Object.keys(completed).length);
  assert.deepEqual(stable(resumed.results), stable(r.results));
});

test('pipeline: aborting stops the run and keeps the finished tasks', async () => {
  const ctrl = new AbortController();
  let seen = 0;
  const r = await runDiscovery({
    options: tiny,
    pool: new ScramblingPool(5),
    signal: ctrl.signal,
    onEvent: (e) => {
      if (e.type === 'result' && ++seen === 4) ctrl.abort();
    },
  });
  assert.equal(r.status, 'stopped');
  assert.equal(Object.keys(r.results).length, 4);
  assert.equal(r.summary.complete, false);
});

// ------------------------------------------------------------------ pipeline with scripted results

/**
 * Pool returning scripted results: a candidate's screening and test means come from `script`
 * (by candidate id and approach), so selection and stop rules can be tested exactly.
 */
class ScriptedPool {
  constructor(script) {
    this.script = script;
    this.calls = [];
  }

  async run(type, payload, transfer, { signal } = {}) {
    await new Promise((r) => setTimeout(r, 0));
    if (signal?.aborted) throw Object.assign(new Error('Task aborted'), { name: 'AbortError' });
    this.calls.push(type);
    const scores = (mean) => Array.from({ length: 10 }, () => mean);
    const measurement = (id, mean) => ({ architecture: id, score: { mean, ci95: [mean, mean] }, scores: scores(mean), seeds: { first: 20000, count: 10 }, counts: { trainable: 1 } });
    if (type === 'discoveryReferences') return { rule: { score: { mean: 100 }, hardcoded: true }, random: { score: { mean: 0 } } };
    if (type === 'discoveryTest') return measurement(payload.model.id, payload.model.id === 'baseline' ? 100 : this.script[payload.model.id]?.test ?? 0);
    const key = `${payload.candidate.id}:${payload.approach}`;
    if (payload.candidate.family === 'baseline') return { model: { id: 'baseline' } };
    const s = this.script[key] ?? { screening: 0, test: 0 };
    return { candidateId: payload.candidate.id, approach: payload.approach, run: payload.run, params: 0, screening: { mean: s.screening }, training: {}, model: { id: key } };
  }
}

const scriptedOptions = {
  baseline: { spec: '5-4-1' },
  approaches: ['independent', 'distilled'],
  independentRuns: 1,
  ladder: { presets: ['ultraNano'], perceptronMaxParams: 2, perceptronMinParams: 1 },
};

test('representatives are chosen on screening (validation) seeds, even when another network tests better', async () => {
  const script = {
    '2-1-nobias@00011:independent': { screening: 90, test: 50 }, // best screening, weaker on test
    '1-1@00001:independent': { screening: 80, test: 120 },
  };
  const r = await runDiscovery({ options: scriptedOptions, pool: new ScriptedPool(script) });
  const two = r.summary.levels.find((l) => l.params === 2);
  assert.equal(two.reps.independent.candidate.id, '2-1-nobias@00011');
  assert.equal(two.reps.independent.verdict.pass, false);
  assert.equal(two.viable, false);
});

test('stop rule: stop after N consecutive non-viable levels; later levels are skipped and not run', async () => {
  const script = { '5-2-1@11111:independent': { screening: 10, test: 10 } }; // 15 params fails, as does everything else
  const pool = new ScriptedPool(script);
  const r = await runDiscovery({ options: { ...scriptedOptions, stopAfterFailedLevels: 2 }, pool });
  assert.equal(r.status, 'finished');
  assert.deepEqual(r.summary.levels.map((l) => l.status), ['done', 'done', 'skipped']);
  assert.equal(r.summary.stoppedAfter, 2);
  assert.equal(r.summary.smallestViable.overall, null);
  // Without the rule every level is searched.
  const full = await runDiscovery({ options: scriptedOptions, pool: new ScriptedPool(script) });
  assert.deepEqual(full.summary.levels.map((l) => l.status), ['done', 'done', 'done']);
});

test('stop rule: results do not depend on how far later levels got before the stop', async () => {
  // All levels' tasks are scheduled up front. Run once with instant tasks (later levels finish
  // before the verdicts) and once with later levels slowed down (none finish): same record.
  const script = { '5-2-1@11111:independent': { screening: 10, test: 10 } };
  const options = { ...scriptedOptions, stopAfterFailedLevels: 1 };
  class SlowSmallPool extends ScriptedPool {
    async run(type, payload, transfer, opts) {
      if (type === 'discoveryCandidate' && payload.candidate?.family === 'perceptron') await new Promise((r) => setTimeout(r, 30));
      return super.run(type, payload, transfer, opts);
    }
  }
  const fast = await runDiscovery({ options, pool: new ScriptedPool(script) });
  const slow = await runDiscovery({ options, pool: new SlowSmallPool(script) });
  assert.equal(fast.summary.stoppedAfter, 15);
  assert.deepEqual(Object.keys(fast.results).sort(), Object.keys(slow.results).sort());
  const skipped = planDiscovery(options).levels.filter((l) => l.params < 15).flatMap((l) => l.entries.map((e) => e.key));
  assert.ok(skipped.every((k) => !(k in fast.results) && !(testKey(k) in fast.results)));
  assert.deepEqual(fast.summary.levels.map((l) => [l.status, l.done]), slow.summary.levels.map((l) => [l.status, l.done]));
});

test('options: the effective trainer config is validated before any task runs', async () => {
  const errors = validateDiscoveryOptions(resolveOptions({ ...scriptedOptions, trainer: { populationSize: 10 } }));
  assert.ok(errors.some((e) => /population \(10\) must be larger than the elite count \(10\)/.test(e)), errors.join('; '));
  assert.deepEqual(validateDiscoveryOptions(resolveOptions({ ...scriptedOptions, trainer: { populationSize: 11 } })), []);
  const pool = new ScriptedPool({});
  await assert.rejects(runDiscovery({ options: { ...scriptedOptions, trainer: { populationSize: 10 } }, pool }), /elite count/);
  assert.equal(pool.calls.length, 0);
});

test('CLI resume: uses the saved options and refuses flags that would change the experiment', () => {
  const dir = mkdtempSync(path.join(tmpdir(), 'nano-discover-'));
  const out = path.join(dir, 'run.json');
  const script = path.resolve('scripts/discover.js');
  const cli = (...args) => spawnSync(process.execPath, [script, ...args], { encoding: 'utf8' });
  try {
    const first = cli('--train-baseline', '--baseline-arch', '5-2-1', '--baseline-generations', '2', '--difficulty', 'easy',
      '--cap', '2', '--test', '3', '--screening', '3', '--runs', '1', '--presets', 'none', '--max-params', '1',
      '--generations', '2', '--population', '12', '--epochs', '1', '--dagger', '0', '--workers', '2', '--out', out);
    assert.equal(first.status, 0, first.stderr);
    const saved = JSON.parse(readFileSync(out, 'utf8'));
    assert.equal(saved.options.cap, 2);

    const conflicting = cli('--resume', out, '--cap', '9');
    assert.equal(conflicting.status, 1);
    assert.match(conflicting.stderr, /remove --cap/);

    const resumed = cli('--resume', out, '--workers', '2', '--out', out);
    assert.equal(resumed.status, 0, resumed.stderr);
    assert.match(resumed.stdout, /Resuming: \d+ finished tasks and the saved options/);
    const again = JSON.parse(readFileSync(out, 'utf8'));
    assert.equal(again.options.cap, 2);
    assert.equal(again.status, 'finished');
    const strip = (r) => stable(r);
    assert.deepEqual(strip(again.results), strip(saved.results));
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('smallest viable: per approach and overall; a failing level does not hide a smaller passing one', async () => {
  const script = {
    '5-2-1@11111:distilled': { screening: 99, test: 99 },
    '1-1-nobias@00001:independent': { screening: 97, test: 97 },
  };
  const r = await runDiscovery({ options: scriptedOptions, pool: new ScriptedPool(script) });
  const sv = r.summary.smallestViable;
  assert.equal(sv.overall.params, 1);
  assert.equal(sv.overall.approach, 'independent');
  assert.equal(sv.independent.params, 1);
  assert.equal(sv.distilled.params, 15);
  assert.equal(r.summary.levels.find((l) => l.params === 2).viable, false);
});

test('summary of a partial run marks levels as running or queued', () => {
  const plan = planDiscovery(scriptedOptions);
  const first = plan.levels[0].entries[0];
  const s = summarizeDiscovery(plan, { [first.key]: { screening: { mean: 1 } } }, scriptedOptions);
  assert.deepEqual(s.levels.map((l) => l.status), ['running', 'queued', 'queued']);
  assert.equal(s.complete, false);
  assert.equal(testKey(taskKey('a@1', 'distilled', 0)), 'test:a@1:distilled:0');
});

test('CSV export: the baseline plus one row per trained network', async () => {
  const r = await referenceRun();
  const rows = discoveryRows(r.summary, r.results);
  const trained = Object.keys(r.results).filter((k) => k.startsWith('train:')).length;
  assert.equal(rows.length, trained + 1);
  assert.equal(rows.filter((row) => row.representative === true).length, 1 + 2 * r.summary.levels.length);
  const csv = discoveryCSV(r.summary, r.results).trim().split('\n');
  assert.equal(csv.length, rows.length + 1);
  assert.ok(csv[0].startsWith('level_params,candidate,'));
});

// ------------------------------------------------------------------ worker pool scheduling

/** Worker-like object that answers each message asynchronously, recording the order. */
function fakeWorkerFactory(log) {
  return () => {
    const w = {
      postMessage({ id, payload }) {
        log.push(payload.name);
        setTimeout(() => w.onmessage({ data: { id, ok: true, result: payload.name } }), 1);
      },
      terminate() {},
      onmessage: null,
      onerror: null,
    };
    return w;
  };
}

test('worker pool: higher priority first, FIFO within a priority, queued tasks can be aborted', async () => {
  const log = [];
  const pool = new WorkerPool({ size: 1, createWorker: fakeWorkerFactory(log) });
  const ctrl = new AbortController();
  const tasks = [
    pool.run('t', { name: 'a' }),
    pool.run('t', { name: 'b' }),
    pool.run('t', { name: 'c' }, [], { priority: 2 }),
    pool.run('t', { name: 'd' }, [], { signal: ctrl.signal }),
    pool.run('t', { name: 'e' }, [], { priority: 2 }),
  ];
  ctrl.abort();
  const settled = await Promise.allSettled(tasks);
  assert.deepEqual(log, ['a', 'c', 'e', 'b']); // 'a' started before the others were queued
  assert.equal(settled[3].status, 'rejected');
  assert.equal(settled[3].reason.name, 'AbortError');
  await assert.rejects(pool.run('t', { name: 'f' }, [], { signal: ctrl.signal }), { name: 'AbortError' });
  pool.terminate();
});
