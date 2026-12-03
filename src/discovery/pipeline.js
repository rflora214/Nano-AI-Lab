// Autonomous Nano AI Discovery: search for the smallest network that keeps the baseline's
// performance.
//
// PROTOCOL
//   1. Baseline: a saved model, or a 5-64-32-1 network trained here by neuroevolution.
//   2. Baseline performance: mean pipes on unseen TEST seeds (default 100 episodes, cap 200).
//   3. Candidates: levels of decreasing trainable-parameter count (see candidates.js), down to
//      the minimum (default 1 parameter).
//   4. Independent: every candidate is trained from random weights by neuroevolution
//      (default 2 runs with different seeds).
//   5. Distilled: the baseline is distilled into every candidate architecture (+ DAgger).
//   6. Screening: every trained network plays the same SCREENING validation episodes. In each
//      level, the best-screening network of each approach becomes the level's representative.
//      Choosing on validation seeds keeps the test seeds unbiased.
//   7. Test: each representative plays the baseline's exact test episodes (same seeds, config
//      and cap).
//   8. Verdict: a representative PASSES when its test mean >= (1 - tolerance) x the baseline's
//      test mean (default tolerance 5%). A level is viable when any representative passes.
//      Retention gets a paired bootstrap 95% CI (pairs = the same test seed), which says
//      whether the verdict is statistically clear.
//   9. Search continues down every level (failures are findings), unless a stop rule is set:
//      stop after N consecutive non-viable levels.
//  10. Result: the smallest viable level, overall and per approach.
//
// Every task is deterministic given its inputs, so results never depend on how many workers ran
// them or in what order. Finished tasks are reported through onEvent('result') and can be passed
// back as `completed` to resume an interrupted run bit-identically (with the SAME options).
// Tasks of smaller levels are scheduled ahead for parallelism; when the stop rule ends a run,
// their results are discarded. onEvent may already have reported some of them, so the returned
// `results`, not the events, are the run's record.

import { createConfig, cloneConfig, mergeConfig } from '../core/config.js';
import { defaultTrainerConfig, validateTrainerConfig } from '../evolution/trainer.js';
import { pairedRatioBootstrapCI95 } from '../core/stats.js';
import { parseArchitecture, Network } from '../nn/network.js';
import { deserializeModel } from '../nn/serialize.js';
import { candidateLadder, DEFAULT_PRESETS } from './candidates.js';

export const APPROACHES = Object.freeze({
  independent: { label: 'Independently trained', short: 'independent' },
  distilled: { label: 'Distilled from baseline', short: 'distilled' },
});

export function defaultDiscoveryOptions() {
  return {
    baseline: { model: null, spec: '5-64-32-1', generations: 150 },
    gameConfig: null, // null = the baseline model's game config (else defaults)
    cap: 200, // pipes per episode, everywhere (training, screening, test)
    testEpisodes: 100,
    screeningEpisodes: 100,
    tolerance: 0.05,
    scoreTarget: null, // success-rate threshold in pipes (null = cap)
    approaches: ['independent', 'distilled'],
    independentRuns: 2,
    stopAfterFailedLevels: 0, // 0 = search every level down to the minimum
    ladder: { presets: [...DEFAULT_PRESETS], perceptronMaxParams: 5, perceptronMinParams: 1, custom: [], hiddenActivation: 'tanh' },
    trainer: { populationSize: 200, eliteCount: 10, episodesPerGeneration: 3, validationEpisodes: 5, maxGenerations: 100, seed: 1 },
    distill: {
      dataEpisodes: 20, maxStates: 20000, stride: 2, epochs: 30, learningRate: 0.005, batchSize: 64, temperature: 1,
      daggerRounds: 2, daggerEpochs: 10, recipe: 'auto', recipeValidationEpisodes: 30, seed: 1,
    },
  };
}

/** Defaults filled in (one level deep for the nested groups). */
export function resolveOptions(options = {}) {
  const d = defaultDiscoveryOptions();
  const o = { ...d, ...options };
  for (const k of ['baseline', 'ladder', 'trainer', 'distill']) o[k] = { ...d[k], ...(options[k] ?? {}) };
  const md = o.baseline.model?.metadata;
  o.gameConfig = cloneConfig(o.gameConfig ?? md?.gameConfig ?? createConfig());
  return o;
}

export function validateDiscoveryOptions(o) {
  const e = [];
  const posInt = (v) => Number.isInteger(v) && v > 0;
  if (!posInt(o.cap)) e.push('episode cap must be a positive whole number');
  if (!posInt(o.testEpisodes)) e.push('test episodes must be a positive whole number');
  if (!posInt(o.screeningEpisodes)) e.push('screening episodes must be a positive whole number');
  if (!(o.tolerance >= 0 && o.tolerance < 1)) e.push('tolerance must be in [0, 1)');
  if (!o.approaches.length || o.approaches.some((a) => !APPROACHES[a])) e.push('choose at least one approach (independent, distilled)');
  if (!posInt(o.independentRuns)) e.push('independent runs must be a positive whole number');
  if (!(Number.isInteger(o.stopAfterFailedLevels) && o.stopAfterFailedLevels >= 0)) e.push('stop rule must be a whole number >= 0');
  // Validate the trainer configs the tasks will actually build (e.g. elites must be fewer than
  // the population), so a bad setting fails here and not after workers have started.
  const candidateTrainer = mergeConfig(defaultTrainerConfig(), { ...o.trainer, maxScorePerEpisode: o.cap });
  for (const msg of validateTrainerConfig(candidateTrainer)) {
    e.push(msg.startsWith('eliteCount')
      ? `population (${candidateTrainer.populationSize}) must be larger than the elite count (${candidateTrainer.eliteCount})`
      : `trainer: ${msg}`);
  }
  if (!o.baseline.model) {
    if (!posInt(o.baseline.generations)) e.push('baseline generations must be a positive whole number');
    try {
      parseArchitecture(o.baseline.spec);
    } catch (err) {
      e.push(`baseline architecture: ${err.message}`);
    }
  }
  return e;
}

/** Parameter count and template of the baseline. */
function baselineInfo(o) {
  if (o.baseline.model) {
    const { net } = deserializeModel(o.baseline.model);
    return { params: net.trainableCount, architecture: o.baseline.model.architectureString };
  }
  const net = new Network(parseArchitecture(o.baseline.spec));
  return { params: net.trainableCount, architecture: o.baseline.spec };
}

export const taskKey = (candidateId, approach, run) => `train:${candidateId}:${approach}:${run}`;
export const testKey = (trainKey) => `test:${trainKey.slice('train:'.length)}`;

/**
 * Every task of a discovery run, grouped by level. Pure: depends only on the options.
 * @returns {{ baseline: { params: number, architecture: string }, levels: object[], taskCount: number }}
 */
export function planDiscovery(options) {
  const o = resolveOptions(options);
  const baseline = baselineInfo(o);
  const ladder = candidateLadder({ ...o.ladder, excludeParams: baseline.params });
  const levels = ladder.map(({ params, candidates }) => ({
    params,
    candidates,
    entries: candidates.flatMap((candidate) => o.approaches.flatMap((approach) => {
      const runs = approach === 'independent' ? o.independentRuns : 1;
      return Array.from({ length: runs }, (_, run) => ({ key: taskKey(candidate.id, approach, run), candidate, approach, run }));
    })),
  }));
  const trainTasks = levels.reduce((n, l) => n + l.entries.length, 0);
  const testTasks = levels.length * o.approaches.length;
  return { baseline, levels, taskCount: trainTasks + testTasks + (o.baseline.model ? 1 : 2) + 1 };
}

/** The best-screening result among `entries` (ties: first in candidate order). null if any is unfinished. */
function representative(entries, results) {
  let best = null;
  for (const e of entries) {
    const r = results[e.key];
    if (!r) return null;
    if (!best || r.screening.mean > best.result.screening.mean) best = { entry: e, result: r };
  }
  return best;
}

/**
 * Verdict of one representative against the baseline (both measured on the same test seeds).
 */
export function verdict(test, baselineTest, tolerance) {
  const b = baselineTest.score.mean;
  const threshold = (1 - tolerance) * b;
  const retention = b > 0 ? test.score.mean / b : null;
  const ci = pairedRatioBootstrapCI95(test.scores, baselineTest.scores);
  const floor = 1 - tolerance;
  return {
    pass: test.score.mean >= threshold,
    threshold,
    retention,
    retentionCI: ci,
    clarity: ci[0] >= floor ? 'clear pass' : ci[1] < floor ? 'clear fail' : 'uncertain',
  };
}

/**
 * Summary of a (possibly partial) run from its plan and results. Pure; the UI calls it on every
 * update, and resumed runs rebuild the same summary from stored results.
 */
export function summarizeDiscovery(plan, results, options, { stoppedAfter = null } = {}) {
  const o = resolveOptions(options);
  const baselineTest = results['baseline:test'] ?? null;
  let stopped = false;
  const levels = plan.levels.map((level) => {
    const done = level.entries.filter((e) => results[e.key]).length;
    const reps = {};
    for (const approach of o.approaches) {
      const entries = level.entries.filter((e) => e.approach === approach);
      const rep = representative(entries, results);
      if (!rep) {
        reps[approach] = null;
        continue;
      }
      const test = results[testKey(rep.entry.key)] ?? null;
      reps[approach] = {
        key: rep.entry.key,
        candidate: rep.entry.candidate,
        run: rep.entry.run,
        screening: rep.result.screening,
        training: rep.result.training,
        test,
        verdict: test && baselineTest ? verdict(test, baselineTest, o.tolerance) : null,
      };
    }
    const verdicts = o.approaches.map((a) => reps[a]?.verdict);
    const complete = verdicts.every(Boolean);
    const status = stopped ? 'skipped' : complete ? 'done' : done || Object.values(reps).some(Boolean) ? 'running' : 'queued';
    if (stoppedAfter !== null && level.params === stoppedAfter) stopped = true;
    return {
      params: level.params,
      candidateCount: level.candidates.length,
      taskCount: level.entries.length,
      done,
      status,
      viable: complete ? verdicts.some((v) => v.pass) : null,
      reps,
      entries: level.entries.map((e) => ({ key: e.key, candidate: e.candidate, approach: e.approach, run: e.run, screening: results[e.key]?.screening ?? null })),
    };
  });

  const finished = levels.filter((l) => l.status === 'done');
  const smallest = (approach) => {
    let best = null;
    for (const l of finished) {
      for (const a of approach ? [approach] : o.approaches) {
        const r = l.reps[a];
        if (!r?.verdict?.pass) continue;
        if (!best || l.params < best.params || (l.params === best.params && r.test.score.mean > best.rep.test.score.mean)) {
          best = { params: l.params, approach: a, rep: r };
        }
      }
    }
    return best;
  };
  return {
    baseline: { ...plan.baseline, test: baselineTest },
    references: results['references'] ?? null,
    threshold: baselineTest ? (1 - o.tolerance) * baselineTest.score.mean : null,
    tolerance: o.tolerance,
    levels,
    smallestViable: {
      overall: smallest(null),
      ...Object.fromEntries(o.approaches.map((a) => [a, smallest(a)])),
    },
    complete: levels.every((l) => l.status === 'done' || l.status === 'skipped') && Boolean(baselineTest),
    stoppedAfter,
  };
}

const isAbort = (err) => err?.name === 'AbortError' || /Pool terminated|aborted/i.test(String(err?.message));

/**
 * Run (or resume) a discovery experiment.
 * @param {{ options: object, pool: { run: Function }, completed?: Record<string, object>,
 *           onEvent?: (e: object) => void, signal?: AbortSignal }} args
 * @returns {Promise<{ status: 'finished'|'stopped', summary: object, results: object }>}
 */
export async function runDiscovery({ options, pool, completed = {}, onEvent = () => {}, signal = null }) {
  const o = resolveOptions(options);
  const errors = validateDiscoveryOptions(o);
  if (errors.length) throw new Error(`Invalid discovery options: ${errors.join('; ')}`);
  const plan = planDiscovery(o);
  const results = { ...completed };
  const ctrl = new AbortController();
  const onAbort = () => ctrl.abort();
  signal?.addEventListener('abort', onAbort, { once: true });
  if (signal?.aborted) ctrl.abort();

  let closed = false;
  const emit = (e) => {
    if (closed) return;
    try {
      onEvent(e);
    } catch (err) {
      console.error('[discovery] event listener failed', err);
    }
  };
  const promises = new Map();
  const submit = (key, type, payload, priority = 0) => {
    if (results[key]) return Promise.resolve(results[key]);
    if (promises.has(key)) return promises.get(key);
    const p = pool.run(type, payload, [], {
      priority,
      signal: ctrl.signal,
      onProgress: (progress) => emit({ type: 'progress', key, progress }),
    }).then((result) => {
      if (closed) return result; // finished after the run ended (stop rule): not part of it
      results[key] = result;
      emit({ type: 'result', key, result });
      return result;
    });
    p.catch(() => {}); // tasks of levels after a stop are never awaited
    promises.set(key, p);
    return p;
  };

  const common = { gameConfig: o.gameConfig, cap: o.cap, trainer: o.trainer, distill: o.distill, screeningEpisodes: o.screeningEpisodes };
  let stoppedAfter = null;
  const summary = () => summarizeDiscovery(plan, results, o, { stoppedAfter });
  emit({ type: 'plan', plan, summary: summary() });

  try {
    // Reference agents and independent candidates do not need the baseline: start them now.
    submit('references', 'discoveryReferences', { gameConfig: o.gameConfig, cap: o.cap, episodes: o.testEpisodes, scoreTarget: o.scoreTarget }, 2);
    const baselineModel = o.baseline.model
      ? Promise.resolve(o.baseline.model)
      : submit('baseline:train', 'discoveryCandidate', {
        ...common,
        trainer: { ...o.trainer, maxGenerations: o.baseline.generations },
        candidate: { id: `baseline@${o.baseline.spec}`, family: 'baseline', spec: o.baseline.spec, featureMask: [true, true, true, true, true], bias: true, hiddenActivation: o.ladder.hiddenActivation, label: o.baseline.spec },
        approach: 'independent',
      }, 1).then((r) => r.model);
    for (const level of plan.levels) {
      for (const e of level.entries) if (e.approach === 'independent') submit(e.key, 'discoveryCandidate', { ...common, candidate: e.candidate, approach: e.approach, run: e.run });
    }
    const model = await baselineModel;
    const baselineTest = submit('baseline:test', 'discoveryTest', { model, gameConfig: o.gameConfig, cap: o.cap, episodes: o.testEpisodes, scoreTarget: o.scoreTarget }, 2);
    for (const level of plan.levels) {
      for (const e of level.entries) if (e.approach === 'distilled') submit(e.key, 'discoveryCandidate', { ...common, candidate: e.candidate, approach: e.approach, run: e.run, baselineModel: model });
    }
    await baselineTest;
    await promises.get('references');
    emit({ type: 'update', summary: summary() });

    let failedInARow = 0;
    for (const level of plan.levels) {
      await Promise.all(level.entries.map((e) => results[e.key] ?? promises.get(e.key)));
      for (const approach of o.approaches) {
        const rep = representative(level.entries.filter((e) => e.approach === approach), results);
        await submit(testKey(rep.entry.key), 'discoveryTest', { model: rep.result.model, gameConfig: o.gameConfig, cap: o.cap, episodes: o.testEpisodes, scoreTarget: o.scoreTarget }, 2);
      }
      const s = summary();
      const l = s.levels.find((x) => x.params === level.params);
      emit({ type: 'level', level: l, summary: s });
      failedInARow = l.viable ? 0 : failedInARow + 1;
      if (o.stopAfterFailedLevels > 0 && failedInARow >= o.stopAfterFailedLevels && level !== plan.levels.at(-1)) {
        stoppedAfter = level.params;
        ctrl.abort(); // drop queued tasks of the remaining levels
        // Tasks of later levels may already have finished (they are scheduled ahead for
        // parallelism). Which ones depends on timing, so discard them all: a stopped run's
        // results then depend only on the verdicts, never on how fast tasks ran.
        const keep = new Set(['references', 'baseline:train', 'baseline:test']);
        for (const l of plan.levels) {
          if (l.params < stoppedAfter) continue;
          for (const e of l.entries) keep.add(e.key).add(testKey(e.key));
        }
        for (const key of Object.keys(results)) if (!keep.has(key)) delete results[key];
        break;
      }
    }
  } catch (err) {
    if (!isAbort(err) || stoppedAfter !== null) throw err;
    const s = summary();
    emit({ type: 'stopped', summary: s });
    return { status: 'stopped', summary: s, results };
  } finally {
    signal?.removeEventListener('abort', onAbort);
  }
  const s = summary();
  emit({ type: 'done', summary: s });
  return { status: 'finished', summary: s, results };
}
