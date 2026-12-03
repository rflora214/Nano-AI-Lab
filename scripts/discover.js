// Autonomous discovery from the command line, in parallel on worker_threads.
//
//   node scripts/discover.js --baseline exports/baseline-normal.json --out exports/discovery.json --csv exports/discovery.csv
//   node scripts/discover.js --train-baseline --env controlled --difficulty normal
//
//   --baseline <file>        baseline model (JSON); its game config and training cap are used
//   --train-baseline         train the baseline here instead (--baseline-arch, --baseline-generations)
//   --env, --difficulty      game config when training the baseline (default controlled / normal)
//   --cap                    pipes per episode (default: the baseline's training cap, else 200)
//   --test, --screening      test / screening episodes (default 100 / 100)
//   --tolerance              allowed drop vs the baseline (default 0.05)
//   --approaches             independent,distilled (default both)
//   --runs                   independent training runs per candidate (default 2)
//   --generations, --population, --seed       neuroevolution settings for candidates
//   --epochs, --dagger                        distillation settings
//   --presets                comma list of small,micro,nano,ultraNano,minimal ("none" for none)
//   --max-params, --min-params                range of the perceptron family (default 5 .. 1)
//   --stop-after             stop after N consecutive non-viable levels (default 0 = never)
//   --workers                worker threads (default: cores - 1)
//   --resume <file>          continue an earlier --out file with ITS saved options and finished
//                            tasks; only --out, --csv and --workers may be given with it
//   --out <file>             full results (JSON, includes every trained model)
//   --csv <file>             one row per trained network

import { readFile, writeFile, mkdir } from 'node:fs/promises';
import path from 'node:path';
import { createConfig, applyDifficulty } from '../src/core/config.js';
import { runDiscovery, planDiscovery, resolveOptions, validateDiscoveryOptions, APPROACHES } from '../src/discovery/pipeline.js';
import { discoveryCSV, discoveryJSON } from '../src/discovery/export.js';
import { DEFAULT_PRESETS } from '../src/discovery/candidates.js';
import { createNodePool, defaultNodeWorkers } from './lib/node-pool.js';

const args = {};
const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; i++) {
  const a = argv[i];
  if (!a.startsWith('--')) continue;
  const next = argv[i + 1];
  if (next === undefined || next.startsWith('--')) args[a.slice(2)] = true;
  else {
    args[a.slice(2)] = next;
    i++;
  }
}
const num = (k, d) => (args[k] === undefined ? d : Number(args[k]));

// Flags that do not change the experiment (and so are allowed with --resume).
const RUN_FLAGS = new Set(['resume', 'out', 'csv', 'workers']);

let options;
let completed = {};
if (args.resume) {
  // A resumed run reuses finished tasks, so it must use exactly the options that produced them:
  // they are read from the file, and flags that would change the experiment are refused.
  const conflicting = Object.keys(args).filter((k) => !RUN_FLAGS.has(k));
  if (conflicting.length) {
    console.error(`--resume uses the options saved in ${args.resume}; remove ${conflicting.map((k) => `--${k}`).join(', ')} ` +
      '(only --out, --csv and --workers can be given with --resume).');
    process.exit(1);
  }
  const saved = JSON.parse(await readFile(args.resume, 'utf8'));
  if (saved.format !== 'nano-ai-lab/discovery' || !saved.options || !saved.results) {
    console.error(`${args.resume} is not a discovery results file (written by --out).`);
    process.exit(1);
  }
  options = resolveOptions(saved.options);
  completed = saved.results;
  console.log(`Resuming: ${Object.keys(completed).length} finished tasks and the saved options from ${args.resume}`);
} else {
  if (!args.baseline && !args['train-baseline']) {
    console.error('Usage: node scripts/discover.js (--baseline <model.json> | --train-baseline | --resume <results.json>) [options]; see the header of this file.');
    process.exit(1);
  }
  const baselineModel = args.baseline ? JSON.parse(await readFile(args.baseline, 'utf8')) : null;
  const gameConfig = baselineModel
    ? null
    : applyDifficulty(createConfig({ environment: { mode: args.env ?? 'controlled' } }), args.difficulty ?? 'normal');
  const presets = args.presets === undefined ? [...DEFAULT_PRESETS] : args.presets === 'none' ? [] : String(args.presets).split(',');
  options = resolveOptions({
    baseline: baselineModel
      ? { model: baselineModel }
      : { spec: args['baseline-arch'] ?? '5-64-32-1', generations: num('baseline-generations', 150) },
    gameConfig,
    cap: num('cap', baselineModel?.metadata?.trainerConfig?.maxScorePerEpisode ?? 200),
    testEpisodes: num('test', 100),
    screeningEpisodes: num('screening', 100),
    tolerance: num('tolerance', 0.05),
    approaches: args.approaches ? String(args.approaches).split(',') : Object.keys(APPROACHES),
    independentRuns: num('runs', 2),
    stopAfterFailedLevels: num('stop-after', 0),
    ladder: { presets, perceptronMaxParams: num('max-params', 5), perceptronMinParams: num('min-params', 1) },
    trainer: { maxGenerations: num('generations', 100), populationSize: num('population', 200), seed: num('seed', 1) },
    distill: { epochs: num('epochs', 30), daggerRounds: num('dagger', 2) },
  });
}

const optionErrors = validateDiscoveryOptions(options);
if (optionErrors.length) {
  console.error(`Invalid options: ${optionErrors.join('; ')}`);
  process.exit(1);
}

const plan = planDiscovery(options);
const workers = num('workers', defaultNodeWorkers());
const g = options.gameConfig;
console.log(`Baseline ${plan.baseline.architecture} (${plan.baseline.params} trainable params) | ${g.environment.mode}/${g.difficulty} | cap ${options.cap} pipes`);
console.log(`Levels: ${plan.levels.map((l) => `${l.params}p×${l.candidates.length}`).join(' ')} | ${plan.taskCount} tasks on ${workers} workers`);
console.log(`Pass rule: test mean >= ${((1 - options.tolerance) * 100).toFixed(0)}% of the baseline's, same ${options.testEpisodes} test seeds\n`);

const pool = createNodePool(workers);
const createdAt = new Date().toISOString();
const t0 = performance.now();
let finished = Object.keys(completed).length;
const save = async (status, summary, results) => {
  if (args.out) {
    await mkdir(path.dirname(path.resolve(args.out)), { recursive: true });
    await writeFile(args.out, discoveryJSON({ options, summary, results, status, createdAt, finishedAt: new Date().toISOString() }));
  }
  if (args.csv) {
    await mkdir(path.dirname(path.resolve(args.csv)), { recursive: true });
    await writeFile(args.csv, discoveryCSV(summary, results));
  }
};
const elapsed = () => `${((performance.now() - t0) / 1000).toFixed(0).padStart(5)} s`;
const fmt = (v, d = 1) => (v === null || v === undefined || !Number.isFinite(v) ? '—' : v.toFixed(d));

let lastSave = 0;
const live = { ...completed }; // finished tasks so far, for periodic saves (resumable with --resume)
const result = await runDiscovery({
  options,
  pool,
  completed,
  onEvent: (e) => {
    if (e.type === 'result') {
      finished++;
      live[e.key] = e.result;
      const r = e.result;
      let line;
      if (e.key === 'references') line = `rule-based (HARDCODED) ${fmt(r.rule.score.mean)} | random ${fmt(r.random.score.mean)}`;
      else if (e.key.startsWith('test:') || e.key === 'baseline:test') line = `${r.architecture} test mean ${fmt(r.score.mean)} [${fmt(r.score.ci95[0])}, ${fmt(r.score.ci95[1])}]`;
      else line = `${r.params}p ${r.approach.padEnd(11)} screening ${fmt(r.screening.mean).padStart(6)}  ${r.training.method === 'neuroevolution' ? `${r.training.generations} gen (${r.training.stopReason})` : r.training.recipe}  ${(r.elapsedMs / 1000).toFixed(1)} s`;
      console.log(`${elapsed()} [${String(finished).padStart(3)}/${plan.taskCount}] ${e.key.padEnd(46)} ${line}`);
      if (args.out && performance.now() - lastSave > 30000) {
        lastSave = performance.now();
        writeFile(args.out, discoveryJSON({ options, summary: null, results: live, status: 'running', createdAt })).catch(() => {});
      }
    } else if (e.type === 'level') {
      const l = e.level;
      const reps = Object.entries(l.reps).map(([a, r]) => `${a} ${r.candidate.id} ${fmt(r.test.score.mean)} (${fmt(r.verdict.retention * 100, 0)}%, ${r.verdict.pass ? 'PASS' : 'fail'}, ${r.verdict.clarity})`);
      console.log(`\n=== level ${l.params} params: ${l.viable ? 'VIABLE' : 'not viable'} — ${reps.join(' | ')}\n`);
    }
  },
});
pool.terminate();
await save(result.status, result.summary, result.results);

const s = result.summary;
const b = s.baseline.test;
console.log(`\n${result.status} in ${((performance.now() - t0) / 60000).toFixed(1)} min`);
console.log(`Baseline ${s.baseline.architecture}: ${fmt(b.score.mean, 2)} pipes [${fmt(b.score.ci95[0])}, ${fmt(b.score.ci95[1])}] — pass threshold ${fmt(s.threshold, 2)}`);
console.log(`References: rule-based (HARDCODED) ${fmt(s.references.rule.score.mean, 2)}, random ${fmt(s.references.random.score.mean, 2)}\n`);
console.log('params  approach     candidate                    screening   test mean [95% CI]        retention [paired 95% CI]   verdict');
for (const l of s.levels) {
  for (const [a, r] of Object.entries(l.reps)) {
    if (!r?.test) {
      console.log(`${String(l.params).padStart(6)}  ${a.padEnd(11)}  ${l.status}`);
      continue;
    }
    const v = r.verdict;
    console.log(`${String(l.params).padStart(6)}  ${a.padEnd(11)}  ${r.candidate.id.padEnd(27)}  ${fmt(r.screening.mean).padStart(9)}   ` +
      `${fmt(r.test.score.mean).padStart(6)} [${fmt(r.test.score.ci95[0]).padStart(5)}, ${fmt(r.test.score.ci95[1]).padStart(5)}]     ` +
      `${fmt(v.retention * 100).padStart(6)}% [${fmt(v.retentionCI[0] * 100, 0)}, ${fmt(v.retentionCI[1] * 100, 0)}]%`.padEnd(30) +
      `   ${v.pass ? 'PASS' : 'fail'} (${v.clarity})`);
  }
}
const sv = s.smallestViable;
const desc = (x) => (x ? `${x.params} params — ${x.rep.candidate.label} (${x.approach}), ${fmt(x.rep.test.score.mean, 2)} pipes` : 'none');
console.log(`\nSmallest viable overall:     ${desc(sv.overall)}`);
for (const a of options.approaches) console.log(`Smallest viable ${a.padEnd(12)} ${desc(sv[a])}`);
if (args.out) console.log(`\nSaved ${args.out}`);
if (args.csv) console.log(`Saved ${args.csv}`);
