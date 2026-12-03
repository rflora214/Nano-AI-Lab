// Benchmarking: random, HARDCODED rule-based and saved neural agents under identical conditions
// (same game config per environment, cap and unseen test seeds). Runs on a worker pool; the run
// lives at module level so it survives navigation. Finished runs are stored as experiments.

import * as db from '../../storage/db.js';
import { DIFFICULTY_PRESETS } from '../../core/config.js';
import { loadLabSettings } from '../../core/labSettings.js';
import { SEED_RANGES } from '../../core/seeds.js';
import {
  runBenchmark, summarizeBenchmark, validateBenchmarkOptions, defaultBenchmarkOptions, benchmarkCSV, benchmarkJSON, taskKey,
} from '../../bench/benchmark.js';
import { WorkerPool, InProcessPool, defaultWorkerCount } from '../../workers/pool.js';
import { createScatterChart } from '../charts/scatterChart.js';
import { createBarChart } from '../charts/barChart.js';
import {
  el, fmtInt, fmtNum, fmtPct, fmtBytes, fmtRatio, fmtUs, fmtCI, fmtDuration, fmtDate, download, slug, stat, modelLabel, modelOrigin,
} from '../dom.js';

const FORM_KEY = 'nanoai.benchmarkForm.v1';
const ENV_LABEL = { controlled: 'Controlled', dynamic: 'Dynamic' };

function defaultForm() {
  const lab = loadLabSettings();
  return {
    selected: ['random', 'rule'],
    referenceId: null,
    difficulty: lab.difficulty,
    environments: [...lab.environments],
    episodes: lab.evalEpisodes,
    cap: lab.cap,
    scoreTarget: lab.scoreTarget,
    seedOffset: lab.benchmarkSeedOffset,
    workers: lab.workers ?? defaultWorkerCount(),
  };
}
function loadForm() {
  try {
    return { ...defaultForm(), ...JSON.parse(localStorage.getItem(FORM_KEY) ?? '{}') };
  } catch {
    return defaultForm();
  }
}
const saveForm = (f) => localStorage.setItem(FORM_KEY, JSON.stringify(f));

// ---------------------------------------------------------------- run state (module level)

const run = {
  running: false, pool: null, controller: null, done: 0, total: 0, startedAt: 0, error: null,
  current: null, // { id, createdAt, finishedAt, status, options, entries, results }
  listeners: new Set(),
};
const notify = () => run.listeners.forEach((l) => l());

async function startRun(entries, options, workers) {
  run.running = true;
  run.error = null;
  run.done = 0;
  run.total = entries.length * options.environments.length;
  run.startedAt = performance.now();
  const leanEntries = entries.map(({ model, ...e }) => ({ ...e, architecture: model?.architectureString ?? null }));
  run.current = { id: db.newId('benchmark'), createdAt: Date.now(), finishedAt: null, status: 'running', options, entries: leanEntries, results: {} };
  run.controller = new AbortController();
  try {
    run.pool = new WorkerPool({ size: Math.min(workers, run.total) });
  } catch {
    run.pool = new InProcessPool();
  }
  notify();
  try {
    await runBenchmark({
      entries, options, pool: run.pool, signal: run.controller.signal,
      onEvent: (e) => {
        if (e.type !== 'result') return;
        run.current.results[e.key] = e.result;
        run.done = e.done;
        notify();
      },
    });
    run.current.status = 'finished';
    run.current.finishedAt = Date.now();
    if (db.isStorageAvailable()) {
      await db.saveExperiment({ ...run.current, kind: 'benchmark', title: benchmarkTitle(run.current) });
    }
  } catch (err) {
    run.current.status = 'stopped';
    run.error = err.name === 'AbortError' || err.message === 'Pool terminated' ? 'Cancelled. Partial results are shown but not saved.' : String(err.message ?? err).split('\n')[0];
  } finally {
    run.running = false;
    run.pool?.terminate();
    run.pool = null;
    notify();
  }
}

function cancelRun() {
  run.controller?.abort();
  run.pool?.terminate();
}

export function benchmarkTitle(x) {
  const o = x.options;
  return `${x.entries.length} agents · ${o.environments.join(' + ')} / ${o.difficulty} · ${o.episodes} episodes, cap ${o.cap}`;
}

// ---------------------------------------------------------------- view

export function render(root) {
  let form = loadForm();
  let models = [];
  let past = [];
  let paretoEnv = form.environments[0] ?? 'controlled';
  let shownId = null; // id of the benchmark on screen
  let resultRef = null; // reference entry id for the benchmark on screen

  root.replaceChildren(
    el('div', { class: 'view-header' }, [
      el('div', {}, [
        el('h1', { text: 'Benchmarking' }),
        el('p', { text: 'Compare the random agent, the HARDCODED rule and any saved networks under identical conditions: the same game config per environment, the same episode cap and the same unseen test seeds. Every number below is measured by running the game.' }),
      ]),
      el('span', { class: 'badge muted', id: 'b-state', text: 'idle' }),
    ]),
    el('div', { class: 'grid-2' }, [
      el('div', { class: 'card' }, [
        el('div', { class: 'card-head' }, [el('h2', { text: 'Agents' }), el('span', { class: 'note', id: 'b-count', style: 'margin:0' })]),
        el('input', { type: 'text', id: 'b-filter', class: 'model-filter', placeholder: 'Filter models…', 'aria-label': 'Filter models' }),
        el('div', { class: 'model-list', id: 'b-agents', style: 'max-height:340px' }),
        el('div', { class: 'controls' }, [
          el('button', { class: 'btn small', id: 'b-all', text: 'Select all shown' }),
          el('button', { class: 'btn small', id: 'b-none', text: 'Clear' }),
        ]),
        el('div', { class: 'field', style: 'margin-top:12px' }, [
          el('label', { for: 'b-reference', text: 'Reference network (for retention and compression ratios)' }),
          el('select', { id: 'b-reference' }),
        ]),
      ]),
      el('div', { class: 'card' }, [
        el('div', { class: 'card-head' }, [el('h2', { text: 'Conditions (identical for every agent)' })]),
        el('div', { class: 'form-grid' }, [
          field('Difficulty', el('select', { id: 'b-difficulty' }, Object.keys(DIFFICULTY_PRESETS).map((d) => el('option', { value: d, text: d })))),
          el('div', { class: 'field' }, [el('span', { class: 'lbl', text: 'Environments' }), el('div', { class: 'seg' }, ['controlled', 'dynamic'].map((m) =>
            el('label', {}, [el('input', { type: 'checkbox', name: 'b-env', value: m }), ENV_LABEL[m]])))]),
          field('Episodes per agent', el('input', { type: 'number', id: 'b-episodes', min: '1', step: '1' })),
          field('Episode cap (pipes)', el('input', { type: 'number', id: 'b-cap', min: '1', step: '1' })),
          field('Success target (pipes, empty = cap)', el('input', { type: 'number', id: 'b-target', min: '1', step: '1' })),
          field('Test seed offset', el('input', { type: 'number', id: 'b-offset', min: '0', step: '1' })),
          field('Parallel workers', el('input', { type: 'number', id: 'b-workers', min: '1', max: '64', step: '1' })),
        ]),
        el('p', { class: 'note', id: 'b-seeds' }),
        el('p', { class: 'note', text: 'Environments use the default game config with the chosen difficulty preset, so a model trained with custom physics is tested outside its training conditions. "Seen" marks the environment and difficulty a model was trained on; every other cell measures generalization.' }),
        el('div', { class: 'error', id: 'b-error', role: 'alert' }),
        el('div', { class: 'controls', style: 'margin-top:12px' }, [
          el('button', { class: 'btn primary', id: 'b-run', text: 'Run benchmark' }),
          el('button', { class: 'btn', id: 'b-cancel', text: 'Cancel', disabled: true }),
          el('span', { class: 'note', id: 'b-progress', role: 'status', style: 'margin:0' }),
        ]),
        el('div', { class: 'progress' }, el('span', { id: 'b-bar' })),
      ]),
    ]),
    el('div', { class: 'card', style: 'margin-top:14px' }, [
      el('div', { class: 'card-head' }, [
        el('h2', { id: 'b-results-title', text: 'Results' }),
        el('div', { class: 'controls', style: 'margin:0' }, [
          el('label', { for: 'b-res-ref', class: 'note', style: 'margin:0', text: 'Compare against' }),
          el('select', { id: 'b-res-ref' }),
          el('button', { class: 'btn small', id: 'b-csv', text: 'Export CSV', disabled: true }),
          el('button', { class: 'btn small', id: 'b-json', text: 'Export JSON', disabled: true }),
        ]),
      ]),
      el('div', { id: 'b-headline', class: 'stats wide', style: 'margin-bottom:12px' }),
      el('div', { class: 'table-wide', id: 'b-table' }, el('p', { class: 'note', text: 'Run a benchmark, or open a stored one below.' })),
      el('p', { class: 'note', id: 'b-conditions' }),
    ]),
    el('div', { class: 'grid-2', style: 'margin-top:14px' }, [
      el('div', { class: 'card' }, [
        el('div', { class: 'card-head' }, [el('h2', { text: 'Parameters vs performance · Pareto frontier' }), el('div', { class: 'segmented', id: 'b-pareto-env' })]),
        el('div', { id: 'b-pareto' }),
        el('p', { class: 'note', text: 'Networks only (log x-axis). Filled markers are on the frontier: no other network has fewer or equal parameters and a higher mean. Whiskers are bootstrap 95% CIs; with overlapping intervals, the frontier order is not statistically established. Reference agents are drawn as lines.' }),
      ]),
      el('div', { class: 'card' }, [
        el('div', { class: 'card-head' }, [el('h2', { text: 'Controlled vs dynamic environment' })]),
        el('div', { id: 'b-envchart' }),
        el('p', { class: 'note', text: 'Mean pipes per agent in each environment, same seeds and cap.' }),
      ]),
      el('div', { class: 'card' }, [
        el('div', { class: 'card-head' }, [el('h2', { text: 'Model size (binary file)' })]),
        el('div', { id: 'b-sizechart' }),
        el('p', { class: 'note', text: 'Compact binary encoding under each model\'s storage format (log scale). Reference agents have no model file.' }),
      ]),
      el('div', { class: 'card' }, [
        el('div', { class: 'card-head' }, [el('h2', { text: 'Inference latency per decision' })]),
        el('div', { id: 'b-latchart' }),
        el('p', { class: 'note', text: 'Median policy call including perception, timed on identical world states for every agent (log scale). Measured in a worker on this machine; it varies with load.' }),
      ]),
      el('div', { class: 'card' }, [
        el('div', { class: 'card-head' }, [el('h2', { text: 'Compression vs performance retention' })]),
        el('div', { id: 'b-retchart' }),
        el('p', { class: 'note', id: 'b-retnote', text: 'Choose a reference network to compare against.' }),
      ]),
      el('div', { class: 'card' }, [
        el('div', { class: 'card-head' }, [el('h2', { text: 'Stored benchmarks' })]),
        el('div', { class: 'list', id: 'b-past' }),
      ]),
    ]),
  );

  const $ = (s) => root.querySelector(s);

  function field(label, control) {
    control.setAttribute('aria-label', label);
    return el('div', { class: 'field' }, [el('label', { for: control.id, text: label }), control]);
  }

  // ------------------------------------------------------------ charts
  const pareto = createScatterChart($('#b-pareto'), {
    series: [{ label: 'network' }], logX: true, xLabel: 'trainable parameters (log)', yLabel: 'mean pipes',
    formatY: (v) => String(v), ariaLabel: 'Mean score versus trainable parameters with the Pareto frontier',
    filledMeans: 'on the frontier', hollowMeans: 'dominated', stepLabel: 'Pareto frontier', emptyText: 'No network results yet',
  });
  const envChart = createBarChart($('#b-envchart'), { series: [{ id: 'controlled', label: 'Controlled' }, { id: 'dynamic', label: 'Dynamic' }], format: (v) => v.toFixed(1), ariaLabel: 'Mean pipes per agent, controlled vs dynamic', unit: 'mean pipes' });
  const sizeChart = createBarChart($('#b-sizechart'), { series: [{ id: 'bytes', label: 'binary bytes' }], format: (v) => fmtInt(v), ariaLabel: 'Model size in bytes', log: true, unit: 'bytes' });
  const latChart = createBarChart($('#b-latchart'), { series: [{ id: 'lat', label: 'µs per decision' }], format: (v) => (v < 0.1 ? v.toFixed(3) : v < 10 ? v.toFixed(2) : v.toFixed(1)), ariaLabel: 'Latency per decision in microseconds', log: true, unit: 'µs' });
  const retChart = createScatterChart($('#b-retchart'), {
    series: [{ label: 'network' }], logX: true, xLabel: '× fewer trainable parameters than the reference (log)', yLabel: 'retention %',
    formatY: (v) => `${v}`, formatX: (v) => `${v}×`, ariaLabel: 'Performance retention versus compression ratio', emptyText: 'Choose a reference network',
  });

  // ------------------------------------------------------------ form
  function writeForm() {
    $('#b-difficulty').value = form.difficulty;
    for (const c of root.querySelectorAll('input[name="b-env"]')) c.checked = form.environments.includes(c.value);
    $('#b-episodes').value = form.episodes;
    $('#b-cap').value = form.cap;
    $('#b-target').value = form.scoreTarget ?? '';
    $('#b-offset').value = form.seedOffset;
    $('#b-workers').value = form.workers;
    const first = SEED_RANGES.test.start + form.seedOffset;
    $('#b-seeds').textContent = Number.isInteger(form.episodes) && form.episodes > 0
      ? `Test seeds ${fmtInt(first)}–${fmtInt(first + form.episodes - 1)}: never used for training, validation or selection. Offset 0 matches the seeds Compression and Discovery report on.`
      : '';
  }
  function readForm() {
    const num = (id) => (root.querySelector(id).value.trim() === '' ? null : Number(root.querySelector(id).value));
    form.difficulty = $('#b-difficulty').value;
    form.environments = [...root.querySelectorAll('input[name="b-env"]:checked')].map((c) => c.value);
    form.episodes = num('#b-episodes');
    form.cap = num('#b-cap');
    form.scoreTarget = num('#b-target');
    form.seedOffset = num('#b-offset') ?? 0;
    form.workers = num('#b-workers') ?? defaultWorkerCount();
    saveForm(form);
  }
  root.addEventListener('change', (e) => {
    if (e.target.closest('#b-agents')) {
      const id = e.target.value;
      form.selected = e.target.checked ? [...new Set([...form.selected, id])] : form.selected.filter((x) => x !== id);
      saveForm(form);
      renderReference();
      updateControls();
      return;
    }
    if (e.target.id === 'b-reference') {
      form.referenceId = e.target.value || null;
      saveForm(form);
      renderResults();
      return;
    }
    if (e.target.id === 'b-res-ref') {
      resultRef = e.target.value || null;
      renderResults();
      return;
    }
    if (e.target.id === 'b-filter') return;
    readForm();
    writeForm();
  });
  $('#b-filter').addEventListener('input', renderAgents);
  $('#b-all').addEventListener('click', () => {
    for (const c of root.querySelectorAll('#b-agents input')) form.selected.push(c.value);
    form.selected = [...new Set(form.selected)];
    saveForm(form);
    renderAgents();
    renderReference();
  });
  $('#b-none').addEventListener('click', () => {
    form.selected = [];
    saveForm(form);
    renderAgents();
    renderReference();
  });

  // ------------------------------------------------------------ agents
  const builtins = [
    { id: 'random', label: 'Random agent', meta: 'flaps with probability 1/33 per step · 0 parameters', badge: ['random', 'muted'] },
    { id: 'rule', label: 'Rule-based agent', meta: 'flap iff gapBottom − y < radius + 12 px · not AI', badge: ['HARDCODED', 'warn'] },
  ];
  function renderAgents() {
    const q = $('#b-filter').value.trim().toLowerCase();
    const rows = [
      ...builtins,
      ...models.map((m) => ({ id: `model:${m.id}`, label: modelLabel(m), meta: `${m.architecture} · ${fmtInt(m.counts?.trainable)} params · ${modelOrigin(m)}`, badge: ['LEARNED', 'good'] })),
    ].filter((r) => !q || `${r.label} ${r.meta}`.toLowerCase().includes(q));
    $('#b-agents').replaceChildren(...rows.map((r) => el('label', { class: 'model-row' }, [
      el('input', { type: 'checkbox', value: r.id, checked: form.selected.includes(r.id) }),
      el('span', { class: 'model-main' }, [el('span', { class: 'model-name', text: r.label }), el('span', { class: 'model-meta', text: r.meta, title: r.meta })]),
      el('span', { class: 'model-side' }, el('span', { class: `badge ${r.badge[1]}`, text: r.badge[0] })),
    ])));
    if (!rows.length) $('#b-agents').append(el('p', { class: 'note empty', text: models.length ? 'No models match the filter.' : 'No saved models yet.' }));
    $('#b-count').textContent = `${form.selected.filter((id) => id === 'random' || id === 'rule' || models.some((m) => `model:${m.id}` === id)).length} selected`;
  }
  function renderReference() {
    const chosen = models.filter((m) => form.selected.includes(`model:${m.id}`));
    if (form.referenceId && !chosen.some((m) => `model:${m.id}` === form.referenceId)) form.referenceId = null;
    if (!form.referenceId && chosen.length) {
      // Default: the selected network with the most trainable parameters (usually the baseline).
      form.referenceId = `model:${chosen.reduce((a, m) => ((m.counts?.trainable ?? 0) > (a.counts?.trainable ?? 0) ? m : a)).id}`;
    }
    $('#b-reference').replaceChildren(el('option', { value: '', text: 'None' }), ...chosen.map((m) => el('option', { value: `model:${m.id}`, text: `${modelLabel(m)} · ${m.architecture}` })));
    $('#b-reference').value = form.referenceId ?? '';
    saveForm(form);
    renderAgentsCount();
  }
  const renderAgentsCount = () => {
    $('#b-count').textContent = `${form.selected.filter((id) => id === 'random' || id === 'rule' || models.some((m) => `model:${m.id}` === id)).length} selected`;
  };

  async function loadData() {
    if (!db.isStorageAvailable()) {
      $('#b-past').replaceChildren(el('p', { class: 'note', text: 'IndexedDB is not available: saved models and stored benchmarks cannot be read.' }));
      renderAgents();
      return;
    }
    [models, past] = await Promise.all([db.listModels(), db.listExperiments('benchmark')]);
    models = models.filter((m) => m.model?.architecture?.layers?.at(-1)?.size === 1);
    renderAgents();
    renderReference();
    renderPast();
    updateControls();
  }

  function renderPast() {
    const box = $('#b-past');
    if (!past.length) {
      box.replaceChildren(el('p', { class: 'note', style: 'margin:0', text: 'No stored benchmarks yet. Finished runs are saved here automatically.' }));
      return;
    }
    box.replaceChildren(...past.slice(0, 20).map((x) => el('div', { class: 'list-item' }, [
      el('div', {}, [el('div', { text: x.title }), el('div', { class: 'meta', text: `${fmtDate(x.createdAt)} · ${x.options.split ?? 'test'} seeds from ${fmtInt(SEED_RANGES.test.start + (x.options.seedOffset ?? 0))}` })]),
      el('div', { class: 'controls', style: 'margin:0' }, [
        el('button', { class: 'btn small', text: 'Open', onclick: () => {
          if (run.running) return;
          run.current = x;
          run.error = null;
          paretoEnv = x.options.environments[0];
          notify();
        } }),
        el('button', { class: 'btn small', text: 'Delete', onclick: async (e) => {
          const b = e.currentTarget;
          if (b.dataset.confirm !== '1') {
            b.dataset.confirm = '1';
            b.textContent = 'Confirm delete';
            return;
          }
          await db.deleteExperiment(x.id);
          if (run.current?.id === x.id) run.current = null;
          past = past.filter((p) => p.id !== x.id);
          renderPast();
          notify();
        } }),
      ]),
    ])));
  }

  // ------------------------------------------------------------ run
  function buildEntries() {
    const entries = [];
    for (const id of form.selected) {
      if (id === 'random') entries.push({ id, kind: 'random', label: 'Random agent' });
      else if (id === 'rule') entries.push({ id, kind: 'rule', label: 'Rule-based agent (HARDCODED)' });
      else {
        const m = models.find((x) => `model:${x.id}` === id);
        if (m) entries.push({ id, kind: 'model', label: modelLabel(m), modelId: m.id, model: m.model });
      }
    }
    return entries;
  }

  $('#b-run').addEventListener('click', () => {
    if (run.running) return;
    readForm();
    const entries = buildEntries();
    const options = { ...defaultBenchmarkOptions(), difficulty: form.difficulty, environments: form.environments, episodes: form.episodes, cap: form.cap,
      scoreTarget: form.scoreTarget, seedOffset: form.seedOffset, referenceId: form.referenceId };
    const errors = validateBenchmarkOptions(options);
    if (!entries.length) errors.push('choose at least one agent');
    if (!(Number.isInteger(form.workers) && form.workers >= 1)) errors.push('workers must be a positive whole number');
    $('#b-error').textContent = errors.length ? `Cannot run: ${errors.join('; ')}.` : '';
    if (errors.length) return;
    paretoEnv = options.environments[0];
    startRun(entries, options, form.workers).then(loadData);
  });
  $('#b-cancel').addEventListener('click', cancelRun);

  $('#b-csv').addEventListener('click', () => {
    const x = run.current;
    if (!x) return;
    download(`benchmark-${slug(x.options.difficulty)}-${new Date(x.createdAt).toISOString().slice(0, 10)}.csv`, benchmarkCSV(summarize(x)), 'text/csv');
  });
  $('#b-json').addEventListener('click', () => {
    const x = run.current;
    if (!x) return;
    download(`benchmark-${slug(x.options.difficulty)}-${new Date(x.createdAt).toISOString().slice(0, 10)}.json`, benchmarkJSON(x));
  });

  const summarize = (x) => summarizeBenchmark(x.entries, x.results, { ...x.options, referenceId: x.id === shownId ? resultRef : x.options.referenceId });

  // ------------------------------------------------------------ results
  function updateControls() {
    $('#b-run').disabled = run.running;
    $('#b-cancel').disabled = !run.running;
    $('#b-csv').disabled = !run.current || run.running;
    $('#b-json').disabled = !run.current || run.running;
    const badge = $('#b-state');
    badge.textContent = run.running ? 'running' : run.error ? 'stopped' : run.current ? 'done' : 'idle';
    badge.className = `badge ${run.running ? 'warn' : run.error ? 'bad' : run.current ? 'good' : 'muted'}`;
    const elapsed = run.running ? ` · ${fmtDuration(performance.now() - run.startedAt)}` : '';
    $('#b-progress').textContent = run.running ? `${run.done} / ${run.total} measurements${elapsed}` : run.error ?? '';
    $('#b-progress').classList.toggle('error', Boolean(run.error) && !run.running);
    $('#b-bar').style.width = run.total ? `${(100 * run.done) / run.total}%` : '0';
  }

  function renderResults() {
    const x = run.current;
    $('#b-res-ref').disabled = !x;
    if (!x || !Object.keys(x.results).length) {
      $('#b-headline').replaceChildren();
      [pareto, retChart].forEach((c) => c.update({ points: [] }));
      [envChart, sizeChart, latChart].forEach((c) => c.update([]));
      return;
    }
    if (x.id !== shownId) {
      shownId = x.id;
      resultRef = x.options.referenceId ?? null;
    }
    $('#b-res-ref').replaceChildren(el('option', { value: '', text: 'no reference' }),
      ...x.entries.filter((e) => e.kind === 'model').map((e) => el('option', { value: e.id, text: e.label })));
    $('#b-res-ref').value = resultRef ?? '';
    const s = summarize(x);
    $('#b-results-title').textContent = `Results · ${x.status === 'finished' ? fmtDate(x.finishedAt ?? x.createdAt) : x.status}`;

    // Headline tiles: best network per environment, and the reference agents.
    const tiles = [];
    for (const env of x.options.environments) {
      const rows = s.rows.filter((r) => r.env === env);
      const nets = rows.filter((r) => r.r.agent.learned);
      const best = nets.reduce((a, r) => (!a || r.r.score.mean > a.r.score.mean || (r.r.score.mean === a.r.score.mean && r.r.counts.trainable < a.r.counts.trainable) ? r : a), null);
      const rule = rows.find((r) => r.entry.kind === 'rule');
      if (best) tiles.push(stat(`${ENV_LABEL[env]}: best network`, `${fmtNum(best.r.score.mean)} pipes`, `${best.entry.label} · ${fmtInt(best.r.counts.trainable)} params`));
      const smallest = s.pareto[env]?.length ? rows.find((r) => r.key === s.pareto[env].at(-1)) : null;
      if (rule) tiles.push(stat(`${ENV_LABEL[env]}: rule (HARDCODED)`, `${fmtNum(rule.r.score.mean)} pipes`, 'reference, not AI'));
      if (smallest && smallest !== best) tiles.push(stat(`${ENV_LABEL[env]}: frontier end`, `${fmtNum(smallest.r.score.mean)} pipes`, `${smallest.entry.label}`));
    }
    $('#b-headline').replaceChildren(...tiles);

    // Table
    const cols = [
      ['Agent', (r) => el('span', {}, [r.entry.label, ' ', el('span', { class: `badge ${r.r.agent.hardcoded ? 'warn' : r.r.agent.learned ? 'good' : 'muted'}`, text: r.r.agent.hardcoded ? 'HARDCODED' : r.r.agent.learned ? 'LEARNED' : 'random' })])],
      ['Env.', (r) => `${r.env}${r.r.seen === true ? ' (seen)' : r.r.seen === false ? ' (unseen)' : ''}`],
      ['Arch.', (r) => r.r.architecture ?? '—'],
      ['Trainable', (r) => (r.r.counts ? fmtInt(r.r.counts.trainable) : '0')],
      ['Mean', (r) => fmtNum(r.r.score.mean, 2)],
      ['95% CI', (r) => fmtCI(r.r.score.ci95)],
      ['Median', (r) => fmtNum(r.r.score.median)],
      ['Std', (r) => fmtNum(r.r.score.std)],
      ['Max', (r) => fmtInt(r.r.score.max)],
      [`Success ≥ ${x.options.scoreTarget ?? x.options.cap}`, (r) => fmtPct(r.r.successRate)],
      ['Survival (steps)', (r) => fmtInt(r.r.survivalSteps)],
      ['Binary size', (r) => fmtBytes(r.r.bytes?.binary)],
      ['Ops / decision', (r) => fmtInt(r.r.ops?.total)],
      ['Latency', (r) => fmtUs(r.r.latencyUs)],
      ['Training time', (r) => (r.r.training ? fmtDuration(r.r.training.ms) : r.r.agent.learned ? 'not recorded' : '—')],
      ['Retention', (r) => (r.retention === null ? '—' : `${fmtPct(r.retention)}${r.retentionCI && r.retention !== 1 ? ` [${fmtPct(r.retentionCI[0], 0)}, ${fmtPct(r.retentionCI[1], 0)}]` : ''}`)],
      ['× fewer params', (r) => fmtRatio(r.trainableRatio)],
      ['× smaller file', (r) => fmtRatio(r.binaryRatio)],
      ['Generalization', (r) => fmtPct(r.generalization)],
      ['Pareto', (r) => (r.r.counts ? (r.pareto ? '✓' : '') : '')],
    ];
    const tableEl = el('table', {}, [
      el('thead', {}, el('tr', {}, cols.map(([h]) => el('th', { scope: 'col', text: h })))),
      el('tbody', {}, s.rows.map((r) => el('tr', {}, cols.map(([, f], i) => {
        const v = f(r);
        return i === 0 ? el('th', { scope: 'row' }, v) : el('td', { class: 'mono', text: v });
      })))),
    ]);
    $('#b-table').replaceChildren(tableEl);
    const first = Object.values(x.results)[0];
    const ref = s.reference ? x.entries.find((e) => e.id === s.reference.id) : null;
    $('#b-conditions').textContent =
      `Every agent: ${first.score.n} ${first.split} episodes on seeds ${fmtInt(first.seeds.first)}–${fmtInt(first.seeds.first + first.seeds.count - 1)}, ` +
      `cap ${first.episodeCap} pipes, ${x.options.difficulty} difficulty. ` +
      (ref ? `Retention = mean / mean of ${ref.label} in the same environment, with a paired bootstrap 95% CI (pairs share a seed). ` : 'No reference network: retention and ratios are not computed. ') +
      'Generalization = mean in an unseen environment / mean in the environment the model was trained on. ' +
      'Training time is the recorded wall-clock time of the step that produced the model (not its ancestors). Ops count multiplies, adds and activations of the network only; perception is the same disclosed preprocessing for every agent.';

    // Pareto chart for one environment
    const envs = x.options.environments;
    if (!envs.includes(paretoEnv)) paretoEnv = envs[0];
    $('#b-pareto-env').replaceChildren(...envs.map((env) => el('button', { type: 'button', 'aria-pressed': String(env === paretoEnv), text: ENV_LABEL[env], onclick: () => {
      paretoEnv = env;
      renderResults();
    } })));
    const envRows = s.rows.filter((r) => r.env === paretoEnv);
    const netRows = envRows.filter((r) => r.r.counts);
    const front = netRows.filter((r) => r.pareto);
    pareto.update({
      points: netRows.map((r) => ({
        x: r.r.counts.trainable, y: r.r.score.mean, ci: r.r.score.ci95, filled: r.pareto,
        label: r.pareto ? r.r.architecture : null,
        title: r.entry.label,
        rows: [[`${fmtNum(r.r.score.mean, 2)}`, 'mean pipes'], [fmtCI(r.r.score.ci95), '95% CI'], [fmtInt(r.r.counts.trainable), 'trainable params'], [r.pareto ? 'yes' : 'no', 'on frontier']],
      })),
      step: front.map((r) => ({ x: r.r.counts.trainable, y: r.r.score.mean })),
      refs: envRows.filter((r) => !r.r.counts).map((r) => ({ y: r.r.score.mean, label: `${r.entry.kind === 'rule' ? 'rule' : 'random'} ${fmtNum(r.r.score.mean)}`, dash: r.entry.kind === 'rule' ? '5 4' : '2 3' })),
    });

    // Bars: one category per agent.
    const agents = x.entries.filter((e) => envs.some((env) => x.results[taskKey(e.id, env)]));
    const res = (e, env) => x.results[taskKey(e.id, env)];
    const anyEnv = (e) => envs.map((env) => res(e, env)).find(Boolean);
    envChart.update(agents.map((e) => ({
      label: e.label,
      values: Object.fromEntries(envs.map((env) => [env, res(e, env)?.score.mean])),
      rows: Object.fromEntries(envs.map((env) => [env, res(e, env) ? [[fmtCI(res(e, env).score.ci95), '95% CI']] : []])),
    })));
    const nets = agents.filter((e) => anyEnv(e)?.bytes);
    sizeChart.update(nets.map((e) => ({ label: e.label, values: { bytes: anyEnv(e).bytes.binary }, rows: { bytes: [[anyEnv(e).scheme, 'storage format'], [fmtInt(anyEnv(e).counts.trainable), 'trainable params']] } })));
    latChart.update(agents.map((e) => {
      const rs = envs.map((env) => res(e, env)).filter(Boolean);
      const v = rs.reduce((a, r) => a + r.latencyUs, 0) / rs.length;
      return { label: e.label, values: { lat: v }, rows: { lat: anyEnv(e).networkLatencyUs ? [[fmtUs(anyEnv(e).networkLatencyUs), 'network only'], [fmtInt(anyEnv(e).ops.total), 'ops']] : [] } };
    }));

    // Compression vs retention (relative to the reference, per environment shown in the Pareto chart).
    const retRows = envRows.filter((r) => r.r.counts && r.retention !== null && r.trainableRatio !== null);
    retChart.update({
      points: retRows.map((r) => ({
        x: r.trainableRatio, y: r.retention * 100, ci: r.retentionCI ? r.retentionCI.map((v) => Math.min(v * 100, 1e6)) : null, filled: r.retention >= 0.95,
        title: r.entry.label,
        rows: [[fmtPct(r.retention), 'retention'], [fmtRatio(r.trainableRatio), 'fewer params'], [fmtRatio(r.binaryRatio), 'smaller file']],
      })),
      refs: retRows.length ? [{ y: 100, label: 'reference 100%' }, { y: 95, label: 'pass ≥ 95%', dash: '5 4' }] : [],
    });
    $('#b-retnote').textContent = s.reference
      ? `${ENV_LABEL[paretoEnv]} environment, relative to ${x.entries.find((e) => e.id === s.reference.id)?.label}. Filled = at least 95% retained. Whiskers: paired bootstrap 95% CI. Above 100% the network beat the reference.`
      : 'Choose a reference network to compare against.';
  }

  const onRun = () => {
    updateControls();
    renderResults();
  };
  run.listeners.add(onRun);
  writeForm();
  onRun();
  loadData().catch((err) => {
    $('#b-past').replaceChildren(el('p', { class: 'error', text: `Could not read storage: ${err.message}` }));
  });
  const tick = setInterval(() => run.running && updateControls(), 1000);

  return () => {
    run.listeners.delete(onRun);
    clearInterval(tick);
    [pareto, retChart, envChart, sizeChart, latChart].forEach((c) => c.destroy());
  };
}
