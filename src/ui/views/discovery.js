// Autonomous Discovery: search for the smallest network that keeps >= 95% of the baseline's
// performance, comparing independently trained and distilled candidates under identical
// conditions (see discovery/pipeline.js for the protocol).
//
// The run lives at module level, so it keeps going while other views are open. Every finished
// task is stored in IndexedDB (experiments store); a stopped run resumes from its finished
// tasks with identical results.

import * as db from '../../storage/db.js';
import { createConfig, applyDifficulty, DIFFICULTY_PRESETS } from '../../core/config.js';
import { PRESET_ARCHITECTURES } from '../../nn/network.js';
import { runDiscovery, planDiscovery, summarizeDiscovery, resolveOptions, validateDiscoveryOptions, APPROACHES, testKey } from '../../discovery/pipeline.js';
import { DEFAULT_PRESETS } from '../../discovery/candidates.js';
import { discoveryCSV, discoveryJSON } from '../../discovery/export.js';
import { WorkerPool, InProcessPool, defaultWorkerCount } from '../../workers/pool.js';
import { createParamsChart } from '../charts/paramsChart.js';
import { loadLabSettings } from '../../core/labSettings.js';

const FORM_KEY = 'nanoai.discoveryForm.v1';
const TRAIN = '__train__';
const APPROACH_IDS = Object.keys(APPROACHES);

const defaultForm = (lab = loadLabSettings()) => ({
  baselineId: null,
  trainArch: '5-64-32-1', trainEnv: 'controlled', trainDifficulty: 'normal', trainGenerations: 150,
  cap: lab.cap, testEpisodes: lab.evalEpisodes, screeningEpisodes: 100, tolerancePct: lab.tolerancePct,
  presets: [...DEFAULT_PRESETS], perceptronMax: 5, perceptronMin: 1,
  approaches: [...APPROACH_IDS], independentRuns: 2,
  maxGenerations: 100, populationSize: 200, daggerRounds: 2, epochs: 30,
  stopAfter: 0, workers: lab.workers ?? defaultWorkerCount(),
});

function loadForm() {
  try {
    return { ...defaultForm(), ...JSON.parse(localStorage.getItem(FORM_KEY) ?? '{}') };
  } catch {
    return defaultForm();
  }
}
const saveForm = (form) => localStorage.setItem(FORM_KEY, JSON.stringify(form));

// ---------------------------------------------------------------- run state (module level)

const run = {
  experiment: null, // { id, kind, title, createdAt, status, options, results }
  plan: null,
  summary: null,
  running: false,
  pool: null,
  controller: null,
  progress: new Map(), // task key -> latest progress text
  startedAt: 0,
  error: null,
  listeners: new Set(),
  saveTimer: null,
};
let notifyQueued = false;
function notify() {
  if (notifyQueued) return;
  notifyQueued = true;
  setTimeout(() => {
    notifyQueued = false;
    run.listeners.forEach((l) => l());
  }, 250);
}

function persist(immediate = false) {
  const exp = run.experiment;
  if (!exp || !db.isStorageAvailable()) return;
  clearTimeout(run.saveTimer);
  const write = () => db.saveExperiment(exp).catch((err) => console.error('[discovery] save failed', err));
  if (immediate) write();
  else run.saveTimer = setTimeout(write, 3000);
}

function describeProgress(p) {
  if (p.stage === 'generation') return `generation ${p.generation} / ${p.of}, champion ${p.championValidation.toFixed(1)}`;
  if (p.stage === 'distill' || p.stage === 'dagger') return p.epoch ? `${p.stage === 'dagger' ? `DAgger ${p.round}` : 'distilling'} epoch ${p.epoch} / ${p.epochs}` : p.stage;
  return p.message ?? p.stage ?? '';
}

function loadExperiment(exp) {
  run.experiment = exp;
  run.plan = planDiscovery(exp.options);
  run.summary = summarizeDiscovery(run.plan, exp.results, exp.options, { stoppedAfter: exp.stoppedAfter ?? null });
  run.error = null;
  run.progress.clear();
}

async function execute(exp, workers) {
  loadExperiment(exp);
  run.running = true;
  run.startedAt = performance.now();
  run.controller = new AbortController();
  try {
    run.pool = new WorkerPool({ size: workers });
  } catch {
    run.pool = new InProcessPool();
  }
  exp.status = 'running';
  persist(true);
  notify();
  try {
    const result = await runDiscovery({
      options: exp.options,
      pool: run.pool,
      completed: exp.results,
      signal: run.controller.signal,
      onEvent: (e) => {
        if (e.type === 'progress') run.progress.set(e.key, describeProgress(e.progress));
        else if (e.type === 'result') {
          exp.results[e.key] = e.result;
          run.progress.delete(e.key);
          run.summary = summarizeDiscovery(run.plan, exp.results, exp.options);
          persist();
        } else if (e.summary) run.summary = e.summary;
        notify();
      },
    });
    exp.status = result.status;
    exp.results = result.results; // authoritative: excludes discarded tasks of skipped levels
    exp.stoppedAfter = result.summary.stoppedAfter;
    run.summary = result.summary;
  } catch (err) {
    exp.status = 'error';
    run.error = String(err.message ?? err).split('\n')[0];
  } finally {
    run.running = false;
    run.pool?.terminate();
    run.pool = null;
    run.progress.clear();
    persist(true);
    notify();
  }
}

function stopRun() {
  if (!run.running) return;
  run.controller?.abort();
  run.pool?.terminate(); // running tasks cannot be interrupted any other way; they restart on resume
}

// ---------------------------------------------------------------- formatting

const fmt = (v, d = 1) => (v === null || v === undefined || !Number.isFinite(v) ? '—' : v.toFixed(d));
const fmtInt = (v) => (Number.isFinite(v) ? Math.round(v).toLocaleString('en-US') : '—');
const fmtPct = (v, d = 1) => (v === null || v === undefined || !Number.isFinite(v) ? '—' : `${(v * 100).toFixed(d)}%`);
const fmtTime = (ms) => {
  const s = Math.round(ms / 1000);
  return s < 120 ? `${s} s` : `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, '0')} s`;
};

function el(tag, props = {}, children = []) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === 'class') e.className = v;
    else if (k === 'text') e.textContent = v;
    else e.setAttribute(k, v);
  }
  for (const c of [].concat(children)) if (c !== null && c !== undefined && c !== false) e.append(c);
  return e;
}

function download(name, text, type) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

// ---------------------------------------------------------------- view

function template() {
  const num = (key, label, attrs = 'min="1" step="1"') => `<div class="field"><label for="d-${key}">${label}</label><input type="number" id="d-${key}" data-key="${key}" ${attrs}></div>`;
  return `
  <div class="view-header">
    <div><h1>Autonomous Discovery</h1>
      <p>Searches for the smallest network, in trainable parameters, that keeps at least 95% of the
      baseline's mean score. Each size is trained from scratch <em>and</em> distilled from the baseline;
      the best network of each approach is picked on validation seeds and judged on the baseline's own
      unseen test seeds.</p></div>
    <span class="badge muted" id="d-state">idle</span>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2>Setup</h2>
      <div class="field"><label for="d-baseline">Baseline</label><select id="d-baseline" data-key="baselineId"></select></div>
      <p class="note" id="d-baseline-note"></p>
      <div class="form-grid" id="d-train" style="margin-top:10px">
        <div class="field"><label for="d-trainArch">Baseline architecture</label><input type="text" id="d-trainArch" data-key="trainArch"></div>
        ${num('trainGenerations', 'Baseline generations')}
        <div class="field"><label for="d-trainEnv">Environment</label><select id="d-trainEnv" data-key="trainEnv"><option value="controlled">Controlled</option><option value="dynamic">Dynamic</option></select></div>
        <div class="field"><label for="d-trainDifficulty">Difficulty</label><select id="d-trainDifficulty" data-key="trainDifficulty">${Object.keys(DIFFICULTY_PRESETS).map((d) => `<option value="${d}">${d}</option>`).join('')}</select></div>
      </div>

      <h3 style="margin:16px 0 6px">Evaluation (identical for every model)</h3>
      <div class="form-grid">
        ${num('cap', 'Episode cap (pipes)')}
        ${num('tolerancePct', 'Allowed drop vs baseline (%)', 'min="0" max="99" step="1"')}
        ${num('testEpisodes', 'Test episodes (final verdict)')}
        ${num('screeningEpisodes', 'Screening episodes (validation)')}
      </div>

      <h3 style="margin:16px 0 6px">Candidates</h3>
      <div class="field"><span class="lbl">Spec architectures</span>
        <div class="row" style="flex-wrap:wrap;gap:4px 14px">${PRESET_ARCHITECTURES.filter((p) => p.id !== 'baseline').map((p) =>
          `<label class="check"><input type="checkbox" data-preset="${p.id}"> ${p.spec}</label>`).join('')}</div></div>
      <div class="form-grid" style="margin-top:10px">
        ${num('perceptronMax', 'Single-neuron family: from (params)', 'min="0" max="6" step="1"')}
        ${num('perceptronMin', '… down to (params)', 'min="1" max="6" step="1"')}
      </div>
      <p class="note">The single-neuron family tries every subset of the five inputs, with and without a bias (61 networks for 5 → 1). Set "from" to 0 to skip it.</p>

      <h3 style="margin:16px 0 6px">Approaches and training</h3>
      <div class="row" style="gap:14px">${APPROACH_IDS.map((a) => `<label class="check"><input type="checkbox" data-approach="${a}"> ${APPROACHES[a].label}</label>`).join('')}</div>
      <div class="form-grid" style="margin-top:10px">
        ${num('independentRuns', 'Independent runs per candidate')}
        ${num('maxGenerations', 'Max generations per run')}
        ${num('populationSize', 'Population', 'min="2" step="1"')}
        ${num('epochs', 'Distillation epochs')}
        ${num('daggerRounds', 'DAgger rounds', 'min="0" max="9" step="1"')}
        ${num('stopAfter', 'Stop after N failed levels (0 = never)', 'min="0" step="1"')}
        ${num('workers', 'Web Workers', 'min="1" max="32" step="1"')}
      </div>
      <p class="note" id="d-plan"></p>
      <div class="error" id="d-error" role="alert"></div>
      <div class="controls">
        <button class="btn primary" id="d-start">Start</button>
        <button class="btn" id="d-stop" disabled>Stop</button>
      </div>

      <h3 style="margin:18px 0 6px">Experiments</h3>
      <div class="row"><select id="d-experiments" style="flex:1;min-width:0"></select>
        <button class="btn small" id="d-resume" disabled>Resume</button>
        <button class="btn small" id="d-delete" disabled>Delete</button></div>
      <p class="note">Stopped runs resume from their finished tasks; the results are identical to an uninterrupted run.</p>
    </div>

    <div class="card">
      <div class="card-head"><h2>Result</h2><span class="note" style="margin:0" id="d-elapsed"></span></div>
      <div id="d-progress"></div>
      <div id="d-headline"><p class="note">Start a run, or pick a stored experiment.</p></div>
      <div class="controls">
        <button class="btn" id="d-csv" disabled>Export CSV</button>
        <button class="btn" id="d-json" disabled>Export JSON</button>
      </div>
      <p class="note" id="d-message" role="status"></p>
    </div>
  </div>

  <div class="card">
    <div class="card-head"><h2>Parameters vs performance</h2></div>
    <p class="note" style="margin:0 0 8px">Mean test score of each level's representatives with bootstrap 95% CIs, on the baseline's test seeds.</p>
    <div id="d-chart"></div>
  </div>

  <div class="card">
    <div class="card-head"><h2>Levels</h2></div>
    <div id="d-levels"><p class="note">No run yet.</p></div>
  </div>`;
}

export function render(root) {
  root.innerHTML = template();
  // The run outlives this view: callbacks that finish after navigation must not touch the DOM
  // (the outlet then holds another view).
  let mounted = true;
  const $ = (s) => root.querySelector(s);
  let form = loadForm();
  let models = [];
  let experiments = [];
  const openLevels = new Set();
  const chart = createParamsChart($('#d-chart'), { series: APPROACH_IDS.map((a) => ({ id: a, label: APPROACHES[a].label })) });

  // ------------------------------------------------------------ form
  const baselineRecord = () => models.find((m) => m.id === form.baselineId) ?? null;

  function writeForm() {
    for (const input of root.querySelectorAll('[data-key]')) {
      if (input.id === 'd-baseline') continue;
      input.value = form[input.dataset.key] ?? '';
    }
    for (const cb of root.querySelectorAll('[data-preset]')) cb.checked = form.presets.includes(cb.dataset.preset);
    for (const cb of root.querySelectorAll('[data-approach]')) cb.checked = form.approaches.includes(cb.dataset.approach);
    $('#d-baseline').value = form.baselineId ?? TRAIN;
    $('#d-train').hidden = form.baselineId !== TRAIN;
    const rec = baselineRecord();
    const md = rec?.model.metadata;
    $('#d-baseline-note').textContent = rec
      ? `${rec.model.architectureString}, ${fmtInt(rec.counts?.trainable)} trainable parameters` +
        (md?.gameConfig ? ` · ${md.gameConfig.environment.mode}/${md.gameConfig.difficulty}` : ' · no game config stored (defaults are used)') +
        (md?.trainerConfig?.maxScorePerEpisode ? `, trained with cap ${md.trainerConfig.maxScorePerEpisode}` : '') +
        '. Candidates are trained and tested in this same game config.'
      : 'A new baseline is trained by neuroevolution first; independent candidates train alongside it.';
    updatePlan();
  }

  function optionsFromForm() {
    const rec = baselineRecord();
    return resolveOptions({
      baseline: rec ? { model: rec.model } : { spec: String(form.trainArch).trim(), generations: form.trainGenerations },
      gameConfig: rec ? null : applyDifficulty(createConfig({ environment: { mode: form.trainEnv } }), form.trainDifficulty),
      cap: form.cap,
      testEpisodes: form.testEpisodes,
      screeningEpisodes: form.screeningEpisodes,
      tolerance: form.tolerancePct / 100,
      approaches: APPROACH_IDS.filter((a) => form.approaches.includes(a)),
      independentRuns: form.independentRuns,
      stopAfterFailedLevels: form.stopAfter,
      ladder: { presets: DEFAULT_PRESETS.filter((p) => form.presets.includes(p)), perceptronMaxParams: form.perceptronMax, perceptronMinParams: form.perceptronMin },
      trainer: { maxGenerations: form.maxGenerations, populationSize: form.populationSize },
      distill: { epochs: form.epochs, daggerRounds: form.daggerRounds },
    });
  }

  function formError() {
    if (form.baselineId !== TRAIN && !baselineRecord()) return 'Choose a baseline model, or train a new one.';
    if (!(Number.isInteger(form.workers) && form.workers >= 1)) return 'Web Workers must be a whole number ≥ 1.';
    const errors = validateDiscoveryOptions(optionsFromForm());
    return errors.length ? `${errors[0][0].toUpperCase()}${errors[0].slice(1)}.` : null;
  }

  function updatePlan() {
    const err = formError();
    $('#d-error').textContent = err ?? '';
    if (err) {
      $('#d-plan').textContent = '';
      return;
    }
    try {
      const plan = planDiscovery(optionsFromForm());
      const cands = plan.levels.reduce((n, l) => n + l.candidates.length, 0);
      $('#d-plan').textContent = plan.levels.length
        ? `${plan.levels.length} levels (${plan.levels.map((l) => fmtInt(l.params)).join(', ')} params), ${cands} candidate architectures, ${plan.taskCount} tasks.`
        : 'No candidate is smaller than the baseline.';
    } catch (e) {
      $('#d-error').textContent = e.message;
    }
  }

  root.addEventListener('change', onInput);
  root.addEventListener('input', onInput);
  function onInput(e) {
    const t = e.target;
    if (t.dataset?.preset) {
      form.presets = DEFAULT_PRESETS.filter((p) => (p === t.dataset.preset ? t.checked : form.presets.includes(p)));
    } else if (t.dataset?.approach) {
      form.approaches = APPROACH_IDS.filter((a) => (a === t.dataset.approach ? t.checked : form.approaches.includes(a)));
    } else if (t.dataset?.key) {
      const key = t.dataset.key;
      form[key] = t.type === 'number' ? Number(t.value) : t.value;
      if (key === 'baselineId') {
        const cap = baselineRecord()?.model.metadata?.trainerConfig?.maxScorePerEpisode;
        if (cap) form.cap = cap; // judge at the cap the baseline was trained for
        saveForm(form);
        writeForm();
        return;
      }
    } else return;
    saveForm(form);
    updatePlan();
  }

  async function loadModels() {
    if (!mounted) return;
    if (!db.isStorageAvailable()) {
      $('#d-baseline-note').textContent = 'IndexedDB is not available in this browser.';
      return;
    }
    models = (await db.listModels()).filter((m) => m.model.outputSize !== 0);
    if (!mounted) return;
    const select = $('#d-baseline');
    select.replaceChildren(
      el('option', { value: TRAIN, text: 'Train a new baseline here' }),
      ...models.map((m) => el('option', { value: m.id, text: `${m.name} v${m.version} · ${m.architecture} · ${fmtInt(m.counts?.trainable)} params` })),
    );
    if (form.baselineId !== TRAIN && !baselineRecord()) form.baselineId = models.find((m) => m.counts?.trainable >= 1000)?.id ?? models[0]?.id ?? TRAIN;
    saveForm(form);
    writeForm();
  }

  async function loadExperiments(selectId = null) {
    if (!mounted || !db.isStorageAvailable()) return;
    experiments = await db.listExperiments('discovery');
    if (!mounted) return;
    const select = $('#d-experiments');
    select.replaceChildren(...(experiments.length
      ? experiments.map((x) => el('option', { value: x.id, text: `${new Date(x.createdAt).toLocaleString()} · ${x.title} · ${x.status}` }))
      : [el('option', { value: '', text: 'No stored experiments' })]));
    select.value = selectId ?? run.experiment?.id ?? experiments[0]?.id ?? '';
    if (!run.running && !run.experiment && experiments[0]) loadExperiment(experiments.find((x) => x.id === select.value) ?? experiments[0]);
    updateAll();
  }

  $('#d-experiments').addEventListener('change', (e) => {
    if (run.running) {
      e.target.value = run.experiment?.id ?? '';
      return;
    }
    const exp = experiments.find((x) => x.id === e.target.value);
    if (exp) {
      loadExperiment(exp);
      openLevels.clear();
      updateAll();
    }
  });

  // ------------------------------------------------------------ controls
  function message(text, isError = false) {
    $('#d-message').textContent = text;
    $('#d-message').classList.toggle('error', isError);
  }

  $('#d-start').addEventListener('click', () => {
    const err = formError();
    $('#d-error').textContent = err ?? '';
    if (err || run.running) return;
    const options = optionsFromForm();
    const plan = planDiscovery(options);
    const g = options.gameConfig;
    const rec = baselineRecord();
    const exp = {
      id: db.newId('discovery'),
      kind: 'discovery',
      title: `${rec ? `${rec.name} v${rec.version}` : `new ${options.baseline.spec}`} · ${g.environment.mode}/${g.difficulty} · ${plan.levels.length} levels`,
      createdAt: Date.now(),
      status: 'running',
      options,
      results: {},
    };
    message('');
    openLevels.clear();
    execute(exp, form.workers).then(() => mounted && loadExperiments(exp.id));
    loadExperiments(exp.id);
  });

  $('#d-stop').addEventListener('click', stopRun);

  $('#d-resume').addEventListener('click', () => {
    const exp = experiments.find((x) => x.id === $('#d-experiments').value);
    if (!exp || run.running) return;
    message('');
    execute(exp, form.workers).then(() => mounted && loadExperiments(exp.id));
    updateAll();
  });

  $('#d-delete').addEventListener('click', async (e) => {
    const exp = experiments.find((x) => x.id === $('#d-experiments').value);
    if (!exp || run.running) return;
    if (e.currentTarget.dataset.confirm !== exp.id) {
      e.currentTarget.dataset.confirm = exp.id;
      e.currentTarget.textContent = 'Click again to delete';
      return;
    }
    delete e.currentTarget.dataset.confirm;
    e.currentTarget.textContent = 'Delete';
    await db.deleteExperiment(exp.id);
    if (!mounted) return;
    if (run.experiment?.id === exp.id) {
      run.experiment = null;
      run.plan = null;
      run.summary = null;
    }
    message('Experiment deleted.');
    await loadExperiments();
  });

  const stamp = () => new Date(run.experiment.createdAt).toISOString().slice(0, 19).replace(/[:T]/g, '-');
  $('#d-csv').addEventListener('click', () => {
    if (!run.summary) return;
    download(`nano-discovery-${stamp()}.csv`, discoveryCSV(run.summary, run.experiment.results), 'text/csv');
  });
  $('#d-json').addEventListener('click', () => {
    if (!run.summary) return;
    const x = run.experiment;
    download(`nano-discovery-${stamp()}.json`, discoveryJSON({ options: x.options, summary: run.summary, results: x.results, status: x.status, createdAt: new Date(x.createdAt).toISOString(), finishedAt: new Date(x.updatedAt ?? Date.now()).toISOString() }), 'application/json');
  });

  async function saveRepresentative(rep, approach) {
    const r = run.experiment.results[rep.key];
    try {
      const rec = await db.saveModel({ name: `${rep.candidate.label} · ${approach} (discovery)`, model: r.model, source: 'discovery' });
      if (!mounted) return;
      message(`Saved "${rec.name}" v${rec.version}. Play it in the Game Arena or compress it further.`);
      loadModels();
    } catch (err) {
      if (mounted) message(`Saving failed: ${err.message}`, true);
    }
  }

  // ------------------------------------------------------------ rendering
  function updateControls() {
    const selected = experiments.find((x) => x.id === $('#d-experiments').value);
    $('#d-start').disabled = run.running;
    $('#d-stop').disabled = !run.running;
    $('#d-resume').disabled = run.running || !selected || selected.status === 'finished';
    $('#d-delete').disabled = run.running || !selected;
    $('#d-csv').disabled = !run.summary;
    $('#d-json').disabled = !run.summary;
    const status = run.running ? 'running' : run.experiment?.status ?? 'idle';
    const badge = $('#d-state');
    badge.textContent = status;
    badge.className = `badge ${{ running: 'warn', finished: 'good', error: 'bad', stopped: 'muted' }[status] ?? 'muted'}`;
  }

  function renderProgress() {
    const box = $('#d-progress');
    if (!run.plan || !run.experiment) {
      box.replaceChildren();
      $('#d-elapsed').textContent = '';
      return;
    }
    const done = Object.keys(run.experiment.results).length;
    const total = run.plan.taskCount;
    $('#d-elapsed').textContent = run.running ? `running for ${fmtTime(performance.now() - run.startedAt)}` : '';
    const bar = el('div', { class: 'progress', role: 'progressbar', 'aria-valuemin': '0', 'aria-valuemax': String(total), 'aria-valuenow': String(done) }, el('span', { style: `width:${(100 * done) / Math.max(1, total)}%` }));
    const children = [el('div', { class: 'note', style: 'margin:0', text: `${done} / ${total} tasks finished${run.experiment.status === 'stopped' ? ' · stopped (resume to continue)' : ''}` }), bar];
    if (run.error) children.push(el('p', { class: 'error', text: run.error }));
    if (run.running && run.progress.size) {
      const items = [...run.progress.entries()].slice(0, 16).map(([key, text]) => el('li', {}, [el('span', { class: 'mono', text: key.replace(/^train:/, '') }), ` — ${text}`]));
      children.push(el('details', { open: '' }, [el('summary', { text: `Running now (${run.progress.size})` }), el('ul', { class: 'note' }, items)]));
    }
    box.replaceChildren(...children);
  }

  function stat(k, v, sub) {
    return el('div', { class: 'stat' }, [el('div', { class: 'k', text: k }), el('div', { class: 'v small', text: v }), sub ? el('div', { class: 'note', style: 'margin:2px 0 0', text: sub }) : null]);
  }

  function renderHeadline() {
    const s = run.summary;
    const box = $('#d-headline');
    if (!s) {
      box.replaceChildren(el('p', { class: 'note', text: 'Start a run, or pick a stored experiment.' }));
      return;
    }
    const b = s.baseline.test;
    const sv = s.smallestViable;
    const describe = (x) => (x ? `${fmtInt(x.params)} params` : s.complete ? 'none passed' : '—');
    const detail = (x) => (x ? `${x.rep.candidate.label} · ${fmt(x.rep.test.score.mean, 1)} pipes (${fmtPct(x.rep.verdict.retention, 0)}, ${x.rep.verdict.clarity})` : '');
    const ref = s.references;
    const stats = [
      stat('Baseline', b ? `${fmt(b.score.mean, 2)} pipes` : 'measuring…', b ? `${s.baseline.architecture}, ${fmtInt(s.baseline.params)} params · 95% CI ${fmt(b.score.ci95[0])}–${fmt(b.score.ci95[1])}` : `${s.baseline.architecture}`),
      stat('Pass threshold', s.threshold !== null ? `≥ ${fmt(s.threshold, 2)} pipes` : '—', `${fmtPct(1 - s.tolerance, 0)} of the baseline mean, same test seeds`),
      stat('Smallest viable', describe(sv.overall), detail(sv.overall) || (s.complete ? 'No level met the pass rule.' : 'Search in progress.')),
      ...run.experiment.options.approaches.map((a) => stat(`Smallest · ${APPROACHES[a].short}`, describe(sv[a]), detail(sv[a]))),
      stat('Reference agents', ref ? `rule ${fmt(ref.rule.score.mean, 1)} · random ${fmt(ref.random.score.mean, 1)}` : '—', 'Rule-based is HARDCODED (not learned); same test seeds'),
    ];
    const g = run.experiment.options.gameConfig;
    box.replaceChildren(
      el('div', { class: 'stats wide', style: 'margin:12px 0 6px' }, stats),
      el('p', { class: 'note', text: `${g.environment.mode}/${g.difficulty}, cap ${run.experiment.options.cap} pipes, ${run.experiment.options.testEpisodes} test episodes (seeds ${b?.seeds.first ?? 20000}+). ` +
        'Viable means the mean score passes the rule; "uncertain" means the paired 95% CI of retention straddles the threshold, so more test episodes would be needed to be sure.' }),
    );
  }

  function renderChart() {
    const s = run.summary;
    if (!s) {
      chart.update({ points: [] });
      return;
    }
    const points = [];
    for (const l of s.levels) {
      APPROACH_IDS.forEach((a, i) => {
        const r = l.reps[a];
        if (!r?.test || !r.verdict) return;
        points.push({
          params: l.params, series: i, mean: r.test.score.mean, ci: r.test.score.ci95, pass: r.verdict.pass,
          rows: [
            [r.candidate.label, ''],
            ['mean pipes', fmt(r.test.score.mean, 2)],
            ['95% CI', `${fmt(r.test.score.ci95[0])}–${fmt(r.test.score.ci95[1])}`],
            ['retention', `${fmtPct(r.verdict.retention, 0)} · ${r.verdict.pass ? 'pass' : 'fail'}`],
          ],
        });
      });
    }
    chart.update({ points, baseline: s.baseline.test?.score.mean, threshold: s.threshold, baselineParams: s.baseline.params, cap: run.experiment.options.cap });
  }

  function renderLevels() {
    const s = run.summary;
    const box = $('#d-levels');
    if (!s) {
      box.replaceChildren(el('p', { class: 'note', text: 'No run yet.' }));
      return;
    }
    const approaches = run.experiment.options.approaches;
    const head = el('tr', {}, ['Params', 'Approach', 'Representative (best on screening)', 'Screening', 'Test mean [95% CI]', 'Retention [paired 95% CI]', 'Verdict', 'Training', ''].map((t) => el('th', { text: t })));
    const rows = [];
    for (const l of s.levels) {
      approaches.forEach((a, k) => {
        const r = l.reps[a];
        const cells = [];
        if (k === 0) {
          cells.push(el('th', { scope: 'row', rowspan: String(approaches.length), class: 'mono' }, [
            fmtInt(l.params),
            el('div', { class: 'note', style: 'margin:2px 0 0', text: `${l.candidateCount} cand.` }),
            l.viable === null ? null : el('span', { class: `badge ${l.viable ? 'good' : 'bad'}`, text: l.viable ? '✓ viable' : '✗ not viable' }),
          ]));
        }
        cells.push(el('td', { text: APPROACHES[a].short }));
        if (!r) {
          const entries = l.entries.filter((e) => e.approach === a);
          const done = entries.filter((e) => e.screening).length;
          cells.push(el('td', { colspan: '7', class: 'note', text: l.status === 'skipped' ? 'skipped (stop rule)' : `${done} / ${entries.length} trained` }));
        } else {
          const v = r.verdict;
          const t = r.test;
          const train = r.training.method === 'neuroevolution'
            ? `${r.training.generations} gen · run ${r.run + 1}${r.training.stopReason === 'target-reached' ? ' · hit cap' : ''}`
            : `${r.training.recipe}`;
          cells.push(
            el('td', { text: r.candidate.label }),
            el('td', { class: 'mono', text: fmt(r.screening.mean) }),
            el('td', { class: 'mono', text: t ? `${fmt(t.score.mean)} [${fmt(t.score.ci95[0])}, ${fmt(t.score.ci95[1])}]` : 'testing…' }),
            el('td', { class: 'mono', text: v ? `${fmtPct(v.retention, 0)} [${fmtPct(v.retentionCI[0], 0)}, ${fmtPct(v.retentionCI[1], 0)}]` : '—' }),
            el('td', {}, v ? [el('span', { class: `badge ${v.pass ? 'good' : 'bad'}`, text: v.pass ? '✓ pass' : '✗ fail' }), el('div', { class: 'note', style: 'margin:2px 0 0', text: v.clarity })] : '—'),
            el('td', { class: 'note', text: train }),
          );
          const save = el('button', { class: 'btn small', text: 'Save', title: 'Save this network to the model repository' });
          save.addEventListener('click', () => saveRepresentative(r, a));
          cells.push(el('td', {}, save));
        }
        rows.push(el('tr', {}, cells));
      });
    }
    const table = el('div', { class: 'table-wide' }, el('table', {}, [el('thead', {}, head), el('tbody', {}, rows)]));

    // All trained networks per level (screening scores), for auditing the selection.
    const details = s.levels.filter((l) => l.done > 0).map((l) => {
      const d = el('details', {}, [el('summary', { text: `${fmtInt(l.params)} params: all ${l.taskCount} trained networks (screening means)` })]);
      if (openLevels.has(l.params)) d.open = true;
      d.addEventListener('toggle', () => (d.open ? openLevels.add(l.params) : openLevels.delete(l.params)));
      const repKeys = new Set(Object.values(l.reps).filter(Boolean).map((r) => r.key));
      const sorted = [...l.entries].sort((x, y) => (y.screening?.mean ?? -1) - (x.screening?.mean ?? -1));
      d.append(el('div', { class: 'table-scroll' }, el('table', {}, [
        el('thead', {}, el('tr', {}, ['Candidate', 'Approach', 'Run', 'Screening mean [95% CI]', ''].map((t) => el('th', { text: t })))),
        el('tbody', {}, sorted.map((e) => el('tr', {}, [
          el('td', { text: e.candidate.label }), el('td', { text: e.approach }), el('td', { text: e.approach === 'independent' ? String(e.run + 1) : '—' }),
          el('td', { class: 'mono', text: e.screening ? `${fmt(e.screening.mean)} [${fmt(e.screening.ci95[0])}, ${fmt(e.screening.ci95[1])}]` : 'pending' }),
          el('td', { class: 'note', text: repKeys.has(e.key) ? 'representative' : '' }),
        ]))),
      ])));
      return d;
    });
    const note = el('p', { class: 'note', text: `Screening uses ${run.experiment.options.screeningEpisodes} validation episodes (seeds 15,000+); only representatives are run on the test seeds, once each.` });
    box.replaceChildren(table, note, ...details);
  }

  function updateAll() {
    updateControls();
    renderProgress();
    renderHeadline();
    renderChart();
    renderLevels();
  }

  const onRun = () => {
    updateControls();
    renderProgress();
    renderHeadline();
    renderChart();
    renderLevels();
  };
  run.listeners.add(onRun);
  const ticker = setInterval(() => run.running && renderProgress(), 1000);

  writeForm();
  updateAll();
  loadModels().catch((err) => {
    if (mounted) $('#d-baseline-note').textContent = `Could not read models: ${err.message}`;
  });
  loadExperiments().catch((err) => mounted && message(`Could not read experiments: ${err.message}`, true));

  return () => {
    mounted = false;
    // The outlet is shared by every view: remove the delegated form listeners added to it.
    root.removeEventListener('change', onInput);
    root.removeEventListener('input', onInput);
    run.listeners.delete(onRun);
    clearInterval(ticker);
    chart.destroy();
  };
}
