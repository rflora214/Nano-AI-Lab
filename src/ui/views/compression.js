// Model Compression: run one compression method on a saved model and compare it before and
// after under identical conditions (same game config, cap and unseen test seeds).
//
// Jobs run in a dedicated Web Worker. The job and its last result live at module level, so
// they survive navigating to other views.

import * as db from '../../storage/db.js';
import { deserializeModel, modelToJSON, modelFromJSON, serializeModel } from '../../nn/serialize.js';
import { architectureToString } from '../../nn/network.js';
import { ACTIVATION_NAMES } from '../../nn/activations.js';
import { METHODS, layerReducedSpec } from '../../compress/jobs.js';
import { QUANT_SCHEMES } from '../../compress/quantize.js';
import { RECIPES } from '../../compress/distill.js';
import { WorkerPool, InProcessPool } from '../../workers/pool.js';
import { loadLabSettings } from '../../core/labSettings.js';

const FORM_KEY = 'nanoai.compressionForm.v1';

const FIELDS = [
  { key: 'architecture', label: 'Student architecture', type: 'text', methods: ['distill'], hint: 'e.g. 5-8-1 (same inputs as the source)' },
  { key: 'hiddenActivation', label: 'Student hidden activation', type: 'select', methods: ['distill', 'layerReduction'], options: ACTIVATION_NAMES.filter((a) => a !== 'step').map((a) => [a, a]) },
  { key: 'epochs', label: 'Epochs', type: 'number', methods: ['distill', 'layerReduction'], attrs: 'min="1" step="1"' },
  { key: 'temperature', label: 'Temperature (0 = hard labels)', type: 'number', methods: ['distill', 'layerReduction'], attrs: 'min="0" step="0.5"' },
  { key: 'daggerRounds', label: 'DAgger rounds', type: 'number', methods: ['distill', 'layerReduction'], attrs: 'min="0" max="9" step="1"' },
  { key: 'fractionPct', label: 'Remove (%)', type: 'number', methods: ['magnitudePrune', 'neuronPrune'], attrs: 'min="0" max="99" step="1"' },
  { key: 'clusters', label: 'Shared values (clusters)', type: 'number', methods: ['share'], attrs: 'min="1" step="1"' },
  { key: 'scope', label: 'Cluster scope', type: 'select', methods: ['share'], options: [['global', 'whole network'], ['layer', 'per layer']] },
  { key: 'includeBiases', label: 'Share biases too', type: 'checkbox', methods: ['share'] },
  { key: 'tolerancePct', label: 'Allowed score drop (%)', type: 'number', methods: ['inputElimination'], attrs: 'min="0" max="100" step="1"' },
  { key: 'recipe', label: 'Training recipe', type: 'select', methods: ['distill', 'layerReduction', 'magnitudePrune', 'neuronPrune', 'share', 'inputElimination'],
    options: [['auto', 'Auto: try all, keep the best on validation'], ...Object.entries(RECIPES).map(([id, r]) => [id, r.label])] },
  { key: 'validationEpisodes', label: 'Validation episodes per candidate', type: 'number', methods: ['distill', 'layerReduction', 'magnitudePrune', 'neuronPrune', 'share', 'inputElimination'], attrs: 'min="1" step="1"' },
  { key: 'scheme', label: 'Storage format', type: 'select', methods: ['quantize'], options: Object.values(QUANT_SCHEMES).map((s) => [s.id, s.label]) },
  { key: 'finetune', label: 'Fine-tune afterwards (distill from the source)', type: 'checkbox', methods: ['magnitudePrune', 'neuronPrune', 'share', 'inputElimination'] },
  { key: 'finetuneEpochs', label: 'Fine-tune epochs', type: 'number', methods: ['magnitudePrune', 'neuronPrune', 'share', 'inputElimination'], attrs: 'min="1" step="1"' },
];

const defaultForm = (lab = loadLabSettings()) => ({
  modelId: null,
  method: 'magnitudePrune',
  cap: lab.cap,
  evalEpisodes: lab.evalEpisodes,
  architecture: '5-8-1',
  hiddenActivation: 'tanh',
  epochs: 30,
  temperature: 1,
  daggerRounds: 1,
  fractionPct: 50,
  clusters: 8,
  scope: 'global',
  includeBiases: false,
  tolerancePct: lab.tolerancePct,
  validationEpisodes: 30,
  scheme: 'int8',
  finetune: true,
  finetuneEpochs: 30,
  recipe: 'auto',
});

function loadForm() {
  try {
    return { ...defaultForm(), ...JSON.parse(localStorage.getItem(FORM_KEY) ?? '{}') };
  } catch {
    return defaultForm();
  }
}
const saveForm = (form) => localStorage.setItem(FORM_KEY, JSON.stringify(form));

// Module-level job state (survives view changes).
const job = { pool: null, running: false, startedAt: 0, progress: '', result: null, error: null, request: null, listeners: new Set() };
const notify = () => job.listeners.forEach((l) => l());

function workerPool() {
  if (!job.pool) {
    try {
      job.pool = new WorkerPool({ size: 1 });
    } catch {
      job.pool = new InProcessPool();
    }
  }
  return job.pool;
}

function jobOptions(form) {
  return {
    evalEpisodes: form.evalEpisodes,
    architecture: form.architecture,
    hiddenActivation: form.hiddenActivation,
    epochs: form.epochs,
    temperature: form.temperature,
    daggerRounds: form.daggerRounds,
    fraction: form.fractionPct / 100,
    clusters: form.clusters,
    scope: form.scope,
    includeBiases: form.includeBiases,
    tolerance: form.tolerancePct / 100,
    validationEpisodes: form.validationEpisodes,
    scheme: form.scheme,
    finetune: form.finetune,
    finetuneEpochs: form.finetuneEpochs,
    recipe: form.recipe,
  };
}

async function startJob(record, form) {
  job.running = true;
  job.error = null;
  job.result = null;
  job.startedAt = performance.now();
  job.progress = 'Starting…';
  job.request = { method: form.method, parentName: `${record.name} v${record.version}`, parentId: record.id, startedAt: Date.now() };
  notify();
  try {
    job.result = await workerPool().run('compress', {
      model: record.model,
      method: form.method,
      options: jobOptions(form),
      cap: form.cap,
      parentName: job.request.parentName,
      parentId: record.id,
    }, [], {
      onProgress: (p) => {
        if (p.message) job.progress = p.message;
        else if (p.epoch) job.progress = `${p.stage === 'dagger' ? `DAgger round ${p.round}` : p.stage === 'finetune' ? 'Fine-tuning' : 'Distilling'}: epoch ${p.epoch} / ${p.epochs}, loss ${p.loss.toFixed(4)}`;
        notify();
      },
    });
    recordExperiment(job.result, job.request, form.cap);
  } catch (err) {
    job.error = err.message === 'Pool terminated' ? 'Cancelled.' : String(err.message ?? err).split('\n')[0];
  } finally {
    job.running = false;
    notify();
  }
}

/** Keep a record of every finished run for Experiment History (metrics only; the model is saved on request). */
function recordExperiment(r, request, cap) {
  if (!db.isStorageAvailable()) return;
  const finishedAt = Date.now();
  const { model, ...rest } = r;
  db.saveExperiment({
    id: db.newId('compression'),
    kind: 'compression',
    title: `${METHODS[r.method].label}: ${request.parentName} → ${r.after.architecture}${r.after.scheme !== 'float32' ? ` (${r.after.scheme})` : ''}`,
    createdAt: request.startedAt ?? finishedAt - r.elapsedMs, // when the run started
    finishedAt,
    status: 'finished',
    options: { method: r.method, options: r.options, cap, parent: { name: request.parentName, id: request.parentId } },
    results: rest,
  }).catch((err) => console.error('[compression] could not record experiment', err));
}

function cancelJob() {
  if (!job.running) return;
  job.pool?.terminate();
  job.pool = null;
}

// ---------------------------------------------------------------- formatting

const fmtInt = (v) => (Number.isFinite(v) ? Math.round(v).toLocaleString('en-US') : '—');
const fmtBytes = (v) => (Number.isFinite(v) ? `${v.toLocaleString('en-US')} B` : '—');
const fmtRatio = (v) => (v === null || !Number.isFinite(v) ? '—' : `${v >= 10 ? v.toFixed(1) : v.toFixed(2)}×`);
const fmtPct = (v) => (v === null || !Number.isFinite(v) ? '—' : `${(v * 100).toFixed(1)}%`);

function el(tag, props = {}, children = []) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === 'class') e.className = v;
    else if (k === 'text') e.textContent = v;
    else e.setAttribute(k, v);
  }
  for (const c of [].concat(children)) if (c !== null && c !== undefined) e.append(c);
  return e;
}

function template() {
  const field = (f) => {
    const id = `c-${f.key}`;
    if (f.type === 'checkbox') {
      return `<div class="field" data-for="${f.methods.join(' ')}"><label class="check"><input type="checkbox" id="${id}" data-key="${f.key}"> ${f.label}</label></div>`;
    }
    const control = f.type === 'select'
      ? `<select id="${id}" data-key="${f.key}">${f.options.map(([v, t]) => `<option value="${v}">${t}</option>`).join('')}</select>`
      : `<input type="${f.type}" id="${id}" data-key="${f.key}" ${f.attrs ?? ''}>`;
    return `<div class="field" data-for="${f.methods.join(' ')}"><label for="${id}">${f.label}</label>${control}${f.hint ? `<span class="note" style="margin:2px 0 0">${f.hint}</span>` : ''}</div>`;
  };
  return `
  <div class="view-header">
    <div><h1>Model Compression</h1>
      <p>Shrink a saved model with one method at a time and compare it before and after on the same
      unseen test seeds. Chain methods by saving a result and compressing it again; quantize last.</p></div>
    <span class="badge muted" id="c-state">idle</span>
  </div>

  <div class="grid-2">
    <div class="card">
      <div class="card-head"><h2>Source model</h2>
        <label class="btn small" for="c-import" title="Add a model JSON file (e.g. from scripts/train.js) to the repository">Import JSON</label>
        <input type="file" id="c-import" accept="application/json,.json" hidden>
      </div>
      <div class="field"><label for="c-model">Model from the repository</label><select id="c-model"></select></div>
      <div id="c-source" class="note" style="margin:8px 0 0">Loading…</div>

      <h3 style="margin:16px 0 6px">Method</h3>
      <div class="field"><label for="c-method">Compression method</label>
        <select id="c-method" data-key="method">${Object.entries(METHODS).map(([id, m]) => `<option value="${id}">${m.label}</option>`).join('')}</select></div>
      <p class="note" id="c-method-note" style="margin:6px 0 10px"></p>
      <div class="form-grid">${FIELDS.map(field).join('')}</div>

      <h3 style="margin:16px 0 6px">Evaluation (identical for before and after)</h3>
      <div class="form-grid">
        <div class="field"><label for="c-cap">Episode cap (pipes)</label><input type="number" id="c-cap" data-key="cap" min="1" step="1"></div>
        <div class="field"><label for="c-evalEpisodes">Test episodes</label><input type="number" id="c-evalEpisodes" data-key="evalEpisodes" min="1" step="1"></div>
      </div>
      <div class="error" id="c-error" role="alert"></div>
      <div class="controls" style="margin-top:12px">
        <button class="btn primary" id="c-run">Run</button>
        <button class="btn" id="c-cancel" disabled>Cancel</button>
        <span class="note" id="c-progress" role="status" style="margin:0"></span>
      </div>
    </div>

    <div class="card">
      <div class="card-head"><h2>Before / after</h2><span class="note" style="margin:0" id="c-elapsed"></span></div>
      <div id="c-result"><p class="note">Run a method to see the comparison.</p></div>
      <div class="controls" style="margin-top:12px">
        <button class="btn" id="c-save" disabled>Save result to model repository</button>
        <button class="btn" id="c-export" disabled>Export JSON</button>
      </div>
      <p class="note" id="c-message" role="status"></p>
    </div>
  </div>`;
}

export function render(root) {
  root.innerHTML = template();
  const $ = (s) => root.querySelector(s);
  let form = loadForm();
  let models = [];

  // ------------------------------------------------------------ form
  function writeForm() {
    for (const input of root.querySelectorAll('[data-key]')) {
      const v = form[input.dataset.key];
      if (input.type === 'checkbox') input.checked = Boolean(v);
      else input.value = v ?? '';
    }
    const method = form.method;
    for (const f of root.querySelectorAll('[data-for]')) f.hidden = !f.dataset.for.split(' ').includes(method);
    const record = selectedRecord();
    let note = `Removes: ${METHODS[method].removes}.`;
    if (method === 'layerReduction' && record) {
      try {
        note += ` Student: ${layerReducedSpec(deserializeModel(record.model).net)}.`;
      } catch (err) {
        note += ` ${err.message}.`;
      }
    }
    if (method === 'quantize') note += ' The parameter counts stay the same; only the bytes per value change.';
    if (['distill', 'layerReduction'].includes(method)) note += ' The student starts from random weights and learns from game states the source visits (training seeds).';
    if (method !== 'quantize' && form.recipe === 'auto') note += ' Auto trains one candidate per recipe (plus, for fine-tuning, the untuned network) and keeps the best on validation seeds; it takes several times longer.';
    $('#c-method-note').textContent = note;
  }

  root.addEventListener('input', onFormInput);
  root.addEventListener('change', onFormInput);
  function onFormInput(e) {
    const t = e.target;
    if (!t.dataset?.key) return;
    const key = t.dataset.key;
    let v = t.type === 'checkbox' ? t.checked : t.value;
    if (t.type === 'number') v = Number(v);
    form[key] = v;
    saveForm(form);
    if (key === 'method' || key === 'recipe') writeForm();
  }

  // ------------------------------------------------------------ models
  const selectedRecord = () => models.find((m) => m.id === form.modelId) ?? null;

  async function loadModels(selectId = null) {
    if (!db.isStorageAvailable()) {
      $('#c-source').textContent = 'IndexedDB is not available in this browser.';
      return;
    }
    models = await db.listModels();
    const select = $('#c-model');
    select.replaceChildren(...models.map((m) => {
      const scheme = m.model.metadata?.quantization?.scheme;
      return el('option', { value: m.id, text: `${m.name} v${m.version} · ${m.architecture} · ${fmtInt(m.counts?.trainable)} params${scheme ? ` · ${scheme}` : ''}` });
    }));
    if (selectId) form.modelId = selectId;
    if (!models.some((m) => m.id === form.modelId)) form.modelId = models[0]?.id ?? null;
    select.value = form.modelId ?? '';
    saveForm(form);
    showSource();
  }

  function showSource() {
    const record = selectedRecord();
    const box = $('#c-source');
    if (!record) {
      box.textContent = 'No saved models yet. Train one in AI Training and save its champion, or import a model JSON file.';
      updateControls();
      return;
    }
    const md = record.model.metadata ?? {};
    const gc = md.gameConfig;
    const cap = md.trainerConfig?.maxScorePerEpisode;
    const c = record.model.counts ?? {};
    box.textContent = `${record.model.architectureString} · ${fmtInt(c.total)} total / ${fmtInt(c.trainable)} trainable / ${fmtInt(c.nonzero)} nonzero parameters` +
      (gc ? ` · trained on ${gc.environment.mode}/${gc.difficulty}` : ' · no game config (defaults are used)') +
      (cap ? `, cap ${cap}` : '') +
      (md.quantization ? ` · stored as ${md.quantization.scheme}` : '') +
      (md.lineage?.length ? ` · compressed ${md.lineage.length}× before (${md.lineage.map((l) => l.method).join(' → ')})` : '') + '.';
    writeForm();
    updateControls();
  }

  $('#c-model').addEventListener('change', (e) => {
    form.modelId = e.target.value;
    const record = selectedRecord();
    const cap = record?.model.metadata?.trainerConfig?.maxScorePerEpisode;
    if (cap) form.cap = cap; // evaluate at the cap the model was trained for
    saveForm(form);
    writeForm();
    showSource();
  });

  $('#c-import').addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    try {
      const text = await file.text();
      const { net, metadata } = modelFromJSON(text); // validates the file
      const model = serializeModel(net, metadata);
      const rec = await db.saveModel({ name: file.name.replace(/\.json$/i, ''), model, source: 'import' });
      message(`Imported "${rec.name}" v${rec.version}.`);
      await loadModels(rec.id);
    } catch (err) {
      message(`Import failed: ${err.message}`, true);
    }
  });

  // ------------------------------------------------------------ run
  function message(text, isError = false) {
    const m = $('#c-message');
    m.textContent = text;
    m.classList.toggle('error', isError);
  }

  function validateForm() {
    if (!selectedRecord()) return 'Choose a source model.';
    if (!(Number.isInteger(form.cap) && form.cap > 0)) return 'Episode cap must be a positive whole number.';
    if (!(Number.isInteger(form.evalEpisodes) && form.evalEpisodes > 0)) return 'Test episodes must be a positive whole number.';
    if (form.method === 'distill' && !/^\d+(-\d+)+$/.test(String(form.architecture).trim())) return 'Student architecture must look like 5-8-1.';
    if (['magnitudePrune', 'neuronPrune'].includes(form.method) && !(form.fractionPct >= 0 && form.fractionPct < 100)) return 'Remove (%) must be between 0 and 99.';
    if (form.method === 'share' && !(Number.isInteger(form.clusters) && form.clusters >= 1)) return 'Clusters must be a positive whole number.';
    if (form.daggerRounds > 9) return 'At most 9 DAgger rounds.';
    return null;
  }

  $('#c-run').addEventListener('click', () => {
    const err = validateForm();
    $('#c-error').textContent = err ?? '';
    if (err || job.running) return;
    message('');
    startJob(selectedRecord(), { ...form, architecture: String(form.architecture).trim() });
  });
  $('#c-cancel').addEventListener('click', cancelJob);

  $('#c-save').addEventListener('click', async () => {
    const r = job.result;
    if (!r) return;
    const name = `${r.after.architecture} · ${METHODS[r.method].label.toLowerCase()}${r.after.scheme !== 'float32' ? ` · ${r.after.scheme}` : ''}`;
    try {
      const rec = await db.saveModel({ name, model: r.model, source: 'compression' });
      message(`Saved "${rec.name}" v${rec.version}. Compress it further or play it in the Game Arena.`);
      await loadModels(form.modelId);
    } catch (err) {
      message(`Saving failed: ${err.message}`, true);
    }
  });

  $('#c-export').addEventListener('click', () => {
    const r = job.result;
    if (!r) return;
    const { net, metadata } = deserializeModel(r.model);
    const blob = new Blob([modelToJSON(net, metadata, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `nano-model-${architectureToString(net.architecture)}-${r.method}${r.after.scheme !== 'float32' ? `-${r.after.scheme}` : ''}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });

  // ------------------------------------------------------------ result
  function updateControls() {
    $('#c-run').disabled = job.running || !selectedRecord();
    $('#c-cancel').disabled = !job.running;
    $('#c-save').disabled = !job.result || job.running;
    $('#c-export').disabled = !job.result || job.running;
    const badge = $('#c-state');
    badge.textContent = job.running ? 'running' : job.error ? 'error' : job.result ? 'done' : 'idle';
    badge.className = `badge ${job.running ? 'warn' : job.error ? 'bad' : job.result ? 'good' : 'muted'}`;
    $('#c-progress').textContent = job.running ? job.progress : job.error ?? '';
    $('#c-progress').classList.toggle('error', Boolean(job.error) && !job.running);
  }

  function renderResult() {
    const r = job.result;
    const box = $('#c-result');
    if (!r) {
      if (!job.running) box.replaceChildren(el('p', { class: 'note', text: 'Run a method to see the comparison.' }));
      $('#c-elapsed').textContent = '';
      return;
    }
    const { before: b, after: a, comparison: c } = r;
    $('#c-elapsed').textContent = `${job.request?.parentName ?? ''} · ${(r.elapsedMs / 1000).toFixed(1)} s`;

    const verdict = c.passes95 === null ? 'No baseline score to compare.' : c.passes95 ? 'Passes the 95% rule' : 'Fails the 95% rule';
    const head = el('div', { class: 'stats', style: 'margin-bottom:12px' }, [
      stat('Performance retained', fmtPct(c.retention), verdict),
      stat('Trainable parameters', fmtRatio(c.trainableRatio) + ' fewer', `${fmtInt(b.counts.trainable)} → ${fmtInt(a.counts.trainable)}`),
      stat('Binary size', fmtRatio(c.binaryRatio) + ' smaller', `${fmtBytes(b.bytes.binary)} → ${fmtBytes(a.bytes.binary)}`),
      stat('Operations per decision', fmtRatio(c.opsRatio) + ' fewer', `${fmtInt(b.ops.total)} → ${fmtInt(a.ops.total)}`),
    ]);

    const rows = [
      ['Architecture', (m) => m.architecture],
      ['Parameters: total slots', (m) => fmtInt(m.counts.total)],
      ['Parameters: trainable', (m) => fmtInt(m.counts.trainable)],
      ['Parameters: nonzero', (m) => fmtInt(m.counts.nonzero)],
      ['Pruned / shared slots', (m) => `${fmtInt(m.counts.pruned)} / ${fmtInt(m.counts.sharedSlots)}`],
      ['Storage format', (m) => QUANT_SCHEMES[m.scheme]?.label ?? m.scheme],
      ['Bytes: binary file', (m) => fmtBytes(m.bytes.binary)],
      ['Bytes: values only', (m) => fmtBytes(m.bytes.payload)],
      ['Bytes: JSON file', (m) => fmtBytes(m.bytes.json)],
      ['Operations per decision', (m) => fmtInt(m.ops.total)],
      ['Latency per decision', (m) => (m.latencyUs === null ? '—' : `${m.latencyUs.toFixed(3)} µs`)],
      ['Mean score (pipes)', (m) => m.score.mean.toFixed(2)],
      ['95% CI (bootstrap)', (m) => `${m.score.ci95[0].toFixed(1)} – ${m.score.ci95[1].toFixed(1)}`],
      ['Median / min / max', (m) => `${m.score.median} / ${m.score.min} / ${m.score.max}`],
      ['Std deviation', (m) => m.score.std.toFixed(2)],
      [`Success rate (≥ ${b.scoreTarget} pipes)`, (m) => fmtPct(m.successRate)],
      ['Mean survival (steps)', (m) => fmtInt(m.survivalSteps)],
    ];
    const table = el('table', {}, [
      el('thead', {}, el('tr', {}, [el('th', { text: '' }), el('th', { text: 'Before' }), el('th', { text: 'After' })])),
      el('tbody', {}, rows.map(([label, f]) => {
        const bv = f(b);
        const av = f(a);
        return el('tr', {}, [el('th', { scope: 'row', text: label }), el('td', { class: 'mono', text: bv }), el('td', { class: 'mono', text: av, style: bv !== av ? 'font-weight:650' : '' })]);
      })),
    ]);
    const conditions = el('p', { class: 'note', text:
      `Both measured on the same ${a.score.n} unseen test seeds (${a.seeds.first}–${a.seeds.first + a.seeds.count - 1}), cap ${a.episodeCap} pipes, ` +
      `same game config. Latency is measured in the worker on this machine and varies with load.` });
    const log = el('details', {}, [el('summary', { text: `Method log (${r.log.length})` }), el('ul', { class: 'note' }, r.log.map((l) => el('li', { text: l.message })))]);
    box.replaceChildren(head, el('div', { class: 'table-scroll' }, table), conditions, log);
  }

  function stat(k, v, sub) {
    return el('div', { class: 'stat' }, [el('div', { class: 'k', text: k }), el('div', { class: 'v small', text: v }), el('div', { class: 'note', style: 'margin:2px 0 0', text: sub })]);
  }

  const onJob = () => {
    updateControls();
    renderResult();
  };
  job.listeners.add(onJob);

  writeForm();
  onJob();
  loadModels().catch((err) => {
    $('#c-source').textContent = `Could not read models: ${err.message}`;
  });

  return () => job.listeners.delete(onJob);
}
