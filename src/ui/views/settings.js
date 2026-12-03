// Settings: lab-wide evaluation defaults, the (fixed) seed ranges, and storage management
// (usage, backup / restore, clearing stores). Defaults seed new forms; stored results never change.

import * as db from '../../storage/db.js';
import { DIFFICULTY_PRESETS } from '../../core/config.js';
import { SEED_RANGES } from '../../core/seeds.js';
import { defaultLabSettings, loadLabSettings, saveLabSettings, validateLabSettings } from '../../core/labSettings.js';
import { defaultWorkerCount } from '../../workers/pool.js';
import { el, fmtInt, fmtBytesHuman, download } from '../dom.js';

// Saved form state of other views. "Apply to open forms" rewrites only the evaluation fields.
const FORMS = [
  { key: 'nanoai.compressionForm.v1', label: 'Model Compression', map: (s) => ({ cap: s.cap, evalEpisodes: s.evalEpisodes, tolerancePct: s.tolerancePct }) },
  { key: 'nanoai.discoveryForm.v1', label: 'Autonomous Discovery', map: (s) => ({ cap: s.cap, testEpisodes: s.evalEpisodes, tolerancePct: s.tolerancePct, ...(s.workers ? { workers: s.workers } : {}) }) },
  { key: 'nanoai.benchmarkForm.v1', label: 'Benchmarking', map: (s) => ({ cap: s.cap, episodes: s.evalEpisodes, scoreTarget: s.scoreTarget, seedOffset: s.benchmarkSeedOffset, difficulty: s.difficulty, environments: [...s.environments], ...(s.workers ? { workers: s.workers } : {}) }) },
];
const UI_KEYS = ['nanoai.gameConfig.v1', 'nanoai.uiPrefs.v1', 'nanoai.humanBest.v1', 'nanoai.trainingForm.v1', 'nanoai.labSettings.v1', ...FORMS.map((f) => f.key)];

const STORE_LABELS = { models: 'Saved models', experiments: 'Experiments (discovery, benchmark, compression)', checkpoints: 'Training checkpoints' };

export function render(root) {
  let settings = loadLabSettings();

  const num = (id, label, attrs, hint) => el('div', { class: 'field' }, [
    el('label', { for: id, text: label }), el('input', { type: 'number', id, ...attrs }), hint ? el('span', { class: 'note', style: 'margin:2px 0 0', text: hint }) : null,
  ]);

  root.replaceChildren(
    el('div', { class: 'view-header' }, [
      el('div', {}, [el('h1', { text: 'Settings' }), el('p', { text: 'Lab-wide defaults for evaluation, and storage management. Defaults apply to new forms in Compression, Discovery and Benchmarking; results already stored are never changed.' })]),
    ]),
    el('div', { class: 'grid-2' }, [
      el('div', {}, [
        el('div', { class: 'card' }, [
          el('div', { class: 'card-head' }, [el('h2', { text: 'Evaluation defaults' })]),
          el('div', { class: 'form-grid' }, [
            num('s-episodes', 'Evaluation episodes', { min: '1', max: '10000', step: '1' }, 'Spec default: 100 per candidate.'),
            num('s-cap', 'Episode cap (pipes)', { min: '1', step: '1' }, 'An episode ends at this score.'),
            num('s-tolerance', 'Allowed degradation (%)', { min: '0', max: '99', step: '0.5' }, 'Pass: mean ≥ (100 − this)% of the baseline. Spec default: 5%.'),
            num('s-target', 'Success target (pipes)', { min: '1', step: '1' }, 'Empty = the episode cap.'),
            el('div', { class: 'field' }, [el('label', { for: 's-difficulty', text: 'Benchmark difficulty' }),
              el('select', { id: 's-difficulty' }, Object.keys(DIFFICULTY_PRESETS).map((d) => el('option', { value: d, text: d })))]),
            el('div', { class: 'field' }, [el('span', { class: 'lbl', text: 'Benchmark environments' }), el('div', { class: 'seg' }, ['controlled', 'dynamic'].map((m) =>
              el('label', {}, [el('input', { type: 'checkbox', name: 's-env', value: m }), m])))]),
            num('s-offset', 'Benchmark test-seed offset', { min: '0', step: '1' }, '0 = the seeds Compression and Discovery report on.'),
            num('s-workers', 'Parallel workers', { min: '1', max: '64', step: '1' }, `Empty = automatic (${defaultWorkerCount()} here).`),
          ]),
          el('div', { class: 'error', id: 's-error', role: 'alert' }),
          el('div', { class: 'controls', style: 'margin-top:12px' }, [
            el('button', { class: 'btn primary', id: 's-save', text: 'Save defaults' }),
            el('button', { class: 'btn', id: 's-apply', text: 'Save and apply to existing forms' }),
            el('button', { class: 'btn', id: 's-reset', text: 'Restore spec defaults' }),
          ]),
          el('p', { class: 'note', id: 's-message', role: 'status' }),
        ]),
        el('div', { class: 'card' }, [
          el('div', { class: 'card-head' }, [el('h2', { text: 'Seed ranges (fixed)' })]),
          el('table', {}, [
            el('thead', {}, el('tr', {}, [el('th', { text: 'Split' }), el('th', { text: 'Seeds' }), el('th', { text: 'Used for' })])),
            el('tbody', {}, [
              ['Training', SEED_RANGES.training, 'fitness during evolution; distillation data from 5,000'],
              ['Validation', SEED_RANGES.validation, 'champion and recipe selection (10,000+); discovery screening (15,000+)'],
              ['Test', SEED_RANGES.test, 'final reports and benchmarks only'],
            ].map(([n, r, use]) => el('tr', {}, [el('th', { scope: 'row', text: n }), el('td', { class: 'mono', text: `${fmtInt(r.start)} – ${fmtInt(r.start + r.size - 1)}` }), el('td', { text: use })]))),
          ]),
          el('p', { class: 'note', text: 'The ranges cannot be edited: they guarantee by construction that no model is ever trained or selected on a seed it is tested on. Choose different test seeds inside the test range with the benchmark seed offset.' }),
        ]),
      ]),
      el('div', {}, [
        el('div', { class: 'card' }, [
          el('div', { class: 'card-head' }, [el('h2', { text: 'Storage' }), el('span', { class: 'note', id: 's-usage', style: 'margin:0' })]),
          el('div', { id: 's-stores' }),
          el('div', { class: 'controls', style: 'margin-top:12px' }, [
            el('button', { class: 'btn', id: 's-backup', text: 'Download full backup' }),
            el('label', { class: 'btn', for: 's-restore', text: 'Restore backup…' }),
            el('input', { type: 'file', id: 's-restore', accept: 'application/json,.json', hidden: true }),
          ]),
          el('p', { class: 'note', text: 'A backup holds every model, experiment and checkpoint in one JSON file. Restoring adds or overwrites records by id; it never deletes anything.' }),
          el('p', { class: 'note', id: 's-storage-message', role: 'status' }),
        ]),
        el('div', { class: 'card' }, [
          el('div', { class: 'card-head' }, [el('h2', { text: 'Interface preferences' })]),
          el('p', { class: 'note', style: 'margin:0 0 10px', text: 'Game settings, form values, human best scores and these defaults are kept in localStorage, separate from models and experiments.' }),
          el('button', { class: 'btn', id: 's-reset-ui', text: 'Reset interface preferences' }),
          el('p', { class: 'note', id: 's-ui-message', role: 'status' }),
        ]),
      ]),
    ]),
  );
  const $ = (s) => root.querySelector(s);

  // ------------------------------------------------------------ defaults
  function write() {
    $('#s-episodes').value = settings.evalEpisodes;
    $('#s-cap').value = settings.cap;
    $('#s-tolerance').value = settings.tolerancePct;
    $('#s-target').value = settings.scoreTarget ?? '';
    $('#s-difficulty').value = settings.difficulty;
    for (const c of root.querySelectorAll('input[name="s-env"]')) c.checked = settings.environments.includes(c.value);
    $('#s-offset').value = settings.benchmarkSeedOffset;
    $('#s-workers').value = settings.workers ?? '';
  }
  function read() {
    const n = (id) => ($(id).value.trim() === '' ? null : Number($(id).value));
    return {
      evalEpisodes: n('#s-episodes'), cap: n('#s-cap'), tolerancePct: n('#s-tolerance'), scoreTarget: n('#s-target'),
      difficulty: $('#s-difficulty').value, environments: [...root.querySelectorAll('input[name="s-env"]:checked')].map((c) => c.value),
      benchmarkSeedOffset: n('#s-offset') ?? 0, workers: n('#s-workers'),
    };
  }
  function save() {
    const next = read();
    const errors = validateLabSettings(next);
    $('#s-error').textContent = errors.join(' ');
    if (errors.length) return false;
    saveLabSettings(next);
    settings = next;
    return true;
  }
  const say = (id, t, err = false) => {
    $(id).textContent = t;
    $(id).classList.toggle('error', err);
  };
  $('#s-save').addEventListener('click', () => {
    if (save()) say('#s-message', 'Saved. New forms start from these values; forms you have already edited keep their values.');
  });
  $('#s-apply').addEventListener('click', () => {
    if (!save()) return;
    const touched = [];
    for (const f of FORMS) {
      const raw = localStorage.getItem(f.key);
      if (!raw) continue;
      try {
        localStorage.setItem(f.key, JSON.stringify({ ...JSON.parse(raw), ...f.map(settings) }));
        touched.push(f.label);
      } catch {
        /* unreadable saved form: leave it */
      }
    }
    say('#s-message', touched.length ? `Saved and applied to: ${touched.join(', ')}. Running jobs are not affected.` : 'Saved. No saved forms to update yet.');
  });
  $('#s-reset').addEventListener('click', () => {
    settings = defaultLabSettings();
    saveLabSettings(settings);
    write();
    $('#s-error').textContent = '';
    say('#s-message', 'Restored the specification defaults (100 episodes, 5% degradation).');
  });

  // ------------------------------------------------------------ storage
  async function renderStorage() {
    if (!db.isStorageAvailable()) {
      $('#s-stores').replaceChildren(el('p', { class: 'note', text: 'IndexedDB is not available in this browser.' }));
      return;
    }
    try {
      const est = await navigator.storage?.estimate?.();
      $('#s-usage').textContent = est ? `${fmtBytesHuman(est.usage)} used of ${fmtBytesHuman(est.quota)} available` : '';
    } catch {
      $('#s-usage').textContent = '';
    }
    const rows = [];
    for (const [store, label] of Object.entries(STORE_LABELS)) {
      const count = await db.countStore(store);
      const clear = el('button', { class: 'btn small', text: 'Clear', disabled: count === 0 });
      clear.addEventListener('click', async () => {
        if (clear.dataset.confirm !== '1') {
          clear.dataset.confirm = '1';
          clear.textContent = `Delete ${count}?`;
          return;
        }
        await db.clearStore(store);
        say('#s-storage-message', `Cleared ${label.toLowerCase()}.`);
        renderStorage();
      });
      rows.push(el('div', { class: 'list-item' }, [el('div', {}, [el('div', { text: label }), el('div', { class: 'meta', text: `${fmtInt(count)} record${count === 1 ? '' : 's'}` })]), clear]));
    }
    $('#s-stores').replaceChildren(el('div', { class: 'list' }, rows));
  }

  $('#s-backup').addEventListener('click', async () => {
    try {
      const backup = await db.exportBackup();
      download(`nano-ai-lab-backup-${new Date().toISOString().slice(0, 10)}.json`, JSON.stringify(backup));
      say('#s-storage-message', `Backup with ${Object.entries(backup.stores).map(([k, v]) => `${v.length} ${k}`).join(', ')}.`);
    } catch (err) {
      say('#s-storage-message', `Backup failed: ${err.message}`, true);
    }
  });
  $('#s-restore').addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    try {
      const written = await db.importBackup(JSON.parse(await file.text()));
      say('#s-storage-message', `Restored ${Object.entries(written).map(([k, v]) => `${v} ${k}`).join(', ')}.`);
      renderStorage();
    } catch (err) {
      say('#s-storage-message', `Restore failed: ${err.message}`, true);
    }
  });

  $('#s-reset-ui').addEventListener('click', (e) => {
    const b = e.currentTarget;
    if (b.dataset.confirm !== '1') {
      b.dataset.confirm = '1';
      b.textContent = 'Click again to reset';
      return;
    }
    for (const k of UI_KEYS) localStorage.removeItem(k);
    settings = defaultLabSettings();
    write();
    b.dataset.confirm = '';
    b.textContent = 'Reset interface preferences';
    say('#s-ui-message', 'Interface preferences reset. Models and experiments were not touched.');
  });

  write();
  renderStorage().catch((err) => say('#s-storage-message', `Could not read storage: ${err.message}`, true));
}
