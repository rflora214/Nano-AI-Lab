// AI Training: configure and run neuroevolution in visual, accelerated or headless mode.

import { createConfig, applyDifficulty, DIFFICULTY_PRESETS } from '../../core/config.js';
import { FEATURES } from '../../game/perception.js';
import { Renderer } from '../../game/renderer.js';
import { Network, parseArchitecture, architectureToString, PRESET_ARCHITECTURES } from '../../nn/network.js';
import { ACTIVATION_NAMES } from '../../nn/activations.js';
import { serializeModel, modelToJSON } from '../../nn/serialize.js';
import { NeuroevolutionTrainer, defaultTrainerConfig, validateTrainerConfig } from '../../evolution/trainer.js';
import { CROSSOVER_TYPES } from '../../evolution/operators.js';
import { TrainingSession, MODES } from '../../training/session.js';
import { getSession, setSession, getPool } from '../../training/registry.js';
import { defaultWorkerCount } from '../../workers/pool.js';
import * as db from '../../storage/db.js';
import { createLineChart } from '../charts/lineChart.js';

const FORM_KEY = 'nanoai.trainingForm.v1';
const SPEEDS = [0.5, 1, 2, 4, 8, 16];
const MODE_LABELS = { visual: 'Visual', accelerated: 'Accelerated', headless: 'Headless' };
const MODE_HINTS = {
  visual: 'Real time × speed on the main thread; every bird is drawn live.',
  accelerated: 'As fast as the main thread allows (~10 ms of simulation per frame), still drawn.',
  headless: 'Population split across Web Workers; nothing drawn. Fastest.',
};

function defaultForm() {
  const t = defaultTrainerConfig();
  return {
    preset: 'baseline',
    hidden: '64-32',
    hiddenActivation: 'tanh',
    outputActivation: 'sigmoid',
    bias: true,
    features: [true, true, true, true, true],
    environment: 'controlled',
    difficulty: 'normal',
    populationSize: t.populationSize,
    eliteCount: t.eliteCount,
    tournamentSize: t.tournamentSize,
    crossoverType: t.crossoverType,
    crossoverRate: t.crossoverRate,
    mutationRate: t.mutationRate,
    mutationSigma: t.mutationSigma,
    adaptive: true,
    episodesPerGeneration: t.episodesPerGeneration,
    maxScorePerEpisode: t.maxScorePerEpisode,
    validationEpisodes: t.validationEpisodes,
    maxGenerations: t.maxGenerations,
    seed: t.seed,
    workers: defaultWorkerCount(),
    checkpointEvery: 10,
    mode: 'visual',
    speed: 4,
  };
}

function loadForm() {
  try {
    return { ...defaultForm(), ...JSON.parse(localStorage.getItem(FORM_KEY) ?? '{}') };
  } catch {
    return defaultForm();
  }
}

const saveForm = (form) => localStorage.setItem(FORM_KEY, JSON.stringify(form));

/** Build template network + configs from the form. Throws with a readable message. */
function buildSetup(form) {
  const inputs = form.features.filter(Boolean).length;
  const hidden = String(form.hidden).trim();
  if (hidden && !/^\d+(-\d+)*$/.test(hidden)) throw new Error('Hidden layers must look like "64-32", "8" or be empty');
  const spec = [inputs, ...(hidden ? hidden.split('-') : []), 1].join('-');
  const architecture = parseArchitecture(spec, { hidden: form.hiddenActivation, output: form.outputActivation, bias: form.bias });
  const template = new Network(architecture, { featureMask: form.features });
  const gameConfig = applyDifficulty(createConfig({ environment: { mode: form.environment } }), form.difficulty);
  const trainerConfig = {
    populationSize: form.populationSize,
    eliteCount: form.eliteCount,
    tournamentSize: form.tournamentSize,
    crossoverType: form.crossoverType,
    crossoverRate: form.crossoverRate,
    mutationRate: form.mutationRate,
    mutationSigma: form.mutationSigma,
    adaptiveMutation: { ...defaultTrainerConfig().adaptiveMutation, enabled: form.adaptive },
    episodesPerGeneration: form.episodesPerGeneration,
    maxScorePerEpisode: form.maxScorePerEpisode,
    validationEpisodes: form.validationEpisodes,
    maxGenerations: form.maxGenerations,
    seed: form.seed,
  };
  const errors = validateTrainerConfig({ ...defaultTrainerConfig(), ...trainerConfig });
  if (errors.length) throw new Error(errors.join('; '));
  return { template, gameConfig, trainerConfig };
}

const num = (id, label, attrs = '') => `<div class="field"><label for="f-${id}">${label}</label><input type="number" id="f-${id}" data-key="${id}" ${attrs}></div>`;
const sel = (id, label, options) => `<div class="field"><label for="f-${id}">${label}</label><select id="f-${id}" data-key="${id}">${options.map(([v, t]) => `<option value="${v}">${t}</option>`).join('')}</select></div>`;
const fmt = (v, d = 1) => (Number.isFinite(v) ? v.toFixed(d) : '—');
const fmtInt = (v) => (Number.isFinite(v) ? Math.round(v).toLocaleString('en-US') : '—');

function template() {
  return `
  <div class="view-header">
    <div><h1>AI Training</h1>
      <p>Neuroevolution of a feedforward network. The champion is selected on validation seeds that are
      never used for training.</p></div>
    <span class="badge muted" id="t-state">no session</span>
  </div>

  <div class="training">
    <div class="stage">
      <canvas id="t-canvas" width="400" height="600" aria-label="Training world: all birds of the current generation"></canvas>
      <div class="headless-panel" id="t-headless" hidden>
        <div><div class="big" id="t-hl-gen">—</div><div>generations</div>
          <div class="note" id="t-hl-note">Headless mode: the population is evaluated by Web Workers and not drawn.</div></div>
      </div>
      <div class="controls">
        <button class="btn primary" id="t-start">Start</button>
        <button class="btn" id="t-pause" disabled>Pause</button>
        <button class="btn" id="t-stop" disabled>Stop</button>
        <button class="btn" id="t-checkpoint" disabled>Checkpoint</button>
        <button class="btn" id="t-reset" disabled>Reset</button>
      </div>
      <div class="controls">
        <div class="segmented" role="group" aria-label="Execution mode">
          ${MODES.map((m) => `<button type="button" data-mode="${m}" aria-pressed="false">${MODE_LABELS[m]}</button>`).join('')}
        </div>
        <span class="spacer"></span>
        <label class="check" for="t-speed">Speed <select id="t-speed">${SPEEDS.map((s) => `<option value="${s}">${s}×</option>`).join('')}</select></label>
      </div>
      <div class="kbd-hint" id="t-mode-hint"></div>
      <div class="note" id="t-message" role="status"></div>
    </div>

    <div>
      <div class="card">
        <div class="card-head"><h2>Live status</h2><span class="note" style="margin:0" id="t-mode-badge"></span></div>
        <div class="stats">
          <div class="stat"><div class="k">Generation</div><div class="v" id="s-gen">—</div></div>
          <div class="stat"><div class="k">Episode</div><div class="v small" id="s-episode">—</div></div>
          <div class="stat"><div class="k">Birds alive</div><div class="v" id="s-alive">—</div></div>
          <div class="stat"><div class="k">Pipes this episode</div><div class="v" id="s-pipes">—</div></div>
          <div class="stat"><div class="k">Champion validation</div><div class="v" id="s-champ">—</div></div>
          <div class="stat"><div class="k">Last gen best / mean</div><div class="v small" id="s-last">—</div></div>
          <div class="stat"><div class="k">Mutation σ</div><div class="v small" id="s-sigma">—</div></div>
          <div class="stat"><div class="k">Throughput</div><div class="v small" id="s-rate">—</div></div>
          <div class="stat"><div class="k">Parameters</div><div class="v small" id="s-params">—</div></div>
          <div class="stat"><div class="k">Workers</div><div class="v small" id="s-workers">—</div></div>
        </div>
        <div class="progress" aria-hidden="true"><span id="s-progress"></span></div>
        <p class="note" id="s-stop"></p>
      </div>

      <div class="card">
        <div class="card-head"><h2>Score by generation (pipes)</h2></div>
        <div id="t-chart"></div>
        <details><summary>Show data table</summary><div class="table-scroll" id="t-table"></div></details>
        <p class="note">Validation uses fixed seeds from the validation range; training scores use fresh training seeds each
        generation. Fitness = 1000 × pipes + steps survived.</p>
      </div>

      <div class="card">
        <div class="card-head"><h2>Champion</h2></div>
        <div id="t-champion" class="note" style="margin:0">No champion yet.</div>
        <div class="controls">
          <button class="btn" id="t-save" disabled>Save to model repository</button>
          <button class="btn" id="t-export" disabled>Export JSON</button>
        </div>
      </div>

      <div class="card">
        <div class="card-head"><h2>Configuration</h2><button class="btn small" id="t-defaults">Defaults</button></div>
        <fieldset id="t-form">
          <h3>Model</h3>
          <div class="form-grid" style="margin:8px 0 14px">
            ${sel('preset', 'Architecture preset', [...PRESET_ARCHITECTURES.map((p) => [p.id, `${p.name} (${p.spec})`]), ['custom', 'Custom']])}
            <div class="field"><label for="f-hidden">Hidden layers (e.g. 64-32, empty = none)</label><input type="text" id="f-hidden" data-key="hidden"></div>
            ${sel('hiddenActivation', 'Hidden activation', ACTIVATION_NAMES.map((a) => [a, a]))}
            ${sel('outputActivation', 'Output activation', ACTIVATION_NAMES.map((a) => [a, a]))}
            <div class="field full"><span class="lbl">Inputs</span>
              <div class="row" style="flex-wrap:wrap">${FEATURES.map((f, i) => `<label class="check"><input type="checkbox" data-feature="${i}"> ${f.label}</label>`).join('')}</div></div>
            <div class="field"><label class="check"><input type="checkbox" id="f-bias" data-key="bias"> Biases</label></div>
            <div class="field"><span class="lbl">Parameters</span><span class="mono" id="f-params">—</span></div>
          </div>
          <h3>Environment</h3>
          <div class="form-grid" style="margin:8px 0 14px">
            ${sel('environment', 'Environment', [['controlled', 'Controlled'], ['dynamic', 'Dynamic']])}
            ${sel('difficulty', 'Difficulty', Object.keys(DIFFICULTY_PRESETS).map((d) => [d, d]))}
            ${num('maxScorePerEpisode', 'Episode cap (pipes)', 'min="1" step="1"')}
            ${num('episodesPerGeneration', 'Episodes per generation', 'min="1" step="1"')}
            ${num('validationEpisodes', 'Validation episodes', 'min="1" step="1"')}
          </div>
          <h3>Evolution</h3>
          <div class="form-grid" style="margin:8px 0 14px">
            ${num('populationSize', 'Population', 'min="2" step="1"')}
            ${num('eliteCount', 'Elites', 'min="0" step="1"')}
            ${num('tournamentSize', 'Tournament size', 'min="1" step="1"')}
            ${sel('crossoverType', 'Crossover', CROSSOVER_TYPES.map((c) => [c, c]))}
            ${num('crossoverRate', 'Crossover rate', 'min="0" max="1" step="0.05"')}
            ${num('mutationRate', 'Mutation rate (per gene)', 'min="0" max="1" step="0.01"')}
            ${num('mutationSigma', 'Mutation σ (initial)', 'min="0.001" step="0.05"')}
            <div class="field"><label class="check"><input type="checkbox" id="f-adaptive" data-key="adaptive"> Adaptive mutation</label></div>
            ${num('maxGenerations', 'Max generations', 'min="1" step="1"')}
            ${num('seed', 'Seed', 'min="0" step="1"')}
            ${num('workers', 'Workers (headless)', 'min="1" max="16" step="1"')}
            ${num('checkpointEvery', 'Auto-checkpoint every N gens (0 = off)', 'min="0" step="1"')}
          </div>
        </fieldset>
        <div class="error" id="f-error" role="alert"></div>
      </div>

      <div class="card">
        <div class="card-head"><h2>Saved checkpoints</h2><button class="btn small" id="t-refresh">Refresh</button></div>
        <div class="list" id="t-checkpoints"><span class="note">Loading…</span></div>
      </div>
    </div>
  </div>`;
}

export function render(root) {
  root.innerHTML = template();
  const $ = (s) => root.querySelector(s);
  let form = loadForm();
  const canvas = $('#t-canvas');
  const renderer = new Renderer(canvas);
  const chart = createLineChart($('#t-chart'), {
    series: [
      { id: 'champion', label: 'Champion validation', short: 'Champion' },
      { id: 'best', label: 'Generation best (training)', short: 'Best' },
      { id: 'mean', label: 'Population mean (training)', short: 'Mean' },
    ],
    formatY: (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(1).replace(/\.0$/, '')),
    formatX: (v) => String(v),
    xLabel: 'gen',
    ariaLabel: 'Score in pipes by generation: champion validation, generation best and population mean',
  });

  let session = getSession();
  let unsubscribe = null;
  let raf = 0;
  let lastStats = 0;
  let resetArmed = false;

  const message = (text, isError = false) => {
    const m = $('#t-message');
    m.textContent = text;
    m.style.color = isError ? 'var(--bad)' : '';
  };

  // ------------------------------------------------------------ form
  function syncForm() {
    for (const input of root.querySelectorAll('[data-key]')) {
      const v = form[input.dataset.key];
      if (input.type === 'checkbox') input.checked = Boolean(v);
      else input.value = v;
    }
    for (const cb of root.querySelectorAll('[data-feature]')) cb.checked = form.features[Number(cb.dataset.feature)];
    $('#t-speed').value = String(form.speed);
    updateParamPreview();
  }

  function updateParamPreview() {
    try {
      const { template: t } = buildSetup(form);
      const c = t.counts();
      $('#f-params').textContent = `${architectureToString(t.architecture)} · ${c.trainable.toLocaleString('en-US')} trainable`;
      $('#f-error').textContent = '';
      return true;
    } catch (err) {
      $('#f-params').textContent = '—';
      $('#f-error').textContent = err.message;
      return false;
    }
  }

  root.querySelector('#t-form').addEventListener('change', (e) => {
    const t = e.target;
    if (t.dataset.feature !== undefined) form.features[Number(t.dataset.feature)] = t.checked;
    else if (t.dataset.key === 'preset') {
      form.preset = t.value;
      const p = PRESET_ARCHITECTURES.find((a) => a.id === t.value);
      if (p) form.hidden = p.spec.split('-').slice(1, -1).join('-');
    } else if (t.dataset.key === 'hidden') {
      form.hidden = t.value.trim();
      form.preset = PRESET_ARCHITECTURES.find((p) => p.spec === `5-${form.hidden ? `${form.hidden}-` : ''}1`)?.id ?? 'custom';
    } else if (t.dataset.key) {
      const key = t.dataset.key;
      form[key] = t.type === 'checkbox' ? t.checked : t.type === 'number' ? Number(t.value) : t.value;
    }
    saveForm(form);
    syncForm();
  });
  $('#t-defaults').addEventListener('click', () => {
    form = defaultForm();
    saveForm(form);
    syncForm();
  });

  // ------------------------------------------------------------ session wiring
  function attach(s) {
    unsubscribe?.();
    session = s;
    if (!s) return;
    unsubscribe = s.on((type, data) => {
      if (type === 'generation') updateChart();
      if (type === 'checkpoint') {
        message(`Checkpoint saved at generation ${data.generation} (${data.reason}).`);
        loadCheckpoints();
      }
      if (type === 'error') message(`Training failed: ${data.message ?? data}`, true);
      updateControls();
    });
    updateChart();
    updateControls();
  }

  async function persistCheckpoint(cp, reason, s) {
    const champ = cp.champion ? cp.champion.validation.mean : null;
    await db.saveCheckpoint(s.id, cp, reason, {
      architecture: architectureToString(cp.template.architecture),
      trainable: cp.template.counts.trainable,
      environment: `${cp.gameConfig.environment.mode}/${cp.gameConfig.difficulty}`,
      championValidation: champ,
    });
  }

  function newSession(trainer, id) {
    const pool = getPool(form.workers);
    const s = new TrainingSession({
      trainer,
      pool,
      mode: form.mode,
      speed: form.speed,
      checkpointEvery: form.checkpointEvery,
      onCheckpoint: db.isStorageAvailable() ? persistCheckpoint : null,
      id,
    });
    setSession(s);
    attach(s);
    s.start();
    return s;
  }

  $('#t-start').addEventListener('click', () => {
    if (session && session.state !== 'stopped' && session.state !== 'finished' && session.state !== 'error') return;
    if (session) return; // ended sessions must be reset first
    try {
      const { template: t, gameConfig, trainerConfig } = buildSetup(form);
      const trainer = new NeuroevolutionTrainer({ template: t, gameConfig, trainerConfig });
      newSession(trainer, db.newId('session'));
      message('Training started.');
    } catch (err) {
      message(err.message, true);
    }
  });

  $('#t-pause').addEventListener('click', () => {
    if (!session) return;
    if (session.state === 'running') {
      session.pause();
      message(session.mode === 'headless' ? 'Pausing after the current generation…' : 'Paused.');
    } else if (session.state === 'paused') {
      session.resume();
      message('Resumed.');
    }
    updateControls();
  });

  $('#t-stop').addEventListener('click', () => {
    session?.stop();
    message('Stopped. The champion is kept; Reset to configure a new run.');
    updateControls();
  });

  $('#t-checkpoint').addEventListener('click', async () => {
    if (!session) return;
    message(session.inGeneration ? 'Checkpoint will be saved at the end of this generation…' : 'Saving checkpoint…');
    try {
      const cp = await session.requestCheckpoint();
      message(`Checkpoint saved at generation ${cp.generation}.`);
    } catch (err) {
      message(`Checkpoint failed: ${err.message}`, true);
    }
  });

  $('#t-reset').addEventListener('click', () => {
    if (!session) return;
    const active = session.state === 'running' || session.state === 'paused';
    if (active && !resetArmed) {
      resetArmed = true;
      $('#t-reset').textContent = 'Click again to discard';
      setTimeout(() => {
        resetArmed = false;
        $('#t-reset').textContent = 'Reset';
      }, 3000);
      return;
    }
    resetArmed = false;
    $('#t-reset').textContent = 'Reset';
    session.stop();
    unsubscribe?.();
    unsubscribe = null;
    setSession(null);
    session = null;
    message('Session cleared. Saved checkpoints are kept.');
    updateChart();
    updateControls();
  });

  for (const b of root.querySelectorAll('[data-mode]')) {
    b.addEventListener('click', () => {
      form.mode = b.dataset.mode;
      saveForm(form);
      session?.setMode(form.mode);
      if (session?.inGeneration && session.trainer.run && form.mode === 'headless') {
        message('Switching to headless after the current generation…');
      }
      updateControls();
    });
  }
  $('#t-speed').addEventListener('change', (e) => {
    form.speed = Number(e.target.value);
    saveForm(form);
    session?.setSpeed(form.speed);
  });

  // ------------------------------------------------------------ champion
  function championNet() {
    return session?.trainer.championNetwork() ?? null;
  }

  function championMetadata() {
    const t = session.trainer;
    return {
      createdAt: new Date().toISOString(),
      source: 'neuroevolution',
      gameConfig: t.gameConfig,
      trainerConfig: t.config,
      championGeneration: t.champion.generation,
      championValidation: t.champion.validation,
      generations: t.generation,
      history: t.history.map(({ trainingSeeds, ...h }) => h),
    };
  }

  $('#t-save').addEventListener('click', async () => {
    const net = championNet();
    if (!net) return;
    const t = session.trainer;
    const name = `${architectureToString(net.architecture)} · ${t.gameConfig.environment.mode}/${t.gameConfig.difficulty}`;
    try {
      const rec = await db.saveModel({ name, model: serializeModel(net, championMetadata()) });
      message(`Saved "${rec.name}" v${rec.version} to the model repository. Play it in the Game Arena.`);
    } catch (err) {
      message(`Saving failed: ${err.message}`, true);
    }
  });

  $('#t-export').addEventListener('click', () => {
    const net = championNet();
    if (!net) return;
    const blob = new Blob([modelToJSON(net, championMetadata(), 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `nano-model-${architectureToString(net.architecture)}-gen${session.trainer.champion.generation}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });

  // ------------------------------------------------------------ checkpoints list
  async function loadCheckpoints() {
    const list = $('#t-checkpoints');
    if (!db.isStorageAvailable()) {
      list.innerHTML = '<span class="note">IndexedDB is not available in this browser.</span>';
      return;
    }
    let items;
    try {
      items = await db.listCheckpoints();
    } catch (err) {
      list.innerHTML = '';
      list.textContent = `Could not read checkpoints: ${err.message}`;
      return;
    }
    list.replaceChildren();
    if (!items.length) {
      list.innerHTML = '<span class="note">No checkpoints yet. They are saved automatically during training.</span>';
      return;
    }
    for (const item of items.slice(0, 12)) {
      const row = document.createElement('div');
      row.className = 'list-item';
      const info = document.createElement('div');
      const title = document.createElement('div');
      title.textContent = `${item.summary.architecture ?? '?'} · ${item.summary.environment ?? ''} · gen ${item.generation}`;
      const meta = document.createElement('div');
      meta.className = 'meta';
      const champ = item.summary.championValidation;
      meta.textContent = `${new Date(item.savedAt).toLocaleString()} · ${item.reason} · champion ${champ === null || champ === undefined ? '—' : champ.toFixed(1)} pipes`;
      info.append(title, meta);
      const actions = document.createElement('div');
      actions.className = 'row';
      const resume = document.createElement('button');
      resume.className = 'btn small';
      resume.textContent = 'Resume';
      resume.disabled = Boolean(session);
      resume.title = session ? 'Reset the current session first' : 'Continue training from this checkpoint';
      resume.addEventListener('click', () => {
        try {
          const trainer = NeuroevolutionTrainer.fromCheckpoint(item.checkpoint);
          // The generation limit only decides when to stop, so raising it from the form does
          // not change any result already in the checkpoint.
          const limit = Math.floor(Number(form.maxGenerations));
          if (limit > trainer.config.maxGenerations) trainer.config.maxGenerations = limit;
          if (trainer.finished) {
            const why = trainer.stopReason() === 'target-reached'
              ? 'its champion already reached the target score'
              : `it reached its generation limit (${trainer.config.maxGenerations})`;
            message(`This checkpoint cannot continue: ${why}. Raise "Max generations" in Evolution settings, then Resume.`, true);
            return;
          }
          newSession(trainer, item.id);
          message(`Resumed from generation ${item.generation} (limit ${trainer.config.maxGenerations}).`);
          loadCheckpoints();
        } catch (err) {
          message(`Resume failed: ${err.message}`, true);
        }
      });
      const del = document.createElement('button');
      del.className = 'btn small';
      del.textContent = 'Delete';
      del.addEventListener('click', async () => {
        await db.remove(db.STORES.checkpoints, item.id);
        loadCheckpoints();
      });
      actions.append(resume, del);
      row.append(info, actions);
      list.appendChild(row);
    }
  }
  $('#t-refresh').addEventListener('click', loadCheckpoints);

  // ------------------------------------------------------------ rendering
  function updateChart() {
    const history = session?.trainer.history ?? [];
    chart.update(history.map((h) => ({
      x: h.generation,
      values: { champion: h.championValidation, best: h.bestScore, mean: h.meanScore },
    })));
    const table = $('#t-table');
    const rows = history.slice(-200).reverse().map((h) =>
      `<tr><td>${h.generation}</td><td>${h.championValidation.toFixed(1)}</td><td>${h.bestScore.toFixed(1)}</td>
       <td>${h.meanScore.toFixed(2)}</td><td>${h.generationBestValidation.toFixed(1)}</td><td>${h.sigma.toFixed(3)}</td>
       <td>${fmtInt(h.birdSteps)}</td><td>${fmtInt(h.elapsedMs)}</td><td>${h.mode ?? ''}</td></tr>`).join('');
    table.innerHTML = history.length
      ? `<table><thead><tr><th>Gen</th><th>Champion val.</th><th>Best</th><th>Mean</th><th>Gen-best val.</th><th>σ</th><th>Bird-steps</th><th>ms</th><th>Mode</th></tr></thead><tbody>${rows}</tbody></table>`
      : '<span class="note">No generations yet.</span>';
  }

  function updateControls() {
    const st = session?.state ?? 'none';
    const active = st === 'running' || st === 'paused';
    const badge = $('#t-state');
    badge.textContent = session ? st : 'no session';
    badge.className = `badge ${st === 'running' ? 'good' : st === 'paused' ? 'warn' : st === 'error' ? 'bad' : 'muted'}`;
    $('#t-start').disabled = Boolean(session);
    $('#t-pause').disabled = !active;
    $('#t-pause').textContent = st === 'paused' ? 'Resume' : 'Pause';
    $('#t-stop').disabled = !active;
    $('#t-checkpoint').disabled = !session || !db.isStorageAvailable();
    $('#t-reset').disabled = !session;
    $('#t-form').disabled = Boolean(session);
    const mode = session?.mode ?? form.mode;
    for (const b of root.querySelectorAll('[data-mode]')) b.setAttribute('aria-pressed', String(b.dataset.mode === mode));
    $('#t-speed').disabled = mode !== 'visual';
    $('#t-mode-hint').textContent = MODE_HINTS[mode];
    const hasChampion = Boolean(session?.trainer.champion);
    $('#t-save').disabled = !hasChampion || !db.isStorageAvailable();
    $('#t-export').disabled = !hasChampion;
    for (const b of root.querySelectorAll('#t-checkpoints .btn')) if (b.textContent === 'Resume') b.disabled = Boolean(session);
  }

  function updateStats() {
    const s = session?.status();
    const t = session?.trainer;
    const last = t?.history.at(-1);
    $('#s-gen').textContent = s ? `${s.generation}${s.inGeneration ? ' ▸' : ''}` : '—';
    $('#s-episode').textContent = s?.episode ? `${s.episode} / ${s.episodesPerGeneration}` : '—';
    $('#s-alive').textContent = s && s.alive !== null ? `${s.alive} / ${s.population}` : '—';
    $('#s-pipes').textContent = s && s.worldScore !== null ? s.worldScore : '—';
    $('#s-champ').textContent = s?.champion ? `${fmt(s.champion.validation.mean)} (gen ${s.champion.generation})` : '—';
    $('#s-last').textContent = last ? `${fmt(last.bestScore)} / ${fmt(last.meanScore, 2)}` : '—';
    $('#s-sigma').textContent = s ? s.sigma.toFixed(3) : '—';
    $('#s-rate').textContent = last && last.elapsedMs > 0 ? `${fmtInt((last.birdSteps / last.elapsedMs) * 1000)} bird-steps/s` : '—';
    const c = t?.template.counts();
    $('#s-params').textContent = c ? `${architectureToString(t.template.architecture)} · ${c.trainable.toLocaleString('en-US')}` : '—';
    $('#s-workers').textContent = s ? `${s.workers} (${s.poolKind})` : '—';
    $('#t-mode-badge').textContent = s ? MODE_LABELS[s.mode] : '';
    const maxGen = t?.config.maxGenerations ?? 1;
    $('#s-progress').style.width = `${Math.min(100, ((t?.generation ?? 0) / maxGen) * 100)}%`;
    const reason = s?.stopReason;
    $('#s-stop').textContent = s?.error
      ? `Error: ${s.error}`
      : s?.state === 'finished'
        ? `Finished: ${reason === 'target-reached' ? 'champion reached the validation target' : 'generation limit reached'}.`
        : t ? `Stops when champion validation ≥ ${t.target} pipes or after ${maxGen} generations.` : '';
    $('#t-hl-gen').textContent = s ? String(s.generation) : '—';

    if (t?.champion) {
      const net = t.championNetwork();
      const cc = net.counts();
      $('#t-champion').textContent =
        `${architectureToString(net.architecture)} · ${cc.trainable} trainable / ${cc.total} total parameters · ` +
        `validation mean ${fmt(t.champion.validation.mean)} pipes (median ${fmt(t.champion.validation.median)}, ` +
        `${t.champion.validation.episodes} episodes, cap ${t.config.maxScorePerEpisode}) · found in generation ${t.champion.generation}.`;
    } else {
      $('#t-champion').textContent = 'No champion yet.';
    }
  }

  function frame() {
    raf = requestAnimationFrame(frame);
    const world = session?.world;
    const showCanvas = Boolean(world) || (session?.mode ?? form.mode) !== 'headless';
    canvas.hidden = !showCanvas;
    $('#t-headless').hidden = showCanvas;
    if (world) {
      const focus = world.birds.findIndex((b) => b.alive);
      renderer.render(world, { focus: focus < 0 ? 0 : focus, showScore: true });
    } else if (showCanvas) {
      renderer.fit({ width: 400, height: 600 });
      const ctx = renderer.ctx;
      ctx.setTransform(renderer.scale, 0, 0, renderer.scale, 0, 0);
      ctx.fillStyle = '#0b1530';
      ctx.fillRect(0, 0, 400, 600);
      ctx.fillStyle = '#8a97b0';
      ctx.font = '15px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(session ? (session.state === 'running' ? 'Validating…' : session.state) : 'Configure and press Start', 200, 300);
    }
    const now = performance.now();
    if (now - lastStats > 100) {
      lastStats = now;
      updateStats();
    }
  }

  syncForm();
  attach(session);
  updateControls();
  updateStats();
  loadCheckpoints();
  raf = requestAnimationFrame(frame);

  return () => {
    cancelAnimationFrame(raf);
    unsubscribe?.();
    chart.destroy();
  };
}
