// Game Arena: real-time play with a fixed-timestep loop.
// Phase 1: human play. AI birds, flap decisions and visual training arrive in Phase 3.

import { applyDifficulty, cloneConfig, defaultConfig, DIFFICULTY_PRESETS, validateConfig } from '../../core/config.js';
import { randomSeed, MAX_SEED } from '../../core/rng.js';
import { createWorld, step, END_REASONS } from '../../game/physics.js';
import { FEATURES, computeFeatures } from '../../game/perception.js';
import { Renderer } from '../../game/renderer.js';
import { InputController } from '../../game/input.js';
import { GameAudio } from '../../game/audio.js';
import { GameMusic } from '../../game/music.js';
import {
  loadGameConfig, saveGameConfig, loadUiPrefs, saveUiPrefs, loadHumanBest, saveHumanBest,
} from '../store.js';
import { randomAgent, ruleBasedAgent, neuralAgent } from '../../eval/agents.js';
import { deserializeModel, modelFromJSON, modelToJSON, serializeModel } from '../../nn/serialize.js';
import { architectureToString } from '../../nn/network.js';
import * as db from '../../storage/db.js';

const SPEEDS = [0.25, 0.5, 1, 2, 4, 8];
const TIMESTEPS = [
  { label: '30 Hz', value: 1 / 30 },
  { label: '60 Hz', value: 1 / 60 },
  { label: '120 Hz', value: 1 / 120 },
];
const MAX_STEPS_PER_FRAME = 1000;
const RESTART_DELAY_MS = 450;

// Sliders. `get`/`set` map between the config and the displayed value.
const SLIDERS = [
  { id: 'gravity', label: 'Gravity', unit: 'px/s²', min: 600, max: 3600, step: 50,
    get: (c) => c.physics.gravity, set: (c, v) => { c.physics.gravity = v; } },
  { id: 'flap', label: 'Flap strength', unit: 'px/s', min: 200, max: 900, step: 10,
    get: (c) => -c.physics.flapVelocity, set: (c, v) => { c.physics.flapVelocity = -v; } },
  { id: 'speed', label: 'Pipe speed', unit: 'px/s', min: 60, max: 400, step: 5, pipe: true,
    get: (c) => c.pipes.speed, set: (c, v) => { c.pipes.speed = v; } },
  { id: 'gap', label: 'Pipe gap', unit: 'px', min: 60, max: 300, step: 5, pipe: true,
    get: (c) => c.pipes.gap, set: (c, v) => { c.pipes.gap = v; } },
  { id: 'spacing', label: 'Pipe spacing', unit: 'px', min: 120, max: 420, step: 5, pipe: true,
    get: (c) => c.pipes.spacing, set: (c, v) => { c.pipes.spacing = v; } },
  { id: 'shift', label: 'Max gap shift (0 = any)', unit: 'px', min: 0, max: 400, step: 10, pipe: true,
    get: (c) => c.pipes.maxGapShift, set: (c, v) => { c.pipes.maxGapShift = v; } },
];

const fmt = (v, d = 0) => (Number.isFinite(v) ? v.toFixed(d) : '—');

function template(config) {
  return `
  <div class="view-header">
    <div><h1>Game Arena</h1>
      <p>Custom Flappy Bird on a deterministic fixed-timestep engine. Play yourself, or watch a trained
      model, the hardcoded rule-based agent or the random agent.</p></div>
    <span class="badge muted" id="mode-badge">Mode: Human Play</span>
  </div>

  <div class="arena">
      <div class="card" id="player-card">
        <div class="card-head"><h2>Player</h2><span class="note" id="model-count" style="margin:0"></span></div>
        <div class="seg" role="radiogroup" aria-label="Built-in players">
          <label><input type="radio" name="player" value="human"> Human</label>
          <label><input type="radio" name="player" value="rule"> Rule-based <span class="faint">(hardcoded)</span></label>
          <label><input type="radio" name="player" value="random"> Random</label>
        </div>
        <input type="text" id="model-filter" class="model-filter" placeholder="Filter saved models (name, architecture, source)…" aria-label="Filter saved models" hidden>
        <div class="model-list" id="model-list" role="radiogroup" aria-label="Saved models"></div>
        <p class="note" id="player-loaded" role="status"></p>
        <p class="note" id="player-note"></p>
        <div class="row" id="model-actions">
          <button class="btn small" id="btn-upload-model">Upload model (.json)</button>
          <input type="file" id="inp-upload-model" accept=".json,application/json" hidden>
          <button class="btn small" id="btn-download-model" hidden>Download model (.json)</button>
        </div>
        <p class="error" id="upload-error" role="alert"></p>
        <div id="training-settings" hidden>
          <p class="note" id="settings-comparison"></p>
          <button class="btn small" id="btn-training-settings">Use training settings</button>
          <p class="note">Applies the saved game configuration and resets this game.</p>
        </div>
      </div>
    <div class="stage">
      <canvas tabindex="0" id="game" width="400" height="600" aria-label="Game canvas. Press Space, click or tap to flap."></canvas>
      <div class="controls">
        <button class="btn primary" id="btn-start">Start</button>
        <button class="btn" id="btn-pause">Pause</button>
        <button class="btn" id="btn-restart">Restart</button>
        <button class="btn" id="btn-sound" aria-label="Sound effects" aria-pressed="true">Effects on</button>
        <button class="btn" id="btn-music" aria-label="Background music" aria-pressed="true">Music on</button>
        <span class="spacer"></span>
        <label class="check" for="sel-speed">Speed
          <select id="sel-speed">${SPEEDS.map((s) => `<option value="${s}">${s}×</option>`).join('')}</select>
        </label>
      </div>
      <div class="kbd-hint"><kbd>Space</kbd> / <kbd>↑</kbd> / click / tap = flap · <kbd>P</kbd> pause · <kbd>R</kbd> restart</div>
    </div>

    <div class="arena-details">
      <div class="card">
        <div class="card-head"><h2>Game state</h2><span class="badge" id="st-state">ready</span></div>
        <div class="stats">
          <div class="stat"><div class="k">Score (pipes)</div><div class="v" id="st-score">0</div></div>
          <div class="stat"><div class="k">Best</div><div class="v" id="st-best">0</div></div>
          <div class="stat"><div class="k">Birds alive</div><div class="v" id="st-alive">1 / 1</div></div>
          <div class="stat"><div class="k">Last action</div><div class="v"><span class="badge flap-indicator" id="st-flap">—</span></div></div>
          <div class="stat"><div class="k">Simulation speed</div><div class="v small" id="st-speed">—</div></div>
          <div class="stat"><div class="k">Step · sim time</div><div class="v small" id="st-step">0 · 0.0 s</div></div>
          <div class="stat"><div class="k">Episode gravity</div><div class="v small" id="st-gravity">—</div></div>
          <div class="stat"><div class="k">Episode pipe speed</div><div class="v small" id="st-pipespeed">—</div></div>
          <div class="stat"><div class="k">Seed</div><div class="v small mono" id="st-seed">—</div></div>
          <div class="stat"><div class="k">Flaps</div><div class="v small" id="st-flaps">0</div></div>
          <div class="stat"><div class="k">Model output</div><div class="v small mono" id="st-output">—</div></div>
          <div class="stat"><div class="k">Decision source</div><div class="v small" id="st-source">human input</div></div>
        </div>
      </div>

      <div class="card">
        <div class="card-head"><h2>AI perception</h2><span class="note" style="margin:0">normalized, clamped to [−1, 1]</span></div>
        <table class="features"><tbody>
          ${FEATURES.map((f, i) => `
            <tr data-feature="${i}">
              <td style="width:24px"><input type="checkbox" id="feat-${i}" aria-label="Enable ${f.label} for AI agents"></td>
              <td title="${f.formula}">${f.label}</td>
              <td style="width:34%"><div class="bar"><span id="bar-${i}"></span></div></td>
              <td class="val" id="val-${i}">0.000</td>
            </tr>`).join('')}
        </tbody></table>
        <p class="note">Checkboxes choose which inputs AI agents receive (used from Phase 2). They don't affect human play.</p>
      </div>

      <div class="card">
        <div class="card-head"><h2>Game settings</h2><button class="btn small" id="btn-defaults">Reset to defaults</button></div>
        <div class="form-grid">
          <div class="field"><label for="sel-env">Environment</label>
            <select id="sel-env"><option value="controlled">Controlled</option><option value="dynamic">Dynamic</option></select></div>
          <div class="field"><label for="sel-diff">Difficulty</label>
            <select id="sel-diff">${Object.keys(DIFFICULTY_PRESETS).map((d) => `<option value="${d}">${d[0].toUpperCase() + d.slice(1)}</option>`).join('')}
            <option value="custom">Custom</option></select></div>
          ${SLIDERS.map((s) => `
            <div class="field"><div class="lbl"><label for="sl-${s.id}">${s.label}</label><output id="out-${s.id}"></output></div>
              <input type="range" id="sl-${s.id}" min="${s.min}" max="${s.max}" step="${s.step}"></div>`).join('')}
          <div class="field"><label for="sel-dt">Simulation timestep</label>
            <select id="sel-dt">${TIMESTEPS.map((t, i) => `<option value="${i}">${t.label}</option>`).join('')}</select></div>
          <div class="field"><span class="lbl">Collisions</span>
            <label class="check"><input type="checkbox" id="chk-pipes"> Pipes are solid</label>
            <label class="check"><input type="checkbox" id="chk-ceiling"> Ceiling kills</label></div>
          <div class="field full"><label for="inp-seed">Random seed (same seed = same pipe sequence)</label>
            <div class="row"><input type="number" id="inp-seed" min="0" max="${MAX_SEED}" step="1">
              <button class="btn small" id="btn-seed">New seed</button>
              <label class="check"><input type="checkbox" id="chk-newseed"> New seed each game</label></div></div>
          <div class="field full"><label class="check"><input type="checkbox" id="chk-sensors"> Show AI sensor lines on the canvas</label></div>
        </div>
        <p class="note" id="env-note"></p>
        <div class="error" id="cfg-error" role="alert"></div>
      </div>
    </div>
  </div>`;
}

/** What is known about a saved model's performance, from its metadata. */
function modelScoreNote(metadata) {
  const c = metadata.compression;
  if (c) {
    const steps = (metadata.lineage ?? []).map((l) => l.method).join(' → ');
    return `Compressed (${steps}) from ${c.parent.architecture}: test mean ${c.after.score.mean.toFixed(1)} pipes ` +
      `vs ${c.before.score.mean.toFixed(1)} before, on ${c.after.score.n} episodes.`;
  }
  if (metadata.championValidation) return `Champion validation: ${metadata.championValidation.mean.toFixed(1)} pipes.`;
  return 'No recorded score.';
}

/** Best known mean score (pipes) of a saved model, or null. */
function modelScore(metadata) {
  const v = metadata.compression?.after?.score?.mean ?? metadata.championValidation?.mean;
  return Number.isFinite(v) ? v : null;
}

const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (ch) => (
  { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));

function modelRow(rec, checked) {
  const meta = rec.model?.metadata ?? {};
  const gc = meta.gameConfig;
  const score = modelScore(meta);
  const date = new Date(rec.createdAt).toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
  const details = [
    `${rec.counts?.trainable?.toLocaleString() ?? '?'} params`,
    rec.architecture,
    gc ? `${gc.environment.mode}/${gc.difficulty}` : null,
    date,
  ].filter(Boolean).map(escapeHtml).join(' · ');
  return `
    <label class="model-row" title="${escapeHtml(`${rec.name} v${rec.version}`)}">
      <input type="radio" name="player" value="model:${escapeHtml(rec.id)}"${checked ? ' checked' : ''}>
      <span class="model-main">
        <span class="model-name">${escapeHtml(rec.name)} <span class="faint">v${rec.version}</span></span>
        <span class="model-meta">${details}</span>
      </span>
      <span class="model-side">
        <span class="model-score${score === null ? ' faint' : ''}">${score === null ? 'no score' : `${score.toFixed(1)} pipes`}</span>
        ${rec.source ? `<span class="badge muted">${escapeHtml(rec.source)}</span>` : ''}
      </span>
    </label>`;
}

export function render(root) {
  let config = loadGameConfig();
  const prefs = loadUiPrefs();
  const audio = new GameAudio(prefs.soundEnabled);
  const music = new GameMusic(prefs.musicEnabled);
  let best = loadHumanBest(config);

  root.innerHTML = template(config);
  const $ = (sel) => root.querySelector(sel);
  const canvas = $('#game');
  const renderer = new Renderer(canvas);

  let world = createWorld(config);
  let state = 'ready'; // ready | playing | paused | over
  let pendingFlap = false;
  let overAt = 0;
  let lastFlapStep = -Infinity;

  // ---------- player: human or an AI agent ----------
  // player.agent is null for human play. A policy is created per episode (the random agent
  // derives its stream from the episode seed).
  let player = { id: 'human', label: 'Human Play', agent: null, net: null, source: 'human input' };
  let policy = null;
  let lastOutput = NaN;
  let aiBest = 0;
  let models = [];

  const BUILTIN_PLAYERS = {
    human: () => ({ id: 'human', label: 'Human Play', agent: null, net: null, source: 'human input' }),
    rule: () => ({ id: 'rule', label: 'Rule-based agent', agent: ruleBasedAgent(), net: null, source: 'HARDCODED rule (not AI)' }),
    random: () => ({ id: 'random', label: 'Random agent', agent: randomAgent(), net: null, source: 'random' }),
  };

  function renderModelList() {
    const q = $('#model-filter').value.trim().toLowerCase();
    const shown = q
      ? models.filter((m) => `${m.name} ${m.architecture ?? ''} ${m.source ?? ''}`.toLowerCase().includes(q))
      : models;
    const list = $('#model-list');
    if (!models.length) list.innerHTML = '<p class="note empty">No saved models yet. Train one in AI Training.</p>';
    else if (!shown.length) list.innerHTML = '<p class="note empty">No models match the filter.</p>';
    else list.innerHTML = shown.map((m) => modelRow(m, `model:${m.id}` === player.id)).join('');
  }

  function syncPlayerRadios() {
    for (const r of root.querySelectorAll('#player-card input[name="player"]')) r.checked = r.value === player.id;
  }

  async function loadPlayers() {
    models = db.isStorageAvailable() ? await db.listModels().catch(() => []) : [];
    $('#model-count').textContent = models.length ? `${models.length} saved model${models.length === 1 ? '' : 's'}` : '';
    $('#model-filter').hidden = models.length <= 5;
    renderModelList();
    syncPlayerRadios();
  }

  function choosePlayer(value) {
    if (BUILTIN_PLAYERS[value]) player = BUILTIN_PLAYERS[value]();
    else {
      const rec = models.find((m) => `model:${m.id}` === value);
      if (!rec) return;
      const { net, metadata } = deserializeModel(rec.model);
      const trained = metadata.gameConfig
        ? `trained on ${metadata.gameConfig.environment.mode}/${metadata.gameConfig.difficulty}, cap ${metadata.trainerConfig?.maxScorePerEpisode ?? '?'}`
        : 'training conditions unknown';
      player = {
        id: value,
        label: `${rec.name} v${rec.version}`,
        agent: neuralAgent(net, { label: rec.name }),
        net,
        metadata,
        record: rec,
        trainingConfig: metadata.gameConfig ? cloneConfig(metadata.gameConfig) : null,
        source: 'learned network',
        note: `${net.counts().trainable} trainable parameters · ${trained}. ${modelScoreNote(metadata)}`,
      };
    }
    aiBest = 0;
    lastOutput = NaN;
    $('#mode-badge').textContent = player.agent ? `Mode: AI Play · ${player.label}` : 'Mode: Human Play';
    $('#st-source').textContent = player.source;
    $('#player-note').textContent = player.agent
      ? `${player.note ?? player.agent.description} Use the play button (or Space) to watch it play; your flaps are ignored.`
      : '';
    $('#player-loaded').textContent = player.net ? `Model loaded: ${player.label}` : `Selected: ${player.label}`;
    $('#btn-download-model').hidden = !player.net;
    syncTrainingSettings();
    newWorld();
  }

  // ---------- game control ----------
  function newWorld() {
    music.stop();
    audio.silence();
    if (prefs.newSeedEachGame && state !== 'ready') {
      config.seed = randomSeed();
      saveGameConfig(config);
      $('#inp-seed').value = config.seed;
    }
    world = createWorld(config);
    state = 'ready';
    pendingFlap = false;
    policy = null;
    accumulator = 0;
    lastFlapStep = -Infinity;
    updateStats(true);
  }

  function flap() {
    audio.unlock();
    if (state === 'ready') {
      state = 'playing';
      music.start();
      if (player.agent) policy = player.agent.createPolicy(world.seed);
      else pendingFlap = true;
    } else if (state === 'playing') {
      if (!player.agent) pendingFlap = true; // AI plays alone
    } else if (state === 'over' && performance.now() - overAt > RESTART_DELAY_MS) {
      newWorld();
    }
  }

  function togglePause() {
    audio.unlock();
    if (state === 'playing') state = 'paused';
    else if (state === 'paused') {
      state = 'playing';
      lastTs = null;
    }
    if (state === 'paused') {
      audio.silence();
      music.stop();
    } else if (state === 'playing') music.start();
    updateStats(true);
  }

  function gameOver() {
    music.stop();
    audio.play(world.endReason === END_REASONS.allDead ? 'crash' : 'complete');
    state = 'over';
    overAt = performance.now();
    const score = world.birds[0].score;
    if (player.agent) aiBest = Math.max(aiBest, score);
    else if (score > best) {
      best = score;
      saveHumanBest(config, best);
    }
    updateStats(true);
  }

  const input = new InputController(canvas, { onFlap: flap, onPause: togglePause, onRestart: newWorld });
  input.attach();

  $('#btn-start').addEventListener('click', () => {
    if (state === 'over') newWorld();
    if (state === 'ready') flap();
    else if (state === 'paused') togglePause();
    canvas.focus?.();
  });
  $('#btn-pause').addEventListener('click', togglePause);
  $('#btn-restart').addEventListener('click', newWorld);
  $('#btn-sound').textContent = prefs.soundEnabled ? 'Effects on' : 'Effects off';
  $('#btn-sound').setAttribute('aria-pressed', String(prefs.soundEnabled));
  $('#btn-sound').addEventListener('click', () => {
    prefs.soundEnabled = !prefs.soundEnabled;
    audio.setEnabled(prefs.soundEnabled);
    saveUiPrefs(prefs);
    $('#btn-sound').textContent = prefs.soundEnabled ? 'Effects on' : 'Effects off';
    $('#btn-sound').setAttribute('aria-pressed', String(prefs.soundEnabled));
  });
  $('#btn-music').textContent = prefs.musicEnabled ? 'Music on' : 'Music off';
  $('#btn-music').setAttribute('aria-pressed', String(prefs.musicEnabled));
  $('#btn-music').addEventListener('click', () => {
    prefs.musicEnabled = !prefs.musicEnabled;
    music.setEnabled(prefs.musicEnabled);
    if (state === 'playing') music.start();
    saveUiPrefs(prefs);
    $('#btn-music').textContent = prefs.musicEnabled ? 'Music on' : 'Music off';
    $('#btn-music').setAttribute('aria-pressed', String(prefs.musicEnabled));
  });

  // ---------- loop ----------
  let raf = 0;
  let lastTs = null;
  let accumulator = 0;
  let stepsWindow = 0;
  let windowStart = performance.now();
  let measuredStepsPerSec = NaN;
  let lastStatsAt = 0;

  function frame(ts) {
    raf = requestAnimationFrame(frame);
    const realDt = lastTs === null ? 0 : Math.min((ts - lastTs) / 1000, 0.25);
    lastTs = ts;

    if (state === 'playing') {
      accumulator += realDt * config.gameSpeed;
      let n = 0;
      while (accumulator >= world.dt && n < MAX_STEPS_PER_FRAME) {
        let doFlap;
        if (policy) {
          doFlap = policy(world, 0);
          if (player.net) lastOutput = player.net.a[player.net.layout.length - 1][0];
        } else {
          doFlap = pendingFlap;
          pendingFlap = false;
        }
        const previousScore = world.birds[0].score;
        step(world, [doFlap ? 1 : 0]);
        if (doFlap) audio.play('flap');
        if (world.birds[0].score > previousScore) audio.play('score');
        if (doFlap) lastFlapStep = world.step;
        accumulator -= world.dt;
        n++;
        if (world.done) {
          gameOver();
          break;
        }
      }
      if (n === MAX_STEPS_PER_FRAME) accumulator = 0; // can't keep up; drop the backlog
      stepsWindow += n;
    }

    // Measured simulation rate, counted only while playing (ready/paused/over time excluded).
    const now = performance.now();
    if (state !== 'playing') {
      stepsWindow = 0;
      windowStart = now;
      measuredStepsPerSec = NaN;
    } else if (now - windowStart >= 500) {
      measuredStepsPerSec = (stepsWindow * 1000) / (now - windowStart);
      stepsWindow = 0;
      windowStart = now;
    }

    renderer.render(world, { showSensors: prefs.showSensors, message: overlayMessage() });
    if (now - lastStatsAt > 80) updateStats(false);
  }

  function overlayMessage() {
    if (state === 'ready' && player.agent) return [player.label.slice(0, 30), 'Press Start or Space to watch', 'P pause · R restart'];
    if (state === 'ready') return ['Get ready', 'Space, click or tap to flap', 'P pause · R restart'];
    if (state === 'paused') return ['Paused', 'Press P or Start to resume'];
    if (state === 'over') {
      const reason = world.endReason === END_REASONS.allDead ? 'Crashed' : `Limit reached (${world.endReason})`;
      const shownBest = player.agent ? aiBest : best;
      return ['Game over', `${reason} · score ${world.birds[0].score} · best ${shownBest}`, 'Flap or R to play again'];
    }
    return null;
  }

  // ---------- stats ----------
  const features = new Float64Array(FEATURES.length);
  function updateStats(force) {
    $('#btn-start').textContent = state === 'paused' ? 'Resume' : state === 'over' ? 'Play again'
      : state === 'playing' ? 'Playing' : player.net ? 'Watch model play' : player.agent ? 'Watch agent play' : 'Start';
    $('#btn-start').disabled = state === 'playing';
    $('#btn-pause').disabled = state !== 'playing';
    $('#btn-restart').disabled = state === 'ready';
    lastStatsAt = performance.now();
    const b = world.birds[0];
    const stateEl = $('#st-state');
    stateEl.textContent = state;
    stateEl.className = `badge ${state === 'playing' ? 'good' : state === 'over' ? 'bad' : state === 'paused' ? 'warn' : 'muted'}`;
    $('#st-score').textContent = b.score;
    $('#st-best').textContent = player.agent ? aiBest : best;
    $('#st-alive').textContent = `${world.aliveCount} / ${world.birds.length}`;
    $('#st-output').textContent = player.net && Number.isFinite(lastOutput)
      ? `${lastOutput.toFixed(3)} → ${player.net.z[player.net.layout.length - 1][0] > 0 ? 'flap' : 'no flap'}`
      : '—';
    const flapping = world.step - lastFlapStep < 6;
    const flapEl = $('#st-flap');
    flapEl.textContent = flapping ? 'FLAP' : 'glide';
    flapEl.classList.toggle('on', flapping);
    const target = (1 / world.dt) * config.gameSpeed;
    $('#st-speed').textContent = state === 'playing'
      ? `${config.gameSpeed}× · ${fmt(measuredStepsPerSec)} / ${fmt(target)} steps/s`
      : `${config.gameSpeed}×`;
    $('#st-step').textContent = `${world.step} · ${fmt(world.time, 1)} s`;
    $('#st-gravity').textContent = `${fmt(world.params.gravity)} px/s²`;
    $('#st-pipespeed').textContent = `${fmt(world.params.pipeSpeed)} px/s`;
    $('#st-seed').textContent = world.seed;
    $('#st-flaps').textContent = b.flaps;

    if (b.alive || force) {
      computeFeatures(world, 0, features);
      for (let i = 0; i < FEATURES.length; i++) {
        const v = features[i];
        $(`#val-${i}`).textContent = (v >= 0 ? '+' : '') + v.toFixed(3);
        const bar = $(`#bar-${i}`);
        bar.style.left = `${50 + Math.min(0, v) * 50}%`;
        bar.style.width = `${Math.abs(v) * 50}%`;
        bar.classList.toggle('neg', v < 0);
      }
    }
  }

  // ---------- settings ----------
  function syncTrainingSettings() {
    const trained = player.trainingConfig;
    $('#training-settings').hidden = !trained;
    if (!trained) return;
    const keys = Object.keys(trained).filter((key) => key !== 'seed' && key !== 'gameSpeed');
    const differences = keys.filter((key) => JSON.stringify(trained[key]) !== JSON.stringify(config[key]));
    const matches = differences.length === 0;
    $('#settings-comparison').textContent = `Training settings: ${trained.environment.mode}/${trained.difficulty}. ` +
      `Current settings: ${config.environment.mode}/${config.difficulty}. ` +
      (matches ? 'Game settings match.' : `Different settings: ${differences.join(', ')}.`);
    $('#btn-training-settings').disabled = matches;
  }

  $('#btn-training-settings').addEventListener('click', () => {
    if (!player.trainingConfig) return;
    applyConfig((c) => {
      const { seed, gameSpeed } = c;
      Object.assign(c, cloneConfig(player.trainingConfig), { seed, gameSpeed });
    });
  });

  function syncForm() {
    syncTrainingSettings();
    $('#sel-env').value = config.environment.mode;
    $('#sel-diff').value = config.difficulty;
    for (const s of SLIDERS) {
      $(`#sl-${s.id}`).value = s.get(config);
      $(`#out-${s.id}`).textContent = `${s.get(config)} ${s.unit}`;
    }
    const dtIndex = TIMESTEPS.findIndex((t) => Math.abs(t.value - config.physics.timestep) < 1e-12);
    $('#sel-dt').value = String(dtIndex >= 0 ? dtIndex : 1);
    $('#chk-pipes').checked = config.collision.pipes;
    $('#chk-ceiling').checked = config.collision.ceilingKills;
    $('#inp-seed').value = config.seed;
    $('#chk-newseed').checked = prefs.newSeedEachGame;
    $('#chk-sensors').checked = prefs.showSensors;
    $('#sel-speed').value = String(config.gameSpeed);
    config.perception.featureMask.forEach((on, i) => {
      $(`#feat-${i}`).checked = on;
      root.querySelector(`tr[data-feature="${i}"]`).classList.toggle('off', !on);
    });
    $('#env-note').textContent = config.environment.mode === 'dynamic'
      ? 'Dynamic: gravity and pipe speed are randomized per episode, gap size and spacing per pipe, around the values above.'
      : 'Controlled: fixed physics; the pipe sequence is fully determined by the seed.';
  }

  /** Apply a config change. Gameplay-relevant changes restart the episode. */
  function applyConfig(mutate, { restart = true } = {}) {
    const next = cloneConfig(config);
    mutate(next);
    const errors = validateConfig(next);
    $('#cfg-error').textContent = errors.join(' · ');
    if (errors.length) {
      syncForm();
      return;
    }
    config = next;
    saveGameConfig(config);
    best = loadHumanBest(config);
    syncForm();
    if (restart) {
      music.stop();
      audio.silence();
      state = 'ready';
      world = createWorld(config);
      pendingFlap = false;
      policy = null;
      lastOutput = NaN;
      accumulator = 0;
      lastFlapStep = -Infinity;
    }
    updateStats(true);
  }

  $('#sel-env').addEventListener('change', (e) => applyConfig((c) => { c.environment.mode = e.target.value; }));
  $('#sel-diff').addEventListener('change', (e) => {
    const v = e.target.value;
    if (v === 'custom') applyConfig((c) => { c.difficulty = 'custom'; }, { restart: false });
    else applyConfig((c) => Object.assign(c, applyDifficulty(c, v)));
  });
  for (const s of SLIDERS) {
    const el = $(`#sl-${s.id}`);
    el.addEventListener('input', () => { $(`#out-${s.id}`).textContent = `${el.value} ${s.unit}`; });
    el.addEventListener('change', () => applyConfig((c) => {
      s.set(c, Number(el.value));
      if (s.pipe) c.difficulty = 'custom';
    }));
  }
  $('#sel-dt').addEventListener('change', (e) => applyConfig((c) => { c.physics.timestep = TIMESTEPS[Number(e.target.value)].value; }));
  $('#chk-pipes').addEventListener('change', (e) => applyConfig((c) => { c.collision.pipes = e.target.checked; }));
  $('#chk-ceiling').addEventListener('change', (e) => applyConfig((c) => { c.collision.ceilingKills = e.target.checked; }));
  $('#inp-seed').addEventListener('change', (e) => applyConfig((c) => { c.seed = Number(e.target.value); }));
  $('#btn-seed').addEventListener('click', () => applyConfig((c) => { c.seed = randomSeed(); }));
  $('#sel-speed').addEventListener('change', (e) => applyConfig((c) => { c.gameSpeed = Number(e.target.value); }, { restart: false }));
  $('#chk-newseed').addEventListener('change', (e) => { prefs.newSeedEachGame = e.target.checked; saveUiPrefs(prefs); });
  $('#chk-sensors').addEventListener('change', (e) => { prefs.showSensors = e.target.checked; saveUiPrefs(prefs); });
  FEATURES.forEach((_, i) => {
    $(`#feat-${i}`).addEventListener('change', (e) => applyConfig((c) => { c.perception.featureMask[i] = e.target.checked; }, { restart: false }));
  });
  $('#btn-defaults').addEventListener('click', () => applyConfig((c) => {
    const d = defaultConfig();
    for (const key of Object.keys(c)) delete c[key];
    Object.assign(c, d);
  }));

  // Pause automatically when the tab is hidden.
  const onVisibility = () => {
    if (document.hidden && state === 'playing') togglePause();
  };
  document.addEventListener('visibilitychange', onVisibility);

  $('#player-card').addEventListener('change', (e) => {
    if (e.target.name === 'player') choosePlayer(e.target.value);
  });
  $('#model-filter').addEventListener('input', renderModelList);

  // Upload a model JSON (as exported by Training, Compression or the download button below).
  // It is validated, saved to the model library and selected as the player.
  $('#btn-upload-model').addEventListener('click', (e) => {
    e.currentTarget.blur();
    $('#inp-upload-model').click();
  });
  $('#inp-upload-model').addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    e.target.value = ''; // allow re-uploading the same file
    if (!file) return;
    const errorEl = $('#upload-error');
    errorEl.textContent = '';
    let model;
    try {
      const { net, metadata } = modelFromJSON(await file.text());
      model = serializeModel(net, metadata); // normalized: recomputed counts and architecture string
    } catch (err) {
      errorEl.textContent = `Could not load "${file.name}": ${err.message}`;
      return;
    }
    const name = file.name.replace(/\.json$/i, '').replace(/^nano-model-/, '') || 'Uploaded model';
    $('#model-filter').value = ''; // make sure the new model is visible in the list
    let rec;
    if (db.isStorageAvailable()) {
      try {
        rec = await db.saveModel({ name, model, source: 'upload' });
      } catch (err) {
        errorEl.textContent = `Saving "${file.name}" failed: ${err.message}`;
        return;
      }
      await loadPlayers();
    } else {
      // No IndexedDB: keep it for this page visit only.
      rec = { id: `upload-${Date.now()}`, name, version: 1, createdAt: Date.now(),
        architecture: model.architectureString, counts: model.counts, source: 'upload (not saved)', model };
      models.unshift(rec);
      renderModelList();
    }
    choosePlayer(`model:${rec.id}`);
    syncPlayerRadios();
  });

  // Same JSON format as the Training and Compression exports.
  $('#btn-download-model').addEventListener('click', (e) => {
    e.currentTarget.blur(); // keep Space flapping instead of re-clicking the button
    if (!player.net || !player.record) return;
    const { name, version } = player.record;
    const slug = String(name).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '') || 'model';
    const blob = new Blob([modelToJSON(player.net, player.metadata, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `nano-model-${slug}-v${version}-${architectureToString(player.net.architecture)}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
  loadPlayers();

  syncForm();
  updateStats(true);
  raf = requestAnimationFrame(frame);

  return () => {
    music.dispose();
    audio.dispose();
    cancelAnimationFrame(raf);
    input.detach();
    document.removeEventListener('visibilitychange', onVisibility);
  };
}
