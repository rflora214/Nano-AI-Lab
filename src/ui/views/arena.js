// Game Arena: real-time play with a fixed-timestep loop.
// Phase 1: human play. AI birds, flap decisions and visual training arrive in Phase 3.

import { applyDifficulty, cloneConfig, defaultConfig, DIFFICULTY_PRESETS, validateConfig } from '../../core/config.js';
import { randomSeed, MAX_SEED } from '../../core/rng.js';
import { createWorld, step, END_REASONS } from '../../game/physics.js';
import { FEATURES, computeFeatures } from '../../game/perception.js';
import { Renderer } from '../../game/renderer.js';
import { InputController } from '../../game/input.js';
import {
  loadGameConfig, saveGameConfig, loadUiPrefs, saveUiPrefs, loadHumanBest, saveHumanBest,
} from '../store.js';
import { randomAgent, ruleBasedAgent, neuralAgent } from '../../eval/agents.js';
import { deserializeModel } from '../../nn/serialize.js';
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
    <div class="stage">
      <canvas id="game" width="400" height="600" aria-label="Game canvas. Press Space, click or tap to flap."></canvas>
      <div class="controls">
        <label class="check" for="sel-player" style="flex:1">Player
          <select id="sel-player" style="flex:1;min-width:0"></select></label>
      </div>
      <div class="controls">
        <button class="btn primary" id="btn-start">Start</button>
        <button class="btn" id="btn-pause">Pause</button>
        <button class="btn" id="btn-restart">Restart</button>
        <span class="spacer"></span>
        <label class="check" for="sel-speed">Speed
          <select id="sel-speed">${SPEEDS.map((s) => `<option value="${s}">${s}×</option>`).join('')}</select>
        </label>
      </div>
      <div class="kbd-hint"><kbd>Space</kbd> / <kbd>↑</kbd> / click / tap = flap · <kbd>P</kbd> pause · <kbd>R</kbd> restart</div>
    </div>

    <div>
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
        <p class="note" id="player-note"></p>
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

export function render(root) {
  let config = loadGameConfig();
  const prefs = loadUiPrefs();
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

  async function loadPlayers() {
    const select = $('#sel-player');
    models = db.isStorageAvailable() ? await db.listModels().catch(() => []) : [];
    select.replaceChildren();
    const add = (parent, value, text) => {
      const o = document.createElement('option');
      o.value = value;
      o.textContent = text;
      parent.appendChild(o);
    };
    add(select, 'human', 'Human');
    add(select, 'rule', 'Rule-based agent (hardcoded)');
    add(select, 'random', 'Random agent');
    const group = document.createElement('optgroup');
    group.label = models.length ? 'Saved models (learned)' : 'Saved models: none yet (train one in AI Training)';
    for (const m of models) add(group, `model:${m.id}`, `${m.name} v${m.version} · ${m.counts.trainable} params`);
    select.appendChild(group);
    select.value = player.id;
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
        source: 'learned network',
        note: `${net.counts().trainable} trainable parameters · ${trained}. ${modelScoreNote(metadata)}`,
      };
    }
    aiBest = 0;
    lastOutput = NaN;
    $('#mode-badge').textContent = player.agent ? `Mode: AI Play · ${player.label}` : 'Mode: Human Play';
    $('#st-source').textContent = player.source;
    $('#player-note').textContent = player.agent
      ? `${player.note ?? player.agent.description} Press Start (or Space) to watch it play; your flaps are ignored.`
      : '';
    newWorld();
  }

  // ---------- game control ----------
  function newWorld() {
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
    if (state === 'ready') {
      state = 'playing';
      if (player.agent) policy = player.agent.createPolicy(world.seed);
      else pendingFlap = true;
    } else if (state === 'playing') {
      if (!player.agent) pendingFlap = true; // AI plays alone
    } else if (state === 'over' && performance.now() - overAt > RESTART_DELAY_MS) {
      newWorld();
    }
  }

  function togglePause() {
    if (state === 'playing') state = 'paused';
    else if (state === 'paused') {
      state = 'playing';
      lastTs = null;
    }
    updateStats(true);
  }

  function gameOver() {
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
        step(world, [doFlap ? 1 : 0]);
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
  function syncForm() {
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
      state = 'ready';
      world = createWorld(config);
      pendingFlap = false;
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

  $('#sel-player').addEventListener('change', (e) => choosePlayer(e.target.value));
  loadPlayers();

  syncForm();
  updateStats(true);
  raf = requestAnimationFrame(frame);

  return () => {
    cancelAnimationFrame(raf);
    input.detach();
    document.removeEventListener('visibilitychange', onVisibility);
  };
}
