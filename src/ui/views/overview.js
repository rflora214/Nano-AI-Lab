// Overview: project status and runtime environment diagnostics.
// Shows no experimental results until real experiments exist (Phase 5+).

import { FEATURES } from '../../game/perception.js';

const PHASES = [
  [0, 'Project setup, dev server, Docker', true],
  [1, 'Game physics, environments, perception, Canvas rendering, human play', true],
  [2, 'Neural network engine and neuroevolution (headless; UI in Phase 3)', true],
  [3, 'Visual, accelerated and headless training (Web Workers), checkpoints, AI play', true],
  [4, 'Model compression and knowledge distillation', false],
  [5, 'Autonomous minimal-parameter discovery', false],
  [6, 'Dashboard, model repository, benchmarking', false],
  [7, 'Testing, optimization, documentation', false],
];

/** Smallest non-zero difference between consecutive performance.now() readings. */
function measureTimerResolution() {
  let best = Infinity;
  let prev = performance.now();
  const end = prev + 20;
  for (let now = prev; now < end; now = performance.now()) {
    const d = now - prev;
    if (d > 0 && d < best) best = d;
    prev = now;
  }
  return best;
}

function fmtResolution(ms) {
  if (!Number.isFinite(ms)) return 'unknown';
  return ms < 0.001 ? `${(ms * 1e6).toFixed(0)} ns` : ms < 1 ? `${(ms * 1000).toFixed(1)} µs` : `${ms.toFixed(2)} ms`;
}

const yesNo = (ok, warn = false) =>
  ok ? '<span class="badge good">yes</span>' : `<span class="badge ${warn ? 'warn' : 'bad'}">no</span>`;

export function render(root) {
  const isolated = globalThis.crossOriginIsolated === true;
  const resolution = measureTimerResolution();
  const checks = [
    ['Cross-origin isolated', yesNo(isolated, true), 'Enables high-resolution timers for latency benchmarks. Served by server.js / nginx.conf.'],
    ['Web Workers', yesNo(typeof Worker !== 'undefined'), 'Required for background training (Phase 3).'],
    ['IndexedDB', yesNo(typeof indexedDB !== 'undefined'), 'Required for models and experiment storage.'],
    ['Native Float16Array', yesNo(typeof globalThis.Float16Array !== 'undefined', true), 'Optional; Float16 quantization falls back to software conversion.'],
    ['Logical CPU cores', `<span class="mono">${navigator.hardwareConcurrency ?? 'unknown'}</span>`, 'Upper bound on parallel training workers.'],
    ['Timer resolution', `<span class="mono">${fmtResolution(resolution)}</span>`, 'Smallest measurable performance.now() step on this page.'],
  ];

  root.innerHTML = `
    <div class="view-header">
      <div>
        <h1>Overview</h1>
        <p>An experimental platform that searches for the smallest neural network, measured in trainable
        parameters, that can autonomously master a custom Flappy Bird game.</p>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-head"><h2>Roadmap status</h2></div>
        <table>
          <thead><tr><th>Phase</th><th>Scope</th><th>Status</th></tr></thead>
          <tbody>
            ${PHASES.map(([n, scope, done]) => `<tr><td class="mono">${n}</td><td>${scope}</td>
              <td>${done ? '<span class="badge good">implemented</span>' : '<span class="badge muted">pending</span>'}</td></tr>`).join('')}
          </tbody>
        </table>
      </div>

      <div>
        <div class="card">
          <div class="card-head"><h2>Runtime environment</h2></div>
          <table><tbody>
            ${checks.map(([k, v, hint]) => `<tr><td>${k}<div class="note">${hint}</div></td><td>${v}</td></tr>`).join('')}
          </tbody></table>
        </div>

        <div class="card">
          <div class="card-head"><h2>Experimental results</h2></div>
          <p class="note" style="margin:0">No experiments have been run yet. Results will appear here only after real
          training and evaluation runs (Phase 5). The lab never shows simulated or sample metrics.</p>
        </div>

        <div class="card">
          <div class="card-head"><h2>AI perception (disclosed preprocessing)</h2></div>
          <table><tbody>
            ${FEATURES.map((f, i) => `<tr><td class="mono">${i + 1}</td><td>${f.label}</td><td class="mono">${f.formula}</td></tr>`).join('')}
          </tbody></table>
          <p class="note">Computed outside the network and clamped to [−1, 1]. Features 4–5 already encode where the gap is
          relative to the bird; Phase 5 includes a raw-input control to measure how much this helps small models.</p>
        </div>
      </div>
    </div>`;
}
