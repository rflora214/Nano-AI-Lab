// Overview: project status and runtime environment diagnostics.
// Experimental results are read from stored discovery experiments only; nothing is simulated.

import { FEATURES } from '../../game/perception.js';
import * as db from '../../storage/db.js';
import { summarizeBenchmark, taskKey } from '../../bench/benchmark.js';
import { createScatterChart } from '../charts/scatterChart.js';
import { createBarChart } from '../charts/barChart.js';
import { fmtNum, fmtPct, fmtRatio, fmtInt, fmtCI, fmtDate } from '../dom.js';

const PHASES = [
  [0, 'Project setup, dev server, Docker', true],
  [1, 'Game physics, environments, perception, Canvas rendering, human play', true],
  [2, 'Neural network engine and neuroevolution (headless; UI in Phase 3)', true],
  [3, 'Visual, accelerated and headless training (Web Workers), checkpoints, AI play', true],
  [4, 'Model compression and knowledge distillation', true],
  [5, 'Autonomous minimal-parameter discovery', true],
  [6, 'Dashboard, network inspector, model repository, benchmarking, history, settings', true],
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
          <div id="ov-results"><p class="note" style="margin:0">Loading stored experiments…</p></div>
        </div>

        <div class="card">
          <div class="card-head"><h2>AI perception (disclosed preprocessing)</h2></div>
          <table><tbody>
            ${FEATURES.map((f, i) => `<tr><td class="mono">${i + 1}</td><td>${f.label}</td><td class="mono">${f.formula}</td></tr>`).join('')}
          </tbody></table>
          <p class="note">Computed outside the network and clamped to [−1, 1]. Features 4–5 already encode where the gap is
          relative to the bird, so discovery results hold for these inputs only. A raw-input control (absolute positions)
          is still to be built.</p>
        </div>
      </div>
    </div>

    <div class="dash-head"><h2>Research dashboard</h2>
      <p>Drawn from stored runs only. Empty charts mean the experiment has not been run in this browser yet.</p></div>
    <div class="grid-2">
      <div class="card">
        <div class="card-head"><h2>Parameters vs performance · Pareto frontier</h2><a class="note" style="margin:0" href="#/benchmarking">Benchmarking →</a></div>
        <div id="ov-pareto"></div>
        <p class="note" id="ov-pareto-note">From the latest finished benchmark.</p>
      </div>
      <div class="card">
        <div class="card-head"><h2>Controlled vs dynamic environment</h2><a class="note" style="margin:0" href="#/benchmarking">Benchmarking →</a></div>
        <div id="ov-env"></div>
        <p class="note">Mean pipes per agent in the latest finished benchmark (same seeds and cap for every agent).</p>
      </div>
      <div class="card">
        <div class="card-head"><h2>Compression vs performance retention</h2><a class="note" style="margin:0" href="#/compression">Compression →</a></div>
        <div id="ov-compress"></div>
        <p class="note">One point per stored compression run: × fewer trainable parameters than its source vs mean test score kept. Filled = at least 95% kept. Quantization removes no parameters, so it sits at 1×.</p>
      </div>
      <div class="card">
        <div class="card-head"><h2>Independently trained vs distilled</h2><a class="note" style="margin:0" href="#/discovery">Discovery →</a></div>
        <div id="ov-discovery"></div>
        <p class="note" id="ov-discovery-note">From the latest finished discovery run.</p>
      </div>
    </div>
    <p class="note">Fitness and scores versus generation are charted live in AI Training and stored with every saved champion (Model Repository).
    Model size and latency comparisons are in Benchmarking.</p>`;
  showResults(root.querySelector('#ov-results'));
  return showDashboard(root);
}

/** Research charts from stored benchmarks, compression runs and discovery runs. */
function showDashboard(root) {
  const $ = (s) => root.querySelector(s);
  const pareto = createScatterChart($('#ov-pareto'), {
    series: [{ label: 'network' }], logX: true, xLabel: 'trainable parameters (log)', yLabel: 'mean pipes',
    ariaLabel: 'Mean score versus trainable parameters', filledMeans: 'on the frontier', hollowMeans: 'dominated', stepLabel: 'Pareto frontier',
    emptyText: 'No benchmark with networks yet',
  });
  const env = createBarChart($('#ov-env'), { series: [{ id: 'controlled', label: 'Controlled' }, { id: 'dynamic', label: 'Dynamic' }], format: (v) => v.toFixed(1), ariaLabel: 'Mean pipes, controlled vs dynamic', unit: 'mean pipes', emptyText: 'No benchmark yet' });
  const compress = createScatterChart($('#ov-compress'), {
    series: [{ label: 'run' }], logX: true, xLabel: '× fewer trainable parameters (log)', yLabel: 'retention %', formatX: (v) => `${v}×`,
    ariaLabel: 'Performance retention versus compression ratio', filledMeans: '≥ 95% kept', hollowMeans: '< 95% kept', emptyText: 'No compression runs yet',
  });
  const disc = createScatterChart($('#ov-discovery'), {
    series: [{ label: 'Independently trained' }, { label: 'Distilled' }], logX: true, xLabel: 'trainable parameters (log)', yLabel: 'mean test pipes',
    ariaLabel: 'Independently trained versus distilled networks per parameter level', filledMeans: 'passes', hollowMeans: 'fails', emptyText: 'No finished discovery run yet',
  });
  const charts = [pareto, env, compress, disc];

  (async () => {
    if (!db.isStorageAvailable()) return;
    const [benchmarks, compressions, discoveries] = await Promise.all([db.listExperiments('benchmark'), db.listExperiments('compression'), db.listExperiments('discovery')]);

    const b = benchmarks.find((x) => x.status === 'finished');
    if (b) {
      const envName = b.options.environments[0];
      const s = summarizeBenchmark(b.entries, b.results, b.options);
      const rows = s.rows.filter((r) => r.env === envName);
      pareto.update({
        points: rows.filter((r) => r.r.counts).map((r) => ({
          x: r.r.counts.trainable, y: r.r.score.mean, ci: r.r.score.ci95, filled: r.pareto, label: r.pareto ? r.r.architecture : null, title: r.entry.label,
          rows: [[fmtNum(r.r.score.mean, 2), 'mean pipes'], [fmtCI(r.r.score.ci95), '95% CI'], [fmtInt(r.r.counts.trainable), 'trainable params']],
        })),
        step: rows.filter((r) => r.pareto).map((r) => ({ x: r.r.counts.trainable, y: r.r.score.mean })),
        refs: rows.filter((r) => !r.r.counts).map((r) => ({ y: r.r.score.mean, label: `${r.entry.kind} ${fmtNum(r.r.score.mean)}`, dash: r.entry.kind === 'rule' ? '5 4' : '2 3' })),
      });
      $('#ov-pareto-note').textContent = `Latest finished benchmark (${fmtDate(b.createdAt)}): ${envName} / ${b.options.difficulty}, ${b.options.episodes} test episodes, cap ${b.options.cap}. Filled markers are on the frontier.`;
      env.update(b.entries.map((e) => ({ label: e.label, values: Object.fromEntries(b.options.environments.map((m) => [m, b.results[taskKey(e.id, m)]?.score.mean])) })));
    } else {
      pareto.update({ points: [] });
      env.update([]);
    }

    const runs = compressions.filter((x) => x.results?.comparison && Number.isFinite(x.results.comparison.retention));
    compress.update({
      points: runs.map((x) => ({
        x: x.results.comparison.trainableRatio ?? 1, y: x.results.comparison.retention * 100, filled: x.results.comparison.retention >= 0.95,
        title: x.title,
        rows: [[fmtPct(x.results.comparison.retention), 'retained'], [fmtRatio(x.results.comparison.trainableRatio), 'fewer params'], [fmtRatio(x.results.comparison.binaryRatio), 'smaller file']],
      })),
      refs: runs.length ? [{ y: 100, label: 'source 100%' }, { y: 95, label: 'pass ≥ 95%', dash: '5 4' }] : [],
    });

    const d = discoveries.find((x) => x.status === 'finished');
    if (d) {
      const { planDiscovery, summarizeDiscovery } = await import('../../discovery/pipeline.js');
      const s = summarizeDiscovery(planDiscovery(d.options), d.results, d.options, { stoppedAfter: d.stoppedAfter ?? null });
      const points = [];
      for (const level of s.levels) {
        ['independent', 'distilled'].forEach((approach, series) => {
          const rep = level.reps[approach];
          if (!rep?.test) return;
          points.push({
            x: level.params, y: rep.test.score.mean, ci: rep.test.score.ci95, series, filled: Boolean(rep.verdict?.pass),
            title: `${level.params} params · ${approach}`,
            rows: [[fmtNum(rep.test.score.mean, 2), 'mean test pipes'], [fmtCI(rep.test.score.ci95), '95% CI'], [rep.verdict ? fmtPct(rep.verdict.retention) : '—', 'retention']],
          });
        });
      }
      disc.update({ points, refs: [
        ...(s.baseline.test ? [{ y: s.baseline.test.score.mean, label: `baseline ${fmtNum(s.baseline.test.score.mean)}` }] : []),
        ...(Number.isFinite(s.threshold) ? [{ y: s.threshold, label: `pass ≥ ${fmtNum(s.threshold)}`, dash: '5 4' }] : []),
      ] });
      $('#ov-discovery-note').textContent = `Latest finished discovery run: ${d.title}. One marker per level and approach (the best on validation seeds), measured on the baseline's test seeds; filled = passes the ${Math.round((1 - s.tolerance) * 100)}% rule.`;
    } else disc.update({ points: [] });
  })().catch((err) => console.error('[overview] dashboard failed', err));

  return () => charts.forEach((c) => c.destroy());
}

/** Smallest viable model of each finished discovery experiment in IndexedDB (real runs only). */
async function showResults(box) {
  const none = 'No finished discovery experiments in this browser yet. Run one in Autonomous Discovery. The lab never shows simulated or sample metrics.';
  if (!db.isStorageAvailable()) {
    box.innerHTML = `<p class="note" style="margin:0">${none}</p>`;
    return;
  }
  try {
    const { planDiscovery, summarizeDiscovery } = await import('../../discovery/pipeline.js');
    const done = (await db.listExperiments('discovery')).filter((x) => x.status === 'finished').slice(0, 5);
    if (!done.length) {
      box.innerHTML = `<p class="note" style="margin:0">${none}</p>`;
      return;
    }
    const table = document.createElement('table');
    table.innerHTML = '<thead><tr><th>Experiment</th><th>Baseline</th><th>Smallest viable</th></tr></thead>';
    const body = document.createElement('tbody');
    for (const x of done) {
      const s = summarizeDiscovery(planDiscovery(x.options), x.results, x.options, { stoppedAfter: x.stoppedAfter ?? null });
      const sv = s.smallestViable.overall;
      const row = document.createElement('tr');
      const cells = [
        x.title,
        `${s.baseline.architecture}: ${s.baseline.test?.score.mean.toFixed(1) ?? '—'} pipes`,
        sv ? `${sv.params} params (${sv.approach}): ${sv.rep.test.score.mean.toFixed(1)} pipes` : 'none passed',
      ];
      for (const c of cells) {
        const td = document.createElement('td');
        td.textContent = c;
        row.appendChild(td);
      }
      body.appendChild(row);
    }
    table.appendChild(body);
    const note = document.createElement('p');
    note.className = 'note';
    note.textContent = 'Smallest level whose best-on-validation network scores ≥ 95% of the baseline on the same unseen test seeds. Details in Autonomous Discovery.';
    box.replaceChildren(table, note);
  } catch (err) {
    box.textContent = `Could not read experiments: ${err.message}`;
  }
}
