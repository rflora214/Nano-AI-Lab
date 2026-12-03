// Experiment History: every stored run (discovery, benchmark, compression) and every training
// checkpoint, with per-run CSV / JSON export, a summary CSV and deletion. Failed and stopped runs
// are listed like successful ones: they are results too.

import * as db from '../../storage/db.js';
import { benchmarkCSV, benchmarkJSON, summarizeBenchmark, taskKey, csvCell } from '../../bench/benchmark.js';
import { el, fmtDate, fmtNum, fmtPct, fmtInt, fmtDuration, download, slug, table } from '../dom.js';

const KINDS = {
  discovery: { label: 'Discovery', view: '#/discovery' },
  benchmark: { label: 'Benchmark', view: '#/benchmarking' },
  compression: { label: 'Compression', view: '#/compression' },
  training: { label: 'Training checkpoint', view: '#/training' },
};

/** Discovery summaries need the pipeline module (loaded lazily, it is large). */
let pipeline = null;
async function discoveryTools() {
  if (!pipeline) {
    const [p, e] = await Promise.all([import('../../discovery/pipeline.js'), import('../../discovery/export.js')]);
    pipeline = { ...p, ...e };
  }
  return pipeline;
}

function discoverySummary(x, p) {
  return p.summarizeDiscovery(p.planDiscovery(x.options), x.results, x.options, { stoppedAfter: x.stoppedAfter ?? null });
}

/** One-line result of a record, computed from its stored measurements. */
function keyResult(x, p) {
  try {
    if (x.kind === 'discovery') {
      const s = discoverySummary(x, p);
      const sv = s.smallestViable.overall;
      const b = s.baseline.test;
      return `${b ? `baseline ${s.baseline.architecture} ${fmtNum(b.score.mean)} pipes; ` : ''}${sv ? `smallest viable: ${sv.params} params (${sv.approach}), ${fmtNum(sv.rep.test.score.mean)} pipes` : 'no level passed yet'}`;
    }
    if (x.kind === 'benchmark') {
      return x.options.environments.map((env) => {
        let best = null;
        for (const e of x.entries) {
          const r = x.results[taskKey(e.id, env)];
          if (e.kind === 'model' && r && (!best || r.score.mean > best.r.score.mean)) best = { e, r };
        }
        return best ? `${env}: best ${best.e.label} ${fmtNum(best.r.score.mean)} pipes (${fmtInt(best.r.counts.trainable)} params)` : `${env}: no networks`;
      }).join('; ');
    }
    if (x.kind === 'compression') {
      const r = x.results;
      return `${r.before.architecture} → ${r.after.architecture}: ${fmtInt(r.before.counts.trainable)} → ${fmtInt(r.after.counts.trainable)} params, ${fmtNum(r.before.score.mean)} → ${fmtNum(r.after.score.mean)} pipes (${fmtPct(r.comparison.retention)} retained)`;
    }
    if (x.kind === 'training') {
      const v = x.summary?.championValidation;
      return `generation ${x.generation} · champion ${Number.isFinite(v) ? `${fmtNum(v)} pipes (validation)` : '—'}`;
    }
  } catch (err) {
    return `unreadable: ${err.message}`;
  }
  return '';
}

/**
 * Run time of a record. A measured run time beats timestamps: compression runs recorded before
 * this fix stored identical start and finish times.
 */
export function duration(x) {
  if (x.kind === 'compression' && Number.isFinite(x.results?.elapsedMs)) return fmtDuration(x.results.elapsedMs);
  if (x.finishedAt && x.createdAt && x.finishedAt > x.createdAt) return fmtDuration(x.finishedAt - x.createdAt);
  return '—';
}

function exportsFor(x, p) {
  const date = new Date(x.createdAt ?? x.savedAt ?? Date.now()).toISOString().slice(0, 10);
  const base = `${x.kind}-${slug(x.title ?? x.id)}-${date}`;
  if (x.kind === 'discovery') {
    const s = discoverySummary(x, p);
    return {
      csv: () => download(`${base}.csv`, p.discoveryCSV(s, x.results), 'text/csv'),
      json: () => download(`${base}.json`, p.discoveryJSON({ options: x.options, summary: s, results: x.results, status: x.status, createdAt: x.createdAt, finishedAt: x.finishedAt ?? x.updatedAt })),
    };
  }
  if (x.kind === 'benchmark') {
    return {
      csv: () => download(`${base}.csv`, benchmarkCSV(summarizeBenchmark(x.entries, x.results, x.options)), 'text/csv'),
      json: () => download(`${base}.json`, benchmarkJSON(x)),
    };
  }
  if (x.kind === 'compression') {
    const cols = ['stage', 'architecture', 'total_params', 'trainable_params', 'nonzero_params', 'scheme', 'binary_bytes', 'json_bytes', 'ops_per_decision', 'latency_us', 'mean', 'ci_lo', 'ci_hi', 'median', 'std', 'success_rate', 'episodes', 'first_seed', 'cap'];
    const row = (stage, m) => [stage, m.architecture, m.counts.total, m.counts.trainable, m.counts.nonzero, m.scheme, m.bytes.binary, m.bytes.json, m.ops.total, m.latencyUs,
      m.score.mean, m.score.ci95[0], m.score.ci95[1], m.score.median, m.score.std, m.successRate, m.score.n, m.seeds.first, m.episodeCap].map(csvCell).join(',');
    return {
      csv: () => download(`${base}.csv`, `${cols.join(',')}\n${row('before', x.results.before)}\n${row('after', x.results.after)}\n`, 'text/csv'),
      json: () => download(`${base}.json`, JSON.stringify({ format: 'nano-ai-lab/compression', version: 1, ...x })),
    };
  }
  return {
    csv: null,
    json: () => download(`${base}.json`, JSON.stringify({ format: 'nano-ai-lab/checkpoint', version: 1, ...x })),
  };
}

export function render(root) {
  let records = [];
  let kind = 'all';
  let p = null;

  root.replaceChildren(
    el('div', { class: 'view-header' }, [
      el('div', {}, [
        el('h1', { text: 'Experiment History' }),
        el('p', { text: 'Every stored discovery run, benchmark, compression run and training checkpoint in this browser, newest first. Stopped and failed runs are kept: unsuccessful experiments are findings too.' }),
      ]),
      el('div', { class: 'controls', style: 'margin:0' }, [
        el('button', { class: 'btn small', id: 'h-csv', text: 'Summary CSV' }),
        el('button', { class: 'btn small', id: 'h-json', text: 'Export all (JSON)' }),
      ]),
    ]),
    el('div', { class: 'card' }, [
      el('div', { class: 'card-head' }, [
        el('div', { class: 'segmented', id: 'h-kinds' }),
        el('span', { class: 'note', id: 'h-count', style: 'margin:0' }),
      ]),
      el('div', { class: 'table-wide', id: 'h-table' }, el('p', { class: 'note', text: 'Loading…' })),
      el('p', { class: 'note', id: 'h-message', role: 'status' }),
    ]),
  );
  const $ = (s) => root.querySelector(s);
  const message = (t, err = false) => {
    $('#h-message').textContent = t;
    $('#h-message').classList.toggle('error', err);
  };

  async function load() {
    if (!db.isStorageAvailable()) {
      $('#h-table').replaceChildren(el('p', { class: 'note', text: 'IndexedDB is not available in this browser.' }));
      return;
    }
    const [experiments, checkpoints] = await Promise.all([db.listExperiments(), db.listCheckpoints()]);
    if (experiments.some((x) => x.kind === 'discovery')) p = await discoveryTools();
    records = [
      ...experiments,
      ...checkpoints.map((c) => ({ ...c, kind: 'training', createdAt: c.savedAt, status: c.reason,
        title: `${c.summary?.architecture ?? '?'} · ${c.summary?.environment ?? ''}` })),
    ].sort((a, b) => (b.createdAt ?? 0) - (a.createdAt ?? 0));
    renderTable();
  }

  function renderTable() {
    const counts = { all: records.length };
    for (const r of records) counts[r.kind] = (counts[r.kind] ?? 0) + 1;
    $('#h-kinds').replaceChildren(...['all', ...Object.keys(KINDS)].map((k) => el('button', {
      type: 'button', 'aria-pressed': String(k === kind), text: `${k === 'all' ? 'All' : KINDS[k].label} (${counts[k] ?? 0})`,
      onclick: () => {
        kind = k;
        renderTable();
      },
    })));
    const shown = records.filter((r) => kind === 'all' || r.kind === kind);
    $('#h-count').textContent = `${shown.length} record${shown.length === 1 ? '' : 's'}`;
    if (!shown.length) {
      $('#h-table').replaceChildren(el('p', { class: 'note', text: 'Nothing stored yet. Runs are saved automatically by AI Training (checkpoints), Model Compression, Autonomous Discovery and Benchmarking.' }));
      return;
    }
    $('#h-table').replaceChildren(table([
      { label: 'Date', value: (x) => fmtDate(x.createdAt) },
      { label: 'Kind', value: (x) => el('a', { href: KINDS[x.kind]?.view ?? '#/', text: KINDS[x.kind]?.label ?? x.kind }) },
      { label: 'Title', value: (x) => x.title ?? x.id },
      { label: 'Status', value: (x) => el('span', { class: `badge ${x.status === 'finished' ? 'good' : x.status === 'running' ? 'warn' : 'muted'}`, text: x.status ?? '—' }) },
      { label: 'Duration', value: duration, class: 'mono' },
      { label: 'Result (measured)', value: (x) => keyResult(x, p) },
      { label: '', value: (x) => actions(x) },
    ], shown));
  }

  function actions(x) {
    const ex = exportsFor(x, p);
    const del = el('button', { class: 'btn small', text: 'Delete' });
    del.addEventListener('click', async () => {
      if (del.dataset.confirm !== '1') {
        del.dataset.confirm = '1';
        del.textContent = 'Confirm';
        return;
      }
      try {
        if (x.kind === 'training') await db.remove(db.STORES.checkpoints, x.id);
        else await db.deleteExperiment(x.id);
        message(`Deleted "${x.title ?? x.id}".`);
        await load();
      } catch (err) {
        message(`Delete failed: ${err.message}`, true);
      }
    });
    return el('div', { class: 'controls', style: 'margin:0;flex-wrap:nowrap' }, [
      ex.csv ? el('button', { class: 'btn small', text: 'CSV', onclick: ex.csv }) : null,
      el('button', { class: 'btn small', text: 'JSON', onclick: ex.json }),
      del,
    ]);
  }

  $('#h-csv').addEventListener('click', () => {
    const cols = ['id', 'kind', 'title', 'status', 'created', 'updated', 'result'];
    const lines = [cols.join(',')];
    for (const x of records) {
      lines.push([x.id, x.kind, x.title, x.status, x.createdAt ? new Date(x.createdAt).toISOString() : '', x.updatedAt ? new Date(x.updatedAt).toISOString() : '', keyResult(x, p)].map(csvCell).join(','));
    }
    download(`nano-experiments-${new Date().toISOString().slice(0, 10)}.csv`, `${lines.join('\n')}\n`, 'text/csv');
  });
  // Everything the table lists: experiments AND training checkpoints (read fresh from storage).
  $('#h-json').addEventListener('click', async () => {
    try {
      const [experiments, checkpoints] = await Promise.all([db.listExperiments(), db.listCheckpoints()]);
      download(`nano-experiments-${new Date().toISOString().slice(0, 10)}.json`, JSON.stringify({
        format: 'nano-ai-lab/experiments', version: 2, exportedAt: new Date().toISOString(), experiments, checkpoints,
      }));
      message(`Exported ${experiments.length} experiment${experiments.length === 1 ? '' : 's'} and ${checkpoints.length} training checkpoint${checkpoints.length === 1 ? '' : 's'}.`);
    } catch (err) {
      message(`Export failed: ${err.message}`, true);
    }
  });

  load().catch((err) => message(`Could not read storage: ${err.message}`, true));
}
