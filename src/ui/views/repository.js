// Model Repository: every saved model, grouped by name with its versions. Import / export JSON,
// architecture metadata, training history, lineage, benchmark results and champion identification.
// Champions are derived from stored benchmark measurements only, never from training fitness.

import * as db from '../../storage/db.js';
import { deserializeModel, modelToJSON, modelFromJSON, serializeModel, serializedByteSize } from '../../nn/serialize.js';
import { encodeBinary } from '../../compress/binary.js';
import { taskKey, csvCell, trainingDuration, findChampions } from '../../bench/benchmark.js';
import { createLineChart } from '../charts/lineChart.js';
import {
  el, fmtInt, fmtNum, fmtBytes, fmtDate, fmtDuration, fmtCI, fmtPct, download, slug, stat, table, modelLabel, modelOrigin,
} from '../dom.js';
import { inspectorHref } from '../routes.js';

const MODEL_COLUMNS = ['id', 'name', 'version', 'created', 'architecture', 'total_params', 'trainable_params', 'nonzero_params', 'source',
  'environment', 'difficulty', 'cap', 'scheme', 'json_bytes', 'binary_bytes', 'training_ms', 'lineage'];

function modelRow(rec) {
  const md = rec.model.metadata ?? {};
  let jsonBytes = null;
  let binaryBytes = null;
  try {
    const { net } = deserializeModel(rec.model);
    jsonBytes = serializedByteSize(net);
    binaryBytes = encodeBinary(net, md.quantization?.scheme ?? 'float32').length;
  } catch {
    /* unreadable model: leave sizes empty */
  }
  return {
    id: rec.id, name: rec.name, version: rec.version, created: new Date(rec.createdAt).toISOString(), architecture: rec.architecture,
    total_params: rec.counts?.total, trainable_params: rec.counts?.trainable, nonzero_params: rec.counts?.nonzero, source: md.source ?? rec.source,
    environment: md.gameConfig?.environment?.mode, difficulty: md.gameConfig?.difficulty, cap: md.trainerConfig?.maxScorePerEpisode,
    scheme: md.quantization?.scheme ?? 'float32', json_bytes: jsonBytes, binary_bytes: binaryBytes, training_ms: trainingDuration(md)?.ms,
    lineage: (md.lineage ?? []).map((l) => `${l.method}:${l.from}->${l.to}`).join(' | '),
  };
}

export function render(root, route, params = {}) {
  let models = [];
  let benchmarks = [];
  let champions = new Map();
  let selectedId = params.model ?? null;
  let query = '';
  let sort = 'newest';
  let historyChart = null;

  root.replaceChildren(
    el('div', { class: 'view-header' }, [
      el('div', {}, [
        el('h1', { text: 'Model Repository' }),
        el('p', { text: 'Every saved network, with its versions, architecture, training history, lineage and measured benchmark results. Saving a model under an existing name creates a new version; weights are never overwritten.' }),
      ]),
      el('div', { class: 'controls', style: 'margin:0' }, [
        el('label', { class: 'btn small', for: 'r-import', text: 'Import JSON' }),
        el('input', { type: 'file', id: 'r-import', accept: 'application/json,.json', multiple: true, hidden: true }),
        el('button', { class: 'btn small', id: 'r-csv', text: 'Export list (CSV)' }),
      ]),
    ]),
    el('div', { class: 'card', id: 'r-champions-card' }, [
      el('div', { class: 'card-head' }, [el('h2', { text: 'Champions' }), el('a', { href: '#/benchmarking', class: 'note', style: 'margin:0', text: 'Run a benchmark →' })]),
      el('div', { id: 'r-champions' }),
    ]),
    el('div', { class: 'repo', style: 'margin-top:14px' }, [
      el('div', { class: 'card' }, [
        el('div', { class: 'card-head' }, [el('h2', { text: 'Models' }), el('span', { class: 'note', id: 'r-count', style: 'margin:0' })]),
        el('div', { class: 'row' }, [
          el('input', { type: 'text', id: 'r-filter', placeholder: 'Filter by name, architecture, source…', 'aria-label': 'Filter models', style: 'flex:1;min-width:0' }),
          el('select', { id: 'r-sort', 'aria-label': 'Sort models' }, [
            el('option', { value: 'newest', text: 'Newest' }), el('option', { value: 'params', text: 'Fewest parameters' }), el('option', { value: 'name', text: 'Name' }),
          ]),
        ]),
        el('div', { class: 'model-list', id: 'r-list', style: 'max-height:none' }),
        el('p', { class: 'note', id: 'r-message', role: 'status' }),
      ]),
      el('div', { class: 'card', id: 'r-detail' }, el('p', { class: 'note', text: 'Select a model.' })),
    ]),
  );
  const $ = (s) => root.querySelector(s);
  const message = (text, isError = false) => {
    $('#r-message').textContent = text;
    $('#r-message').classList.toggle('error', isError);
  };

  async function load() {
    if (!db.isStorageAvailable()) {
      $('#r-list').replaceChildren(el('p', { class: 'note', text: 'IndexedDB is not available in this browser.' }));
      return;
    }
    [models, benchmarks] = await Promise.all([db.listModels(), db.listExperiments('benchmark')]);
    champions = findChampions(benchmarks);
    if (selectedId && !models.some((m) => m.id === selectedId)) selectedId = null;
    if (!selectedId) selectedId = models[0]?.id ?? null;
    renderChampions();
    renderList();
    renderDetail();
  }

  function championSettings(id) {
    return [...champions.values()].filter((c) => c.modelId === id).map((c) => c.setting);
  }

  function renderChampions() {
    const box = $('#r-champions');
    if (!champions.size) {
      box.replaceChildren(el('p', { class: 'note', style: 'margin:0', text: 'No champions yet. A champion is the network with the highest mean score in the most recent benchmark of a setting (ties go to fewer parameters). Run a benchmark with saved networks to identify one.' }));
      return;
    }
    const rows = [...champions.values()];
    box.replaceChildren(
      table([
        { label: 'Setting', value: (c) => c.setting },
        { label: 'Champion', value: (c) => el('a', { href: `#/repository?model=${encodeURIComponent(c.modelId)}`, text: c.label }) },
        { label: 'Trainable', value: (c) => fmtInt(c.params), class: 'mono' },
        { label: 'Mean pipes [95% CI]', value: (c) => `${fmtNum(c.mean, 2)} [${fmtCI(c.ci)}]`, class: 'mono' },
        { label: 'Benchmark', value: (c) => fmtDate(c.benchmark.createdAt) },
      ], rows),
      el('p', { class: 'note', text: 'Only networks included in that benchmark compete. A model deleted after the benchmark is still listed, but its link is dead.' }),
    );
  }

  function renderList() {
    const q = query.toLowerCase();
    let shown = models.filter((m) => !q || `${m.name} ${m.architecture} ${modelOrigin(m)} ${m.notes ?? ''}`.toLowerCase().includes(q));
    if (sort === 'params') shown = [...shown].sort((a, b) => (a.counts?.trainable ?? 0) - (b.counts?.trainable ?? 0) || b.createdAt - a.createdAt);
    else if (sort === 'name') shown = [...shown].sort((a, b) => a.name.localeCompare(b.name) || b.version - a.version);
    $('#r-count').textContent = `${models.length} model${models.length === 1 ? '' : 's'} · ${new Set(models.map((m) => m.name)).size} names`;
    const list = $('#r-list');
    if (!models.length) {
      list.replaceChildren(el('p', { class: 'note empty', text: 'No saved models yet. Save a champion in AI Training, a result in Model Compression or Autonomous Discovery, or import a model JSON file.' }));
      return;
    }
    if (!shown.length) {
      list.replaceChildren(el('p', { class: 'note empty', text: 'No models match the filter.' }));
      return;
    }
    const versions = new Map();
    for (const m of models) versions.set(m.name, (versions.get(m.name) ?? 0) + 1);
    list.replaceChildren(...shown.map((m) => {
      const champ = championSettings(m.id).length > 0;
      return el('label', { class: 'model-row' }, [
        el('input', { type: 'radio', name: 'r-model', value: m.id, checked: m.id === selectedId }),
        el('span', { class: 'model-main' }, [
          el('span', { class: 'model-name', text: modelLabel(m) }),
          el('span', { class: 'model-meta', text: `${m.architecture} · ${fmtInt(m.counts?.trainable)} params · ${modelOrigin(m)}` }),
        ]),
        el('span', { class: 'model-side' }, [
          champ ? el('span', { class: 'badge good', text: 'champion' }) : null,
          versions.get(m.name) > 1 ? el('span', { class: 'faint', style: 'font-size:11.5px', text: `${versions.get(m.name)} versions` }) : null,
        ]),
      ]);
    }));
  }

  $('#r-list').addEventListener('change', (e) => {
    if (e.target.name !== 'r-model') return;
    selectedId = e.target.value;
    history.replaceState(null, '', `#/repository?model=${encodeURIComponent(selectedId)}`);
    renderDetail();
  });
  $('#r-filter').addEventListener('input', (e) => {
    query = e.target.value.trim();
    renderList();
  });
  $('#r-sort').addEventListener('change', (e) => {
    sort = e.target.value;
    renderList();
  });

  // ------------------------------------------------------------ detail
  function renderDetail() {
    historyChart?.destroy();
    historyChart = null;
    const box = $('#r-detail');
    const rec = models.find((m) => m.id === selectedId);
    if (!rec) {
      box.replaceChildren(el('p', { class: 'note', text: models.length ? 'Select a model.' : 'Nothing to show yet.' }));
      return;
    }
    let net;
    let md;
    try {
      ({ net, metadata: md } = deserializeModel(rec.model));
    } catch (err) {
      box.replaceChildren(el('h2', { text: modelLabel(rec) }), el('p', { class: 'error', text: `This record cannot be read: ${err.message}` }), deleteButton(rec));
      return;
    }
    const c = net.counts();
    const scheme = md.quantization?.scheme ?? 'float32';
    const ops = net.opCount();
    const champ = championSettings(rec.id);
    const siblings = models.filter((m) => m.name === rec.name).sort((a, b) => b.version - a.version);
    const train = trainingDuration(md);

    const head = el('div', { class: 'card-head' }, [
      el('div', {}, [el('h2', { text: modelLabel(rec) }), el('div', { class: 'note', style: 'margin:2px 0 0', text: `${modelOrigin(rec)} · saved ${fmtDate(rec.createdAt)}` })]),
      el('div', { class: 'controls', style: 'margin:0' }, [
        el('a', { class: 'btn small', href: inspectorHref(rec.id), text: 'Inspect', style: 'text-decoration:none' }),
        el('a', { class: 'btn small', href: '#/arena', text: 'Game Arena', title: 'Every saved model is listed in the Game Arena player list', style: 'text-decoration:none' }),
        el('button', { class: 'btn small', text: 'Export JSON', onclick: () => download(`nano-model-${slug(rec.name)}-v${rec.version}.json`, modelToJSON(net, md, 2)) }),
        deleteButton(rec),
      ]),
    ]);

    const tiles = el('div', { class: 'stats wide', style: 'margin-bottom:12px' }, [
      stat('Trainable parameters', fmtInt(c.trainable), `${fmtInt(c.total)} total slots · ${fmtInt(c.nonzero)} nonzero`),
      stat('Binary size', fmtBytes(encodeBinary(net, scheme).length), `${scheme} · JSON ${fmtBytes(serializedByteSize(net))}`),
      stat('Ops per decision', fmtInt(ops.total), `${fmtInt(ops.multiplies)} mul · ${fmtInt(ops.adds)} add · ${fmtInt(ops.activations)} act`),
      stat('Training time', train ? fmtDuration(train.ms) : 'not recorded', train?.what ?? 'older models did not record it'),
    ]);
    if (champ.length) tiles.prepend(stat('Champion', `${champ.length} setting${champ.length > 1 ? 's' : ''}`, champ.join('; ')));

    const layers = [['input', `${net.architecture.inputSize} (${net.featureMask.map((on, i) => (on ? ['birdY', 'birdVy', 'pipeDx', 'gapTopDy', 'gapBottomDy'][i] : null)).filter(Boolean).join(', ')})`],
      ...net.architecture.layers.map((l, i) => [i === net.architecture.layers.length - 1 ? 'output' : `hidden ${i + 1}`, `${l.size} · ${l.activation}${l.bias ? ' + bias' : ' (no bias)'}`])];
    const info = [
      ...layers,
      ['pruned / shared slots', `${fmtInt(c.pruned)} / ${fmtInt(c.sharedSlots)}`],
      ['trained on', md.gameConfig ? `${md.gameConfig.environment.mode} / ${md.gameConfig.difficulty}, seed ranges disjoint from test` : 'unknown (no game config stored)'],
      ['episode cap', md.trainerConfig?.maxScorePerEpisode ?? '—'],
    ];
    const champVal = md.championValidation?.mean ?? md.championValidation;
    if (Number.isFinite(champVal)) info.push(['champion validation', `${fmtNum(champVal, 2)} pipes (generation ${md.championGeneration}, validation seeds)`]);
    if (md.discovery) info.push(['discovery', `${md.discovery.label} · ${md.discovery.approach} · screening ${fmtNum(md.discovery.screening?.mean, 2)} pipes`]);
    if (md.manualEdits?.length) info.push(['manual edits', `${md.manualEdits.length} hand-set value${md.manualEdits.length > 1 ? 's' : ''}: not learned`]);

    const parts = [head, tiles,
      el('h3', { text: 'Architecture and origin', style: 'margin:4px 0 6px' }),
      el('table', {}, el('tbody', {}, info.map(([k, v]) => el('tr', {}, [el('th', { scope: 'row', text: k }), el('td', { class: 'mono', text: String(v) })])))),
    ];

    // Name and notes
    const nameInput = el('input', { type: 'text', value: rec.name, 'aria-label': 'Model name', style: 'flex:1;min-width:0' });
    const notes = el('textarea', { rows: '2', 'aria-label': 'Notes', placeholder: 'Notes (free text)', style: 'width:100%;background:var(--bg-2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:6px 8px;font:inherit' });
    notes.value = rec.notes ?? '';
    parts.push(el('h3', { text: 'Name and notes', style: 'margin:16px 0 6px' }),
      el('div', { class: 'row' }, [nameInput, el('button', { class: 'btn small', text: 'Save', onclick: async () => {
        try {
          await db.updateModelInfo(rec.id, { name: nameInput.value, notes: notes.value });
          message('Saved name and notes. The version number is unchanged.');
          await load();
        } catch (err) {
          message(err.message, true);
        }
      } })]),
      el('div', { style: 'margin-top:6px' }, notes),
      el('p', { class: 'note', text: 'Renaming a model does not renumber it; new saves under the new name continue from the highest version with that name.' }));

    // Versions
    if (siblings.length > 1) {
      parts.push(el('h3', { text: `Versions of "${rec.name}"`, style: 'margin:16px 0 6px' }), table([
        { label: 'Version', value: (m) => (m.id === rec.id ? el('strong', { text: `v${m.version}` }) : el('a', { href: `#/repository?model=${encodeURIComponent(m.id)}`, text: `v${m.version}` })) },
        { label: 'Saved', value: (m) => fmtDate(m.createdAt) },
        { label: 'Architecture', value: (m) => m.architecture, class: 'mono' },
        { label: 'Trainable', value: (m) => fmtInt(m.counts?.trainable), class: 'mono' },
        { label: 'Source', value: (m) => modelOrigin(m) },
      ], siblings));
    }

    // Lineage
    if (md.lineage?.length) {
      parts.push(el('h3', { text: 'Lineage', style: 'margin:16px 0 6px' }),
        el('ol', { class: 'note', style: 'margin:0;padding-left:20px' }, md.lineage.map((l) => el('li', { text: `${l.method}: ${l.from} → ${l.to}` }))));
      if (md.compression) {
        const b = md.compression.before;
        const a = md.compression.after;
        parts.push(el('p', { class: 'note', text: `Last step (${md.compression.method}) measured on test seeds: ${fmtNum(b.score.mean, 2)} → ${fmtNum(a.score.mean, 2)} pipes (${fmtPct(md.compression.comparison.retention)} retained), ${fmtInt(b.counts.trainable)} → ${fmtInt(a.counts.trainable)} trainable parameters, ${fmtBytes(b.bytes.binary)} → ${fmtBytes(a.bytes.binary)}.${md.compression.parent?.name ? ` Parent: ${md.compression.parent.name}.` : ''}` }));
      }
    }

    // Training history
    if (Array.isArray(md.history) && md.history.length) {
      const chartBox = el('div');
      parts.push(el('h3', { text: 'Training history', style: 'margin:16px 0 6px' }), chartBox);
      historyChart = createLineChart(chartBox, {
        series: [{ id: 'champ', label: 'Champion validation', short: 'champ' }, { id: 'best', label: 'Generation best (training)', short: 'best' }, { id: 'mean', label: 'Population mean', short: 'mean' }],
        xLabel: 'gen', formatY: (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(1)), ariaLabel: 'Training history: mean pipes per generation',
      });
      historyChart.update(md.history.map((h) => ({ x: h.generation, values: { champ: h.championValidation, best: h.bestScore, mean: h.meanScore } })));
      parts.push(el('p', { class: 'note', text: `Mean pipes per generation. Champion validation is on validation seeds; the other two are on that generation's training seeds. ${md.history.length} generations.` }));
    }

    // Benchmarks involving this model
    const rows = [];
    for (const b of benchmarks) {
      const entry = b.entries.find((e) => e.modelId === rec.id);
      if (!entry) continue;
      for (const env of b.options.environments) {
        const r = b.results[taskKey(entry.id, env)];
        if (r) rows.push({ b, env, r });
      }
    }
    parts.push(el('h3', { text: 'Benchmark results', style: 'margin:16px 0 6px' }));
    if (rows.length) {
      parts.push(el('div', { class: 'table-scroll' }, table([
        { label: 'Date', value: (x) => fmtDate(x.b.createdAt) },
        { label: 'Environment', value: (x) => `${x.env} / ${x.b.options.difficulty}${x.r.seen === true ? ' (seen)' : x.r.seen === false ? ' (unseen)' : ''}` },
        { label: 'Episodes, cap', value: (x) => `${x.r.score.n}, ${x.r.episodeCap}`, class: 'mono' },
        { label: 'Mean [95% CI]', value: (x) => `${fmtNum(x.r.score.mean, 2)} [${fmtCI(x.r.score.ci95)}]`, class: 'mono' },
        { label: 'Success', value: (x) => fmtPct(x.r.successRate), class: 'mono' },
      ], rows)));
    } else {
      parts.push(el('p', { class: 'note', style: 'margin:0', text: 'Not benchmarked yet.' }));
    }
    box.replaceChildren(...parts);
  }

  function deleteButton(rec) {
    return el('button', { class: 'btn small', text: 'Delete', onclick: async (e) => {
      const b = e.currentTarget;
      if (b.dataset.confirm !== '1') {
        b.dataset.confirm = '1';
        b.textContent = `Delete ${modelLabel(rec)}?`;
        setTimeout(() => {
          if (b.isConnected) {
            b.dataset.confirm = '';
            b.textContent = 'Delete';
          }
        }, 4000);
        return;
      }
      await db.deleteModel(rec.id);
      message(`Deleted ${modelLabel(rec)}. Stored benchmark and experiment records that mention it are kept.`);
      selectedId = null;
      await load();
    } });
  }

  // ------------------------------------------------------------ import / export
  $('#r-import').addEventListener('change', async (e) => {
    const files = [...(e.target.files ?? [])];
    e.target.value = '';
    const done = [];
    const failed = [];
    for (const file of files) {
      try {
        const { net, metadata } = modelFromJSON(await file.text());
        const rec = await db.saveModel({ name: file.name.replace(/\.json$/i, ''), model: serializeModel(net, metadata), source: 'import' });
        done.push(modelLabel(rec));
        selectedId = rec.id;
      } catch (err) {
        failed.push(`${file.name}: ${err.message}`);
      }
    }
    message([done.length ? `Imported ${done.join(', ')}.` : '', failed.length ? `Failed: ${failed.join('; ')}` : ''].filter(Boolean).join(' '), failed.length > 0);
    await load();
  });

  $('#r-csv').addEventListener('click', () => {
    const lines = [MODEL_COLUMNS.join(',')];
    for (const m of models) {
      const row = modelRow(m);
      lines.push(MODEL_COLUMNS.map((k) => csvCell(row[k])).join(','));
    }
    download(`nano-models-${new Date().toISOString().slice(0, 10)}.csv`, `${lines.join('\n')}\n`, 'text/csv');
  });

  load().catch((err) => message(`Could not read the repository: ${err.message}`, true));
  return () => historyChart?.destroy();
}
