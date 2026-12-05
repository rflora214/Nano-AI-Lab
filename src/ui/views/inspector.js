// Neural Network Inspector: the graph of a saved network (inputs, hidden layers, output,
// connection weights, biases, pruned and shared connections) with live activations while the
// network plays, and manual editing of weights and biases.
//
// Edits are made on a working copy. A hand-edited network is no longer purely learned: it is
// saved as a NEW version with source "manual-edit" and a list of every hand-set value.

import * as db from '../../storage/db.js';
import { createConfig, cloneConfig } from '../../core/config.js';
import { randomSeed } from '../../core/rng.js';
import { createWorld, step } from '../../game/physics.js';
import { perceive } from '../../game/perception.js';
import { Renderer } from '../../game/renderer.js';
import { deserializeModel, serializeModel } from '../../nn/serialize.js';
import { networkGraph, setSlotValue, traceForward } from '../../nn/graph.js';
import { WorkerPool, InProcessPool } from '../../workers/pool.js';
import { el, fmtInt, fmtNum, fmtCI, stat, modelLabel, modelOrigin } from '../dom.js';
import { inspectorHref } from '../routes.js';

const SVG = 'http://www.w3.org/2000/svg';
const svgNode = (name, attrs = {}, parent = null) => {
  const n = document.createElementNS(SVG, name);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
};
const POS = 'var(--series-1)';
const NEG = 'var(--series-2)';

/** Stored models the inspector can show: single-output (flap) networks. */
export function inspectableModels(records) {
  return records.filter((m) => m.model?.architecture?.layers?.at(-1)?.size === 1);
}

/** The model a link asks for if it is inspectable, otherwise the first one (null if none). */
export function initialModelId(models, requested) {
  if (!models.length) return null;
  return models.some((m) => m.id === requested) ? requested : models[0].id;
}

export function render(root, route, params = {}) {
  let models = [];
  let record = null; // selected repository record
  let original = null; // { net, metadata } as stored
  let net = null; // working copy (edits apply here)
  let edits = []; // { slot, representative, from, to, affectedSlots, label }
  let graph = null;
  let selected = null; // neuron id "layer:index"
  let highlightSlot = null;
  let showPruned = true;
  let trace = null;
  let raf = 0;
  let playing = true;
  let speed = 1;
  let world = null;
  let accumulator = 0;
  let lastTs = null;
  let evalPool = null;
  let revision = 0; // bumped whenever the network under comparison changes (model switch, edit, revert)
  const input = { buf: null };

  root.replaceChildren(
    el('div', { class: 'view-header' }, [
      el('div', {}, [
        el('h1', { text: 'Network Inspector' }),
        el('p', { text: 'Connections, biases and live activations of a saved network while it plays. Edit any weight or bias by hand and test the change; edited networks are saved as new, clearly marked versions.' }),
      ]),
      el('span', { class: 'badge muted', id: 'i-state', text: 'unmodified' }),
    ]),
    el('div', { class: 'inspector' }, [
      el('div', { class: 'inspector-side' }, [
        el('div', { class: 'card' }, [
          el('div', { class: 'field' }, [el('label', { for: 'i-model', text: 'Model from the repository' }), el('select', { id: 'i-model' })]),
          el('p', { class: 'note', id: 'i-origin' }),
          el('div', { class: 'stats', id: 'i-counts', style: 'margin-top:10px' }),
        ]),
        el('div', { class: 'card' }, [
          el('div', { class: 'card-head' }, [el('h2', { text: 'Live play' }), el('span', { class: 'note', id: 'i-score', style: 'margin:0' })]),
          el('canvas', { id: 'i-canvas', class: 'inspector-canvas', 'aria-label': 'The selected network playing the game' }),
          el('div', { class: 'controls' }, [
            el('button', { class: 'btn small', id: 'i-play', text: 'Pause' }),
            el('button', { class: 'btn small', id: 'i-restart', text: 'New episode' }),
            el('label', { class: 'note', for: 'i-speed', style: 'margin:0' }, 'Speed'),
            el('select', { id: 'i-speed' }, [0.25, 0.5, 1, 2, 4].map((v) => el('option', { value: String(v), text: `${v}×`, selected: v === 1 }))),
          ]),
          el('p', { class: 'note', text: 'A random seed per episode, in the game config the model was trained on. This view is for watching, not measuring: use Benchmarking for numbers.' }),
        ]),
      ]),
      el('div', { class: 'card inspector-graph-card' }, [
        el('div', { class: 'card-head' }, [
          el('h2', { text: 'Network graph' }),
          el('div', { class: 'controls', style: 'margin:0' }, [
            el('label', { class: 'check' }, [el('input', { type: 'checkbox', id: 'i-pruned', checked: true }), 'Show pruned']),
          ]),
        ]),
        el('div', { class: 'chart-legend', id: 'i-legend' }),
        el('div', { id: 'i-graph', class: 'inspector-graph' }),
        el('p', { class: 'note', text: 'Line color: weight sign; width and opacity: |weight| relative to the largest in its layer. Neuron fill: live activation (blue positive, orange negative, strength = magnitude). Click a neuron or a connection, or use the neuron list below, to edit.' }),
      ]),
    ]),
    el('div', { class: 'grid-2', style: 'margin-top:14px' }, [
      el('div', { class: 'card' }, [
        el('div', { class: 'card-head' }, [el('h2', { id: 'i-sel-title', text: 'Selected neuron' }), el('select', { id: 'i-neuron', 'aria-label': 'Select a neuron' })]),
        el('div', { id: 'i-sel' }, el('p', { class: 'note', text: 'Select a neuron to see and edit its bias and incoming weights.' })),
      ]),
      el('div', { class: 'card' }, [
        el('div', { class: 'card-head' }, [el('h2', { text: 'Manual edits' })]),
        el('div', { id: 'i-edits' }),
        el('div', { class: 'controls' }, [
          el('button', { class: 'btn', id: 'i-revert', text: 'Revert all', disabled: true }),
          el('button', { class: 'btn', id: 'i-eval', text: 'Compare on validation seeds', disabled: true }),
          el('button', { class: 'btn primary', id: 'i-save', text: 'Save as new version', disabled: true }),
        ]),
        el('div', { id: 'i-eval-result' }),
        el('p', { class: 'note', id: 'i-message', role: 'status' }),
      ]),
    ]),
  );
  const $ = (s) => root.querySelector(s);
  const renderer = new Renderer($('#i-canvas'));
  const message = (t, err = false) => {
    $('#i-message').textContent = t;
    $('#i-message').classList.toggle('error', err);
  };

  // Legend for the graph (sign colors, pruned style).
  const legendItem = (css, text) => el('span', { class: 'chart-legend-item' }, [el('span', { class: 'chart-key', style: css }), text]);
  $('#i-legend').replaceChildren(
    legendItem(`background:${POS}`, 'positive weight'),
    legendItem(`background:${NEG}`, 'negative weight'),
    legendItem('background:repeating-linear-gradient(90deg,var(--faint) 0 3px,transparent 3px 5px)', 'pruned (not a parameter)'),
    legendItem('width:14px;height:2px;background:var(--text)', 'shared value (tied)'),
  );

  // ------------------------------------------------------------ model loading
  async function loadModels() {
    if (!db.isStorageAvailable()) {
      $('#i-origin').textContent = 'IndexedDB is not available in this browser.';
      return;
    }
    models = inspectableModels(await db.listModels());
    const sel = $('#i-model');
    sel.replaceChildren(...models.map((m) => el('option', { value: m.id, text: `${modelLabel(m)} · ${m.architecture} · ${fmtInt(m.counts?.trainable)} params` })));
    if (!models.length) {
      $('#i-origin').textContent = 'No saved models yet. Train one in AI Training and save its champion.';
      return;
    }
    const id = initialModelId(models, params.model);
    sel.value = id;
    selectModel(id);
  }

  function selectModel(id) {
    record = models.find((m) => m.id === id);
    if (!record) return;
    try {
      original = deserializeModel(record.model);
    } catch (err) {
      $('#i-origin').textContent = `Cannot read this model: ${err.message}`;
      return;
    }
    net = original.net.clone();
    edits = [];
    selected = null;
    highlightSlot = null;
    trace = null; // the previous network's activations do not fit this graph
    world = null;
    input.buf = new Float64Array(net.architecture.inputSize);
    graph = networkGraph(net);
    $('#i-origin').textContent = `${modelOrigin(record)}.`;
    invalidateComparison();
    message('');
    buildNeuronSelect();
    drawGraph();
    renderCounts();
    renderSelection();
    renderEdits();
    newEpisode();
  }

  $('#i-model').addEventListener('change', (e) => {
    if (edits.length && !confirmDiscard()) {
      e.target.value = record.id;
      return;
    }
    history.replaceState(null, '', inspectorHref(e.target.value));
    selectModel(e.target.value);
  });
  let discardArmed = 0;
  function confirmDiscard() {
    // Second attempt within 4 s discards the edits (no browser dialogs).
    if (Date.now() - discardArmed < 4000) return true;
    discardArmed = Date.now();
    message(`You have ${edits.length} unsaved edit${edits.length > 1 ? 's' : ''}. Choose the other model again within 4 s to discard them, or save first.`, true);
    return false;
  }

  function renderCounts() {
    const c = net.counts();
    const ops = net.opCount();
    $('#i-counts').replaceChildren(
      stat('Trainable', fmtInt(c.trainable), 'free values'),
      stat('Total slots', fmtInt(c.total), 'weights + biases'),
      stat('Nonzero', fmtInt(c.nonzero), 'trainable ≠ 0'),
      stat('Pruned / shared', `${fmtInt(c.pruned)} / ${fmtInt(c.sharedSlots)}`, 'slots'),
      stat('Ops / decision', fmtInt(ops.total), `${fmtInt(ops.multiplies)} multiplies`),
      stat('Decision', 'output z > 0', 'disclosed rule'),
    );
  }

  // ------------------------------------------------------------ graph
  let geo = null; // { pos: Map<id, {x,y}>, circles: Map<id, el>, edgeEls: [] }
  function drawGraph() {
    const box = $('#i-graph');
    box.replaceChildren();
    const layers = graph.layers;
    const maxN = Math.max(...layers.map((l) => l.neurons.length));
    const width = Math.max(420, box.clientWidth || 600);
    const spacing = maxN > 40 ? 9 : maxN > 20 ? 14 : maxN > 8 ? 22 : 34;
    const r = maxN > 40 ? 3.5 : maxN > 20 ? 5 : 8;
    // right: room for the live output label, e.g. "no flap (z -0.83)".
    const margin = { top: 28, bottom: 14, left: 96, right: 150 };
    const height = margin.top + margin.bottom + Math.max(1, maxN - 1) * spacing + 2 * r;
    const svg = svgNode('svg', { width: String(width), height: String(height), viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-label': `Network graph ${record.architecture}` }, box);
    const colX = (l) => margin.left + (layers.length === 1 ? 0 : (l / (layers.length - 1)) * (width - margin.left - margin.right));
    const pos = new Map();
    const span = Math.max(1, maxN - 1) * spacing; // height of the tallest column
    layers.forEach((layer, l) => {
      const n = layer.neurons.length;
      // Smaller layers spread out (up to 34 px) so their labels never overlap.
      const gap = n > 1 ? Math.min(34, span / (n - 1)) : 0;
      const top = margin.top + r + (span - (n - 1) * gap) / 2;
      layer.neurons.forEach((nr, i) => pos.set(nr.id, { x: colX(l), y: top + i * gap }));
      svgNode('text', { x: colX(l), y: 14, 'text-anchor': 'middle', class: 'graph-label' }, svg).textContent = `${layer.label} (${n})`;
    });

    // Edges, per layer scaled to the largest |w| of that layer.
    const gEdges = svgNode('g', {}, svg);
    const maxAbs = new Map();
    for (const e of graph.edges) if (!e.pruned) maxAbs.set(e.layer, Math.max(maxAbs.get(e.layer) ?? 0, Math.abs(net.effective[e.slot])));
    const edgeEls = [];
    for (const e of graph.edges) {
      const a = pos.get(`${e.layer - 1}:${e.from}`);
      const b = pos.get(`${e.layer}:${e.to}`);
      const line = svgNode('line', { x1: a.x + r, y1: a.y, x2: b.x - r, y2: b.y, 'data-slot': String(e.slot), class: 'graph-edge' }, gEdges);
      edgeEls.push({ e, line });
    }
    // Neurons
    const gNodes = svgNode('g', {}, svg);
    const circles = new Map();
    for (const layer of layers) {
      for (const nr of layer.neurons) {
        const p = pos.get(nr.id);
        const c = svgNode('circle', { cx: p.x, cy: p.y, r: String(r), class: 'graph-neuron', 'data-id': nr.id }, gNodes);
        const t = svgNode('title', {}, c);
        t.textContent = nr.label;
        circles.set(nr.id, c);
        if (nr.layer === 0) svgNode('text', { x: p.x - r - 6, y: p.y + 4, 'text-anchor': 'end', class: 'graph-label' }, gNodes).textContent = nr.label;
        if (nr.layer === layers.length - 1) svgNode('text', { x: p.x + r + 6, y: p.y + 4, class: 'graph-label', id: 'i-out-label' }, gNodes).textContent = nr.label;
      }
    }
    svg.addEventListener('click', (ev) => {
      const t = ev.target;
      if (t.dataset?.id) selectNeuron(t.dataset.id);
      else if (t.dataset?.slot) {
        const e = graph.edges.find((x) => x.slot === Number(t.dataset.slot));
        highlightSlot = e.slot;
        selectNeuron(`${e.layer}:${e.to}`);
      }
    });
    geo = { pos, circles, edgeEls, maxAbs, r };
    styleEdges();
    styleNeurons();
  }

  function styleEdges() {
    if (!geo) return;
    // Recompute per-layer scale (edits can change the largest weight).
    const maxAbs = new Map();
    for (const { e } of geo.edgeEls) if (!e.pruned) maxAbs.set(e.layer, Math.max(maxAbs.get(e.layer) ?? 0, Math.abs(net.effective[e.slot])));
    for (const { e, line } of geo.edgeEls) {
      const sel = selected && `${e.layer}:${e.to}` === selected;
      if (e.pruned) {
        line.setAttribute('stroke', 'var(--faint)');
        line.setAttribute('stroke-width', '0.6');
        line.setAttribute('stroke-dasharray', '2 3');
        line.setAttribute('stroke-opacity', showPruned ? (sel ? '0.7' : '0.3') : '0');
        continue;
      }
      const w = net.effective[e.slot];
      const m = maxAbs.get(e.layer) || 1;
      const k = Math.abs(w) / m;
      line.setAttribute('stroke', w >= 0 ? POS : NEG);
      line.setAttribute('stroke-width', String((e.slot === highlightSlot ? 1.5 : 0) + 0.4 + 2.6 * k));
      line.setAttribute('stroke-opacity', String(selected && !sel ? 0.08 + 0.3 * k : 0.15 + 0.85 * k));
      line.setAttribute('stroke-dasharray', e.sharedWith > 0 ? '6 2' : '');
    }
  }

  function styleNeurons() {
    if (!geo) return;
    for (const [id, c] of geo.circles) {
      const [l, i] = id.split(':').map(Number);
      let v = null;
      if (trace) v = l === 0 ? trace.inputs[i] : trace.layers[l - 1].a[i];
      const isOut = l === graph.layers.length - 1;
      if (v === null || !Number.isFinite(v)) {
        c.setAttribute('fill', 'var(--bg-2)');
      } else {
        // Sigmoid outputs live in [0, 1]: center them at 0.5 so color shows the flap side.
        const centered = isOut && graph.layers[l].neurons[i].activation === 'sigmoid' ? (v - 0.5) * 2 : Math.max(-1, Math.min(1, v));
        c.setAttribute('fill', centered >= 0 ? POS : NEG);
        c.setAttribute('fill-opacity', String(0.12 + 0.88 * Math.min(1, Math.abs(centered))));
      }
      c.setAttribute('stroke', id === selected ? 'var(--text)' : isOut && trace?.flap ? 'var(--warn)' : 'var(--border)');
      c.setAttribute('stroke-width', id === selected || (isOut && trace?.flap) ? '2.5' : '1');
    }
    const outLabel = root.querySelector('#i-out-label');
    if (outLabel && trace) {
      const z = trace.layers.at(-1).z[0];
      outLabel.textContent = `${trace.flap ? 'FLAP' : 'no flap'} (z ${z >= 0 ? '+' : ''}${z.toFixed(2)})`;
    }
  }

  $('#i-pruned').addEventListener('change', (e) => {
    showPruned = e.target.checked;
    styleEdges();
  });

  // ------------------------------------------------------------ selection and editing
  function buildNeuronSelect() {
    const sel = $('#i-neuron');
    sel.replaceChildren(el('option', { value: '', text: 'Choose a neuron…' }),
      ...graph.layers.slice(1).flatMap((layer) => layer.neurons.map((nr) => el('option', { value: nr.id, text: `${layer.label} · ${nr.label}` }))));
  }
  $('#i-neuron').addEventListener('change', (e) => {
    highlightSlot = null;
    selectNeuron(e.target.value || null);
  });

  function selectNeuron(id) {
    if (id && id.startsWith('0:')) {
      selected = id;
      highlightSlot = null;
    } else selected = id;
    $('#i-neuron').value = id && !id.startsWith('0:') ? id : '';
    styleEdges();
    styleNeurons();
    renderSelection();
  }

  function slotLabel(e) {
    const from = graph.layers[e.layer - 1].neurons[e.from].label;
    const to = graph.layers[e.layer].neurons[e.to].label;
    return `${from} → ${to}`;
  }

  function renderSelection() {
    const box = $('#i-sel');
    if (!selected) {
      $('#i-sel-title').textContent = 'Selected neuron';
      box.replaceChildren(el('p', { class: 'note', text: 'Select a neuron to see and edit its bias and incoming weights.' }));
      return;
    }
    const [l, i] = selected.split(':').map(Number);
    const nr = graph.layers[l].neurons[i];
    $('#i-sel-title').textContent = `${graph.layers[l].label} · ${nr.label}`;
    if (l === 0) {
      box.replaceChildren(el('p', { class: 'note', text: `Input "${nr.label}": a disclosed perception feature, computed outside the network and clamped to [−1, 1]. It has no parameters.${trace ? ` Current value ${trace.inputs[i].toFixed(3)}.` : ''}` }));
      return;
    }
    const current = trace ? `z = ${trace.layers[l - 1].z[i].toFixed(4)}, a = ${trace.layers[l - 1].a[i].toFixed(4)}` : 'not playing';
    const rows = [];
    const addRow = (label, info, kind) => rows.push({ label, info, kind });
    if (nr.bias) addRow('bias', nr.bias, 'bias');
    for (const e of graph.edges) if (e.layer === l && e.to === i) addRow(slotLabel(e), e, 'weight');

    const tbl = el('table', {}, [
      el('thead', {}, el('tr', {}, [el('th', { text: 'Parameter' }), el('th', { text: 'Value' }), el('th', { text: 'Status' })])),
      el('tbody', {}, rows.map(({ label, info, kind }) => {
        const value = net.effective[info.slot];
        const inp = el('input', { type: 'number', step: 'any', value: String(Number(value.toPrecision(7))), 'aria-label': `${kind} ${label}`, disabled: info.pruned, style: 'width:120px' });
        inp.addEventListener('change', () => applyEdit(info, label, Number(inp.value), inp));
        const status = info.pruned ? 'pruned' : info.sharedWith > 0 ? `shared with ${info.sharedWith} other slot${info.sharedWith > 1 ? 's' : ''}` : 'free';
        return el('tr', { class: info.slot === highlightSlot ? 'row-highlight' : null }, [
          el('th', { scope: 'row', class: 'mono', text: label }),
          el('td', {}, inp),
          el('td', { class: 'note', style: 'margin:0', text: `${status} · slot ${info.slot}` }),
        ]);
      })),
    ]);
    box.replaceChildren(
      el('p', { class: 'note', style: 'margin:0 0 8px', text: `Activation ${nr.activation}. Live: ${current}.${l === graph.layers.length - 1 ? ' The bird flaps iff z > 0.' : ''}` }),
      el('div', { class: 'table-scroll', style: 'max-height:320px' }, tbl),
      el('p', { class: 'note', text: 'Values are stored as float32. Editing a shared value changes every slot tied to it. Pruned connections are not parameters and cannot be edited here.' }),
    );
    if (highlightSlot !== null) box.querySelector('.row-highlight')?.scrollIntoView({ block: 'nearest' });
  }

  /** Drop the shown comparison and make any comparison still running ignore its result. */
  function invalidateComparison() {
    revision++;
    $('#i-eval-result').replaceChildren();
  }

  function applyEdit(info, label, value, inputEl) {
    try {
      const r = setSlotValue(net, info.slot, value);
      if (r.from === r.to) return;
      const prior = edits.find((e) => e.representative === r.representative);
      if (prior) {
        prior.to = r.to;
        if (prior.to === prior.from) edits = edits.filter((e) => e !== prior);
      } else edits.push({ ...r, label });
      invalidateComparison();
      inputEl.value = String(Number(r.to.toPrecision(7)));
      message(r.affectedSlots > 1 ? `Changed a shared value: ${r.affectedSlots} connections now use ${r.to.toPrecision(5)}.` : '');
      trace = null;
      styleEdges();
      renderCounts();
      renderEdits();
      renderSelection();
    } catch (err) {
      message(err.message, true);
      inputEl.value = String(Number(net.effective[info.slot].toPrecision(7)));
    }
  }

  function renderEdits() {
    const box = $('#i-edits');
    const badge = $('#i-state');
    badge.textContent = edits.length ? `${edits.length} manual edit${edits.length > 1 ? 's' : ''}` : 'unmodified';
    badge.className = `badge ${edits.length ? 'warn' : 'muted'}`;
    $('#i-revert').disabled = !edits.length;
    $('#i-save').disabled = !edits.length || !db.isStorageAvailable();
    $('#i-eval').disabled = !net;
    if (!edits.length) {
      box.replaceChildren(el('p', { class: 'note', style: 'margin:0', text: 'No edits. The network is exactly as stored.' }));
      return;
    }
    box.replaceChildren(el('div', { class: 'table-scroll', style: 'max-height:200px' }, el('table', {}, [
      el('thead', {}, el('tr', {}, [el('th', { text: 'Parameter' }), el('th', { text: 'Stored' }), el('th', { text: 'Edited' })])),
      el('tbody', {}, edits.map((e) => el('tr', {}, [
        el('th', { scope: 'row', class: 'mono', text: `${e.label}${e.affectedSlots > 1 ? ` (+${e.affectedSlots - 1} tied)` : ''}` }),
        el('td', { class: 'mono', text: e.from.toPrecision(6) }),
        el('td', { class: 'mono', text: e.to.toPrecision(6) }),
      ]))),
    ])), el('p', { class: 'note', text: 'A hand-edited network mixes learned and hand-set values. It is saved as a new version marked "manual-edit", with this list in its metadata.' }));
  }

  $('#i-revert').addEventListener('click', () => {
    net = original.net.clone();
    edits = [];
    trace = null;
    invalidateComparison();
    graph = networkGraph(net);
    drawGraph();
    renderCounts();
    renderSelection();
    renderEdits();
    message('Reverted to the stored network.');
  });

  $('#i-save').addEventListener('click', async () => {
    const md = original.metadata;
    const metadata = {
      ...md,
      createdAt: new Date().toISOString(),
      source: 'manual-edit',
      editedFrom: { id: record.id, name: record.name, version: record.version, source: md.source ?? record.source },
      manualEdits: [...(md.manualEdits ?? []), ...edits.map((e) => ({ slot: e.slot, representative: e.representative, label: e.label, from: e.from, to: e.to, at: new Date().toISOString() }))],
      lineage: [...(md.lineage ?? []), { method: 'manual-edit', options: { edits: edits.length }, from: record.architecture, to: record.architecture }],
    };
    delete metadata.history; // the training history belongs to the learned parent
    delete metadata.trainingMs;
    try {
      const rec = await db.saveModel({ name: `${record.name} (edited)`, model: serializeModel(net, metadata), source: 'manual-edit' });
      message(`Saved "${modelLabel(rec)}". The stored original is unchanged.`);
      params.model = rec.id;
      edits = [];
      await loadModels();
    } catch (err) {
      message(`Saving failed: ${err.message}`, true);
    }
  });

  // Quick comparison: stored vs edited on 30 VALIDATION episodes (never the test seeds).
  $('#i-eval').addEventListener('click', async () => {
    const md = original.metadata;
    const gc = md.gameConfig;
    const cap = md.trainerConfig?.maxScorePerEpisode ?? 200;
    const options = { difficulty: gc?.difficulty ?? 'normal', environments: [gc?.environment?.mode ?? 'controlled'], episodes: 30, cap, split: 'validation', seedOffset: 0 };
    const job = (model, id) => ({ entry: { id, kind: 'model', label: id, model }, environment: options.environments[0], options });
    // Snapshot both networks now; a result is shown only if nothing changed while it ran.
    const rev = revision;
    const storedModel = record.model;
    const editedModel = serializeModel(net, md);
    const editCount = edits.length;
    $('#i-eval').disabled = true;
    $('#i-eval-result').replaceChildren(el('p', { class: 'note', text: 'Evaluating both networks on the same 30 validation episodes…' }));
    try {
      if (!evalPool) {
        try {
          evalPool = new WorkerPool({ size: 2 });
        } catch {
          evalPool = new InProcessPool();
        }
      }
      const [a, b] = await Promise.all([
        evalPool.run('benchmarkAgent', job(storedModel, 'stored')),
        evalPool.run('benchmarkAgent', job(editedModel, 'edited')),
      ]);
      if (rev !== revision) return; // the network changed while this ran: the result is stale
      const row = (name, r) => el('tr', {}, [el('th', { scope: 'row', text: name }), el('td', { class: 'mono', text: fmtNum(r.score.mean, 2) }), el('td', { class: 'mono', text: fmtCI(r.score.ci95) }), el('td', { class: 'mono', text: `${fmtInt(r.score.min)} / ${fmtInt(r.score.max)}` })]);
      $('#i-eval-result').replaceChildren(el('table', { style: 'margin-top:10px' }, [
        el('thead', {}, el('tr', {}, [el('th', { text: '' }), el('th', { text: 'Mean pipes' }), el('th', { text: '95% CI' }), el('th', { text: 'Min / max' })])),
        el('tbody', {}, [row('Stored', a), row(editCount ? `Edited (${editCount} edit${editCount > 1 ? 's' : ''})` : 'Edited (no edits)', b)]),
      ]), el('p', { class: 'note', text: `${options.environments[0]} / ${options.difficulty}, cap ${cap}, validation seeds ${fmtInt(a.seeds.first)}–${fmtInt(a.seeds.first + a.seeds.count - 1)} (same for both). A quick check only: benchmark a saved version for test-seed numbers.` }));
    } catch (err) {
      if (rev !== revision) return;
      $('#i-eval-result').replaceChildren(el('p', { class: 'error', text: `Evaluation failed: ${String(err.message).split('\n')[0]}` }));
    } finally {
      $('#i-eval').disabled = false;
    }
  });

  // ------------------------------------------------------------ live play
  function playConfig() {
    const gc = original?.metadata.gameConfig;
    return gc ? cloneConfig(gc) : createConfig();
  }
  function newEpisode() {
    if (!net) return;
    const cfg = playConfig();
    cfg.seed = randomSeed();
    world = createWorld(cfg, { seed: cfg.seed });
    accumulator = 0;
    lastTs = null;
    observe();
  }
  function observe() {
    if (!world || !net) return;
    perceive(world, 0, net.featureMask, input.buf);
    trace = traceForward(net, input.buf);
  }
  function frame(ts) {
    raf = requestAnimationFrame(frame);
    if (!world || !net) return;
    if (lastTs === null) lastTs = ts;
    const dt = Math.min(0.1, (ts - lastTs) / 1000);
    lastTs = ts;
    if (playing && !world.done) {
      accumulator += dt * speed;
      let steps = 0;
      while (accumulator >= world.dt && !world.done && steps < 200) {
        observe();
        step(world, [trace.flap ? 1 : 0]);
        accumulator -= world.dt;
        steps++;
      }
      if (steps) observe();
    }
    if (world.done && playing) {
      if (!world.restartAt) world.restartAt = ts + 1200;
      else if (ts > world.restartAt) newEpisode();
    }
    renderer.render(world, { showSensors: true, message: world.done ? ['Episode over', `${world.birds[0].score} pipes`] : null });
    $('#i-score').textContent = `${world.birds[0].score} pipes · seed ${world.seed}`;
    styleNeurons();
    if (selected && !selected.startsWith('0:') && frameCount++ % 6 === 0) updateLiveLine();
  }
  let frameCount = 0;
  function updateLiveLine() {
    const p = $('#i-sel .note');
    if (!p || !trace) return;
    const [l, i] = selected.split(':').map(Number);
    const nr = graph.layers[l].neurons[i];
    p.textContent = `Activation ${nr.activation}. Live: z = ${trace.layers[l - 1].z[i].toFixed(4)}, a = ${trace.layers[l - 1].a[i].toFixed(4)}.${l === graph.layers.length - 1 ? ' The bird flaps iff z > 0.' : ''}`;
  }
  $('#i-play').addEventListener('click', () => {
    playing = !playing;
    $('#i-play').textContent = playing ? 'Pause' : 'Play';
  });
  $('#i-restart').addEventListener('click', newEpisode);
  $('#i-speed').addEventListener('change', (e) => {
    speed = Number(e.target.value);
  });
  raf = requestAnimationFrame(frame);

  let lastWidth = 0;
  let redrawFrame = 0;
  const graphBox = $('#i-graph');
  const ro2 = typeof ResizeObserver === 'function' ? new ResizeObserver(() => {
    const w = graphBox.clientWidth;
    if (graph && Math.abs(w - lastWidth) > 4) {
      lastWidth = w;
      cancelAnimationFrame(redrawFrame);
      redrawFrame = requestAnimationFrame(() => graph && drawGraph()); // outside the observer callback
    }
  }) : null;
  ro2?.observe(graphBox);

  loadModels().catch((err) => {
    $('#i-origin').textContent = `Could not read models: ${err.message}`;
  });

  return () => {
    revision++; // the view is gone: ignore comparisons still running
    cancelAnimationFrame(raf);
    cancelAnimationFrame(redrawFrame);
    ro2?.disconnect();
    evalPool?.terminate();
  };
}
