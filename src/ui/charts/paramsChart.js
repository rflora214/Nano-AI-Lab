// Parameters vs performance: trainable parameters on a log x-axis, mean test score (pipes) on y.
// One marker per level representative and approach, with its bootstrap 95% CI as a whisker,
// joined by a thin line per approach. Horizontal reference lines: baseline mean and the pass
// threshold. Pass / fail is encoded by the marker fill (filled = pass, hollow = fail), so the
// verdict never depends on color. Hover or arrow keys show a tooltip per marker.
// Colors reuse the lab's validated categorical slots (see lineChart.js).

import { SERIES_COLORS, niceTicks } from './lineChart.js';

const SVG = 'http://www.w3.org/2000/svg';
const node = (name, attrs = {}, parent = null) => {
  const n = document.createElementNS(SVG, name);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
};

/**
 * @param {HTMLElement} container
 * @param {{ series: { id: string, label: string }[], height?: number }} options
 */
export function createParamsChart(container, { series, height = 260 }) {
  const margin = { top: 14, right: 110, bottom: 34, left: 44 };
  container.classList.add('chart');

  const legend = document.createElement('div');
  legend.className = 'chart-legend';
  const legendItem = (swatch, text) => {
    const item = document.createElement('span');
    item.className = 'chart-legend-item';
    const label = document.createElement('span');
    label.textContent = text;
    item.append(swatch, label);
    legend.appendChild(item);
  };
  series.forEach((s, i) => {
    const key = document.createElement('span');
    key.className = 'chart-key';
    key.style.cssText = `width:9px;height:9px;border-radius:50%;background:${SERIES_COLORS[i]}`;
    legendItem(key, s.label);
  });
  const hollow = document.createElement('span');
  hollow.className = 'chart-key';
  hollow.style.cssText = 'width:9px;height:9px;border-radius:50%;border:2px solid var(--muted);box-sizing:border-box';
  legendItem(hollow, 'hollow = fails the pass rule');

  const wrap = document.createElement('div');
  wrap.className = 'chart-plot';
  const svg = node('svg', { role: 'img', 'aria-label': 'Mean test score versus trainable parameters', tabindex: '0', height: String(height) });
  wrap.appendChild(svg);
  const tooltip = document.createElement('div');
  tooltip.className = 'chart-tooltip';
  tooltip.hidden = true;
  wrap.appendChild(tooltip);
  const empty = document.createElement('div');
  empty.className = 'chart-empty';
  empty.textContent = 'No tested levels yet';
  wrap.appendChild(empty);
  container.append(legend, wrap);

  let data = { points: [], baseline: null, threshold: null, cap: null };
  let flat = []; // points in keyboard order (by params, then series)
  let hover = null;
  let width = container.clientWidth || 500;
  const g = { grid: node('g', {}, svg), axis: node('g', { class: 'chart-axis' }, svg), refs: node('g', {}, svg), lines: node('g', {}, svg), marks: node('g', {}, svg) };

  function render() {
    width = Math.max(260, container.clientWidth || width);
    svg.setAttribute('width', String(width));
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    Object.values(g).forEach((x) => x.replaceChildren());
    const pts = data.points;
    empty.hidden = pts.length > 0;
    flat = [...pts].sort((a, b) => a.params - b.params || a.series - b.series);
    if (!pts.length) return;

    const iw = width - margin.left - margin.right;
    const ih = height - margin.top - margin.bottom;
    const xs = [...pts.map((p) => p.params), ...(data.baselineParams ? [data.baselineParams] : [])];
    const lx0 = Math.floor(Math.log10(Math.min(...xs)));
    const lx1 = Math.max(lx0 + 1, Math.ceil(Math.log10(Math.max(...xs))));
    let yMax = Math.max(1, data.baseline ?? 0, ...pts.map((p) => p.ci?.[1] ?? p.mean));
    if (data.cap) yMax = Math.min(Math.max(yMax, 1), data.cap);
    const yTicks = niceTicks(yMax);
    const yTop = yTicks.at(-1);
    const sx = (v) => margin.left + ((Math.log10(v) - lx0) / (lx1 - lx0)) * iw;
    const sy = (v) => margin.top + ih - (v / yTop) * ih;

    for (const t of yTicks) {
      node('line', { x1: margin.left, x2: margin.left + iw, y1: sy(t), y2: sy(t), class: t === 0 ? 'chart-baseline' : 'chart-gridline' }, g.grid);
      node('text', { x: margin.left - 6, y: sy(t) + 4, 'text-anchor': 'end' }, g.axis).textContent = String(t);
    }
    for (let e = lx0; e <= lx1; e++) {
      const v = 10 ** e;
      node('line', { x1: sx(v), x2: sx(v), y1: margin.top, y2: margin.top + ih, class: 'chart-gridline' }, g.grid);
      node('text', { x: sx(v), y: margin.top + ih + 18, 'text-anchor': 'middle' }, g.axis).textContent = v.toLocaleString('en-US');
    }
    node('text', { x: margin.left + iw, y: margin.top + ih + 30, 'text-anchor': 'end' }, g.axis).textContent = 'trainable parameters (log scale)';

    // Reference lines, labeled directly at the right edge (neutral inks; not series colors).
    const refs = [];
    if (Number.isFinite(data.baseline)) refs.push({ y: data.baseline, label: `baseline ${data.baseline.toFixed(1)}`, dash: '' });
    if (Number.isFinite(data.threshold)) refs.push({ y: data.threshold, label: `pass ≥ ${data.threshold.toFixed(1)}`, dash: '5 4' });
    refs.sort((a, b) => sy(a.y) - sy(b.y));
    let lastY = -Infinity;
    for (const r of refs) {
      node('line', { x1: margin.left, x2: margin.left + iw, y1: sy(r.y), y2: sy(r.y), stroke: 'var(--muted)', 'stroke-width': '1.5', 'stroke-dasharray': r.dash }, g.refs);
      const ty = Math.max(sy(r.y) + 4, lastY + 13);
      lastY = ty;
      node('text', { x: margin.left + iw + 8, y: ty, class: 'chart-end-label' }, g.refs).textContent = r.label;
    }

    series.forEach((s, i) => {
      const own = pts.filter((p) => p.series === i).sort((a, b) => a.params - b.params);
      if (own.length > 1) {
        node('path', { d: own.map((p, k) => `${k ? 'L' : 'M'}${sx(p.params).toFixed(1)},${sy(p.mean).toFixed(1)}`).join(''), fill: 'none', stroke: SERIES_COLORS[i], 'stroke-width': '2', 'stroke-opacity': '0.55', 'stroke-linejoin': 'round' }, g.lines);
      }
    });
    // Approaches at the same level are nudged apart horizontally so whiskers do not overlap.
    const nudge = (p) => sx(p.params) + (p.series - (series.length - 1) / 2) * 7;
    for (const p of pts) {
      const x = nudge(p);
      if (p.ci) node('line', { x1: x, x2: x, y1: sy(p.ci[0]), y2: sy(p.ci[1]), stroke: SERIES_COLORS[p.series], 'stroke-width': '1.5', 'stroke-linecap': 'round' }, g.marks);
      node('circle', {
        cx: x, cy: sy(p.mean), r: '4.5',
        fill: p.pass ? SERIES_COLORS[p.series] : 'var(--panel)',
        stroke: p.pass ? 'var(--panel)' : SERIES_COLORS[p.series], 'stroke-width': '2',
      }, g.marks);
    }
    if (hover !== null && flat[hover]) {
      const p = flat[hover];
      node('circle', { cx: nudge(p), cy: sy(p.mean), r: '8', fill: 'none', stroke: 'var(--text)', 'stroke-width': '1.5' }, g.marks);
      showTooltip(p, nudge(p), sy(p.mean));
    } else tooltip.hidden = true;
    data.scale = { nudge, sy };
  }

  function showTooltip(p, x, y) {
    tooltip.replaceChildren();
    const head = document.createElement('div');
    head.className = 'chart-tooltip-head';
    head.textContent = `${p.params.toLocaleString('en-US')} params · ${series[p.series].label}`;
    tooltip.appendChild(head);
    for (const [k, v] of p.rows) {
      const row = document.createElement('div');
      row.className = 'chart-tooltip-row';
      const val = document.createElement('strong');
      val.textContent = v;
      const name = document.createElement('span');
      name.textContent = k;
      row.append(val, name);
      tooltip.appendChild(row);
    }
    tooltip.hidden = false;
    tooltip.style.left = `${Math.min(Math.max(0, x + 14), width - 230)}px`;
    tooltip.style.top = `${Math.max(0, y - 20)}px`;
  }

  function nearest(clientX, clientY) {
    if (!flat.length || !data.scale) return null;
    const rect = svg.getBoundingClientRect();
    const px = clientX - rect.left;
    const py = clientY - rect.top;
    let best = null;
    let bestD = 30 ** 2; // hit radius larger than the mark
    flat.forEach((p, i) => {
      const d = (data.scale.nudge(p) - px) ** 2 + (data.scale.sy(p.mean) - py) ** 2;
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    });
    return best;
  }

  const setHover = (i) => {
    if (i === hover) return;
    hover = i;
    render();
  };
  svg.addEventListener('pointermove', (e) => setHover(nearest(e.clientX, e.clientY)));
  svg.addEventListener('pointerleave', () => setHover(null));
  svg.addEventListener('blur', () => setHover(null));
  svg.addEventListener('keydown', (e) => {
    if (!flat.length) return;
    if (e.key === 'ArrowLeft') setHover(Math.max(0, (hover ?? flat.length) - 1));
    else if (e.key === 'ArrowRight') setHover(Math.min(flat.length - 1, (hover ?? -1) + 1));
    else if (e.key === 'Escape') setHover(null);
    else return;
    e.preventDefault();
  });

  const ro = typeof ResizeObserver === 'function' ? new ResizeObserver(() => render()) : null;
  ro?.observe(container);

  return {
    /**
     * @param {{ points: { params: number, series: number, mean: number, ci?: number[], pass: boolean,
     *           rows: [string, string][] }[], baseline?: number, threshold?: number,
     *           baselineParams?: number, cap?: number }} next
     */
    update(next) {
      data = { ...next };
      if (hover !== null && hover >= next.points.length) hover = null;
      render();
    },
    destroy() {
      ro?.disconnect();
      container.replaceChildren();
    },
  };
}
