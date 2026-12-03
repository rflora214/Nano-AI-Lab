// Scatter chart: one y-axis, optional log x-axis, optional CI whiskers, an optional step line
// (the Pareto frontier), and labeled horizontal reference lines. Filled vs hollow markers encode a
// binary property (e.g. on / off the frontier) so it never depends on color alone. Per-point
// tooltip on hover and on the keyboard (arrow keys). Labels use textContent only.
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
 * @param {{ series: { label: string }[], height?: number, logX?: boolean, xLabel?: string, yLabel?: string,
 *           formatX?: (v: number) => string, formatY?: (v: number) => string, ariaLabel?: string,
 *           filledMeans?: string, hollowMeans?: string, stepLabel?: string, emptyText?: string }} options
 */
export function createScatterChart(container, options) {
  const { series, height = 260, logX = false, xLabel = '', yLabel = '', formatX = (v) => v.toLocaleString('en-US'),
    formatY = (v) => String(v), ariaLabel = 'Scatter chart', filledMeans = null, hollowMeans = null, stepLabel = null, emptyText = 'No data yet' } = options;
  const margin = { top: 14, right: 118, bottom: 36, left: 48 };
  container.classList.add('chart');

  const legend = document.createElement('div');
  legend.className = 'chart-legend';
  const legendItem = (swatchCss, text) => {
    const item = document.createElement('span');
    item.className = 'chart-legend-item';
    const key = document.createElement('span');
    key.className = 'chart-key';
    key.style.cssText = swatchCss;
    const label = document.createElement('span');
    label.textContent = text;
    item.append(key, label);
    legend.appendChild(item);
  };
  if (series.length > 1) series.forEach((s, i) => legendItem(`width:9px;height:9px;border-radius:50%;background:${SERIES_COLORS[i]}`, s.label));
  if (filledMeans) legendItem('width:9px;height:9px;border-radius:50%;background:var(--muted)', filledMeans);
  if (hollowMeans) legendItem('width:9px;height:9px;border-radius:50%;border:2px solid var(--muted);box-sizing:border-box', hollowMeans);
  if (stepLabel) legendItem('width:14px;height:2px;background:var(--text)', stepLabel);

  const wrap = document.createElement('div');
  wrap.className = 'chart-plot';
  const svg = node('svg', { role: 'img', 'aria-label': ariaLabel, tabindex: '0', height: String(height) });
  wrap.appendChild(svg);
  const tooltip = document.createElement('div');
  tooltip.className = 'chart-tooltip';
  tooltip.hidden = true;
  wrap.appendChild(tooltip);
  const empty = document.createElement('div');
  empty.className = 'chart-empty';
  empty.textContent = emptyText;
  wrap.appendChild(empty);
  container.append(legend, wrap);

  let data = { points: [], refs: [], step: [] };
  let order = [];
  let hover = null;
  let scale = null;
  let width = container.clientWidth || 500;
  const g = { grid: node('g', {}, svg), axis: node('g', { class: 'chart-axis' }, svg), refs: node('g', {}, svg), step: node('g', {}, svg), marks: node('g', {}, svg) };

  function render() {
    width = Math.max(280, container.clientWidth || width);
    svg.setAttribute('width', String(width));
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    Object.values(g).forEach((x) => x.replaceChildren());
    const pts = data.points.filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y) && (!logX || p.x > 0));
    empty.hidden = pts.length > 0;
    order = [...pts].sort((a, b) => a.x - b.x || a.y - b.y);
    tooltip.hidden = true;
    if (!pts.length) return;

    const iw = width - margin.left - margin.right;
    const ih = height - margin.top - margin.bottom;
    const xs = pts.map((p) => p.x);
    let sx;
    let xTicks;
    if (logX) {
      const lx0 = Math.floor(Math.log10(Math.min(...xs)));
      const lx1 = Math.max(lx0 + 1, Math.ceil(Math.log10(Math.max(...xs))));
      sx = (v) => margin.left + ((Math.log10(v) - lx0) / (lx1 - lx0)) * iw;
      xTicks = Array.from({ length: lx1 - lx0 + 1 }, (_, k) => 10 ** (lx0 + k));
    } else {
      xTicks = niceTicks(Math.max(...xs));
      const top = xTicks.at(-1);
      sx = (v) => margin.left + (v / top) * iw;
    }
    const yMaxData = Math.max(1e-9, ...pts.map((p) => p.ci?.[1] ?? p.y), ...data.refs.map((r) => r.y));
    const yTicks = niceTicks(yMaxData);
    const yTop = yTicks.at(-1);
    const sy = (v) => margin.top + ih - (v / yTop) * ih;
    scale = { sx, sy };

    for (const t of yTicks) {
      node('line', { x1: margin.left, x2: margin.left + iw, y1: sy(t), y2: sy(t), class: t === 0 ? 'chart-baseline' : 'chart-gridline' }, g.grid);
      node('text', { x: margin.left - 6, y: sy(t) + 4, 'text-anchor': 'end' }, g.axis).textContent = formatY(t);
    }
    for (const t of xTicks) {
      node('line', { x1: sx(t), x2: sx(t), y1: margin.top, y2: margin.top + ih, class: 'chart-gridline' }, g.grid);
      node('text', { x: sx(t), y: margin.top + ih + 16, 'text-anchor': 'middle' }, g.axis).textContent = formatX(t);
    }
    if (xLabel) node('text', { x: margin.left + iw, y: margin.top + ih + 32, 'text-anchor': 'end' }, g.axis).textContent = xLabel;
    if (yLabel) {
      node('text', { x: margin.left + 4, y: margin.top + 10, 'text-anchor': 'start' }, g.axis).textContent = yLabel;
      svg.setAttribute('aria-label', `${ariaLabel}. y: ${yLabel}; x: ${xLabel}`);
    }

    // Reference lines, labeled at the right edge (neutral inks, never series colors).
    const refs = [...data.refs].filter((r) => Number.isFinite(r.y)).sort((a, b) => sy(a.y) - sy(b.y));
    let lastY = -Infinity;
    for (const r of refs) {
      node('line', { x1: margin.left, x2: margin.left + iw, y1: sy(r.y), y2: sy(r.y), stroke: 'var(--muted)', 'stroke-width': '1.5', 'stroke-dasharray': r.dash ?? '' }, g.refs);
      const ty = Math.max(sy(r.y) + 4, lastY + 13);
      lastY = ty;
      node('text', { x: margin.left + iw + 8, y: ty, class: 'chart-end-label' }, g.refs).textContent = r.label;
    }

    // Step line (Pareto frontier): horizontal then vertical between consecutive frontier points.
    const stepPts = (data.step ?? []).filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y) && (!logX || p.x > 0)).sort((a, b) => a.x - b.x);
    if (stepPts.length > 1) {
      let d = `M${sx(stepPts[0].x).toFixed(1)},${sy(stepPts[0].y).toFixed(1)}`;
      for (let k = 1; k < stepPts.length; k++) d += `H${sx(stepPts[k].x).toFixed(1)}V${sy(stepPts[k].y).toFixed(1)}`;
      node('path', { d, fill: 'none', stroke: 'var(--text)', 'stroke-width': '1.5', 'stroke-opacity': '0.7', 'stroke-linejoin': 'round' }, g.step);
    }

    for (const p of pts) {
      const color = SERIES_COLORS[p.series ?? 0];
      const x = sx(p.x);
      if (p.ci) node('line', { x1: x, x2: x, y1: sy(p.ci[0]), y2: sy(p.ci[1]), stroke: color, 'stroke-width': '1.5', 'stroke-linecap': 'round', 'stroke-opacity': '0.8' }, g.marks);
      node('circle', { cx: x, cy: sy(p.y), r: '5', fill: p.filled === false ? 'var(--panel)' : color, stroke: p.filled === false ? color : 'var(--panel)', 'stroke-width': '2' }, g.marks);
    }
    // Direct labels for a few points only (those flagged `label`), nudged to avoid overlap.
    let lastLabel = null;
    for (const p of order.filter((q) => q.label)) {
      const x = sx(p.x) + 8;
      let y = sy(p.y) - 8;
      if (lastLabel && Math.abs(lastLabel.x - x) < 60 && Math.abs(lastLabel.y - y) < 12) y = lastLabel.y - 12;
      node('text', { x, y, class: 'chart-end-label' }, g.marks).textContent = p.label;
      lastLabel = { x, y };
    }
    if (hover !== null && order[hover]) {
      const p = order[hover];
      node('circle', { cx: sx(p.x), cy: sy(p.y), r: '9', fill: 'none', stroke: 'var(--text)', 'stroke-width': '1.5' }, g.marks);
      showTooltip(p, sx(p.x), sy(p.y));
    }
  }

  function showTooltip(p, x, y) {
    tooltip.replaceChildren();
    const head = document.createElement('div');
    head.className = 'chart-tooltip-head';
    head.textContent = p.title ?? '';
    tooltip.appendChild(head);
    for (const [k, v] of p.rows ?? []) {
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
    tooltip.style.left = `${Math.min(Math.max(0, x + 14), width - 200)}px`;
    tooltip.style.top = `${Math.max(0, Math.min(y - 20, height - 120))}px`;
  }

  function nearest(clientX, clientY) {
    if (!order.length || !scale) return null;
    const rect = svg.getBoundingClientRect();
    const px = clientX - rect.left;
    const py = clientY - rect.top;
    let best = null;
    let bestD = 24 ** 2;
    order.forEach((p, i) => {
      const d = (scale.sx(p.x) - px) ** 2 + (scale.sy(p.y) - py) ** 2;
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
    if (!order.length) return;
    if (e.key === 'ArrowLeft') setHover(Math.max(0, (hover ?? order.length) - 1));
    else if (e.key === 'ArrowRight') setHover(Math.min(order.length - 1, (hover ?? -1) + 1));
    else if (e.key === 'Escape') setHover(null);
    else return;
    e.preventDefault();
  });

  const ro = typeof ResizeObserver === 'function' ? new ResizeObserver(() => render()) : null;
  ro?.observe(container);

  return {
    /**
     * @param {{ points: { x: number, y: number, ci?: number[], series?: number, filled?: boolean, label?: string,
     *           title?: string, rows?: [string, string][] }[], refs?: { y: number, label: string, dash?: string }[],
     *           step?: { x: number, y: number }[] }} next
     */
    update(next) {
      data = { refs: [], step: [], ...next };
      hover = null;
      render();
    },
    destroy() {
      ro?.disconnect();
      container.replaceChildren();
    },
  };
}
