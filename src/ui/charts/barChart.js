// Horizontal bar chart: one row per category, one bar per series (grouped, 2px gap), anchored at
// zero with a 4px rounded data end. Category names sit left of the plot; the value is printed at
// each bar's end in the text ink (not the series color). Optional log scale for values that span
// orders of magnitude (bytes, latency). Hover and arrow keys show a per-bar tooltip.

import { SERIES_COLORS, niceTicks } from './lineChart.js';

const SVG = 'http://www.w3.org/2000/svg';
const node = (name, attrs = {}, parent = null) => {
  const n = document.createElementNS(SVG, name);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
};

/** Bar from x0 to x1 (x1 > x0) with the far end rounded (radius r). */
function barPath(x0, x1, y, h, r) {
  const w = x1 - x0;
  const rr = Math.min(r, w, h / 2);
  return `M${x0},${y}H${x1 - rr}Q${x1},${y} ${x1},${y + rr}V${y + h - rr}Q${x1},${y + h} ${x1 - rr},${y + h}H${x0}Z`;
}

/**
 * @param {HTMLElement} container
 * @param {{ series: { id: string, label: string }[], format?: (v: number) => string, ariaLabel?: string,
 *           log?: boolean, unit?: string, labelWidth?: number, emptyText?: string }} options
 */
export function createBarChart(container, options) {
  const { series, format = (v) => String(v), ariaLabel = 'Bar chart', log = false, unit = '', labelWidth = 170, emptyText = 'No data yet' } = options;
  const margin = { top: 6, right: 72, bottom: 24, left: labelWidth };
  const barH = 9;
  const gap = 2;
  container.classList.add('chart');

  const legend = document.createElement('div');
  legend.className = 'chart-legend';
  if (series.length > 1) {
    series.forEach((s, i) => {
      const item = document.createElement('span');
      item.className = 'chart-legend-item';
      const key = document.createElement('span');
      key.className = 'chart-key';
      key.style.cssText = `width:10px;height:10px;border-radius:2px;background:${SERIES_COLORS[i]}`;
      const label = document.createElement('span');
      label.textContent = s.label;
      item.append(key, label);
      legend.appendChild(item);
    });
  }
  const wrap = document.createElement('div');
  wrap.className = 'chart-plot';
  const svg = node('svg', { role: 'img', 'aria-label': ariaLabel, tabindex: '0' });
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

  let categories = [];
  let bars = []; // flat, in keyboard order
  let hover = null;
  let width = container.clientWidth || 500;

  function render() {
    width = Math.max(320, container.clientWidth || width);
    svg.replaceChildren();
    const groupH = series.length * barH + (series.length - 1) * gap;
    const rowH = groupH + 12;
    const height = margin.top + margin.bottom + Math.max(1, categories.length) * rowH;
    svg.setAttribute('width', String(width));
    svg.setAttribute('height', String(height));
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    bars = [];
    const values = categories.flatMap((c) => series.map((s) => c.values[s.id])).filter((v) => Number.isFinite(v) && (!log || v > 0));
    empty.hidden = values.length > 0;
    tooltip.hidden = true;
    if (!values.length) return;

    const iw = width - margin.left - margin.right;
    let sx;
    let ticks;
    let x0;
    if (log) {
      const lo = Math.floor(Math.log10(Math.min(...values)));
      const hi = Math.max(lo + 1, Math.ceil(Math.log10(Math.max(...values))));
      // The bar starts one decade below the smallest value so every bar has visible length.
      const base = lo - 1;
      sx = (v) => margin.left + ((Math.log10(v) - base) / (hi - base)) * iw;
      ticks = Array.from({ length: hi - base + 1 }, (_, k) => 10 ** (base + k));
      x0 = margin.left;
    } else {
      ticks = niceTicks(Math.max(...values));
      const top = ticks.at(-1);
      sx = (v) => margin.left + (v / top) * iw;
      x0 = sx(0);
    }
    const plotBottom = height - margin.bottom;
    const gGrid = node('g', {}, svg);
    const gAxis = node('g', { class: 'chart-axis' }, svg);
    const gBars = node('g', {}, svg);
    for (const t of ticks) {
      node('line', { x1: sx(t), x2: sx(t), y1: margin.top, y2: plotBottom, class: t === 0 || (log && t === ticks[0]) ? 'chart-baseline' : 'chart-gridline' }, gGrid);
      node('text', { x: sx(t), y: plotBottom + 16, 'text-anchor': 'middle' }, gAxis).textContent = format(t);
    }
    if (unit) node('text', { x: width - 4, y: plotBottom + 16, 'text-anchor': 'end' }, gAxis).textContent = unit;

    categories.forEach((c, ci) => {
      const top = margin.top + ci * rowH + 6;
      const name = node('text', { x: margin.left - 8, y: top + groupH / 2 + 4, 'text-anchor': 'end', class: 'chart-end-label' }, gAxis);
      name.textContent = c.label.length > 26 ? `${c.label.slice(0, 25)}…` : c.label;
      if (c.label.length > 26) node('title', {}, name).textContent = c.label;
      series.forEach((s, si) => {
        const v = c.values[s.id];
        const y = top + si * (barH + gap);
        if (!Number.isFinite(v) || (log && v <= 0)) {
          node('text', { x: x0 + 4, y: y + barH - 1, class: 'chart-axis' }, gBars).textContent = 'n/a';
          return;
        }
        const x1 = Math.max(x0 + 1, sx(v));
        node('path', { d: barPath(x0, x1, y, barH, 4), fill: SERIES_COLORS[si] }, gBars);
        node('text', { x: x1 + 5, y: y + barH - 1, class: 'chart-end-label' }, gBars).textContent = format(v);
        bars.push({ c, s, v, x: x1, y });
      });
    });
    if (hover !== null && bars[hover]) {
      const b = bars[hover];
      node('rect', { x: margin.left - labelWidth + 4, y: b.y - 2, width: labelWidth + (b.x - margin.left) + 4, height: barH + 4, fill: 'none', stroke: 'var(--text)', 'stroke-width': '1', rx: '3' }, gBars);
      showTooltip(b);
    }
  }

  function showTooltip(b) {
    tooltip.replaceChildren();
    const head = document.createElement('div');
    head.className = 'chart-tooltip-head';
    head.textContent = b.c.label;
    tooltip.appendChild(head);
    const rows = [[format(b.v), series.length > 1 ? b.s.label : (unit || 'value')], ...(b.c.rows?.[b.s.id] ?? [])];
    for (const [v, k] of rows) {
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
    tooltip.style.left = `${Math.min(Math.max(0, b.x + 40), width - 200)}px`;
    tooltip.style.top = `${Math.max(0, b.y - 10)}px`;
  }

  function nearest(clientY, clientX) {
    const rect = svg.getBoundingClientRect();
    const py = clientY - rect.top;
    const px = clientX - rect.left;
    if (px < 0) return null;
    let best = null;
    let bestD = 10;
    bars.forEach((b, i) => {
      const d = Math.abs(b.y + barH / 2 - py);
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
  svg.addEventListener('pointermove', (e) => setHover(nearest(e.clientY, e.clientX)));
  svg.addEventListener('pointerleave', () => setHover(null));
  svg.addEventListener('blur', () => setHover(null));
  svg.addEventListener('keydown', (e) => {
    if (!bars.length) return;
    if (e.key === 'ArrowUp' || e.key === 'ArrowLeft') setHover(Math.max(0, (hover ?? bars.length) - 1));
    else if (e.key === 'ArrowDown' || e.key === 'ArrowRight') setHover(Math.min(bars.length - 1, (hover ?? -1) + 1));
    else if (e.key === 'Escape') setHover(null);
    else return;
    e.preventDefault();
  });

  const ro = typeof ResizeObserver === 'function' ? new ResizeObserver(() => render()) : null;
  ro?.observe(container);

  return {
    /** @param {{ label: string, values: Record<string, number>, rows?: Record<string, [string, string][]> }[]} next */
    update(next) {
      categories = next;
      hover = null;
      render();
    },
    destroy() {
      ro?.disconnect();
      container.replaceChildren();
    },
  };
}
