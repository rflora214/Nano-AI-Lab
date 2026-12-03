// Minimal SVG line chart: one y-axis, multiple series, legend + direct end labels,
// crosshair tooltip on pointer AND keyboard (arrow keys), recessive grid.
// Labels are inserted with textContent only (they can come from user data).
//
// Colors: categorical slots 1-3, dark steps, validated against the panel surface #131b2b
// (dataviz validator: all checks pass; worst adjacent CVD dE 12.8).

const SVG = 'http://www.w3.org/2000/svg';
const el = (name, attrs = {}, parent = null) => {
  const node = document.createElementNS(SVG, name);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
};

export const SERIES_COLORS = ['var(--series-1)', 'var(--series-2)', 'var(--series-3)'];

/** "Nice" tick values covering [0, max]. */
export function niceTicks(max, count = 4) {
  if (!(max > 0)) return [0, 1];
  const raw = max / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const ticks = [];
  for (let v = 0; v <= max + step * 0.001; v += step) ticks.push(Number(v.toPrecision(12)));
  if (ticks.at(-1) < max) ticks.push(Number((ticks.at(-1) + step).toPrecision(12)));
  return ticks;
}

/**
 * @param {HTMLElement} container
 * @param {{ series: { id: string, label: string, short?: string }[], height?: number,
 *           formatY?: (v: number) => string, formatX?: (v: number) => string, xLabel?: string,
 *           ariaLabel?: string }} options
 */
export function createLineChart(container, options) {
  const { series, height = 220, formatY = (v) => String(v), formatX = (v) => String(v), xLabel = '', ariaLabel = 'Line chart' } = options;
  const margin = { top: 12, right: 96, bottom: 30, left: 44 };

  container.classList.add('chart');
  const legend = document.createElement('div');
  legend.className = 'chart-legend';
  series.forEach((s, i) => {
    const item = document.createElement('span');
    item.className = 'chart-legend-item';
    const key = document.createElement('span');
    key.className = 'chart-key';
    key.style.background = SERIES_COLORS[i];
    const label = document.createElement('span');
    label.textContent = s.label;
    item.append(key, label);
    legend.appendChild(item);
  });

  const wrap = document.createElement('div');
  wrap.className = 'chart-plot';
  const svg = el('svg', { role: 'img', 'aria-label': ariaLabel, tabindex: '0', height: String(height) });
  wrap.appendChild(svg);
  const tooltip = document.createElement('div');
  tooltip.className = 'chart-tooltip';
  tooltip.hidden = true;
  wrap.appendChild(tooltip);

  const empty = document.createElement('div');
  empty.className = 'chart-empty';
  empty.textContent = 'No data yet';
  wrap.appendChild(empty);

  container.append(legend, wrap);

  let points = [];
  let width = container.clientWidth || 400;
  let hoverIndex = null;
  let scales = null;

  const gGrid = el('g', { class: 'chart-grid' }, svg);
  const gAxis = el('g', { class: 'chart-axis' }, svg);
  const gLines = el('g', {}, svg);
  const gLabels = el('g', { class: 'chart-end-labels' }, svg);
  const crosshair = el('line', { class: 'chart-crosshair', visibility: 'hidden' }, svg);
  const dots = series.map((_, i) => el('circle', { r: '4', fill: SERIES_COLORS[i], class: 'chart-dot', visibility: 'hidden' }, svg));
  const paths = series.map((_, i) => el('path', { fill: 'none', stroke: SERIES_COLORS[i], 'stroke-width': '2', 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }, gLines));

  function render() {
    width = Math.max(240, container.clientWidth || width);
    svg.setAttribute('width', String(width));
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    gGrid.replaceChildren();
    gAxis.replaceChildren();
    gLabels.replaceChildren();
    empty.hidden = points.length > 0;
    if (!points.length) {
      paths.forEach((p) => p.setAttribute('d', ''));
      return;
    }

    const xs = points.map((p) => p.x);
    const xMin = Math.min(...xs);
    const xMax = Math.max(xMin + 1, Math.max(...xs));
    let yMax = 0;
    for (const p of points) for (const s of series) if (Number.isFinite(p.values[s.id])) yMax = Math.max(yMax, p.values[s.id]);
    const yTicks = niceTicks(yMax);
    const yTop = yTicks.at(-1);
    const iw = width - margin.left - margin.right;
    const ih = height - margin.top - margin.bottom;
    const sx = (x) => margin.left + ((x - xMin) / (xMax - xMin)) * iw;
    const sy = (y) => margin.top + ih - (y / yTop) * ih;
    scales = { sx, sy, iw, ih };

    for (const t of yTicks) {
      const y = sy(t);
      el('line', { x1: margin.left, x2: margin.left + iw, y1: y, y2: y, class: t === 0 ? 'chart-baseline' : 'chart-gridline' }, gGrid);
      const label = el('text', { x: margin.left - 6, y: y + 4, 'text-anchor': 'end' }, gAxis);
      label.textContent = formatY(t);
    }
    const xTickCount = Math.min(6, xMax - xMin + 1);
    const xTicks = new Set();
    for (let k = 0; k < xTickCount; k++) xTicks.add(Math.round(xMin + ((xMax - xMin) * k) / Math.max(1, xTickCount - 1)));
    for (const t of xTicks) {
      const label = el('text', { x: sx(t), y: margin.top + ih + 18, 'text-anchor': 'middle' }, gAxis);
      label.textContent = formatX(t);
    }
    if (xLabel) {
      const label = el('text', { x: margin.left + iw, y: margin.top + ih + 18, 'text-anchor': 'start', dx: 8 }, gAxis);
      label.textContent = xLabel;
    }

    // Lines, and a direct label at each series' last point (nudged apart to avoid collisions).
    const ends = [];
    series.forEach((s, i) => {
      let d = '';
      let last = null;
      for (const p of points) {
        const v = p.values[s.id];
        if (!Number.isFinite(v)) continue;
        d += `${d ? 'L' : 'M'}${sx(p.x).toFixed(1)},${sy(v).toFixed(1)}`;
        last = { x: sx(p.x), y: sy(v), v };
      }
      paths[i].setAttribute('d', d);
      if (last) ends.push({ i, ...last });
    });
    ends.sort((a, b) => a.y - b.y);
    for (let k = 1; k < ends.length; k++) if (ends[k].y - ends[k - 1].y < 13) ends[k].y = ends[k - 1].y + 13;
    for (const e of ends) {
      const t = el('text', { x: margin.left + iw + 8, y: e.y + 4, class: 'chart-end-label' }, gLabels);
      t.textContent = `${series[e.i].short ?? series[e.i].label} ${formatY(e.v)}`;
    }
    showHover(hoverIndex);
  }

  function showHover(index) {
    hoverIndex = index;
    const visible = index !== null && points[index] && scales;
    crosshair.setAttribute('visibility', visible ? 'visible' : 'hidden');
    tooltip.hidden = !visible;
    dots.forEach((d) => d.setAttribute('visibility', 'hidden'));
    if (!visible) return;
    const p = points[index];
    const x = scales.sx(p.x);
    crosshair.setAttribute('x1', x);
    crosshair.setAttribute('x2', x);
    crosshair.setAttribute('y1', margin.top);
    crosshair.setAttribute('y2', margin.top + scales.ih);

    tooltip.replaceChildren();
    const head = document.createElement('div');
    head.className = 'chart-tooltip-head';
    head.textContent = `${xLabel ? `${xLabel} ` : ''}${formatX(p.x)}`;
    tooltip.appendChild(head);
    series.forEach((s, i) => {
      const v = p.values[s.id];
      if (!Number.isFinite(v)) return;
      dots[i].setAttribute('cx', x);
      dots[i].setAttribute('cy', scales.sy(v));
      dots[i].setAttribute('visibility', 'visible');
      const row = document.createElement('div');
      row.className = 'chart-tooltip-row';
      const key = document.createElement('span');
      key.className = 'chart-line-key';
      key.style.background = SERIES_COLORS[i];
      const val = document.createElement('strong');
      val.textContent = formatY(v);
      const name = document.createElement('span');
      name.textContent = s.label;
      row.append(key, val, name);
      tooltip.appendChild(row);
    });
    const left = Math.min(Math.max(0, x + 12), width - 190);
    tooltip.style.left = `${left}px`;
    tooltip.style.top = `${margin.top}px`;
  }

  function indexAt(clientX) {
    if (!scales || !points.length) return null;
    const rect = svg.getBoundingClientRect();
    const px = clientX - rect.left;
    let best = 0;
    let bestD = Infinity;
    points.forEach((p, i) => {
      const d = Math.abs(scales.sx(p.x) - px);
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    });
    return best;
  }

  svg.addEventListener('pointermove', (e) => showHover(indexAt(e.clientX)));
  svg.addEventListener('pointerleave', () => showHover(null));
  svg.addEventListener('focus', () => showHover(points.length ? points.length - 1 : null));
  svg.addEventListener('blur', () => showHover(null));
  svg.addEventListener('keydown', (e) => {
    if (!points.length) return;
    if (e.key === 'ArrowLeft') showHover(Math.max(0, (hoverIndex ?? points.length) - 1));
    else if (e.key === 'ArrowRight') showHover(Math.min(points.length - 1, (hoverIndex ?? -1) + 1));
    else return;
    e.preventDefault();
  });

  const ro = typeof ResizeObserver === 'function' ? new ResizeObserver(() => render()) : null;
  ro?.observe(container);

  return {
    /** @param {{ x: number, values: Record<string, number> }[]} next */
    update(next) {
      points = next;
      if (hoverIndex !== null && hoverIndex >= points.length) hoverIndex = null;
      render();
    },
    destroy() {
      ro?.disconnect();
      container.replaceChildren();
    },
  };
}
