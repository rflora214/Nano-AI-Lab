// Small DOM and formatting helpers shared by the Phase 6 views.
// Text from records (model names, notes) is always inserted with textContent, never as HTML.

export function el(tag, props = {}, children = []) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') e.className = v;
    else if (k === 'text') e.textContent = v;
    else if (k.startsWith('on') && typeof v === 'function') e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? '' : v);
  }
  for (const c of [].concat(children)) if (c !== null && c !== undefined && c !== false) e.append(c);
  return e;
}

export const fmtInt = (v) => (Number.isFinite(v) ? Math.round(v).toLocaleString('en-US') : '—');
export const fmtNum = (v, d = 1) => (Number.isFinite(v) ? v.toFixed(d) : '—');
export const fmtPct = (v, d = 1) => (Number.isFinite(v) ? `${(v * 100).toFixed(d)}%` : '—');
export const fmtBytes = (v) => (Number.isFinite(v) ? `${v.toLocaleString('en-US')} B` : '—');
export const fmtRatio = (v) => (Number.isFinite(v) ? `${v >= 10 ? v.toFixed(1) : v.toFixed(2)}×` : '—');
export const fmtUs = (v) => (Number.isFinite(v) ? `${v < 0.1 ? v.toFixed(3) : v.toFixed(2)} µs` : '—');
export const fmtCI = (ci, d = 1) => (ci && Number.isFinite(ci[0]) ? `${ci[0].toFixed(d)} – ${ci[1].toFixed(d)}` : '—');
export const fmtDate = (t) => (t ? new Date(t).toLocaleString() : '—');

export function fmtDuration(ms) {
  if (!Number.isFinite(ms)) return '—';
  if (ms < 1000) return `${Math.round(ms)} ms`;
  const s = ms / 1000;
  if (s < 90) return `${s.toFixed(1)} s`;
  const m = s / 60;
  return m < 90 ? `${m.toFixed(1)} min` : `${(m / 60).toFixed(1)} h`;
}

export function fmtBytesHuman(v) {
  if (!Number.isFinite(v)) return '—';
  if (v < 1024) return `${v} B`;
  if (v < 1024 ** 2) return `${(v / 1024).toFixed(1)} KB`;
  return `${(v / 1024 ** 2).toFixed(1)} MB`;
}

/** Download text as a file. */
export function download(filename, text, type = 'application/json') {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

/** File-name-safe slug. */
export const slug = (s) => String(s).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 60) || 'export';

/** A stat tile: label, value, optional sub-line. */
export function stat(k, v, sub = null) {
  return el('div', { class: 'stat' }, [
    el('div', { class: 'k', text: k }),
    el('div', { class: 'v small', text: v }),
    sub ? el('div', { class: 'note', style: 'margin:2px 0 0', text: sub }) : null,
  ]);
}

/** A table from column definitions: [{ label, value: (row) => string|Node, class? }]. */
export function table(columns, rows, { rowAttrs = () => ({}) } = {}) {
  return el('table', {}, [
    el('thead', {}, el('tr', {}, columns.map((c) => el('th', { scope: 'col', text: c.label, title: c.title ?? null })))),
    el('tbody', {}, rows.map((r) => el('tr', rowAttrs(r), columns.map((c) => {
      const v = c.value(r);
      return el('td', { class: c.class ?? null }, v instanceof Node ? v : String(v ?? '—'));
    })))),
  ]);
}

/** Label for a model record: "name v3". */
export const modelLabel = (rec) => `${rec.name} v${rec.version}`;

/** Where a model came from, in words. */
export function modelOrigin(rec) {
  const md = rec.model?.metadata ?? {};
  const gc = md.gameConfig;
  const parts = [];
  const src = md.source ?? rec.source;
  parts.push({ neuroevolution: 'neuroevolution', training: 'neuroevolution', compression: `compression (${md.compression?.method ?? '?'})`,
    discovery: `discovery (${md.discovery?.approach ?? '?'})`, 'manual-edit': 'manually edited', import: 'imported', upload: 'imported' }[src] ?? src ?? 'unknown');
  if (gc) parts.push(`${gc.environment?.mode}/${gc.difficulty}`);
  const cap = md.trainerConfig?.maxScorePerEpisode;
  if (cap) parts.push(`cap ${cap}`);
  return parts.join(' · ');
}
