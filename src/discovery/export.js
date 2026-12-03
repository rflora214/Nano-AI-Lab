// CSV / JSON export of discovery results. One CSV row per trained network; test columns are
// filled for the level representatives only (the only networks evaluated on test seeds).

import { testKey } from './pipeline.js';

const COLUMNS = [
  'level_params', 'candidate', 'family', 'architecture', 'features', 'bias', 'approach', 'run',
  'screening_mean', 'screening_ci_lo', 'screening_ci_hi', 'representative',
  'test_mean', 'test_ci_lo', 'test_ci_hi', 'test_median', 'test_std', 'test_success_rate',
  'retention', 'retention_ci_lo', 'retention_ci_hi', 'pass', 'clarity',
  'trainable_params', 'nonzero_params', 'binary_bytes', 'ops_per_decision', 'latency_us',
  'training', 'generations_or_recipe', 'elapsed_s',
];

function cell(v) {
  if (v === null || v === undefined || (typeof v === 'number' && !Number.isFinite(v))) return '';
  const s = typeof v === 'number' ? String(Number(v.toPrecision(10))) : String(v);
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

export function discoveryRows(summary, results) {
  const rows = [];
  const b = summary.baseline.test;
  if (b) {
    rows.push({
      level_params: summary.baseline.params, candidate: 'BASELINE', family: 'baseline', architecture: summary.baseline.architecture,
      features: 'all', bias: true, approach: 'reference', representative: true,
      test_mean: b.score.mean, test_ci_lo: b.score.ci95[0], test_ci_hi: b.score.ci95[1], test_median: b.score.median, test_std: b.score.std,
      test_success_rate: b.successRate, retention: 1, trainable_params: b.counts.trainable, nonzero_params: b.counts.nonzero,
      binary_bytes: b.bytes.binary, ops_per_decision: b.ops.total, latency_us: b.latencyUs,
    });
  }
  for (const level of summary.levels) {
    const repKeys = new Set(Object.values(level.reps).filter(Boolean).map((r) => r.key));
    for (const e of level.entries) {
      const r = results[e.key];
      if (!r) continue;
      const rep = repKeys.has(e.key) ? level.reps[e.approach] : null;
      const t = rep ? results[testKey(e.key)] : null;
      const v = rep?.verdict;
      rows.push({
        level_params: level.params, candidate: e.candidate.id, family: e.candidate.family, architecture: e.candidate.spec,
        features: e.candidate.features.join(' '), bias: e.candidate.bias, approach: e.approach, run: e.run,
        screening_mean: r.screening.mean, screening_ci_lo: r.screening.ci95[0], screening_ci_hi: r.screening.ci95[1],
        representative: Boolean(rep),
        test_mean: t?.score.mean, test_ci_lo: t?.score.ci95[0], test_ci_hi: t?.score.ci95[1], test_median: t?.score.median, test_std: t?.score.std,
        test_success_rate: t?.successRate, retention: v?.retention, retention_ci_lo: v?.retentionCI[0], retention_ci_hi: v?.retentionCI[1],
        pass: v ? v.pass : '', clarity: v?.clarity,
        trainable_params: r.params, nonzero_params: t?.counts.nonzero ?? r.model.counts.nonzero,
        binary_bytes: t?.bytes.binary, ops_per_decision: t?.ops.total, latency_us: t?.latencyUs,
        training: r.training.method,
        generations_or_recipe: r.training.method === 'neuroevolution' ? `${r.training.generations} (${r.training.stopReason})` : r.training.recipe,
        elapsed_s: r.elapsedMs / 1000,
      });
    }
  }
  return rows;
}

export function discoveryCSV(summary, results) {
  const lines = [COLUMNS.join(',')];
  for (const row of discoveryRows(summary, results)) lines.push(COLUMNS.map((c) => cell(row[c])).join(','));
  return `${lines.join('\n')}\n`;
}

/** Everything needed to reproduce and audit the run: options, summary and every task result. */
export function discoveryJSON({ options, summary, results, status, createdAt = null, finishedAt = null }) {
  return JSON.stringify({ format: 'nano-ai-lab/discovery', version: 1, createdAt, finishedAt, status, options, summary, results });
}
