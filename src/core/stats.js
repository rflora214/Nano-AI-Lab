// Descriptive statistics and confidence intervals for evaluation results.

import { Rng } from './rng.js';

export function mean(xs) {
  if (!xs.length) return NaN;
  let s = 0;
  for (const x of xs) s += x;
  return s / xs.length;
}

/** Sample variance (n - 1 denominator). */
export function variance(xs) {
  if (xs.length < 2) return 0;
  const m = mean(xs);
  let s = 0;
  for (const x of xs) s += (x - m) ** 2;
  return s / (xs.length - 1);
}

export function std(xs) {
  return Math.sqrt(variance(xs));
}

/** Linear-interpolated quantile, q in [0, 1]. */
export function quantile(xs, q) {
  if (!xs.length) return NaN;
  const s = [...xs].sort((a, b) => a - b);
  const pos = (s.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}

export function median(xs) {
  return quantile(xs, 0.5);
}

// Two-sided 95% critical values of Student's t for df = 1..30.
const T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.16, 2.145,
  2.131, 2.12, 2.11, 2.101, 2.093, 2.086, 2.08, 2.074, 2.069, 2.064, 2.06, 2.056, 2.052, 2.048, 2.045, 2.042];

/** Two-sided 95% t critical value. Exact table up to df 30, then a close approximation. */
export function tCritical95(df) {
  if (df < 1) return NaN;
  if (df <= 30) return T95[df - 1];
  return 1.95996 + 2.37 / df + 2.8 / (df * df);
}

/** 95% confidence interval of the mean (Student's t). */
export function meanCI95(xs) {
  const n = xs.length;
  const m = mean(xs);
  if (n < 2) return [m, m];
  const h = (tCritical95(n - 1) * std(xs)) / Math.sqrt(n);
  return [m - h, m + h];
}

/**
 * Percentile-bootstrap 95% CI of the mean. Deterministic for a given seed.
 * Preferred for skewed score distributions (scores are bounded below by 0 and capped above).
 */
export function bootstrapCI95(xs, { iterations = 2000, seed = 0 } = {}) {
  const n = xs.length;
  if (n === 0) return [NaN, NaN];
  if (n === 1) return [xs[0], xs[0]];
  const rng = new Rng(seed, 'bootstrap');
  const means = new Float64Array(iterations);
  for (let b = 0; b < iterations; b++) {
    let s = 0;
    for (let i = 0; i < n; i++) s += xs[rng.int(0, n)];
    means[b] = s / n;
  }
  means.sort();
  return [means[Math.floor(0.025 * (iterations - 1))], means[Math.ceil(0.975 * (iterations - 1))]];
}

/**
 * Percentile-bootstrap 95% CI of mean(a) / mean(b) for PAIRED samples (a[i] and b[i] come from
 * the same episode seed). Resampling pairs keeps the shared difficulty of each seed, so the
 * interval is narrower and more honest than comparing two independent intervals.
 * Resamples where mean(b) is 0 count as +Infinity (or 1 when both are 0).
 */
export function pairedRatioBootstrapCI95(a, b, { iterations = 2000, seed = 0 } = {}) {
  const n = a.length;
  if (n !== b.length) throw new Error('paired samples must have the same length');
  if (n === 0) return [NaN, NaN];
  const rng = new Rng(seed, 'bootstrap-ratio');
  const ratios = new Float64Array(iterations);
  for (let k = 0; k < iterations; k++) {
    let sa = 0;
    let sb = 0;
    for (let i = 0; i < n; i++) {
      const j = rng.int(0, n);
      sa += a[j];
      sb += b[j];
    }
    ratios[k] = sb > 0 ? sa / sb : sa > 0 ? Infinity : 1;
  }
  ratios.sort();
  return [ratios[Math.floor(0.025 * (iterations - 1))], ratios[Math.ceil(0.975 * (iterations - 1))]];
}

/** Fraction of values >= target. */
export function successRate(xs, target) {
  if (!xs.length) return NaN;
  let k = 0;
  for (const x of xs) if (x >= target) k++;
  return k / xs.length;
}

/**
 * Summary used throughout evaluation reports.
 *   ci95          Student-t interval; assumes unbounded, roughly normal data.
 *   ci95Bootstrap percentile bootstrap; stays inside the observed range, so it is the one to
 *                 report for scores, which are bounded below by 0 and above by the episode cap.
 */
export function summarize(xs) {
  return {
    n: xs.length,
    mean: mean(xs),
    median: median(xs),
    std: std(xs),
    min: xs.length ? Math.min(...xs) : NaN,
    max: xs.length ? Math.max(...xs) : NaN,
    ci95: meanCI95(xs),
    ci95Bootstrap: bootstrapCI95(xs),
  };
}
