import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  mean, variance, std, median, quantile, tCritical95, meanCI95, bootstrapCI95, successRate, summarize,
} from '../src/core/stats.js';
import { trainingSeeds, validationSeeds, testSeeds, seedSplit, SEED_RANGES } from '../src/core/seeds.js';
import { Rng } from '../src/core/rng.js';

const close = (a, b, eps = 1e-9) => assert.ok(Math.abs(a - b) <= eps, `${a} != ${b}`);

test('basic descriptive statistics', () => {
  const xs = [2, 4, 4, 4, 5, 5, 7, 9];
  assert.equal(mean(xs), 5);
  close(variance(xs), 32 / 7);
  close(std(xs), Math.sqrt(32 / 7));
  assert.equal(median(xs), 4.5);
  assert.equal(median([3, 1, 2]), 2);
  assert.equal(quantile(xs, 0), 2);
  assert.equal(quantile(xs, 1), 9);
  assert.equal(variance([7]), 0);
  assert.ok(Number.isNaN(mean([])));
});

test('t critical values and the mean confidence interval', () => {
  assert.equal(tCritical95(1), 12.706);
  assert.equal(tCritical95(10), 2.228);
  close(tCritical95(99), 1.984, 2e-3); // reference value 1.9842
  close(tCritical95(1000), 1.962, 2e-3);
  const xs = [2, 4, 4, 4, 5, 5, 7, 9];
  const h = (2.365 * Math.sqrt(32 / 7)) / Math.sqrt(8);
  const [lo, hi] = meanCI95(xs);
  close(lo, 5 - h);
  close(hi, 5 + h);
});

test('bootstrap CI is deterministic, ordered and stays within the data range', () => {
  const rng = new Rng(1);
  const xs = Array.from({ length: 100 }, () => (rng.float() < 0.9 ? 200 : rng.int(0, 200)));
  const a = bootstrapCI95(xs, { seed: 3 });
  assert.deepEqual(a, bootstrapCI95(xs, { seed: 3 }));
  assert.ok(a[0] <= mean(xs) && mean(xs) <= a[1]);
  assert.ok(a[1] <= 200 && a[0] >= 0);
  assert.deepEqual(bootstrapCI95([5, 5, 5]), [5, 5]);
});

test('success rate and summary', () => {
  assert.equal(successRate([0, 50, 100, 100], 100), 0.5);
  const s = summarize([1, 2, 3]);
  assert.equal(s.n, 3);
  assert.equal(s.mean, 2);
  assert.equal(s.min, 1);
  assert.equal(s.max, 3);
  assert.equal(s.ci95.length, 2);
  assert.equal(s.ci95Bootstrap.length, 2);
});

test('seed ranges are disjoint and generators stay inside their range', () => {
  const ranges = Object.values(SEED_RANGES).sort((a, b) => a.start - b.start);
  for (let i = 1; i < ranges.length; i++) assert.ok(ranges[i - 1].start + ranges[i - 1].size <= ranges[i].start);
  for (const s of trainingSeeds(12345, 7)) assert.equal(seedSplit(s), 'training');
  for (const s of validationSeeds(20)) assert.equal(seedSplit(s), 'validation');
  for (const s of testSeeds(20)) assert.equal(seedSplit(s), 'test');
  assert.notDeepEqual(trainingSeeds(0, 3), trainingSeeds(1, 3));
  assert.deepEqual(validationSeeds(3), validationSeeds(3));
});
