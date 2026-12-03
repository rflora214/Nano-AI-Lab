import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Rng, isValidSeed } from '../src/core/rng.js';

const take = (rng, n) => Array.from({ length: n }, () => rng.nextUint32());

test('same seed and stream give the same sequence', () => {
  assert.deepEqual(take(new Rng(42, 'pipes'), 100), take(new Rng(42, 'pipes'), 100));
});

test('different seeds give different sequences', () => {
  assert.notDeepEqual(take(new Rng(1), 20), take(new Rng(2), 20));
});

test('different streams from the same seed are independent', () => {
  assert.notDeepEqual(take(new Rng(7, 'pipes'), 20), take(new Rng(7, 'environment'), 20));
});

test('known-answer: sequence is stable across versions', () => {
  // Locks the generator: if this changes, every stored seed would replay differently.
  assert.deepEqual(take(new Rng(12345, 'pipes'), 3), [1693244621, 1692241931, 932017692]);
});

test('float() is in [0, 1) and roughly uniform', () => {
  const rng = new Rng(99);
  let sum = 0;
  const n = 100000;
  for (let i = 0; i < n; i++) {
    const v = rng.float();
    assert.ok(v >= 0 && v < 1);
    sum += v;
  }
  assert.ok(Math.abs(sum / n - 0.5) < 0.01);
});

test('range() and int() respect their bounds', () => {
  const rng = new Rng(5);
  for (let i = 0; i < 10000; i++) {
    const r = rng.range(-3, 7);
    assert.ok(r >= -3 && r < 7);
    const k = rng.int(2, 5);
    assert.ok(Number.isInteger(k) && k >= 2 && k < 5);
  }
});

test('getState/setState resumes the exact sequence', () => {
  const rng = new Rng(2024);
  take(rng, 50);
  const state = rng.getState();
  const expected = take(rng, 20);
  rng.setState(state);
  assert.deepEqual(take(rng, 20), expected);
});

test('seed validation', () => {
  assert.equal(isValidSeed(0), true);
  assert.equal(isValidSeed(0xffffffff), true);
  assert.equal(isValidSeed(-1), false);
  assert.equal(isValidSeed(1.5), false);
  assert.equal(isValidSeed(2 ** 32), false);
  assert.throws(() => new Rng(-5));
});
