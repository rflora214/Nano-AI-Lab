import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Rng } from '../src/core/rng.js';
import { createConfig, applyDifficulty } from '../src/core/config.js';
import { Network, parseArchitecture } from '../src/nn/network.js';
import { tournamentSelect, crossover, mutate } from '../src/evolution/operators.js';
import { NeuroevolutionTrainer, validateTrainerConfig, defaultTrainerConfig } from '../src/evolution/trainer.js';

const strip = (history) => history.map(({ elapsedMs, ...rest }) => rest);

function smallTrainer(overrides = {}, template = new Network(parseArchitecture('5-4-1'))) {
  return new NeuroevolutionTrainer({
    template,
    gameConfig: applyDifficulty(createConfig(), 'easy'),
    trainerConfig: {
      populationSize: 24, eliteCount: 2, episodesPerGeneration: 2, maxScorePerEpisode: 20,
      validationEpisodes: 3, maxGenerations: 50, seed: 9, ...overrides,
    },
  });
}

test('tournament selection favors fitter individuals', () => {
  const rng = new Rng(1);
  const fitness = Array.from({ length: 50 }, (_, i) => i);
  let sum = 0;
  for (let i = 0; i < 2000; i++) sum += tournamentSelect(rng, fitness, 5);
  assert.ok(sum / 2000 > 35, `mean selected index ${sum / 2000}`);
  assert.equal(tournamentSelect(new Rng(2), [3, 3, 3], 50), 0); // ties -> lowest index
});

test('crossover operators', () => {
  const rng = new Rng(3);
  const a = Float32Array.from({ length: 64 }, () => 1);
  const b = Float32Array.from({ length: 64 }, () => -1);

  const u = crossover(rng, Float32Array.from(a), a, b, 'uniform');
  assert.ok(u.every((v) => v === 1 || v === -1));
  assert.ok(u.some((v) => v === 1) && u.some((v) => v === -1));

  const o = crossover(rng, Float32Array.from(a), a, b, 'onePoint');
  const cut = o.indexOf(-1);
  if (cut >= 0) assert.ok(o.slice(cut).every((v) => v === -1) && o.slice(0, cut).every((v) => v === 1));

  const bl = crossover(rng, Float32Array.from(a), a, b, 'blend');
  assert.ok(bl.every((v) => v <= 1.5 + 1e-6 && v >= -1.5 - 1e-6));
  assert.throws(() => crossover(rng, a, a, b, 'nope'));
});

test('mutation: rate, minimum one mutation, clamping, determinism', () => {
  const g = new Float32Array(10000);
  const n = mutate(new Rng(4), g, { rate: 0.1, sigma: 1 });
  assert.ok(n > 900 && n < 1100, `mutated ${n}`);

  const tiny = new Float32Array(1);
  assert.equal(mutate(new Rng(5), tiny, { rate: 0, sigma: 1 }), 1);
  assert.notEqual(tiny[0], 0);

  const big = Float32Array.from([5]);
  mutate(new Rng(6), big, { rate: 1, sigma: 100, limit: 2 });
  assert.ok(Math.abs(big[0]) <= 2);

  const x = new Float32Array(50);
  const y = new Float32Array(50);
  mutate(new Rng(7), x, { rate: 0.3, sigma: 0.5 });
  mutate(new Rng(7), y, { rate: 0.3, sigma: 0.5 });
  assert.deepEqual(x, y);
});

test('rng.normal has mean ~0 and variance ~1', () => {
  const rng = new Rng(8);
  let s = 0;
  let s2 = 0;
  const n = 50000;
  for (let i = 0; i < n; i++) {
    const v = rng.normal();
    s += v;
    s2 += v * v;
  }
  assert.ok(Math.abs(s / n) < 0.02);
  assert.ok(Math.abs(s2 / n - 1) < 0.03);
});

test('trainer config validation', () => {
  assert.deepEqual(validateTrainerConfig(defaultTrainerConfig()), []);
  assert.ok(validateTrainerConfig({ ...defaultTrainerConfig(), eliteCount: 200 }).length > 0);
  assert.ok(validateTrainerConfig({ ...defaultTrainerConfig(), crossoverType: 'x' }).length > 0);
  assert.throws(() => smallTrainer({ populationSize: 1 }));
});

test('training is deterministic for a given seed', () => {
  const a = smallTrainer();
  const b = smallTrainer();
  a.train({ maxGenerations: 4 });
  b.train({ maxGenerations: 4 });
  assert.deepEqual(strip(a.history), strip(b.history));
  assert.deepEqual(a.population, b.population);
  assert.deepEqual(a.champion.genome, b.champion.genome);
  const c = smallTrainer({ seed: 10 });
  c.train({ maxGenerations: 4 });
  assert.notDeepEqual(c.population, a.population);
});

test('checkpoint + resume reproduces an uninterrupted run exactly', () => {
  const straight = smallTrainer();
  straight.train({ maxGenerations: 5 });

  const first = smallTrainer();
  first.train({ maxGenerations: 2 });
  const cp = JSON.parse(JSON.stringify(first.checkpoint()));
  const resumed = NeuroevolutionTrainer.fromCheckpoint(cp);
  resumed.train({ maxGenerations: 3 });

  assert.equal(resumed.generation, straight.generation);
  assert.deepEqual(strip(resumed.history), strip(straight.history));
  assert.deepEqual(resumed.population, straight.population);
  assert.deepEqual(resumed.champion.genome, straight.champion.genome);
});

test('checkpoints are refused in the middle of a generation', () => {
  const t = smallTrainer();
  t.startGeneration();
  assert.throws(() => t.checkpoint());
});

test('elitism carries the best genome unchanged into the next generation', () => {
  const t = smallTrainer();
  t.startGeneration();
  t.advance();
  const run = t.run;
  const fitness = Array.from(run.evaluation.fitnessSum);
  const best = fitness.indexOf(Math.max(...fitness));
  const bestGenome = Float32Array.from(t.population[best]);
  t.finishGeneration();
  assert.deepEqual(t.population[0], bestGenome);
});

test('champion validation never decreases', () => {
  const t = smallTrainer();
  t.train({ maxGenerations: 8 });
  for (let i = 1; i < t.history.length; i++) {
    assert.ok(t.history[i].championValidation >= t.history[i - 1].championValidation);
  }
});

test('steppable generation equals a one-shot generation', () => {
  const a = smallTrainer();
  const b = smallTrainer();
  a.runGeneration();
  b.startGeneration();
  let guard = 0;
  while (!b.advance(7) && guard++ < 1e6);
  b.finishGeneration();
  assert.deepEqual(strip(a.history), strip(b.history));
});

test('only trainable parameters evolve (pruned slots stay untouched)', () => {
  const template = new Network(parseArchitecture('5-2-1'));
  const mask = new Uint8Array(15).fill(1);
  mask[0] = 0;
  mask[5] = 0;
  template.setMask(mask);
  const t = smallTrainer({}, template);
  assert.equal(t.genomeLength, 13);
  t.train({ maxGenerations: 2 });
  const champ = t.championNetwork();
  assert.equal(champ.effective[0], 0);
  assert.equal(champ.effective[5], 0);
});

test('evolution learns to pass pipes (small network, easy level)', () => {
  const t = smallTrainer({ populationSize: 50, eliteCount: 4, maxScorePerEpisode: 30, maxGenerations: 40 });
  t.train();
  assert.ok(t.champion.validation.mean >= 15, `champion validation ${t.champion.validation.mean}`);
  assert.equal(t.championNetwork().counts().trainable, 29);
});

test('training stops when the validation target is reached', () => {
  const t = smallTrainer({ populationSize: 50, eliteCount: 4, maxScorePerEpisode: 10, maxGenerations: 60 });
  t.train();
  assert.equal(t.stopReason(), 'target-reached');
  assert.ok(t.champion.validation.mean >= 10);
});
