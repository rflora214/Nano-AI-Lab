import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createConfig, applyDifficulty } from '../src/core/config.js';
import { Network, parseArchitecture } from '../src/nn/network.js';
import { NeuroevolutionTrainer } from '../src/evolution/trainer.js';
import { evaluateGenomes } from '../src/evolution/evaluate.js';
import { TrainingSession } from '../src/training/session.js';
import { InProcessPool } from '../src/workers/pool.js';
import { packGenomes, unpackGenomes, runTask } from '../src/workers/tasks.js';
import { serializeModel } from '../src/nn/serialize.js';

const strip = (history) => history.map(({ elapsedMs, mode, ...rest }) => rest);

function makeTrainer(overrides = {}) {
  return new NeuroevolutionTrainer({
    template: new Network(parseArchitecture('5-4-1')),
    gameConfig: applyDifficulty(createConfig(), 'easy'),
    trainerConfig: {
      populationSize: 30, eliteCount: 3, episodesPerGeneration: 2, maxScorePerEpisode: 15,
      validationEpisodes: 3, maxGenerations: 6, seed: 4, ...overrides,
    },
  });
}

/** In-process pool that pretends to have `size` workers, to exercise chunking. */
class FakePool extends InProcessPool {
  constructor(size) {
    super();
    this.size = size;
    this.calls = [];
  }

  async run(type, payload, transfer) {
    this.calls.push({ type, count: payload.count });
    return super.run(type, payload, transfer);
  }
}

async function runSession(mode, poolSize = 4, trainerOverrides = {}) {
  const session = new TrainingSession({ trainer: makeTrainer(trainerOverrides), pool: new FakePool(poolSize), mode, speed: 1e6, checkpointEvery: 0 });
  await session.start();
  return session;
}

test('genome packing round trip', () => {
  const genomes = [Float32Array.from([1, 2, 3]), Float32Array.from([4, 5, 6])];
  const packed = packGenomes(genomes, 3);
  assert.equal(packed.length, 6);
  assert.deepEqual(unpackGenomes(packed, 2).map((g) => Array.from(g)), [[1, 2, 3], [4, 5, 6]]);
  assert.deepEqual(unpackGenomes(new Float32Array(0), 0), []);
});

test('chunked evaluation equals whole-population evaluation, bird for bird', () => {
  const t = makeTrainer();
  const { seeds, population, episodeConfig } = t.prepareGeneration();
  const whole = evaluateGenomes(t.template, episodeConfig, seeds, population);
  const a = evaluateGenomes(t.template, episodeConfig, seeds, population.slice(0, 11));
  const b = evaluateGenomes(t.template, episodeConfig, seeds, population.slice(11));
  assert.deepEqual(Array.from(whole.fitnessSum), [...a.fitnessSum, ...b.fitnessSum]);
  assert.deepEqual(Array.from(whole.scoreSum), [...a.scoreSum, ...b.scoreSum]);
  assert.equal(whole.birdSteps, a.birdSteps + b.birdSteps);
});

test('worker task protocol: evaluate and validate through serialized payloads', () => {
  const t = makeTrainer();
  const { seeds, population, episodeConfig, validationSeeds } = t.prepareGeneration();
  const template = JSON.stringify(serializeModel(t.template));
  const { result } = runTask('evaluate', { template, episodeConfig, seeds, genomes: packGenomes(population, t.genomeLength), count: population.length });
  const direct = evaluateGenomes(t.template, episodeConfig, seeds, population);
  assert.deepEqual(Array.from(result.fitnessSum), Array.from(direct.fitnessSum));
  const v = runTask('validate', { template, episodeConfig, seeds: validationSeeds, genome: population[0] }).result;
  assert.equal(v.episodes, validationSeeds.length);
  assert.throws(() => runTask('nope', {}));
});

test('headless, accelerated and visual modes produce the same history as the serial trainer', async () => {
  const serial = makeTrainer();
  serial.train();
  const headless = await runSession('headless', 4);
  const accelerated = await runSession('accelerated');
  const visual = await runSession('visual');
  for (const s of [headless, accelerated, visual]) {
    assert.equal(s.state, 'finished');
    assert.deepEqual(strip(s.trainer.history), strip(serial.history), s.mode);
    assert.deepEqual(s.trainer.population, serial.population, s.mode);
    assert.deepEqual(s.trainer.champion.genome, serial.champion.genome, s.mode);
  }
});

test('headless mode splits the population into interleaved chunks, one task per episode', async () => {
  const s = await runSession('headless', 7);
  const evals = s.pool.calls.filter((c) => c.type === 'evaluate');
  const chunks = 14; // 2 x pool size
  const episodes = 2;
  assert.equal(evals.length, 6 * chunks * episodes); // 6 generations
  // Each episode covers the whole population once.
  assert.equal(evals.slice(0, chunks * episodes).reduce((n, c) => n + c.count, 0), 30 * episodes);
  assert.equal(s.pool.calls.filter((c) => c.type === 'validationScores').length, 6 * 3); // one task per validation seed
});

test('a population smaller than the chunk count still evaluates every genome once', async () => {
  const s = await runSession('headless', 16, { populationSize: 5, eliteCount: 1 });
  const serial = makeTrainer({ populationSize: 5, eliteCount: 1 });
  serial.train();
  assert.deepEqual(strip(s.trainer.history), strip(serial.history));
});

test('switching modes between generations does not change results', async () => {
  const serial = makeTrainer();
  serial.train();
  const session = new TrainingSession({ trainer: makeTrainer(), pool: new FakePool(3), mode: 'headless', speed: 1e6, checkpointEvery: 0 });
  const modes = ['accelerated', 'visual', 'headless', 'accelerated', 'headless'];
  session.on((type) => {
    if (type === 'generation' && modes.length) session.setMode(modes.shift());
  });
  await session.start();
  assert.deepEqual(new Set(session.trainer.history.map((h) => h.mode)), new Set(['headless', 'accelerated', 'visual']));
  assert.deepEqual(strip(session.trainer.history), strip(serial.history));
});

test('pause, resume and stop', async () => {
  // Unreachable target, so only stop() can end this session.
  const trainer = makeTrainer({ maxGenerations: 500, targetValidationScore: 1e9 });
  const session = new TrainingSession({ trainer, pool: new FakePool(2), mode: 'headless', checkpointEvery: 0 });
  const states = [];
  let generations = 0;
  session.on((type, data) => {
    if (type === 'state') states.push(data);
    if (type === 'generation' && ++generations === 2) session.pause();
  });
  const done = session.start();
  while (session.state !== 'paused') await new Promise((r) => setTimeout(r, 1));
  const genAtPause = session.trainer.generation;
  await new Promise((r) => setTimeout(r, 30));
  assert.equal(session.trainer.generation, genAtPause, 'no progress while paused');
  session.resume();
  while (session.trainer.generation < genAtPause + 2) await new Promise((r) => setTimeout(r, 1));
  session.stop();
  await done;
  assert.equal(session.state, 'stopped');
  assert.deepEqual(states.slice(0, 3), ['running', 'paused', 'running']);
  assert.equal(states.at(-1), 'stopped');
});

test('stop during a main-thread generation discards it and leaves the trainer consistent', async () => {
  const session = new TrainingSession({ trainer: makeTrainer({ maxGenerations: 50 }), pool: new FakePool(1), mode: 'visual', speed: 0.5, checkpointEvery: 0 });
  const done = session.start();
  while (!session.trainer.run) await new Promise((r) => setTimeout(r, 1));
  session.stop();
  await done;
  assert.equal(session.trainer.run, null);
  assert.equal(session.trainer.generation, 0);
  assert.doesNotThrow(() => session.trainer.checkpoint());
});

test('automatic and requested checkpoints, and resume from a checkpoint', async () => {
  const saved = [];
  const session = new TrainingSession({
    trainer: makeTrainer(),
    pool: new FakePool(2),
    mode: 'headless',
    checkpointEvery: 2,
    onCheckpoint: (cp, reason) => saved.push({ generation: cp.generation, reason, cp: JSON.parse(JSON.stringify(cp)) }),
  });
  await session.start();
  assert.deepEqual(saved.map((s) => s.generation), [2, 4, 6]);
  assert.ok(saved.every((s) => s.reason === 'auto'));

  const manual = await session.requestCheckpoint();
  assert.equal(manual.generation, 6);

  // Resume from generation 2 and finish: identical to the uninterrupted session.
  const resumed = new TrainingSession({
    trainer: NeuroevolutionTrainer.fromCheckpoint(saved[0].cp),
    pool: new FakePool(5),
    mode: 'accelerated',
    checkpointEvery: 0,
  });
  await resumed.start();
  assert.deepEqual(strip(resumed.trainer.history), strip(session.trainer.history));
  assert.deepEqual(resumed.trainer.champion.genome, session.trainer.champion.genome);
});

test('a failing task puts the session into the error state', async () => {
  const pool = new FakePool(2);
  pool.run = async () => {
    throw new Error('boom');
  };
  const session = new TrainingSession({ trainer: makeTrainer(), pool, mode: 'headless', checkpointEvery: 0 });
  const errors = [];
  session.on((type, data) => type === 'error' && errors.push(data));
  await session.start();
  assert.equal(session.state, 'error');
  assert.match(String(errors[0]), /boom/);
  assert.equal(session.status().error, 'boom');
});
