#!/usr/bin/env node
// Micro-benchmarks of the hot paths: forward pass, perception, the physics step, and the
// population-evaluation part of a training generation. Prints medians of several repeats.
// Numbers depend on the machine and its load.
//
//   node scripts/perf.js            # all benchmarks
//   node scripts/perf.js --quick    # fewer repeats

import { Rng } from '../src/core/rng.js';
import { createConfig, withScoreCap } from '../src/core/config.js';
import { trainingSeeds } from '../src/core/seeds.js';
import { createWorld, step, survivalSteps } from '../src/game/physics.js';
import { perceive } from '../src/game/perception.js';
import { Network, parseArchitecture, initializeNetwork, randomGenome, PRESET_ARCHITECTURES } from '../src/nn/network.js';
import { evaluateGenomes } from '../src/evolution/evaluate.js';

const quick = process.argv.includes('--quick');
const REPEATS = quick ? 3 : 7;

function median(xs) {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

/** Median over repeats of (time per op) in microseconds. */
function time(fn, ops) {
  fn(); // warm-up
  const runs = [];
  for (let r = 0; r < REPEATS; r++) {
    const t0 = performance.now();
    fn();
    runs.push(((performance.now() - t0) * 1000) / ops);
  }
  return median(runs);
}

const fmt = (us) => (us < 0.1 ? `${(us * 1000).toFixed(1)} ns` : us < 1000 ? `${us.toFixed(3)} µs` : `${(us / 1000).toFixed(1)} ms`);
let sink = 0;

console.log(`Nano AI Lab hot paths (median of ${REPEATS}) · node ${process.version}\n`);

// 1. Forward pass / decision per architecture.
const rng = new Rng(1);
const inputs = Array.from({ length: 1024 }, () => Float64Array.from({ length: 5 }, () => rng.range(-1, 1)));
console.log('decide() per call:');
for (const p of PRESET_ARCHITECTURES) {
  const net = initializeNetwork(new Network(parseArchitecture(p.spec)), new Rng(2));
  const N = Math.max(20000, Math.round(4e6 / net.totalParams));
  const us = time(() => {
    for (let i = 0; i < N; i++) sink += net.decide(inputs[i & 1023]) ? 1 : 0;
  }, N);
  console.log(`  ${p.spec.padEnd(10)} ${String(net.trainableCount).padStart(5)} params  ${fmt(us)}`);
}

// 2. Perception and physics.
const config = createConfig();
{
  const world = createWorld(config, { seed: 3, birdCount: 1 });
  const out = new Float64Array(5);
  const N = 500000;
  const us = time(() => {
    for (let i = 0; i < N; i++) {
      perceive(world, 0, config.perception.featureMask, out);
      sink += out[0];
    }
  }, N);
  console.log(`\nperceive() per call: ${fmt(us)}`);
}
{
  // Only step() is timed. Worlds and the random action tape are built before the clock starts,
  // and every repeat replays the same episodes, so each repeat does identical work.
  const birds = 200;
  const episodes = 20;
  const maxSteps = 3000;
  const r = new Rng(5);
  const tape = Array.from({ length: maxSteps }, () => Uint8Array.from({ length: birds }, () => (r.float() < 1 / 33 ? 1 : 0)));
  const cfg = withScoreCap(config, 1e6);
  const runs = [];
  let steps = 0;
  let birdSteps = 0;
  for (let rep = 0; rep <= REPEATS; rep++) {
    const worlds = Array.from({ length: episodes }, (_, e) => createWorld(cfg, { seed: 100 + e, birdCount: birds }));
    let ms = 0;
    for (const world of worlds) {
      let s = 0;
      const t0 = performance.now();
      while (s < maxSteps && !world.done) step(world, tape[s++]);
      ms += performance.now() - t0;
    }
    // Counted after timing: steps taken, and bird-steps processed for live birds.
    steps = 0;
    birdSteps = 0;
    for (const world of worlds) {
      steps += world.step;
      for (let i = 0; i < birds; i++) birdSteps += survivalSteps(world, i);
    }
    if (rep > 0) runs.push(ms * 1000); // rep 0 is the warm-up
  }
  const us = median(runs);
  console.log(
    `physics step() only, ${birds} birds, ${episodes} episodes (random actions; setup excluded): ` +
      `${fmt(us / steps)} per step · ${fmt(us / birdSteps)} per live bird-step (${steps} steps)`,
  );
}

// 3. Population evaluation: evaluateGenomes() for population 200 x 3 episodes, as in training
// (cap 50 keeps it short). This is the play step only, not a whole generation: selection,
// mutation and validation-seed evaluation are not included.
console.log('\npopulation evaluation only (evaluateGenomes), population 200, 3 episodes, cap 50:');
for (const spec of ['5-64-32-1', '5-8-1', '2-1']) {
  const arch = parseArchitecture(spec, { bias: spec !== '2-1' });
  const template = new Network(arch, spec === '2-1' ? { featureMask: [false, true, false, false, true] } : {});
  const g = new Rng(6);
  const genomes = Array.from({ length: 200 }, () => randomGenome(template, g));
  // Make some birds survive: for 2-1 use a known solver for half the population.
  if (spec === '2-1') for (let i = 0; i < 100; i++) genomes[i] = Float32Array.from([0.5, -5]);
  let birdSteps = 0;
  const us = time(() => {
    birdSteps = evaluateGenomes(template, withScoreCap(config, 50), trainingSeeds(0, 3), genomes).birdSteps;
  }, 1);
  console.log(`  ${spec.padEnd(10)} ${fmt(us).padStart(10)} per population evaluation · ${(birdSteps / (us / 1e6) / 1e6).toFixed(2)} M bird-steps/s`);
}

if (sink === 0.123) console.log(''); // keep `sink` observable
