import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createConfig } from '../src/core/config.js';
import { Rng } from '../src/core/rng.js';
import { Network, parseArchitecture, initializeNetwork } from '../src/nn/network.js';
import { randomAgent, ruleBasedAgent, neuralAgent } from '../src/eval/agents.js';
import { evaluateAgent } from '../src/eval/evaluator.js';
import { createWorld } from '../src/game/physics.js';

test('agents declare learned vs hardcoded', () => {
  const net = new Network(parseArchitecture('5-1'));
  assert.deepEqual([randomAgent().learned, randomAgent().hardcoded], [false, false]);
  assert.deepEqual([ruleBasedAgent().learned, ruleBasedAgent().hardcoded], [false, true]);
  assert.deepEqual([neuralAgent(net).learned, neuralAgent(net).hardcoded], [true, false]);
  assert.equal(neuralAgent(net).trainableParams, 6);
});

test('random agent is reproducible per episode seed', () => {
  const cfg = createConfig();
  const a = evaluateAgent(randomAgent({ flapProbability: 0.05 }), cfg, [1, 2, 3]);
  const b = evaluateAgent(randomAgent({ flapProbability: 0.05 }), cfg, [1, 2, 3]);
  assert.deepEqual(a.episodes, b.episodes);
});

test('neural agent reads only its enabled features', () => {
  const net = new Network(parseArchitecture('1-1', { bias: false }), { featureMask: [false, false, false, false, true] });
  net.setGenome(Float32Array.from([-1])); // flap iff gapBottomDy < 0 (bird below the lower gap edge)
  const world = createWorld(createConfig());
  const policy = neuralAgent(net).createPolicy(0);
  const pipe = world.pipes[0];
  world.birds[0].y = pipe.gapBottom + 10;
  assert.equal(policy(world, 0), true);
  world.birds[0].y = pipe.gapBottom - 10;
  assert.equal(policy(world, 0), false);
});

test('neural agent requires a single output', () => {
  assert.throws(() => neuralAgent(new Network(parseArchitecture('5-2'))));
});

test('evaluator statistics match the episodes', () => {
  const net = initializeNetwork(new Network(parseArchitecture('5-4-1')), new Rng(1));
  const r = evaluateAgent(neuralAgent(net), createConfig(), [5, 6, 7, 8], { maxScore: 10, scoreTarget: 1 });
  assert.equal(r.episodes.length, 4);
  assert.equal(r.score.n, 4);
  assert.equal(r.score.mean, r.episodes.reduce((s, e) => s + e.score, 0) / 4);
  assert.equal(r.episodeCap, 10);
  assert.equal(r.successRate, r.episodes.filter((e) => e.score >= 1).length / 4);
  assert.equal(Object.values(r.endReasons).reduce((a, b) => a + b, 0), 4);
});

test('rule-based agent passes many pipes on the default level', () => {
  const r = evaluateAgent(ruleBasedAgent(), createConfig(), [1, 2, 3, 4, 5], { maxScore: 100 });
  assert.ok(r.score.mean >= 50, `mean ${r.score.mean}`);
});
