import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createConfig } from '../src/core/config.js';
import { createWorld, step, circleIntersectsRect, nextPipe, END_REASONS } from '../src/game/physics.js';

const close = (a, b, eps = 1e-9) => assert.ok(Math.abs(a - b) <= eps, `${a} != ${b}`);

// Config with no pipes in reach so bird motion can be checked in isolation.
const freeFall = () => createConfig({ pipes: { firstPipeOffset: 5000 } });

test('gravity: one step of semi-implicit Euler', () => {
  const cfg = freeFall();
  const w = createWorld(cfg);
  const y0 = w.birds[0].y;
  const dt = cfg.physics.timestep;
  step(w, [0]);
  const vy = cfg.physics.gravity * dt;
  close(w.birds[0].vy, vy);
  close(w.birds[0].y, y0 + vy * dt);
});

test('flap sets velocity to flapVelocity before gravity is applied', () => {
  const cfg = freeFall();
  const w = createWorld(cfg);
  step(w, [0]);
  step(w, [0]);
  const y0 = w.birds[0].y;
  step(w, [1]);
  const dt = cfg.physics.timestep;
  const vy = cfg.physics.flapVelocity + cfg.physics.gravity * dt;
  close(w.birds[0].vy, vy);
  close(w.birds[0].y, y0 + vy * dt);
  assert.equal(w.birds[0].flaps, 1);
  assert.equal(w.birds[0].flapped, true);
});

test('fall speed is clamped at maxFallSpeed', () => {
  const cfg = createConfig({ pipes: { firstPipeOffset: 5000 }, world: { height: 5000 } });
  const w = createWorld(cfg);
  for (let i = 0; i < 60; i++) step(w, [0]);
  assert.equal(w.birds[0].vy, cfg.physics.maxFallSpeed);
});

test('hitting the floor kills the bird and ends the episode', () => {
  const w = createWorld(freeFall());
  let guard = 0;
  while (!w.done && guard++ < 1000) step(w, [0]);
  const b = w.birds[0];
  assert.equal(b.alive, false);
  assert.ok(b.y + w.radius >= w.floorY);
  assert.equal(w.endReason, END_REASONS.allDead);
  assert.equal(b.deathStep, w.step);
});

test('ceiling kills by default, clamps when ceilingKills is false', () => {
  const kill = createWorld(freeFall());
  for (let i = 0; i < 200 && !kill.done; i++) step(kill, [1]);
  assert.equal(kill.birds[0].alive, false);

  const clampCfg = createConfig({ pipes: { firstPipeOffset: 5000 }, collision: { ceilingKills: false } });
  const clamp = createWorld(clampCfg);
  for (let i = 0; i < 200; i++) step(clamp, [1]);
  assert.equal(clamp.birds[0].alive, true);
  assert.ok(clamp.birds[0].y >= clamp.radius);
});

test('circle/rectangle intersection', () => {
  assert.equal(circleIntersectsRect(0, 0, 5, 3, -1, 10, 1), true); // overlaps left edge
  assert.equal(circleIntersectsRect(0, 0, 5, 6, -1, 10, 1), false); // gap of 1
  assert.equal(circleIntersectsRect(0, 0, 5, 5, -1, 10, 1), false); // exactly touching
  assert.equal(circleIntersectsRect(0, 0, 5, 3, 3, 10, 10), true); // corner within radius
  assert.equal(circleIntersectsRect(0, 0, 5, 4, 4, 10, 10), false); // corner just outside
  assert.equal(circleIntersectsRect(5, 5, 1, 0, 0, 10, 10), true); // fully inside
});

test('pipes scroll at pipeSpeed * dt and spawn ahead of the screen', () => {
  const cfg = createConfig();
  const w = createWorld(cfg);
  const x0 = w.pipes[0].x;
  step(w, [0]);
  close(w.pipes[0].x, x0 - cfg.pipes.speed * cfg.physics.timestep);
  const last = w.pipes[w.pipes.length - 1];
  assert.ok(last.x + last.width > w.width, 'a pipe exists beyond the right edge');
});

test('gaps respect margin and maxGapShift', () => {
  const cfg = createConfig({ limits: { maxSteps: 20000 }, collision: { pipes: false, ceilingKills: false } });
  const w = createWorld(cfg);
  const seen = new Map();
  // Hover in place with collisions off so the episode runs long enough to see many pipes.
  while (!w.done) {
    step(w, [w.birds[0].y > w.floorY / 2 ? 1 : 0]);
    for (const p of w.pipes) seen.set(p.id, p);
  }
  const pipes = [...seen.values()].sort((a, b) => a.id - b.id);
  assert.ok(pipes.length > 100);
  for (let i = 0; i < pipes.length; i++) {
    const p = pipes[i];
    assert.ok(p.gapTop >= cfg.pipes.margin - 1e-9);
    assert.ok(p.gapBottom <= w.floorY - cfg.pipes.margin + 1e-9);
    close(p.gapBottom - p.gapTop, cfg.pipes.gap, 1e-9);
    if (i > 0) assert.ok(Math.abs(p.gapCenter - pipes[i - 1].gapCenter) <= cfg.pipes.maxGapShift + 1e-9);
  }
});

test('a bird inside a pipe column but outside the gap dies', () => {
  // Pipe leading edge at birdX + 5, so the column already overlaps the bird (radius 12).
  const cfg = createConfig({ pipes: { firstPipeOffset: 5 } });
  const w = createWorld(cfg);
  const pipe = w.pipes[0];
  assert.ok(pipe.x < w.birdX + w.radius);
  // Put the bird just below the gap.
  w.birds[0].y = pipe.gapBottom + 2;
  step(w, [0]);
  assert.equal(w.birds[0].alive, false);
});

test('collision.pipes = false lets the bird pass through pipes', () => {
  const cfg = createConfig({ pipes: { firstPipeOffset: 5 }, collision: { pipes: false } });
  const w = createWorld(cfg);
  w.birds[0].y = w.pipes[0].gapBottom + 2;
  step(w, [0]);
  assert.equal(w.birds[0].alive, true);
});

test('score increments once per pipe when the bird center passes its right edge', () => {
  const cfg = createConfig({ collision: { pipes: false, ceilingKills: false } });
  const w = createWorld(cfg, { birdCount: 3 });
  const first = w.pipes[0];
  while (!(first.x + first.width < w.birdX)) {
    assert.equal(w.birds[0].score, 0);
    step(w, [w.birds[0].y > 270, w.birds[1].y > 270, w.birds[2].y > 270]);
  }
  for (const b of w.birds) assert.equal(b.score, 1);
  assert.equal(w.pipesPassed, 1);
  step(w, [0, 0, 0]);
  assert.equal(w.pipesPassed, 1);
});

test('dead birds stop moving and stop scoring', () => {
  const cfg = createConfig({ collision: { pipes: false } });
  const w = createWorld(cfg, { birdCount: 2 });
  w.birds[1].y = w.floorY; // kill bird 1 on the next step
  step(w, [0, 0]);
  assert.equal(w.birds[1].alive, false);
  const frozen = { ...w.birds[1] };
  for (let i = 0; i < 50 && !w.done; i++) step(w, [w.birds[0].vy > 0 && w.birds[0].y > 250 ? 1 : 0, 1]);
  assert.equal(w.birds[1].y, frozen.y);
  assert.equal(w.birds[1].score, frozen.score);
  assert.equal(w.aliveCount, w.birds[0].alive ? 1 : 0);
});

test('episode ends at maxSteps and at maxScore', () => {
  const cfgSteps = createConfig({ limits: { maxSteps: 10 }, collision: { pipes: false } });
  const a = createWorld(cfgSteps);
  for (let i = 0; i < 10; i++) step(a, [0]);
  assert.equal(a.done, true);
  assert.equal(a.endReason, END_REASONS.maxSteps);

  const cfgScore = createConfig({ limits: { maxScore: 2 }, collision: { pipes: false, ceilingKills: false } });
  const b = createWorld(cfgScore);
  while (!b.done) step(b, [b.birds[0].y > 270 ? 1 : 0]);
  assert.equal(b.endReason, END_REASONS.maxScore);
  assert.equal(b.pipesPassed, 2);
});

test('nextPipe switches only after the bird fully clears a pipe', () => {
  const cfg = createConfig({ collision: { pipes: false, ceilingKills: false } });
  const w = createWorld(cfg);
  const first = w.pipes[0];
  while (first.x + first.width >= w.birdX - w.radius) {
    assert.equal(nextPipe(w).id, first.id);
    step(w, [w.birds[0].y > 270 ? 1 : 0]);
  }
  assert.equal(nextPipe(w).id, first.id + 1);
});

test('stepping a finished world is a no-op', () => {
  const w = createWorld(createConfig({ limits: { maxSteps: 1 } }));
  step(w, [0]);
  const snapshot = JSON.stringify({ birds: w.birds, step: w.step });
  step(w, [1]);
  assert.equal(JSON.stringify({ birds: w.birds, step: w.step }), snapshot);
});
