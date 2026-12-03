// Training session: runs a NeuroevolutionTrainer in one of three execution modes.
//
//   visual       main thread, real time x speed, the shared world can be rendered live
//   accelerated  main thread, as many steps as fit in ~10 ms per frame, still renderable
//   headless     population dealt into interleaved chunks, evaluated in parallel by Web Workers
//
// All three modes produce bit-identical training histories (birds never interact; see
// evolution/evaluate.js). Validation of each generation's best genome always runs in the pool.
// A mode change made during a generation takes effect from the next generation (switching
// between visual and accelerated applies immediately).

import { serializeModel } from '../nn/serialize.js';
import { packGenomes } from '../workers/tasks.js';
import { summarizeValidation } from '../evolution/evaluate.js';

export const MODES = Object.freeze(['visual', 'accelerated', 'headless']);
export const STATES = Object.freeze(['ready', 'running', 'paused', 'stopped', 'finished', 'error']);

const schedule = (cb) =>
  typeof requestAnimationFrame === 'function' ? requestAnimationFrame(cb) : setTimeout(() => cb(performance.now()), 16);

export class TrainingSession {
  /**
   * @param {{ trainer: import('../evolution/trainer.js').NeuroevolutionTrainer,
   *           pool: { size: number, run: Function },
   *           mode?: string, speed?: number, budgetMs?: number, checkpointEvery?: number,
   *           onCheckpoint?: (checkpoint: object, reason: string) => Promise<void>|void,
   *           id?: string }} options
   */
  constructor({ trainer, pool, mode = 'visual', speed = 1, budgetMs = 10, checkpointEvery = 10, onCheckpoint = null, id = null }) {
    if (!MODES.includes(mode)) throw new Error(`Unknown mode "${mode}"`);
    this.trainer = trainer;
    this.pool = pool;
    this.mode = mode;
    this.speed = speed;
    this.budgetMs = budgetMs;
    this.checkpointEvery = checkpointEvery;
    this.onCheckpoint = onCheckpoint;
    this.id = id ?? `session-${Date.now().toString(36)}`;
    this.state = 'ready';
    this.error = null;
    this.templateJSON = JSON.stringify(serializeModel(trainer.template));
    this.listeners = new Set();
    this.mainRun = null; // in-progress main-thread generation
    this.inGeneration = false;
    this.wake = null; // resolves a paused loop
    this.checkpointWaiters = [];
    this.lastCheckpoint = null;
    this.createdAt = Date.now();
  }

  // ---------------------------------------------------------------- events

  /** Subscribe to events: 'state', 'generation', 'checkpoint', 'error'. Returns unsubscribe. */
  on(listener) {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  emit(type, data) {
    for (const l of this.listeners) {
      try {
        l(type, data, this);
      } catch (err) {
        console.error('[session] listener failed', err);
      }
    }
  }

  setState(state) {
    if (this.state === state) return;
    this.state = state;
    this.emit('state', state);
  }

  // ---------------------------------------------------------------- controls

  start() {
    if (this.state !== 'ready') throw new Error(`Cannot start from state "${this.state}"`);
    this.setState('running');
    this.loopPromise = this.loop();
    return this.loopPromise;
  }

  pause() {
    if (this.state === 'running') this.setState('paused');
  }

  resume() {
    if (this.state !== 'paused') return;
    this.setState('running');
    this.wake?.();
  }

  /** End the session. An in-progress generation is discarded (trainer state is unchanged). */
  stop() {
    if (this.state === 'stopped' || this.state === 'finished') return;
    this.trainer.abortGeneration();
    if (this.mainRun) {
      const r = this.mainRun;
      this.mainRun = null;
      r.resolve(null);
    }
    this.setState('stopped');
    this.wake?.();
    this.flushCheckpointWaiters();
  }

  setMode(mode) {
    if (!MODES.includes(mode)) throw new Error(`Unknown mode "${mode}"`);
    this.mode = mode;
    this.emit('state', this.state);
  }

  setSpeed(speed) {
    this.speed = speed;
  }

  /** Save a checkpoint now if between generations, otherwise at the end of the current one. */
  requestCheckpoint() {
    if (!this.inGeneration) return this.saveCheckpoint('manual');
    return new Promise((resolve, reject) => this.checkpointWaiters.push({ resolve, reject }));
  }

  // ---------------------------------------------------------------- status

  get world() {
    return this.trainer.world;
  }

  status() {
    const t = this.trainer;
    const world = t.world;
    return {
      id: this.id,
      state: this.state,
      mode: this.mode,
      generation: t.generation,
      inGeneration: this.inGeneration,
      episode: t.run ? t.run.episode + 1 : null,
      episodesPerGeneration: t.config.episodesPerGeneration,
      alive: world ? world.aliveCount : null,
      population: t.populationSize,
      worldScore: world ? world.pipesPassed : null,
      champion: t.champion ? { validation: t.champion.validation, generation: t.champion.generation } : null,
      sigma: t.sigma,
      stopReason: t.stopReason(),
      workers: this.pool.size,
      poolKind: this.pool.kind,
      lastCheckpoint: this.lastCheckpoint,
      error: this.error ? String(this.error.message ?? this.error) : null,
    };
  }

  // ---------------------------------------------------------------- main loop

  async loop() {
    try {
      for (;;) {
        while (this.state === 'paused') await new Promise((r) => (this.wake = r));
        this.wake = null;
        if (this.state !== 'running') break;
        if (this.trainer.finished) {
          this.setState('finished');
          break;
        }
        const stats = await this.runGeneration();
        if (!stats) break; // stopped mid-generation
        this.emit('generation', stats);
        await this.afterGeneration();
      }
    } catch (err) {
      this.error = err;
      this.trainer.abortGeneration();
      this.setState('error');
      this.emit('error', err);
    } finally {
      this.inGeneration = false;
      this.flushCheckpointWaiters();
    }
  }

  async runGeneration() {
    const t0 = performance.now();
    const mode = this.mode;
    this.inGeneration = true;
    const evaluation = mode === 'headless' ? await this.evaluateParallel() : await this.evaluateMainThread();
    if (!evaluation || this.state === 'stopped') return null;

    // Validate the generation's best genome: one task per validation seed, merged in seed order
    // and summarized exactly as the single-threaded trainer does.
    const best = this.trainer.bestIndex(evaluation);
    const prep = this.trainer.prepareGeneration();
    const genome = prep.population[best];
    const perSeed = await Promise.all(prep.validationSeeds.map((seed) =>
      this.pool.run('validationScores', {
        template: this.templateJSON,
        episodeConfig: prep.episodeConfig,
        seeds: [seed],
        genome: Float32Array.from(genome),
      })));
    const validation = summarizeValidation(perSeed.flat());
    if (this.state === 'stopped') return null;

    const stats = this.trainer.completeGeneration(evaluation, validation, { elapsedMs: performance.now() - t0 });
    stats.mode = mode;
    this.inGeneration = false;
    return stats;
  }

  async afterGeneration() {
    const due = this.checkpointEvery > 0 && this.trainer.generation % this.checkpointEvery === 0;
    if (this.checkpointWaiters.length) {
      const waiters = this.checkpointWaiters.splice(0);
      try {
        const cp = await this.saveCheckpoint('manual');
        waiters.forEach((w) => w.resolve(cp));
      } catch (err) {
        waiters.forEach((w) => w.reject(err));
      }
    } else if (due) {
      await this.saveCheckpoint('auto');
    }
  }

  async saveCheckpoint(reason) {
    const checkpoint = this.trainer.checkpoint();
    await this.onCheckpoint?.(checkpoint, reason, this);
    this.lastCheckpoint = { generation: checkpoint.generation, reason, at: Date.now() };
    this.emit('checkpoint', this.lastCheckpoint);
    return checkpoint;
  }

  flushCheckpointWaiters() {
    if (!this.checkpointWaiters.length) return;
    const waiters = this.checkpointWaiters.splice(0);
    let cp = null;
    try {
      if (!this.trainer.run) cp = this.saveCheckpoint('manual');
    } catch (err) {
      waiters.forEach((w) => w.reject(err));
      return;
    }
    waiters.forEach((w) => (cp ? Promise.resolve(cp).then(w.resolve, w.reject) : w.reject(new Error('No checkpoint available'))));
  }

  // ---------------------------------------------------------------- evaluation strategies

  /**
   * Headless: one task per (chunk, episode).
   *   - Genomes are dealt round-robin (genome i -> chunk i mod k). Elites sit at the front of the
   *     population and survive longest; contiguous chunks would put them all in one task.
   *   - Each episode is its own task, so one long-lived bird's episodes run in parallel.
   *   - k = 2 x pool size chunks, so the queue can balance uneven tasks.
   * Fitness and score values are integers, so the merged sums are exact in any order and the
   * result is bit-identical to single-threaded evaluation.
   */
  async evaluateParallel() {
    const { seeds, population, episodeConfig } = this.trainer.prepareGeneration();
    const N = population.length;
    const G = this.trainer.genomeLength;
    const k = Math.max(1, Math.min(this.pool.size * 2, N));
    const chunks = Array.from({ length: k }, (_, c) => {
      const indices = [];
      for (let i = c; i < N; i += k) indices.push(i);
      return indices;
    });
    const tasks = [];
    for (const indices of chunks) {
      for (const seed of seeds) {
        const packed = packGenomes(indices.map((i) => population[i]), G);
        const payload = { template: this.templateJSON, episodeConfig, seeds: [seed], genomes: packed, count: indices.length };
        tasks.push(this.pool.run('evaluate', payload, [packed.buffer]).then((result) => ({ indices, result })));
      }
    }
    const parts = await Promise.all(tasks);
    const merged = { fitnessSum: new Float64Array(N), scoreSum: new Float64Array(N), birdSteps: 0 };
    for (const { indices, result } of parts) {
      indices.forEach((i, j) => {
        merged.fitnessSum[i] += result.fitnessSum[j];
        merged.scoreSum[i] += result.scoreSum[j];
      });
      merged.birdSteps += result.birdSteps;
    }
    return merged;
  }

  /** Visual / accelerated: step the shared world from a frame loop until the generation ends. */
  evaluateMainThread() {
    this.trainer.startGeneration();
    return new Promise((resolve) => {
      this.mainRun = { resolve, acc: 0, last: null };
      const frame = (ts) => {
        if (!this.mainRun) return;
        const run = this.mainRun;
        const realDt = run.last === null ? 0 : Math.min((ts - run.last) / 1000, 0.25);
        run.last = ts;
        this.tick(realDt);
        if (this.mainRun) schedule(frame);
      };
      schedule(frame);
    });
  }

  /** Advance the main-thread generation by one frame's worth of simulation. */
  tick(realDt) {
    const run = this.mainRun;
    if (!run || this.state !== 'running' || !this.trainer.run) return;
    let done;
    if (this.mode === 'visual') {
      const dt = this.trainer.episodeConfig.physics.timestep;
      run.acc += realDt * this.speed;
      let steps = Math.floor(run.acc / dt);
      run.acc -= steps * dt;
      if (steps > 5000) {
        steps = 5000;
        run.acc = 0;
      }
      done = this.trainer.advance(steps);
    } else {
      const end = performance.now() + this.budgetMs;
      do done = this.trainer.advance(25);
      while (!done && performance.now() < end);
    }
    if (done) {
      const evaluation = this.trainer.run.evaluation;
      this.trainer.abortGeneration(); // clears the finished run; completeGeneration follows
      this.mainRun = null;
      run.resolve(evaluation);
    }
  }
}
