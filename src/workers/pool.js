// Worker pools with one interface: run(type, payload, transfer?) -> Promise<result>.
//
//   WorkerPool     N module Web Workers; tasks are queued and handed to idle workers.
//   InProcessPool  runs tasks on the calling thread (Node tests, or browsers without workers).

import { runTask } from './tasks.js';

const yieldToEventLoop = () =>
  new Promise((resolve) => (typeof setImmediate === 'function' ? setImmediate(resolve) : setTimeout(resolve, 0)));

export class InProcessPool {
  constructor() {
    this.size = 1;
    this.kind = 'in-process';
  }

  async run(type, payload, transfer, { onProgress } = {}) {
    // Yield a full macrotask (not just a microtask) so timers, input and rendering can run
    // between tasks, like they do with real workers. Otherwise a training loop on this pool
    // would never let the event loop breathe and would freeze the page.
    await yieldToEventLoop();
    return runTask(type, payload, { progress: onProgress }).result;
  }

  terminate() {}
}

export class WorkerPool {
  /**
   * @param {{ size?: number, url?: URL|string }} [options]
   */
  constructor({ size = defaultWorkerCount(), url = new URL('./eval.worker.js', import.meta.url) } = {}) {
    if (typeof Worker === 'undefined') throw new Error('Web Workers are not available');
    this.size = Math.max(1, size);
    this.kind = 'web-workers';
    this.url = url;
    this.workers = [];
    this.idle = [];
    this.queue = [];
    this.pending = new Map(); // id -> { resolve, reject, worker }
    this.nextId = 1;
    this.terminated = false;
    for (let i = 0; i < this.size; i++) this.spawn();
  }

  spawn() {
    const worker = new Worker(this.url, { type: 'module', name: `nano-eval-${this.workers.length}` });
    worker.onmessage = (e) => this.onMessage(worker, e.data);
    worker.onerror = (e) => this.onError(worker, e);
    this.workers.push(worker);
    this.idle.push(worker);
  }

  /** @param {{ onProgress?: (p: object) => void }} [options] */
  run(type, payload, transfer = [], { onProgress = null } = {}) {
    if (this.terminated) return Promise.reject(new Error('Pool terminated'));
    return new Promise((resolve, reject) => {
      this.queue.push({ id: this.nextId++, type, payload, transfer, resolve, reject, onProgress });
      this.dispatch();
    });
  }

  dispatch() {
    while (this.idle.length && this.queue.length) {
      const worker = this.idle.pop();
      const task = this.queue.shift();
      this.pending.set(task.id, { resolve: task.resolve, reject: task.reject, onProgress: task.onProgress, worker });
      worker.postMessage({ id: task.id, type: task.type, payload: task.payload }, task.transfer);
    }
  }

  onMessage(worker, { id, ok, result, error, progress }) {
    const p = this.pending.get(id);
    if (!p) return;
    if (progress !== undefined) {
      try {
        p.onProgress?.(progress);
      } catch (err) {
        console.error('[pool] progress listener failed', err);
      }
      return;
    }
    this.pending.delete(id);
    this.idle.push(worker);
    if (ok) p.resolve(result);
    else p.reject(new Error(error));
    this.dispatch();
  }

  onError(worker, event) {
    event.preventDefault?.();
    const message = event.message || 'Worker failed to load or crashed';
    for (const [id, p] of this.pending) {
      if (p.worker === worker) {
        this.pending.delete(id);
        p.reject(new Error(message));
      }
    }
    // Replace the broken worker so the pool keeps its size.
    this.workers = this.workers.filter((w) => w !== worker);
    this.idle = this.idle.filter((w) => w !== worker);
    worker.terminate();
    if (!this.terminated) {
      this.spawn();
      this.dispatch();
    }
  }

  terminate() {
    this.terminated = true;
    for (const w of this.workers) w.terminate();
    for (const p of this.pending.values()) p.reject(new Error('Pool terminated'));
    for (const t of this.queue) t.reject(new Error('Pool terminated'));
    this.pending.clear();
    this.queue = [];
    this.workers = [];
    this.idle = [];
  }
}

/** Logical cores minus one (keep one for the UI), capped at 16. */
export function defaultWorkerCount() {
  const cores = globalThis.navigator?.hardwareConcurrency ?? 2;
  return Math.max(1, Math.min(16, cores - 1));
}

/** A WorkerPool when workers are available, otherwise an InProcessPool. */
export function createPool(size) {
  try {
    return new WorkerPool({ size });
  } catch {
    return new InProcessPool();
  }
}
