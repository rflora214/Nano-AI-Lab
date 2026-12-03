// Worker pools with one interface: run(type, payload, transfer?, options?) -> Promise<result>.
//
//   WorkerPool     N module Web Workers; tasks are queued and handed to idle workers.
//   InProcessPool  runs tasks on the calling thread (Node tests, or browsers without workers).
//
// options: onProgress(p) receives progress messages; priority (default 0): queued tasks with a
// higher priority start first (FIFO within a priority); signal (AbortSignal): aborting rejects
// the task with an AbortError if it has not started yet (a running task cannot be interrupted
// without terminating its worker).

import { runTask } from './tasks.js';

const yieldToEventLoop = () =>
  new Promise((resolve) => (typeof setImmediate === 'function' ? setImmediate(resolve) : setTimeout(resolve, 0)));

export class InProcessPool {
  constructor() {
    this.size = 1;
    this.kind = 'in-process';
  }

  async run(type, payload, transfer, { onProgress, signal } = {}) {
    // Yield a full macrotask (not just a microtask) so timers, input and rendering can run
    // between tasks, like they do with real workers. Otherwise a training loop on this pool
    // would never let the event loop breathe and would freeze the page.
    await yieldToEventLoop();
    if (signal?.aborted) throw abortError();
    return runTask(type, payload, { progress: onProgress }).result;
  }

  terminate() {}
}

export class WorkerPool {
  /**
   * @param {{ size?: number, url?: URL|string, createWorker?: (name: string) => object }} [options]
   *   createWorker builds a worker-like object (postMessage, terminate, onmessage, onerror);
   *   the default is a module Web Worker. Node scripts pass a worker_threads adapter.
   */
  constructor({ size = defaultWorkerCount(), url = new URL('./eval.worker.js', import.meta.url), createWorker = null } = {}) {
    if (!createWorker && typeof Worker === 'undefined') throw new Error('Web Workers are not available');
    this.size = Math.max(1, size);
    this.kind = createWorker ? 'custom-workers' : 'web-workers';
    this.url = url;
    this.createWorker = createWorker ?? ((name) => new Worker(this.url, { type: 'module', name }));
    this.workers = [];
    this.idle = [];
    this.queue = [];
    this.pending = new Map(); // id -> { resolve, reject, worker }
    this.nextId = 1;
    this.terminated = false;
    for (let i = 0; i < this.size; i++) this.spawn();
  }

  spawn() {
    const worker = this.createWorker(`nano-eval-${this.workers.length}`);
    worker.onmessage = (e) => this.onMessage(worker, e.data);
    worker.onerror = (e) => this.onError(worker, e);
    this.workers.push(worker);
    this.idle.push(worker);
  }

  /** @param {{ onProgress?: (p: object) => void, priority?: number, signal?: AbortSignal }} [options] */
  run(type, payload, transfer = [], { onProgress = null, priority = 0, signal = null } = {}) {
    if (this.terminated) return Promise.reject(new Error('Pool terminated'));
    if (signal?.aborted) return Promise.reject(abortError());
    return new Promise((resolve, reject) => {
      const task = { id: this.nextId++, type, payload, transfer, resolve, reject, onProgress, priority };
      // Insert after every queued task of the same or higher priority (stable FIFO per priority).
      let at = this.queue.length;
      while (at > 0 && this.queue[at - 1].priority < priority) at--;
      this.queue.splice(at, 0, task);
      signal?.addEventListener('abort', () => {
        const i = this.queue.indexOf(task);
        if (i >= 0) {
          this.queue.splice(i, 1);
          reject(abortError());
        }
      }, { once: true });
      this.dispatch();
    });
  }

  /** Tasks waiting for a worker / tasks running now. */
  get load() {
    return { queued: this.queue.length, running: this.pending.size };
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

function abortError() {
  const err = new Error('Task aborted');
  err.name = 'AbortError';
  return err;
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
