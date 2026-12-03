// A WorkerPool backed by Node worker_threads, for command-line scripts.

import { Worker } from 'node:worker_threads';
import os from 'node:os';
import { WorkerPool } from '../../src/workers/pool.js';

const WORKER_FILE = new URL('./node-worker.js', import.meta.url);

/** Adapts a worker_threads Worker to the Web Worker shape WorkerPool expects. */
function nodeWorker(name) {
  const w = new Worker(WORKER_FILE, { name });
  return {
    postMessage: (message, transfer) => w.postMessage(message, transfer),
    terminate: () => w.terminate(),
    set onmessage(fn) {
      w.on('message', (data) => fn({ data }));
    },
    set onerror(fn) {
      w.on('error', (err) => fn({ message: String(err?.stack ?? err) }));
    },
  };
}

export function defaultNodeWorkers() {
  return Math.max(1, (os.availableParallelism?.() ?? os.cpus().length) - 1);
}

export function createNodePool(size = defaultNodeWorkers()) {
  return new WorkerPool({ size, createWorker: nodeWorker });
}
