// worker_threads entry point: the same protocol as src/workers/eval.worker.js.

import { parentPort } from 'node:worker_threads';
import { runTask } from '../../src/workers/tasks.js';

parentPort.on('message', ({ id, type, payload }) => {
  try {
    const progress = (p) => parentPort.postMessage({ id, progress: p });
    const { result, transfer = [] } = runTask(type, payload, { progress });
    parentPort.postMessage({ id, ok: true, result }, transfer);
  } catch (err) {
    parentPort.postMessage({ id, ok: false, error: String(err?.stack ?? err) });
  }
});
