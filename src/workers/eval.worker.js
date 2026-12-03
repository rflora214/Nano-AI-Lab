// Module Web Worker: runs evaluation tasks off the main thread.
// Protocol: in  { id, type, payload }
//           out { id, ok: true, result } | { id, ok: false, error }

import { runTask } from './tasks.js';

self.onmessage = (event) => {
  const { id, type, payload } = event.data;
  try {
    const { result, transfer = [] } = runTask(type, payload);
    self.postMessage({ id, ok: true, result }, transfer);
  } catch (err) {
    self.postMessage({ id, ok: false, error: String(err?.stack ?? err) });
  }
};
