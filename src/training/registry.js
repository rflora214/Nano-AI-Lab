// Holds the active training session and the worker pool across view changes, so training
// keeps running while the user browses other pages.

import { createPool, defaultWorkerCount } from '../workers/pool.js';

let session = null;
let pool = null;

export function getSession() {
  return session;
}

export function setSession(next) {
  session = next;
}

/** Worker pool of the requested size (recreated only when the size changes and no session runs). */
export function getPool(size = defaultWorkerCount()) {
  const busy = session && (session.state === 'running' || session.state === 'paused');
  if (pool && (pool.size === size || busy || pool.kind === 'in-process')) return pool;
  pool?.terminate();
  pool = createPool(size);
  return pool;
}
