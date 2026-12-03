// IndexedDB persistence: training checkpoints, saved models, experiment records.
// Thin promise wrapper; every record has a string `id`.

const DB_NAME = 'nano-ai-lab';
const DB_VERSION = 1;
export const STORES = Object.freeze({
  checkpoints: 'checkpoints', // { id: sessionId, savedAt, generation, reason, summary, checkpoint }
  models: 'models', // { id, name, version, createdAt, architecture, counts, source, model }
  experiments: 'experiments', // { id, kind: 'discovery', title, createdAt, updatedAt, status, options, results }
});

let dbPromise = null;

export function isStorageAvailable() {
  return typeof indexedDB !== 'undefined';
}

function openDb() {
  if (!isStorageAvailable()) return Promise.reject(new Error('IndexedDB is not available'));
  if (!dbPromise) {
    dbPromise = new Promise((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        for (const name of Object.values(STORES)) {
          if (!db.objectStoreNames.contains(name)) db.createObjectStore(name, { keyPath: 'id' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
      req.onblocked = () => reject(new Error('Database upgrade blocked by another open tab'));
    });
    dbPromise.catch(() => (dbPromise = null));
  }
  return dbPromise;
}

async function withStore(store, mode, fn) {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(store, mode);
    const req = fn(tx.objectStore(store));
    tx.oncomplete = () => resolve(req?.result);
    tx.onerror = () => reject(tx.error);
    tx.onabort = () => reject(tx.error ?? new Error('Transaction aborted'));
  });
}

export const put = (store, record) => withStore(store, 'readwrite', (s) => s.put(record));
export const get = (store, id) => withStore(store, 'readonly', (s) => s.get(id));
export const getAll = (store) => withStore(store, 'readonly', (s) => s.getAll());
export const remove = (store, id) => withStore(store, 'readwrite', (s) => s.delete(id));

export function newId(prefix) {
  const rand = globalThis.crypto?.randomUUID?.() ?? `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
  return `${prefix}-${rand}`;
}

// ---------------------------------------------------------------- checkpoints

/** Store (or overwrite) the latest checkpoint of a training session. */
export function saveCheckpoint(sessionId, checkpoint, reason, summary = {}) {
  return put(STORES.checkpoints, {
    id: sessionId,
    savedAt: Date.now(),
    generation: checkpoint.generation,
    reason,
    summary,
    checkpoint,
  });
}

export async function listCheckpoints() {
  const all = await getAll(STORES.checkpoints);
  return all.sort((a, b) => b.savedAt - a.savedAt);
}

// ---------------------------------------------------------------- models

/**
 * Save a serialized model. Models with the same name get increasing version numbers.
 * @param {{ name: string, model: object, source?: string }} entry model = serializeModel(...)
 */
export async function saveModel({ name, model, source = 'training' }) {
  const existing = (await getAll(STORES.models)).filter((m) => m.name === name);
  const version = existing.reduce((v, m) => Math.max(v, m.version), 0) + 1;
  const record = {
    id: newId('model'),
    name,
    version,
    createdAt: Date.now(),
    architecture: model.architectureString,
    counts: model.counts,
    source,
    model,
  };
  await put(STORES.models, record);
  return record;
}

export async function listModels() {
  const all = await getAll(STORES.models);
  return all.sort((a, b) => b.createdAt - a.createdAt);
}

// ---------------------------------------------------------------- experiments

/**
 * Store (or overwrite) an experiment record: { id, kind, title, createdAt, updatedAt, status,
 * options, results }. Discovery results are keyed by task, so a stopped run can be resumed.
 */
export function saveExperiment(record) {
  return put(STORES.experiments, { ...record, updatedAt: Date.now() });
}

export const getExperiment = (id) => get(STORES.experiments, id);
export const deleteExperiment = (id) => remove(STORES.experiments, id);

export async function listExperiments(kind = null) {
  const all = await getAll(STORES.experiments);
  return all.filter((e) => !kind || e.kind === kind).sort((a, b) => b.createdAt - a.createdAt);
}
