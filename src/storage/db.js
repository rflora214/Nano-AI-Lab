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

export const getModel = (id) => get(STORES.models, id);
export const deleteModel = (id) => remove(STORES.models, id);

/** Change a model record's label fields only (name, notes). Weights and version are never rewritten. */
export async function updateModelInfo(id, { name, notes }) {
  const rec = await getModel(id);
  if (!rec) throw new Error('Model not found');
  if (name !== undefined) {
    const trimmed = String(name).trim();
    if (!trimmed) throw new Error('Name must not be empty');
    rec.name = trimmed;
  }
  if (notes !== undefined) rec.notes = String(notes);
  await put(STORES.models, rec);
  return rec;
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

// ---------------------------------------------------------------- storage management

export const clearStore = (store) => withStore(store, 'readwrite', (s) => s.clear());
export const countStore = (store) => withStore(store, 'readonly', (s) => s.count());

export const BACKUP_FORMAT = 'nano-ai-lab/backup';

/** Every record of every store, as one JSON-serializable object. */
export async function exportBackup() {
  const stores = {};
  for (const name of Object.values(STORES)) stores[name] = await getAll(name);
  return { format: BACKUP_FORMAT, version: 1, exportedAt: new Date().toISOString(), dbVersion: DB_VERSION, stores };
}

/**
 * Check a backup without touching the database.
 * @returns {Record<string, object[]>} records per store (missing stores = [])
 */
export function validateBackup(backup) {
  if (!backup || backup.format !== BACKUP_FORMAT) throw new Error('Not a Nano AI Lab backup file');
  if (backup.stores !== undefined && (backup.stores === null || typeof backup.stores !== 'object' || Array.isArray(backup.stores))) {
    throw new Error('"stores" must be an object');
  }
  const out = {};
  for (const name of Object.values(STORES)) {
    const records = backup.stores?.[name] ?? [];
    if (!Array.isArray(records)) throw new Error(`Store "${name}" must be an array`);
    const bad = records.findIndex((r) => !r || typeof r !== 'object' || typeof r.id !== 'string' || !r.id);
    if (bad >= 0) throw new Error(`Store "${name}", record ${bad + 1}: every record needs a non-empty string id`);
    out[name] = records;
  }
  return out;
}

/**
 * Restore a backup. Records are added or overwritten by id; nothing else is deleted.
 * The whole file is validated first and written in ONE transaction: if anything fails,
 * nothing is written.
 * @returns {Promise<Record<string, number>>} records written per store
 */
export async function importBackup(backup) {
  const stores = validateBackup(backup);
  const names = Object.keys(stores);
  const db = await openDb();
  await new Promise((resolve, reject) => {
    const tx = db.transaction(names, 'readwrite');
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
    tx.onabort = () => reject(tx.error ?? new Error('Restore aborted; nothing was written'));
    try {
      for (const name of names) {
        const store = tx.objectStore(name);
        for (const r of stores[name]) store.put(r);
      }
    } catch (err) {
      // e.g. a record that cannot be cloned: roll back everything
      try {
        tx.abort();
      } catch {
        /* already aborted */
      }
      reject(err);
    }
  });
  return Object.fromEntries(names.map((n) => [n, stores[n].length]));
}
