import { test } from 'node:test';
import assert from 'node:assert/strict';
import { validateBackup, BACKUP_FORMAT } from '../src/storage/db.js';
import { duration } from '../src/ui/views/history.js';

const backup = (stores) => ({ format: BACKUP_FORMAT, version: 1, stores });

test('backup validation checks EVERY store before anything is written', () => {
  const ok = validateBackup(backup({ models: [{ id: 'm1' }], experiments: [{ id: 'x1' }] }));
  assert.deepEqual(ok, { checkpoints: [], models: [{ id: 'm1' }], experiments: [{ id: 'x1' }] });
  // A bad LATER store must fail the whole file (models alone would be valid).
  assert.throws(() => validateBackup(backup({ models: [{ id: 'm1' }], experiments: [{ id: 'x1' }, { id: 7 }] })), /experiments", record 2/);
  assert.throws(() => validateBackup(backup({ checkpoints: 'nope' })), /must be an array/);
  assert.throws(() => validateBackup(backup({ models: [null] })), /record 1/);
  assert.throws(() => validateBackup(backup({ models: [{ id: '' }] })), /non-empty/);
  assert.throws(() => validateBackup(backup([])), /"stores" must be an object/);
  assert.throws(() => validateBackup({ format: 'other' }), /Not a Nano AI Lab backup/);
});

test('history duration: measured run time wins over identical timestamps', () => {
  // A compression record saved before the fix: start == finish, real run time in results.
  assert.equal(duration({ kind: 'compression', createdAt: 5000, finishedAt: 5000, results: { elapsedMs: 2500 } }), '2.5 s');
  assert.equal(duration({ kind: 'benchmark', createdAt: 1000, finishedAt: 4000 }), '3.0 s');
  assert.equal(duration({ kind: 'benchmark', createdAt: 1000, finishedAt: 1000 }), '—');
  assert.equal(duration({ kind: 'training', createdAt: 1000 }), '—');
});
