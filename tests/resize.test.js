import { test } from 'node:test';
import assert from 'node:assert/strict';
import { observeWidth } from '../src/ui/charts/resize.js';

// observeWidth() uses three browser globals. These fakes let a test trigger resize
// notifications and animation frames by hand.
function installFakes() {
  const saved = {
    ResizeObserver: globalThis.ResizeObserver,
    requestAnimationFrame: globalThis.requestAnimationFrame,
    cancelAnimationFrame: globalThis.cancelAnimationFrame,
  };
  const observers = [];
  const frames = new Map();
  let nextId = 1;
  globalThis.ResizeObserver = class {
    constructor(cb) {
      this.cb = cb;
      this.targets = [];
      this.disconnected = false;
      observers.push(this);
    }
    observe(t) {
      this.targets.push(t);
    }
    disconnect() {
      this.disconnected = true;
    }
  };
  globalThis.requestAnimationFrame = (fn) => {
    const id = nextId++;
    frames.set(id, fn);
    return id;
  };
  globalThis.cancelAnimationFrame = (id) => {
    frames.delete(id);
  };
  return {
    observers,
    pending: () => frames.size,
    /** Run every pending frame, as the browser would before the next paint. */
    flush() {
      const due = [...frames.values()];
      frames.clear();
      for (const fn of due) fn(123.4); // browsers pass a timestamp
    },
    /** Deliver a resize notification, unless the observer was disconnected. */
    notify(ro = observers.at(-1)) {
      if (!ro.disconnected) ro.cb([]);
    },
    restore() {
      Object.assign(globalThis, saved);
      for (const k of Object.keys(saved)) if (saved[k] === undefined) delete globalThis[k];
    },
  };
}

function setup(width = 600) {
  const fx = installFakes();
  const box = { clientWidth: width, clientHeight: 300 };
  const calls = [];
  const stop = observeWidth(box, (...args) => calls.push({ args, width: box.clientWidth }));
  return { fx, box, calls, stop, ro: fx.observers[0] };
}

test('observeWidth: a width change re-renders once, on the next frame, with no arguments', (t) => {
  const { fx, box, calls, ro } = setup();
  t.after(fx.restore);
  assert.deepEqual(ro.targets, [box], 'observes the container');
  box.clientWidth = 480;
  fx.notify();
  assert.equal(calls.length, 0, 'never renders inside the observer callback');
  assert.equal(fx.pending(), 1);
  fx.flush();
  assert.deepEqual(calls, [{ args: [], width: 480 }], 'one render, without the frame timestamp');
});

test('observeWidth: height-only changes and the initial notification are ignored', (t) => {
  const { fx, box, calls } = setup();
  t.after(fx.restore);
  fx.notify(); // browsers notify once when observation starts; the width has not changed
  box.clientHeight = 900; // e.g. the chart grew taller while rendering
  fx.notify();
  assert.equal(fx.pending(), 0);
  fx.flush();
  assert.equal(calls.length, 0);
});

test('observeWidth: several changes before a frame collapse into one render at the last width', (t) => {
  const { fx, box, calls } = setup();
  t.after(fx.restore);
  for (const w of [500, 420, 700]) {
    box.clientWidth = w;
    fx.notify();
  }
  assert.equal(fx.pending(), 1, 'earlier frames were cancelled');
  fx.flush();
  assert.deepEqual(calls.map((c) => c.width), [700]);
  box.clientWidth = 700;
  fx.notify();
  assert.equal(fx.pending(), 0, '700 is the width already rendered');
  // An earlier width is still a change relative to the last one.
  box.clientWidth = 500;
  fx.notify();
  fx.flush();
  assert.deepEqual(calls.map((c) => c.width), [700, 500]);
});

test('observeWidth: cleanup cancels a pending render and disconnects', (t) => {
  const { fx, box, calls, stop, ro } = setup();
  t.after(fx.restore);
  box.clientWidth = 300;
  fx.notify();
  assert.equal(fx.pending(), 1);
  stop();
  assert.equal(fx.pending(), 0, 'the scheduled render was cancelled');
  assert.equal(ro.disconnected, true);
  box.clientWidth = 200;
  fx.notify(ro); // a disconnected observer gets no more notifications
  fx.flush();
  assert.equal(calls.length, 0, 'nothing renders after cleanup');
  stop(); // calling cleanup twice is harmless
});

test('observeWidth: without ResizeObserver it does nothing and cleanup is safe', (t) => {
  const fx = installFakes();
  t.after(fx.restore);
  delete globalThis.ResizeObserver;
  const calls = [];
  const stop = observeWidth({ clientWidth: 100 }, () => calls.push(1));
  assert.equal(typeof stop, 'function');
  stop();
  assert.equal(calls.length, 0);
});
