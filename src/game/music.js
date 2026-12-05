import { GameAudio } from './audio.js';

// Original eight-bar arcade loop, synthesized locally at a steady 112 BPM.
const MELODY = [
  72, 76, 79, 76, 74, 76, 79, 0,
  69, 72, 76, 72, 71, 72, 76, 0,
  65, 69, 72, 69, 67, 69, 72, 74,
  67, 71, 74, 79, 77, 74, 71, 0,
  72, 0, 79, 81, 79, 76, 74, 76,
  69, 0, 76, 79, 76, 72, 71, 72,
  65, 69, 72, 76, 74, 72, 69, 0,
  67, 71, 74, 71, 74, 79, 71, 0,
];
const BASS = [48, 45, 41, 43, 48, 45, 41, 43];
const hz = (midi) => 440 * 2 ** ((midi - 69) / 12);
const EIGHTH = 60 / 112 / 2;

export class GameMusic extends GameAudio {
  constructor(enabled = true) {
    super(enabled);
    this.timer = null;
    this.note = 0;
    this.nextTime = null;
  }

  start() {
    if (!this.enabled || this.timer !== null) return;
    this.unlock();
    if (!this.context) return;
    this.nextTime = null;
    this.schedule();
    this.timer = setInterval(() => this.schedule(), 100);
  }

  schedule() {
    const ctx = this.context;
    if (!ctx || ctx.state !== 'running') return;
    // Never replay a backlog after the browser stalls or suspends audio.
    if (this.nextTime === null || this.nextTime < ctx.currentTime) this.nextTime = ctx.currentTime + 0.03;
    while (this.nextTime < ctx.currentTime + 0.25) {
      const pitch = MELODY[this.note];
      if (pitch) this.tone(hz(pitch), hz(pitch), EIGHTH * 0.75, 0.025, this.nextTime, 'triangle');
      if (this.note % 2 === 0) {
        const bass = hz(BASS[Math.floor(this.note / 8)] + (this.note % 4 === 2 ? 12 : 0));
        this.tone(bass, bass, EIGHTH * 1.5, 0.035, this.nextTime);
      }
      this.note = (this.note + 1) % MELODY.length;
      this.nextTime += EIGHTH;
    }
  }

  stop() {
    clearInterval(this.timer);
    this.timer = null;
    this.nextTime = null;
    this.silence();
  }

  setEnabled(enabled) {
    this.enabled = enabled;
    if (!enabled) this.stop();
  }

  dispose() {
    this.stop();
    super.dispose();
  }
}
