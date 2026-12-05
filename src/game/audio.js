// Short synthesized effects; no downloads or audio playback before a user gesture.
export class GameAudio {
  constructor(enabled = true) {
    this.enabled = enabled;
    this.context = null;
    this.voices = new Set();
    this.lastPlayed = new Map();
  }

  unlock() {
    if (!this.enabled) return;
    try {
      const AudioContext = globalThis.AudioContext ?? globalThis.webkitAudioContext;
      if (!AudioContext) return;
      this.context ??= new AudioContext();
      if (this.context.state === 'suspended') this.context.resume().catch(() => {});
    } catch {
      // Sound is optional; unsupported or blocked audio must not interrupt gameplay.
    }
  }

  setEnabled(enabled) {
    this.enabled = enabled;
    if (enabled) this.unlock();
    else this.silence();
  }

  play(effect) {
    const ctx = this.context;
    if (!this.enabled || !ctx || ctx.state !== 'running') return;
    const now = ctx.currentTime;
    // Rate-limit in real time so accelerated AI play doesn't flood the speakers.
    const cooldown = effect === 'flap' ? 0.12 : 0.18;
    if (now - (this.lastPlayed.get(effect) ?? -Infinity) < cooldown) return;
    this.lastPlayed.set(effect, now);
    if (effect === 'flap') this.tone(380, 720, 0.07, 0.045, now);
    else if (effect === 'score') {
      this.tone(880, 880, 0.09, 0.07, now);
      this.tone(1320, 1320, 0.12, 0.06, now + 0.08);
    } else if (effect === 'crash') this.tone(180, 45, 0.24, 0.10, now, 'triangle');
    else if (effect === 'complete') {
      [660, 880, 1320].forEach((hz, i) => this.tone(hz, hz, 0.14, 0.06, now + i * 0.1));
    }
  }

  tone(from, to, duration, volume, start, type = 'sine') {
    const oscillator = this.context.createOscillator();
    const gain = this.context.createGain();
    oscillator.type = type;
    oscillator.frequency.setValueAtTime(from, start);
    oscillator.frequency.exponentialRampToValueAtTime(to, start + duration);
    gain.gain.setValueAtTime(0, start);
    gain.gain.linearRampToValueAtTime(volume, start + 0.008);
    gain.gain.exponentialRampToValueAtTime(0.0001, start + duration);
    oscillator.connect(gain);
    gain.connect(this.context.destination);
    this.voices.add(oscillator);
    oscillator.onended = () => {
      oscillator.disconnect();
      gain.disconnect();
      this.voices.delete(oscillator);
    };
    oscillator.start(start);
    oscillator.stop(start + duration + 0.01);
  }

  silence() {
    for (const voice of this.voices) voice.stop();
    this.voices.clear();
    this.lastPlayed.clear();
  }

  dispose() {
    this.silence();
    this.context?.close().catch(() => {});
    this.context = null;
  }
}
