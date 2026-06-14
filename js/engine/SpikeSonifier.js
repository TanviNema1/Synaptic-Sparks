/**
 * ═══════════════════════════════════════════════════════
 * SpikeSonifier.js — Web Audio API spike sonification
 * ═══════════════════════════════════════════════════════
 *
 * Maps spike rate to short sine-wave beeps.
 * Frequency increases with spike count.
 */

export class SpikeSonifier {
  constructor() {
    this.enabled = false;
    this.ctx = null;
    this.count = 0;
    this.last = 0;
  }

  /** Create AudioContext (must be called from user gesture). */
  init() {
    this.ctx = new (window.AudioContext || window.webkitAudioContext)();
  }

  /** Accumulate spike count. */
  add(n) {
    this.count += n;
  }

  /** Trigger a beep if enough spikes have accumulated. */
  tick() {
    if (!this.enabled || !this.ctx || this.count === 0) {
      this.count = 0;
      return;
    }

    const now = performance.now();
    if (now - this.last < 80) return;  // min 80 ms between beeps
    this.last = now;

    const freq = Math.min(2500, Math.max(300, 300 + this.count * 3));
    this.count = 0;

    const osc = this.ctx.createOscillator();
    const gain = this.ctx.createGain();
    osc.connect(gain);
    gain.connect(this.ctx.destination);
    osc.frequency.value = freq;
    osc.type = 'sine';
    gain.gain.setValueAtTime(.08, this.ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(.001, this.ctx.currentTime + .035);
    osc.start(this.ctx.currentTime);
    osc.stop(this.ctx.currentTime + .035);
  }
}
