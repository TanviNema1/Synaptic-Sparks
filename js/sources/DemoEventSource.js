/**
 * ═══════════════════════════════════════════════════════
 * DemoEventSource.js — Synthetic demo pattern generator
 * ═══════════════════════════════════════════════════════
 *
 * Cycles through five visual patterns that showcase the
 * temporal-contrast detection of neuromorphic processing:
 *
 *   0 – Rotating bar
 *   1 – Orbiting dot cluster
 *   2 – Expanding concentric rings
 *   3 – Random flash bursts
 *   4 – Diagonal sine wave
 */

import { W, H, N } from '../config.js';

export class DemoEventSource {
  constructor() {
    this.prev = new Float32Array(N);
    this.t0 = performance.now() / 1000;
  }

  /** Generate one frame of events + frame data. */
  generate() {
    const t = performance.now() / 1000 - this.t0;
    const frame = new Float32Array(N);
    const dur = 5;
    const pid = ((t / dur) | 0) % 5;
    const lt = t % dur;
    const cx = W / 2, cy = H / 2;

    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        const dx = x - cx, dy = y - cy;

        if (pid === 0) {
          // ── Rotating bar ──
          const a = lt * 1.5;
          const cdx = Math.cos(a), cdy = Math.sin(a);
          const proj = dx * cdx + dy * cdy;
          const perp = Math.abs(-dx * cdy + dy * cdx);
          frame[i] = (Math.abs(proj) < W * .4 && perp < 2) ? 1 : 0;

        } else if (pid === 1) {
          // ── Orbiting dot ──
          const ox = 18 * Math.cos(lt * 2.5);
          const oy = 18 * Math.sin(lt * 2.5);
          const d2 = (dx - ox) ** 2 + (dy - oy) ** 2;
          frame[i] = Math.min(1, Math.exp(-d2 / 12));

        } else if (pid === 2) {
          // ── Expanding concentric rings ──
          const dist = Math.sqrt(dx * dx + dy * dy);
          let v = 0;
          for (let r = 0; r < 3; r++) {
            const rad = ((lt * 12) + r * 10) % 35;
            v += Math.exp(-((dist - rad) ** 2) / 3);
          }
          frame[i] = Math.min(1, v);

        } else if (pid === 3) {
          // ── Random flash bursts ──
          const seed = (lt * 10 | 0) % 100000;
          const fx = (Math.sin(seed * 1.23) * 0.5 + 0.5) * (W - 16) + 8;
          const fy = (Math.cos(seed * 4.56) * 0.5 + 0.5) * (H - 16) + 8;
          const d2 = (x - fx) ** 2 + (y - fy) ** 2;
          frame[i] = Math.min(1, Math.exp(-d2 / 18));

        } else {
          // ── Diagonal sine wave ──
          frame[i] = 0.5 + 0.5 * Math.sin((x + y) * .25 + lt * 4);
        }
      }
    }

    const events = this._diff(frame, t);
    return { events, frame };
  }

  /**
   * Temporal-contrast detection: compare current frame to previous
   * and emit events for pixels that changed beyond threshold.
   * Returns a flat array: [x, y, polarity, timestamp, ...]
   */
  _diff(frame, ts) {
    const evts = [];
    for (let i = 0; i < N; i++) {
      const d = frame[i] - this.prev[i];
      if (Math.abs(d) > .04) {
        evts.push(i % W, (i / W) | 0, d > 0 ? 1 : -1, ts);
      }
    }
    this.prev.set(frame);
    return evts;
  }
}
