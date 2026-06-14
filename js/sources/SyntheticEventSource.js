/**
 * ═══════════════════════════════════════════════════════
 * SyntheticEventSource.js — MNIST-like digit patterns
 * ═══════════════════════════════════════════════════════
 *
 * Pre-computes simple digit shapes and cycles through them,
 * producing events from temporal transitions between digits.
 */

import { W, H, N } from '../config.js';

export class SyntheticEventSource {
  constructor() {
    this.prev = new Float32Array(N);
    this.t0 = performance.now() / 1000;
    this.digits = this._precompute();
  }

  /** Pre-compute 5 digit-like patterns. */
  _precompute() {
    const ds = [];
    const cx = W / 2, cy = H / 2;
    const r = Math.min(W, H) / 4 | 0;

    const make = (fn) => {
      const f = new Float32Array(N);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          f[y * W + x] = fn(x, y);
        }
      }
      return f;
    };

    // 0: circle
    ds.push(make((x, y) => {
      const d = Math.sqrt((x - cx) ** 2 + (y - cy) ** 2);
      return Math.max(0, 1 - Math.abs(d - r) / 2.5);
    }));

    // 1: vertical line
    ds.push(make((x, y) =>
      (Math.abs(x - cx) < 2 && Math.abs(y - cy) < r) ? 1 : 0
    ));

    // 2: S-shape
    ds.push(make((x, y) => {
      if ((y === cy - r || y === cy || y === cy + r) && x >= cx - r && x <= cx + r) return 1;
      if (x === cx + r - 1 && y >= cy - r && y <= cy) return 1;
      if (x === cx - r && y >= cy && y <= cy + r) return 1;
      return 0;
    }));

    // 3: E-shape
    ds.push(make((x, y) => {
      if ((y === cy - r || y === cy || y === cy + r) && x >= cx - r && x <= cx + r) return 1;
      if (x === cx + r - 1 && y >= cy - r && y <= cy + r) return 1;
      return 0;
    }));

    // 4: two circles
    ds.push(make((x, y) => {
      const d1 = Math.sqrt((x - cx) ** 2 + (y - cy + r / 2) ** 2);
      const d2 = Math.sqrt((x - cx) ** 2 + (y - cy - r / 2) ** 2);
      return Math.min(1,
        Math.max(0, 1 - Math.abs(d1 - r * .5) / 2.5) +
        Math.max(0, 1 - Math.abs(d2 - r * .5) / 2.5)
      );
    }));

    return ds;
  }

  /** Generate one frame of scrolling digit events. */
  generate() {
    const t = performance.now() / 1000 - this.t0;
    const idx = ((t / 2) | 0) % this.digits.length;
    const src = this.digits[idx];
    const frame = new Float32Array(N);

    // Gentle scroll motion
    const sx = Math.round(3 * Math.sin(t));
    const sy = Math.round(3 * Math.cos(t * .7));
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const ox = (x - sx + W) % W;
        const oy = (y - sy + H) % H;
        frame[y * W + x] = src[oy * W + ox];
      }
    }

    // Temporal contrast
    const evts = [];
    const ts = performance.now() / 1000;
    for (let i = 0; i < N; i++) {
      const d = frame[i] - this.prev[i];
      if (Math.abs(d) > .04) {
        evts.push(i % W, (i / W) | 0, d > 0 ? 1 : -1, ts);
      }
    }
    this.prev.set(frame);

    return { events: evts, frame };
  }
}
