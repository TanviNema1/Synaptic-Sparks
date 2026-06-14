/**
 * ═══════════════════════════════════════════════════════
 * ParticleSystem.js — Ring-buffer particle effect
 * ═══════════════════════════════════════════════════════
 *
 * Pre-allocates typed arrays for zero-GC-pressure updates.
 * Particles drift outward from spike locations with drag.
 */

import { MAX_PARTICLES } from '../config.js';

export class ParticleSystem {
  constructor() {
    this.cap = MAX_PARTICLES;
    this.px      = new Float32Array(this.cap);
    this.py      = new Float32Array(this.cap);
    this.vx      = new Float32Array(this.cap);
    this.vy      = new Float32Array(this.cap);
    this.life    = new Float32Array(this.cap);
    this.maxLife = new Float32Array(this.cap);
    this.head = 0;
  }

  /**
   * Spawn 2 particles per spike coordinate.
   * @param {Array<[number, number]>} coords – [[x, y], ...]
   */
  spawn(coords) {
    for (const [sx, sy] of coords) {
      for (let p = 0; p < 2; p++) {
        const i = this.head++ % this.cap;
        this.px[i] = sx;
        this.py[i] = sy;
        const a = Math.random() * Math.PI * 2;
        const s = 1 + Math.random() * 4;
        this.vx[i] = Math.cos(a) * s;
        this.vy[i] = Math.sin(a) * s;
        const l = .4 + Math.random() * .8;
        this.life[i] = l;
        this.maxLife[i] = l;
      }
    }
  }

  /** Advance all alive particles by dt seconds. */
  update(dt) {
    for (let i = 0; i < this.cap; i++) {
      if (this.life[i] <= 0) continue;
      this.px[i] += this.vx[i] * dt;
      this.py[i] += this.vy[i] * dt;
      this.vx[i] *= .96;  // drag
      this.vy[i] *= .96;
      this.life[i] -= dt;
    }
  }
}
