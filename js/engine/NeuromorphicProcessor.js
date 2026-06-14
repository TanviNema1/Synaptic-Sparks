/**
 * ═══════════════════════════════════════════════════════
 * NeuromorphicProcessor.js — LIF + STDP + Homeostatic
 * ═══════════════════════════════════════════════════════
 *
 * Implements:
 *   · LIF  – Leaky Integrate-and-Fire neuron model
 *   · STDP – Spike-Timing-Dependent Plasticity (trace-based)
 *   · Homeostatic plasticity — auto-adjusts per-neuron thresholds
 *   · Refractory periods — neurons are silenced after spiking
 *
 * All heavy arrays use typed arrays for performance.
 */

import { W, H, N } from '../config.js';

export class NeuromorphicProcessor {
  constructor() {
    // ── State arrays ──
    this.membrane   = new Float64Array(N);
    this.weights    = new Float64Array(N);
    this.thresholds = new Float64Array(N);
    this.refractory = new Int32Array(N);
    this.preTrace   = new Float64Array(N);
    this.postTrace  = new Float64Array(N);
    this.firingRate = new Float64Array(N);
    this.spikes     = new Uint8Array(N);
    this.spikeCount = 0;
    this.totalSpikes = 0;

    // ── Tunable parameters ──
    this.baseThr    = 0.8;
    this.decay      = 0.95;
    this.refPeriod  = 5;
    this.stdpLR     = 0.01;
    this.traceDecay = 0.92;
    this.homeoLR    = 0.001;
    this.targetRate = 0.05;
    this.rateSm     = 0.995;
    this.homeoEnabled = true;

    // ── Ripples for weight-matrix visualisation ──
    this.ripples = []; // { cx, cy, t0 }

    this.reset();
  }

  /** Reset all processor state to initial conditions. */
  reset() {
    this.membrane.fill(0);
    this.refractory.fill(0);
    this.preTrace.fill(0);
    this.postTrace.fill(0);
    this.firingRate.fill(0);
    this.spikes.fill(0);
    this.totalSpikes = 0;
    this.ripples.length = 0;
    for (let i = 0; i < N; i++) {
      this.weights[i] = .3 + Math.random() * .4;
      this.thresholds[i] = this.baseThr;
    }
  }

  /**
   * Process a flat events array [x, y, polarity, timestamp, ...].
   * Returns spike count for this step.
   */
  process(evts) {
    const m = this.membrane, w = this.weights, th = this.thresholds;
    const ref = this.refractory;
    const pre = this.preTrace, post = this.postTrace;
    const fr = this.firingRate, sp = this.spikes;
    const dc = this.decay, td = this.traceDecay, lr = this.stdpLR;

    // 1. Leak + pre-trace decay
    for (let i = 0; i < N; i++) {
      m[i] *= dc;
      pre[i] *= td;
    }

    // 2. Integrate incoming events
    const inp = new Float64Array(N);
    const preAct = new Float64Array(N);
    for (let e = 0; e < evts.length; e += 4) {
      const x = evts[e] | 0, y = evts[e + 1] | 0, p = evts[e + 2];
      if (x >= 0 && x < W && y >= 0 && y < H) {
        const idx = y * W + x;
        inp[idx] += p;
        preAct[idx] += Math.abs(p);
      }
    }
    for (let i = 0; i < N; i++) {
      m[i] += inp[i] * w[i] * .15;
      pre[i] += preAct[i];
    }

    // 3. Refractory mask
    for (let i = 0; i < N; i++) {
      if (ref[i] > 0) { m[i] = 0; ref[i]--; }
    }

    // 4. Spike detection + STDP weight update
    let sc = 0;
    const now = performance.now() / 1000;
    let ripX = -1, ripY = -1, maxDW = 0;

    for (let i = 0; i < N; i++) {
      if (m[i] >= th[i]) {
        sp[i] = 1;
        m[i] = 0;
        ref[i] = this.refPeriod;
        sc++;

        // STDP: potentiation & depression
        post[i] = post[i] * td + 1;
        const dw = lr * pre[i] - lr * .15 * post[i] * pre[i];
        w[i] = Math.max(0, Math.min(1, w[i] + dw));

        if (Math.abs(dw) > maxDW) {
          maxDW = Math.abs(dw);
          ripX = i % W;
          ripY = (i / W) | 0;
        }
      } else {
        sp[i] = 0;
        post[i] *= td;
      }
    }

    // Record ripple for weight visualisation
    if (maxDW > .003) {
      this.ripples.push({ cx: ripX, cy: ripY, t0: now });
    }
    if (this.ripples.length > 8) {
      this.ripples.splice(0, this.ripples.length - 8);
    }

    // 5. Homeostatic plasticity
    if (this.homeoEnabled) {
      const sm = this.rateSm, hlr = this.homeoLR, tr = this.targetRate;
      for (let i = 0; i < N; i++) {
        fr[i] = fr[i] * sm + (1 - sm) * sp[i];
        th[i] += hlr * (fr[i] - tr);
        if (th[i] < .3) th[i] = .3;
        if (th[i] > 2) th[i] = 2;
      }
    }

    this.spikeCount = sc;
    this.totalSpikes += sc;
    return sc;
  }

  /**
   * Compute ripple overlay (Float32Array) for weight-matrix animation.
   * Returns null if no active ripples.
   */
  getRipple() {
    if (!this.ripples.length) return null;

    const ov = new Float32Array(N);
    const now = performance.now() / 1000;
    const alive = [];

    for (const r of this.ripples) {
      const dt = now - r.t0;
      if (dt > 1.5) continue;
      alive.push(r);

      const rad = dt * 20;
      const amp = ((1 - dt / 1.5) ** 2) * .25;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const d = Math.sqrt((x - r.cx) ** 2 + (y - r.cy) ** 2);
          ov[y * W + x] += Math.exp(-((d - rad) ** 2) / 6) * amp;
        }
      }
    }

    this.ripples = alive;
    return ov;
  }
}
