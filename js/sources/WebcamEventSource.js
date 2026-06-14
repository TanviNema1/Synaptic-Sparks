/**
 * ═══════════════════════════════════════════════════════
 * WebcamEventSource.js — Live webcam DVS emulation
 * ═══════════════════════════════════════════════════════
 *
 * Captures frames from the browser's getUserMedia API,
 * downscales to the neuron grid, and detects per-pixel
 * brightness changes to produce a DVS-style event stream.
 */

import { W, H, N } from '../config.js';

export class WebcamEventSource {
  constructor() {
    this.prev = null;
    this.active = false;
    this.frame = new Float32Array(N);

    // Offscreen video + canvas for capture
    this.video = document.createElement('video');
    this.video.muted = true;
    this.video.playsInline = true;
    this.oc = document.createElement('canvas');
    this.oc.width = W;
    this.oc.height = H;
    this.octx = this.oc.getContext('2d', { willReadFrequently: true });
  }

  /** Request camera access. Returns true on success. */
  async start() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 320, height: 240 },
      });
      this.video.srcObject = stream;
      await this.video.play();
      this.active = true;
      return true;
    } catch (e) {
      console.warn('Webcam unavailable:', e);
      return false;
    }
  }

  /** Release camera resources. */
  stop() {
    if (this.video.srcObject) {
      this.video.srcObject.getTracks().forEach(t => t.stop());
    }
    this.active = false;
  }

  /** Generate one frame of events + greyscale frame data. */
  generate() {
    if (!this.active) return { events: [], frame: this.frame };

    // Draw video to offscreen canvas at grid resolution
    this.octx.drawImage(this.video, 0, 0, W, H);
    const px = this.octx.getImageData(0, 0, W, H).data;

    // Convert to greyscale
    for (let i = 0; i < N; i++) {
      this.frame[i] = (px[i * 4] * .299 + px[i * 4 + 1] * .587 + px[i * 4 + 2] * .114) / 255;
    }

    // Temporal contrast detection
    const evts = [];
    if (this.prev) {
      const ts = performance.now() / 1000;
      for (let i = 0; i < N; i++) {
        const d = this.frame[i] - this.prev[i];
        if (Math.abs(d) > .08) {
          evts.push(i % W, (i / W) | 0, d > 0 ? 1 : -1, ts);
        }
      }
    }

    if (!this.prev) this.prev = new Float32Array(N);
    this.prev.set(this.frame);
    return { events: evts, frame: this.frame };
  }
}
