/**
 * ═══════════════════════════════════════════════════════
 * canvasUtils.js — Shared canvas rendering utilities
 * ═══════════════════════════════════════════════════════
 *
 * Provides cached context access, offscreen canvas pooling,
 * and the core renderGrid function for 64×64 heatmaps.
 */

import { W, H, N } from '../config.js';

// ── Canvas context cache (avoid getContext overhead) ──
const _ctxCache = new WeakMap();

export function getCtx(canvas) {
  if (!_ctxCache.has(canvas)) {
    _ctxCache.set(canvas, canvas.getContext('2d'));
  }
  return _ctxCache.get(canvas);
}

// ── Grid offscreen cache (one per canvas element) ──
const _gridCache = new WeakMap();

function _getGridCache(canvas) {
  if (!_gridCache.has(canvas)) {
    const oc = document.createElement('canvas');
    oc.width = W;
    oc.height = H;
    const octx = oc.getContext('2d');
    const img = octx.createImageData(W, H);
    _gridCache.set(canvas, { oc, octx, img });
  }
  return _gridCache.get(canvas);
}

/** Resize canvas to match its CSS layout size. */
export function fitCanvas(c) {
  const r = c.getBoundingClientRect();
  const w = Math.max(1, r.width | 0);
  const h = Math.max(1, r.height | 0);
  if (c.width !== w || c.height !== h) {
    c.width = w;
    c.height = h;
  }
}

/**
 * Render a 64×64 data array to a canvas with a colour LUT,
 * scaled up with crisp nearest-neighbour interpolation.
 *
 * @param {HTMLCanvasElement} canvas – target display canvas
 * @param {Float32Array|Float64Array} data – N-element array [0..1]
 * @param {Uint8Array} lut – 256×3 colour look-up table
 * @param {Float32Array} [overlay] – optional additive overlay
 */
export function renderGrid(canvas, data, lut, overlay) {
  fitCanvas(canvas);
  const ctx = getCtx(canvas);
  const gc = _getGridCache(canvas);
  const d = gc.img.data;

  if (overlay) {
    for (let i = 0; i < N; i++) {
      const li = (Math.min(1, Math.max(0, data[i]) + overlay[i]) * 255) | 0;
      d[i * 4]     = lut[li * 3];
      d[i * 4 + 1] = lut[li * 3 + 1];
      d[i * 4 + 2] = lut[li * 3 + 2];
      d[i * 4 + 3] = 255;
    }
  } else {
    for (let i = 0; i < N; i++) {
      const li = (Math.max(0, Math.min(1, data[i])) * 255) | 0;
      d[i * 4]     = lut[li * 3];
      d[i * 4 + 1] = lut[li * 3 + 1];
      d[i * 4 + 2] = lut[li * 3 + 2];
      d[i * 4 + 3] = 255;
    }
  }

  gc.octx.putImageData(gc.img, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(gc.oc, 0, 0, canvas.width, canvas.height);
}
