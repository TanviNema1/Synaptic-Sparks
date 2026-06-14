/**
 * ═══════════════════════════════════════════════════════
 * renderParticles.js — Glowing particle renderer
 * ═══════════════════════════════════════════════════════
 *
 * Renders particles with additive blending (glow halo + core)
 * over a subtle grid background.
 */

import { W, H } from '../config.js';
import { fitCanvas, getCtx } from './canvasUtils.js';

// Pre-build alpha-indexed colour strings (64 levels)
const _glowColors = new Array(64);
const _coreColors = new Array(64);
for (let i = 0; i < 64; i++) {
  const a = i / 63;
  _glowColors[i] = `rgba(0,240,255,${(a * .15).toFixed(3)})`;
  _coreColors[i] = `rgba(0,240,255,${(a * .7).toFixed(3)})`;
}

/**
 * Render a ParticleSystem onto a canvas.
 * @param {HTMLCanvasElement} canvas
 * @param {ParticleSystem} ps
 */
export function renderParticles(canvas, ps) {
  fitCanvas(canvas);
  const ctx = getCtx(canvas);
  const cw = canvas.width, ch = canvas.height;
  const sx = cw / W, sy = ch / H;

  ctx.fillStyle = '#08081a';
  ctx.fillRect(0, 0, cw, ch);

  // Subtle grid
  ctx.strokeStyle = 'rgba(0,240,255,.03)';
  ctx.lineWidth = .5;
  ctx.beginPath();
  for (let x = 0; x < W; x += 8) { ctx.moveTo(x * sx, 0); ctx.lineTo(x * sx, ch); }
  for (let y = 0; y < H; y += 8) { ctx.moveTo(0, y * sy); ctx.lineTo(cw, y * sy); }
  ctx.stroke();

  // Additive-blend particles
  ctx.globalCompositeOperation = 'lighter';
  for (let i = 0; i < ps.cap; i++) {
    if (ps.life[i] <= 0) continue;
    const alpha = ps.life[i] / ps.maxLife[i];
    if (alpha <= 0) continue;
    const ai = (alpha * 63) | 0;
    const sz = 2 + alpha * 4;
    const px = ps.px[i] * sx, py = ps.py[i] * sy;

    // Glow halo
    ctx.fillStyle = _glowColors[ai];
    ctx.beginPath();
    ctx.arc(px, py, sz * 2.5, 0, 6.2832);
    ctx.fill();

    // Bright core
    ctx.fillStyle = _coreColors[ai];
    ctx.beginPath();
    ctx.arc(px, py, sz, 0, 6.2832);
    ctx.fill();
  }
  ctx.globalCompositeOperation = 'source-over';
}
