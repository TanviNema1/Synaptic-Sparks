/**
 * ═══════════════════════════════════════════════════════
 * config.js — Global constants & pre-computed LUTs
 * ═══════════════════════════════════════════════════════
 */

// ── Grid & Simulation ──
export const W = 64;
export const H = 64;
export const N = W * H;
export const TARGET_FPS = 60;

// ── Energy Model (picojoules) ──
export const E_MAC = 4.6;    // pJ per MAC (45nm CMOS)
export const E_SYN = 0.02;   // pJ per synaptic op (Loihi-class)

// ── Buffer Capacities ──
export const MAX_PARTICLES = 2500;
export const MAX_RASTER    = 4000;
export const MAX_3D        = 1500;


// ─────────────────────────────────────────────────────
// Pre-computed Look-Up Tables (256-entry RGB)
// ─────────────────────────────────────────────────────

/** Build a 256×3 Uint8Array LUT from a mapping function (t → [r,g,b]). */
function buildLUT(fn) {
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const c = fn(i / 255);
    lut[i * 3]     = c[0];
    lut[i * 3 + 1] = c[1];
    lut[i * 3 + 2] = c[2];
  }
  return lut;
}

/** Dark → deep-blue → teal → neon-cyan → white */
export const CYAN_LUT = buildLUT(t => {
  if (t < .25) { const f = t / .25; return [8 + 2 * f | 0, 8 + 14 * f | 0, 26 + 44 * f | 0]; }
  if (t < .50) { const f = (t - .25) / .25; return [10 - 10 * f | 0, 22 + 98 * f | 0, 70 + 56 * f | 0]; }
  if (t < .80) { const f = (t - .50) / .30; return [0, 120 + 120 * f | 0, 126 + 129 * f | 0]; }
  const f = (t - .80) / .20; return [255 * f | 0, 240 + 15 * f | 0, 255];
});

/** Dark → purple → magenta → pink */
export const MAG_LUT = buildLUT(t => {
  if (t < .25) { const f = t / .25; return [8 + 24 * f | 0, 8, 26 + 40 * f | 0]; }
  if (t < .50) { const f = (t - .25) / .25; return [32 + 64 * f | 0, 8, 66 + 60 * f | 0]; }
  if (t < .80) { const f = (t - .50) / .30; return [96 + 159 * f | 0, 8, 126 + 103 * f | 0]; }
  const f = (t - .80) / .20; return [255, 8 + 120 * f | 0, 229 + 26 * f | 0];
});

/** Dark → orange → amber (frame-based comparison) */
export const WARM_LUT = buildLUT(t => [t * 255 | 0, t * 140 | 0, t * 40 | 0]);
