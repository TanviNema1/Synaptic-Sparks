#!/usr/bin/env python3
"""
╔═══════════════════════════════════════════════════════════════════════╗
║                                                                       ║
║       ⚡  N E U R O M O R P H I C   S T U D I O   v1.0  ⚡          ║
║       ─────────────────────────────────────────────────────            ║
║       Event-Driven Neuromorphic Processing  ·  POC                    ║
║                                                                       ║
╠═══════════════════════════════════════════════════════════════════════╣
║                                                                       ║
║  A production-grade, real-time neuromorphic computing workstation      ║
║  featuring cyberpunk aesthetics and comprehensive visualizations.      ║
║                                                                       ║
║  FEATURES:                                                            ║
║   · LIF (Leaky Integrate-and-Fire) neuron simulation                  ║
║   · STDP (Spike-Timing-Dependent Plasticity) learning                 ║
║   · Homeostatic plasticity & refractory periods                       ║
║   · Real-time heatmap, weight matrix, particles, raster plot          ║
║   · 3D rotatable spike viewer (x, y, t)                               ║
║   · Side-by-side neuromorphic vs frame-based comparison               ║
║   · Audio sonification of spike activity                              ║
║   · Live metrics dashboard with power savings estimation              ║
║                                                                       ║
║  USAGE:                                                               ║
║   python neuromorphic_studio.py --mode demo                           ║
║   python neuromorphic_studio.py --mode webcam                         ║
║   python neuromorphic_studio.py --mode synthetic                      ║
║                                                                       ║
║  REQUIREMENTS:                                                        ║
║   pip install PyQt6 pyqtgraph numpy opencv-python PyOpenGL            ║
║                                                                       ║
╚═══════════════════════════════════════════════════════════════════════╝

Power Savings Calculation:
─────────────────────────
Frame-based:   P_frame = W × H × FPS × E_mac     (every pixel, every frame)
Neuromorphic:  P_neuro = N_events × E_synop       (only changed pixels)
Savings:       (1 − P_neuro / P_frame) × 100%

Where:
  E_mac   = 4.6  pJ   (energy per MAC at 45nm CMOS)
  E_synop = 0.02 pJ   (energy per synaptic op, Loihi-class neuromorphic)

For low-motion scenes, N_events << W×H×FPS, yielding >90% savings.
"""

# ══════════════════════════════════════════════════════════════════════
# SECTION 1: IMPORTS & CONFIGURATION
# ══════════════════════════════════════════════════════════════════════

from __future__ import annotations

import sys
import os
import math
import time
import wave
import tempfile
import argparse
import textwrap
import threading
from collections import deque
from typing import Optional, List, Tuple

import numpy as np

# ── PyQt6 ──
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QSlider, QPushButton, QGroupBox, QGridLayout, QCheckBox,
    QSplitter, QFrame, QSizePolicy,
)
from PyQt6.QtCore import (
    Qt, QTimer, QThread, pyqtSignal, QUrl,
)
from PyQt6.QtGui import (
    QColor, QPainter, QBrush, QPen, QFont, QLinearGradient,
    QRadialGradient, QPalette,
)

# ── pyqtgraph ──
import pyqtgraph as pg

# ── Optional: 3D viewer ──
HAS_3D = False
try:
    import pyqtgraph.opengl as gl
    HAS_3D = True
except Exception:
    pass

# ── Optional: Webcam (OpenCV) ──
HAS_CV2 = False
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    pass

# ── Optional: Audio sonification (Windows winsound) ──
HAS_AUDIO = False
try:
    import winsound  # type: ignore[import]
    HAS_AUDIO = True
except ImportError:
    pass

# ─────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────

GRID_W, GRID_H = 64, 64          # Neuron grid dimensions
TARGET_FPS = 60                    # Target frames per second
TIMER_INTERVAL_MS = 16             # ~60 fps update interval
MAX_PARTICLES = 3000               # Particle ring-buffer capacity
MAX_RASTER_POINTS = 5000           # Max points in raster plot
PARTICLE_SPAWN_PER_SPIKE = 2       # Particles spawned per spike
MAX_3D_SPIKES = 2000               # Max spikes in 3D buffer

# Energy model (picojoules)
E_MAC_PJ = 4.6                    # pJ per MAC (45nm CMOS)
E_SYNOP_PJ = 0.02                 # pJ per synaptic op (Loihi-class)

# Color palette (RGB tuples)
NEON_CYAN = (0, 240, 255)
NEON_MAGENTA = (255, 0, 229)
NEON_GREEN = (0, 255, 136)
NEON_ORANGE = (255, 140, 0)
NEON_BLUE = (68, 136, 255)
NEON_RED = (255, 60, 60)
BG_DARK = "#08081a"

# Configure pyqtgraph defaults
pg.setConfigOptions(
    background=BG_DARK,
    foreground="#00f0ff",
    antialias=True,
    useOpenGL=False,  # We use gl explicitly for 3D
)


# ══════════════════════════════════════════════════════════════════════
# SECTION 2: CYBERPUNK STYLESHEET
# ══════════════════════════════════════════════════════════════════════

CYBERPUNK_STYLESHEET = """
/* ── Global ── */
QMainWindow { background-color: #08081a; }
QWidget {
    background-color: transparent;
    color: #c0d8e8;
    font-family: 'Consolas', 'Cascadia Code', 'Courier New', monospace;
    font-size: 11px;
}

/* ── Group Boxes (glassmorphism panels) ── */
QGroupBox {
    background-color: rgba(12, 14, 36, 200);
    border: 1px solid rgba(0, 240, 255, 0.2);
    border-radius: 6px;
    margin-top: 16px;
    padding: 14px 10px 10px 10px;
    font-weight: bold;
    font-size: 11px;
    color: #00f0ff;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 14px;
    padding: 0 8px;
    color: #00f0ff;
}

/* ── Labels ── */
QLabel { color: #a0b8c8; background: transparent; }

/* ── Buttons ── */
QPushButton {
    background-color: rgba(0, 240, 255, 0.06);
    border: 1px solid rgba(0, 240, 255, 0.35);
    border-radius: 4px;
    color: #00f0ff;
    padding: 6px 16px;
    font-weight: bold;
    font-size: 11px;
    min-height: 24px;
}
QPushButton:hover {
    background-color: rgba(0, 240, 255, 0.18);
    border-color: rgba(0, 240, 255, 0.7);
}
QPushButton:pressed { background-color: rgba(0, 240, 255, 0.3); }
QPushButton:checked {
    background-color: rgba(0, 240, 255, 0.22);
    border-color: #00f0ff;
    color: #ffffff;
}
QPushButton#accentBtn {
    border-color: rgba(255, 0, 229, 0.5);
    color: #ff00e5;
}
QPushButton#accentBtn:hover {
    background-color: rgba(255, 0, 229, 0.15);
    border-color: #ff00e5;
}
QPushButton#dangerBtn {
    border-color: rgba(255, 60, 60, 0.5);
    color: #ff3c3c;
}
QPushButton#dangerBtn:hover {
    background-color: rgba(255, 60, 60, 0.15);
    border-color: #ff3c3c;
}

/* ── Sliders ── */
QSlider::groove:horizontal {
    background: rgba(0, 240, 255, 0.12);
    height: 4px;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: qradialgradient(cx:0.5, cy:0.5, radius:0.5,
        fx:0.5, fy:0.5,
        stop:0 #00f0ff, stop:0.8 #006688, stop:1 transparent);
    width: 16px; height: 16px;
    margin: -6px 0;
    border-radius: 8px;
}
QSlider::sub-page:horizontal {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 rgba(0, 240, 255, 0.5), stop:1 rgba(0, 240, 255, 0.15));
    border-radius: 2px;
}

/* ── Check-boxes ── */
QCheckBox { color: #a0b8c8; spacing: 8px; }
QCheckBox::indicator {
    width: 16px; height: 16px;
    border: 1px solid rgba(0, 240, 255, 0.35);
    border-radius: 3px;
    background-color: rgba(10, 15, 40, 200);
}
QCheckBox::indicator:checked {
    background-color: rgba(0, 240, 255, 0.35);
    border-color: #00f0ff;
}

/* ── Status bar ── */
QStatusBar {
    background-color: rgba(5, 5, 20, 230);
    border-top: 1px solid rgba(0, 240, 255, 0.12);
    color: #00f0ff;
    font-size: 10px;
    padding: 2px 8px;
}

/* ── Tooltips ── */
QToolTip {
    background-color: rgba(10, 15, 40, 245);
    border: 1px solid rgba(0, 240, 255, 0.4);
    color: #c0d8e8;
    padding: 8px;
    border-radius: 4px;
    font-size: 10px;
}

/* ── Splitters ── */
QSplitter::handle { background: rgba(0, 240, 255, 0.08); margin: 1px; }
QSplitter::handle:horizontal { width: 3px; }
QSplitter::handle:vertical   { height: 3px; }
"""


# ══════════════════════════════════════════════════════════════════════
# SECTION 3: UTILITY FUNCTIONS
# ══════════════════════════════════════════════════════════════════════

def create_cyan_lut() -> np.ndarray:
    """Create a dark→deep-blue→teal→neon-cyan→white LUT (256×4 ubyte)."""
    lut = np.zeros((256, 4), dtype=np.ubyte)
    for i in range(256):
        t = i / 255.0
        if t < 0.25:
            f = t / 0.25
            lut[i] = [int(8 + 2 * f), int(8 + 14 * f), int(26 + 44 * f), 255]
        elif t < 0.50:
            f = (t - 0.25) / 0.25
            lut[i] = [int(10 - 10 * f), int(22 + 98 * f), int(70 + 56 * f), 255]
        elif t < 0.80:
            f = (t - 0.50) / 0.30
            lut[i] = [0, int(120 + 120 * f), int(126 + 129 * f), 255]
        else:
            f = (t - 0.80) / 0.20
            lut[i] = [int(255 * f), int(240 + 15 * f), 255, 255]
    return lut


def create_magenta_lut() -> np.ndarray:
    """Create a dark→purple→magenta→pink LUT (256×4 ubyte)."""
    lut = np.zeros((256, 4), dtype=np.ubyte)
    for i in range(256):
        t = i / 255.0
        if t < 0.25:
            f = t / 0.25
            lut[i] = [int(8 + 24 * f), 8, int(26 + 40 * f), 255]
        elif t < 0.50:
            f = (t - 0.25) / 0.25
            lut[i] = [int(32 + 64 * f), 8, int(66 + 60 * f), 255]
        elif t < 0.80:
            f = (t - 0.50) / 0.30
            lut[i] = [int(96 + 159 * f), 8, int(126 + 103 * f), 255]
        else:
            f = (t - 0.80) / 0.20
            lut[i] = [255, int(8 + 120 * f), int(229 + 26 * f), 255]
    return lut


def create_warm_lut() -> np.ndarray:
    """Create a dark→orange→amber LUT for the frame-based comparison view."""
    lut = np.zeros((256, 4), dtype=np.ubyte)
    for i in range(256):
        t = i / 255.0
        lut[i] = [int(t * 255), int(t * 140), int(t * 40), 255]
    return lut


# ══════════════════════════════════════════════════════════════════════
# SECTION 4: EVENT SOURCES  (asynchronous, threaded)
# ══════════════════════════════════════════════════════════════════════

class EventSource(QThread):
    """Base class for asynchronous event streaming.

    Events are emitted as numpy arrays of shape (N, 4):
        column 0 : x coordinate
        column 1 : y coordinate
        column 2 : polarity  (+1 ON, −1 OFF)
        column 3 : timestamp (seconds, wall-clock)

    Subclasses must override ``run()`` and call ``events_ready.emit(arr)``
    and optionally ``frame_ready.emit(frame)``.
    """
    events_ready = pyqtSignal(object)   # np.ndarray  (N, 4)
    frame_ready  = pyqtSignal(object)   # np.ndarray  (H, W)  for comparison view

    def __init__(self, width: int = GRID_W, height: int = GRID_H) -> None:
        super().__init__()
        self.width = width
        self.height = height
        self._running = True

    def stop(self) -> None:
        """Request graceful shutdown and wait for the thread to exit."""
        self._running = False
        self.wait(2000)


class DemoEventSource(EventSource):
    """Generates synthetic demo patterns that showcase neuromorphic processing.

    Cycles through five visual patterns:
      0 – Rotating bar
      1 – Orbiting dot cluster
      2 – Expanding concentric rings
      3 – Random flash bursts
      4 – Diagonal sine wave
    """

    def __init__(self, width: int = GRID_W, height: int = GRID_H) -> None:
        super().__init__(width, height)
        self._prev_frame = np.zeros((height, width), dtype=np.float32)
        self._t0 = time.time()

    # ────────────────────────────────────────────
    def run(self) -> None:
        interval = 1.0 / TARGET_FPS
        while self._running:
            tick = time.perf_counter()
            t = time.time() - self._t0

            frame = self._generate_pattern(t)
            events = self._frame_to_events(frame, t)

            if events.shape[0] > 0:
                self.events_ready.emit(events)
            self.frame_ready.emit(frame)

            elapsed = time.perf_counter() - tick
            time.sleep(max(0.001, interval - elapsed))

    # ────────────────────────────────────────────
    def _generate_pattern(self, t: float) -> np.ndarray:
        """Return a (H, W) float32 frame for the current demo pattern."""
        dur = 5.0
        pid = int((t / dur) % 5)
        lt = t % dur

        frame = np.zeros((self.height, self.width), dtype=np.float32)
        cx, cy = self.width / 2.0, self.height / 2.0
        yg, xg = np.ogrid[: self.height, : self.width]

        if pid == 0:
            # ── Rotating bar ──
            angle = lt * 1.5
            dx, dy = math.cos(angle), math.sin(angle)
            length = min(self.width, self.height) * 0.4
            proj = (xg - cx) * dx + (yg - cy) * dy
            perp = np.abs((xg - cx) * (-dy) + (yg - cy) * dx)
            frame[(np.abs(proj) < length) & (perp < 2.0)] = 1.0

        elif pid == 1:
            # ── Orbiting dot ──
            ox = cx + 18 * math.cos(lt * 2.5)
            oy = cy + 18 * math.sin(lt * 2.5)
            dist = np.sqrt((xg - ox) ** 2 + (yg - oy) ** 2)
            frame = np.clip(np.exp(-(dist ** 2) / 12), 0, 1).astype(np.float32)

        elif pid == 2:
            # ── Expanding concentric rings ──
            dist = np.sqrt((xg - cx) ** 2 + (yg - cy) ** 2)
            for ring in range(3):
                r = ((lt * 12) + ring * 10) % 35
                frame += np.exp(-(((dist - r) ** 2) / 3))
            frame = np.clip(frame, 0, 1).astype(np.float32)

        elif pid == 3:
            # ── Random flash bursts ──
            rng = np.random.default_rng(int(lt * 10) % 100_000)
            for _ in range(rng.integers(1, 4)):
                fx = rng.uniform(8, self.width - 8)
                fy = rng.uniform(8, self.height - 8)
                dist = np.sqrt((xg - fx) ** 2 + (yg - fy) ** 2)
                frame += rng.uniform(0.5, 1.0) * np.exp(-(dist ** 2) / 15)
            frame = np.clip(frame, 0, 1).astype(np.float32)

        elif pid == 4:
            # ── Diagonal sine wave ──
            frame = (0.5 + 0.5 * np.sin((xg + yg) * 0.25 + lt * 4)).astype(
                np.float32
            )

        return frame

    # ────────────────────────────────────────────
    def _frame_to_events(
        self, frame: np.ndarray, timestamp: float
    ) -> np.ndarray:
        """Temporal-contrast detection: convert pixel changes to events.

        Mimics a Dynamic Vision Sensor (DVS) by detecting per-pixel
        brightness differences between consecutive frames.
        """
        diff = frame - self._prev_frame
        self._prev_frame = frame.copy()

        threshold = 0.04
        pos_mask = diff > threshold
        neg_mask = diff < -threshold

        parts: list[np.ndarray] = []
        for mask, pol in ((pos_mask, 1.0), (neg_mask, -1.0)):
            coords = np.argwhere(mask)  # (N, 2) → [row=y, col=x]
            if coords.shape[0] > 0:
                n = coords.shape[0]
                parts.append(
                    np.column_stack(
                        [
                            coords[:, 1].astype(np.float64),        # x
                            coords[:, 0].astype(np.float64),        # y
                            np.full(n, pol, dtype=np.float64),      # polarity
                            np.full(n, timestamp, dtype=np.float64),# time
                        ]
                    )
                )

        if parts:
            return np.vstack(parts)
        return np.empty((0, 4), dtype=np.float64)


class WebcamEventSource(EventSource):
    """Generate events from a live webcam via temporal contrast.

    Captures frames from the default camera, downscales to the neuron
    grid size, and detects per-pixel brightness changes to produce a
    DVS-style event stream.  Falls back to ``DemoEventSource`` if
    OpenCV is not installed or no camera is available.
    """

    def __init__(self, width: int = GRID_W, height: int = GRID_H) -> None:
        super().__init__(width, height)
        self._prev_gray: Optional[np.ndarray] = None

    def run(self) -> None:
        if not HAS_CV2:
            print("[WARN] OpenCV not installed – falling back to demo mode.")
            self._run_fallback()
            return

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[WARN] Cannot open webcam – falling back to demo mode.")
            self._run_fallback()
            return

        interval = 1.0 / TARGET_FPS
        while self._running:
            tick = time.perf_counter()
            ret, bgr = cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (self.width, self.height))
            gray_f = gray.astype(np.float32) / 255.0

            self.frame_ready.emit(gray_f)

            if self._prev_gray is not None:
                diff = gray_f - self._prev_gray
                thr = 0.08
                parts: list[np.ndarray] = []
                t = time.time()
                for mask, pol in (
                    (diff > thr, 1.0),
                    (diff < -thr, -1.0),
                ):
                    coords = np.argwhere(mask)
                    if coords.shape[0] > 0:
                        n = coords.shape[0]
                        parts.append(
                            np.column_stack(
                                [
                                    coords[:, 1].astype(np.float64),
                                    coords[:, 0].astype(np.float64),
                                    np.full(n, pol),
                                    np.full(n, t),
                                ]
                            )
                        )
                if parts:
                    self.events_ready.emit(np.vstack(parts))

            self._prev_gray = gray_f.copy()

            elapsed = time.perf_counter() - tick
            time.sleep(max(0.001, interval - elapsed))

        cap.release()

    def _run_fallback(self) -> None:
        fb = DemoEventSource(self.width, self.height)
        fb.events_ready = self.events_ready
        fb.frame_ready = self.frame_ready
        fb._running = True
        # Borrow our running flag
        orig_check = lambda: self._running  # noqa: E731
        fb_orig_run = fb.run

        def patched_run():
            fb._running = True
            fb_orig_run.__func__(fb)  # type: ignore[attr-defined]

        fb._running_ref = orig_check
        fb.run = patched_run  # type: ignore[assignment]
        fb.run()


class SyntheticEventSource(EventSource):
    """Generate MNIST-like digit patterns as neuromorphic events.

    Pre-computes simple digit shapes and cycles through them, producing
    events from the temporal transitions between successive digits.
    """

    def __init__(self, width: int = GRID_W, height: int = GRID_H) -> None:
        super().__init__(width, height)
        self._prev_frame = np.zeros((height, width), dtype=np.float32)
        self._t0 = time.time()
        self._digits = self._precompute_digits()

    def _precompute_digits(self) -> List[np.ndarray]:
        """Create 10 simple digit-like patterns."""
        digits: list[np.ndarray] = []
        h, w = self.height, self.width
        cx, cy = w // 2, h // 2
        r = min(w, h) // 4
        yg, xg = np.ogrid[:h, :w]

        # 0 – circle
        dist = np.sqrt((xg - cx) ** 2 + (yg - cy) ** 2)
        digits.append(np.clip(1 - np.abs(dist - r) / 2.5, 0, 1).astype(np.float32))

        # 1 – vertical line
        d = np.zeros((h, w), np.float32)
        d[cy - r : cy + r, cx - 1 : cx + 2] = 1.0
        digits.append(d)

        # 2 – three horizontals + zig-zag
        d = np.zeros((h, w), np.float32)
        d[cy - r, cx - r : cx + r] = 1.0
        d[cy, cx - r : cx + r] = 1.0
        d[cy + r, cx - r : cx + r] = 1.0
        d[cy - r : cy, cx + r - 1] = 1.0
        d[cy : cy + r, cx - r] = 1.0
        digits.append(d)

        # 3 – right-aligned horizontals
        d = np.zeros((h, w), np.float32)
        d[cy - r, cx - r : cx + r] = 1.0
        d[cy, cx - r : cx + r] = 1.0
        d[cy + r, cx - r : cx + r] = 1.0
        d[cy - r : cy + r, cx + r - 1] = 1.0
        digits.append(d)

        # 4 – L-shape + vertical
        d = np.zeros((h, w), np.float32)
        d[cy - r : cy, cx - r] = 1.0
        d[cy, cx - r : cx + r] = 1.0
        d[cy - r : cy + r, cx + r - 1] = 1.0
        digits.append(d)

        # 5 – S-shape
        d = np.zeros((h, w), np.float32)
        d[cy - r, cx - r : cx + r] = 1.0
        d[cy, cx - r : cx + r] = 1.0
        d[cy + r, cx - r : cx + r] = 1.0
        d[cy - r : cy, cx - r] = 1.0
        d[cy : cy + r, cx + r - 1] = 1.0
        digits.append(d)

        # 6 – circle bottom + horizontal top
        dist_b = np.sqrt((xg - cx) ** 2 + (yg - (cy + r // 2)) ** 2)
        d = np.clip(1 - np.abs(dist_b - r * 0.6) / 2.5, 0, 1).astype(np.float32)
        d[cy - r, cx - r : cx + r] = 1.0
        d[cy - r : cy, cx - r] = 1.0
        digits.append(d)

        # 7 – top bar + diagonal
        d = np.zeros((h, w), np.float32)
        d[cy - r, cx - r : cx + r] = 1.0
        for i in range(2 * r):
            xi = int(cx + r - i * 0.5)
            yi = cy - r + i
            if 0 <= xi < w and 0 <= yi < h:
                d[yi, max(0, xi - 1) : min(w, xi + 2)] = 1.0
        digits.append(d)

        # 8 – two circles
        dist_t = np.sqrt((xg - cx) ** 2 + (yg - (cy - r // 2)) ** 2)
        dist_b2 = np.sqrt((xg - cx) ** 2 + (yg - (cy + r // 2)) ** 2)
        d = np.clip(1 - np.abs(dist_t - r * 0.5) / 2.5, 0, 1)
        d += np.clip(1 - np.abs(dist_b2 - r * 0.5) / 2.5, 0, 1)
        digits.append(np.clip(d, 0, 1).astype(np.float32))

        # 9 – top circle + vertical
        d = np.clip(1 - np.abs(dist_t - r * 0.6) / 2.5, 0, 1).astype(np.float32)
        d[cy : cy + r, cx + r - 1 : cx + r + 1] = 1.0
        digits.append(d)

        return digits

    def run(self) -> None:
        interval = 1.0 / TARGET_FPS
        while self._running:
            tick = time.perf_counter()
            t = time.time() - self._t0

            idx = int((t / 2.0) % len(self._digits))
            frame = np.roll(self._digits[idx], int(3 * math.sin(t)), axis=1)
            frame = np.roll(frame, int(3 * math.cos(t * 0.7)), axis=0)

            events = self._to_events(frame, t)
            if events.shape[0] > 0:
                self.events_ready.emit(events)
            self.frame_ready.emit(frame)

            elapsed = time.perf_counter() - tick
            time.sleep(max(0.001, interval - elapsed))

    def _to_events(self, frame: np.ndarray, ts: float) -> np.ndarray:
        diff = frame - self._prev_frame
        self._prev_frame = frame.copy()
        thr = 0.04
        parts: list[np.ndarray] = []
        for mask, pol in ((diff > thr, 1.0), (diff < -thr, -1.0)):
            c = np.argwhere(mask)
            if c.shape[0]:
                n = c.shape[0]
                parts.append(
                    np.column_stack(
                        [c[:, 1].astype(np.float64), c[:, 0].astype(np.float64),
                         np.full(n, pol), np.full(n, ts)]
                    )
                )
        return np.vstack(parts) if parts else np.empty((0, 4), np.float64)


# ══════════════════════════════════════════════════════════════════════
# SECTION 5: NEUROMORPHIC PROCESSOR  (LIF + STDP + Homeostatic)
# ══════════════════════════════════════════════════════════════════════

class NeuromorphicProcessor:
    """Fully-vectorised neuromorphic processor.

    Implements:
    * **LIF** – Leaky Integrate-and-Fire neuron model
    * **STDP** – Spike-Timing-Dependent Plasticity (trace-based)
    * **Homeostatic plasticity** – auto-adjust thresholds to target rate
    * **Refractory periods** – neurons cannot fire for *n* time-steps
      after spiking

    All heavy arrays are updated with NumPy (no Python loops over
    individual neurons).

    Attributes
    ----------
    membrane        : (H, W) membrane potential
    weights         : (H, W) synaptic weight (input→neuron, 1-to-1)
    thresholds      : (H, W) per-neuron threshold (homeostatic)
    refractory      : (H, W) refractory countdown
    pre_trace       : (H, W) STDP pre-synaptic eligibility trace
    post_trace      : (H, W) STDP post-synaptic eligibility trace
    firing_rates    : (H, W) exponential moving average of firing rates
    ripples         : list[(cx, cy, t0)] for weight-matrix ripple FX
    """

    def __init__(self, width: int = GRID_W, height: int = GRID_H) -> None:
        self.width, self.height = width, height

        # LIF parameters
        self.base_threshold: float = 0.80
        self.decay: float = 0.95
        self.refractory_period: int = 5

        # STDP parameters
        self.stdp_lr: float = 0.01
        self.trace_decay: float = 0.92

        # Homeostatic parameters
        self.target_rate: float = 0.05
        self.homeostatic_lr: float = 0.001
        self.rate_smoothing: float = 0.995

        # State arrays
        self.membrane = np.zeros((height, width), np.float64)
        self.weights = np.random.uniform(0.3, 0.7, (height, width)).astype(np.float64)
        self.thresholds = np.full((height, width), self.base_threshold, np.float64)
        self.refractory = np.zeros((height, width), np.int32)
        self.pre_trace = np.zeros((height, width), np.float64)
        self.post_trace = np.zeros((height, width), np.float64)
        self.firing_rates = np.zeros((height, width), np.float64)

        # Ripple tracking for weight-matrix visualisation
        self.ripples: List[Tuple[int, int, float]] = []

        # Statistics
        self.total_spikes: int = 0
        self.last_spikes = np.zeros((height, width), dtype=bool)

    # ────────────────────────────────────────────
    def process(self, events: np.ndarray) -> np.ndarray:
        """Process a batch of events through the LIF neuron layer.

        Parameters
        ----------
        events : ndarray (N, 4)
            Columns: [x, y, polarity, timestamp].  May be empty (0, 4).

        Returns
        -------
        spikes : ndarray (H, W) bool – which neurons fired this step.
        """
        # 1. Leak
        self.membrane *= self.decay

        # 2. Integrate input events (vectorised with np.add.at)
        if events.shape[0] > 0:
            xc = np.clip(events[:, 0].astype(np.intp), 0, self.width - 1)
            yc = np.clip(events[:, 1].astype(np.intp), 0, self.height - 1)
            pol = events[:, 2]

            inp = np.zeros_like(self.membrane)
            np.add.at(inp, (yc, xc), pol)
            self.membrane += inp * self.weights * 0.15

            pre_act = np.zeros_like(self.membrane)
            np.add.at(pre_act, (yc, xc), np.abs(pol))
            self.pre_trace = self.pre_trace * self.trace_decay + pre_act
        else:
            self.pre_trace *= self.trace_decay

        # 3. Refractory mask
        ref_mask = self.refractory > 0
        self.membrane[ref_mask] = 0.0
        self.refractory = np.maximum(self.refractory - 1, 0)

        # 4. Spike detection
        spikes = self.membrane >= self.thresholds

        # 5. Reset spiked neurons
        self.membrane[spikes] = 0.0
        self.refractory[spikes] = self.refractory_period

        # 6. STDP weight update
        if np.any(spikes):
            s_f = spikes.astype(np.float64)
            self.post_trace = self.post_trace * self.trace_decay + s_f

            dw = self.stdp_lr * s_f * self.pre_trace
            dw -= self.stdp_lr * 0.15 * self.pre_trace * self.post_trace
            self.weights = np.clip(self.weights + dw, 0.0, 1.0)

            # Record ripple locations for visualisation
            sig = np.abs(dw) > 0.002
            if np.any(sig):
                sc = np.argwhere(sig)
                nr = min(5, sc.shape[0])
                if nr:
                    chosen = np.random.choice(sc.shape[0], nr, replace=False)
                    now = time.time()
                    for ci in chosen:
                        self.ripples.append((int(sc[ci, 1]), int(sc[ci, 0]), now))
        else:
            self.post_trace *= self.trace_decay

        # 7. Homeostatic plasticity
        self.firing_rates = (
            self.firing_rates * self.rate_smoothing
            + (1 - self.rate_smoothing) * spikes.astype(np.float64)
        )
        self.thresholds += self.homeostatic_lr * (
            self.firing_rates - self.target_rate
        )
        self.thresholds = np.clip(self.thresholds, 0.3, 2.0)

        # Stats
        sc = int(np.sum(spikes))
        self.total_spikes += sc
        self.last_spikes = spikes
        return spikes

    # ────────────────────────────────────────────
    def get_ripple_overlay(self) -> Optional[np.ndarray]:
        """Compute animated ripple overlay for the weight-matrix view."""
        if not self.ripples:
            return None
        overlay = np.zeros((self.height, self.width), np.float64)
        now = time.time()
        yg, xg = np.ogrid[: self.height, : self.width]
        alive: list[Tuple[int, int, float]] = []
        for cx, cy, t0 in self.ripples:
            dt = now - t0
            if dt > 1.5:
                continue
            radius = dt * 20
            amp = ((1 - dt / 1.5) ** 2) * 0.25
            dist = np.sqrt((xg - cx) ** 2 + (yg - cy) ** 2)
            overlay += np.exp(-(((dist - radius) ** 2) / 6)) * amp
            alive.append((cx, cy, t0))
        self.ripples = alive
        return overlay if np.any(overlay > 0.001) else None

    # ────────────────────────────────────────────
    def reset(self) -> None:
        """Reset all processor state to initial conditions."""
        self.membrane[:] = 0
        self.weights[:] = np.random.uniform(0.3, 0.7, self.weights.shape)
        self.thresholds[:] = self.base_threshold
        self.refractory[:] = 0
        self.pre_trace[:] = 0
        self.post_trace[:] = 0
        self.firing_rates[:] = 0
        self.ripples.clear()
        self.total_spikes = 0
        self.last_spikes[:] = False


# ══════════════════════════════════════════════════════════════════════
# SECTION 6: PARTICLE SYSTEM
# ══════════════════════════════════════════════════════════════════════

class ParticleSystem:
    """Ring-buffer particle system for spike visualisation.

    Pre-allocates NumPy arrays for zero-GC-pressure updates.
    Particles drift outward from spike locations with fading glow trails.
    """

    def __init__(self, capacity: int = MAX_PARTICLES) -> None:
        self.cap = capacity
        self.pos = np.zeros((capacity, 2), np.float64)
        self.vel = np.zeros((capacity, 2), np.float64)
        self.life = np.zeros(capacity, np.float64)
        self.max_life = np.ones(capacity, np.float64)
        self.rgba = np.zeros((capacity, 4), np.float64)
        self.sizes = np.zeros(capacity, np.float64)
        self.head = 0

        # Pre-built brushes at 64 alpha levels for cyan & magenta
        self._cyan_br = [
            pg.mkBrush(0, 240, 255, int(a)) for a in np.linspace(0, 200, 64)
        ]
        self._mag_br = [
            pg.mkBrush(255, 0, 229, int(a)) for a in np.linspace(0, 200, 64)
        ]

    # ────────────────────────────────────────────
    def spawn_batch(self, spike_coords: np.ndarray) -> None:
        """Spawn particles for each spike location (vectorised).

        Parameters
        ----------
        spike_coords : ndarray (N, 2) – [row=y, col=x] of each spike.
        """
        n = spike_coords.shape[0]
        if n == 0:
            return
        per = PARTICLE_SPAWN_PER_SPIKE
        total = min(n * per, 400)

        if n * per > total:
            sel = np.random.choice(n, total // per, replace=False)
            coords = spike_coords[sel]
        else:
            coords = spike_coords
        actual = coords.shape[0] * per
        idx = np.arange(self.head, self.head + actual) % self.cap

        rep = np.repeat(coords, per, axis=0)
        self.pos[idx, 0] = rep[:, 1].astype(np.float64)   # x
        self.pos[idx, 1] = rep[:, 0].astype(np.float64)   # y

        angles = np.random.uniform(0, 2 * np.pi, actual)
        speeds = np.random.uniform(1.0, 5.0, actual)
        self.vel[idx, 0] = speeds * np.cos(angles)
        self.vel[idx, 1] = speeds * np.sin(angles)

        lt = np.random.uniform(0.4, 1.2, actual)
        self.life[idx] = lt
        self.max_life[idx] = lt
        self.rgba[idx] = [0, 0.94, 1.0, 1.0]              # cyan default
        self.sizes[idx] = np.random.uniform(3, 8, actual)
        self.head += actual

    # ────────────────────────────────────────────
    def update(self, dt: float) -> None:
        alive = self.life > 0
        if not np.any(alive):
            return
        self.pos[alive] += self.vel[alive] * dt
        self.vel[alive] *= 0.96                             # drag
        self.life[alive] -= dt
        still = self.life > 0
        if np.any(still):
            ratio = np.clip(self.life[still] / self.max_life[still], 0, 1)
            self.rgba[still, 3] = ratio
            self.sizes[still] *= 0.995

    # ────────────────────────────────────────────
    def get_alive(self) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, list]]:
        """Return (x, y, sizes, brushes) for alive particles, or None."""
        alive = self.life > 0
        if not np.any(alive):
            return None
        x = self.pos[alive, 0]
        y = self.pos[alive, 1]
        sz = self.sizes[alive]
        alphas = self.rgba[alive, 3]
        # Map alpha → brush index (0-63)
        ai = np.clip((alphas * 63).astype(int), 0, 63)
        brushes = [self._cyan_br[i] for i in ai]
        return x, y, sz, brushes


# ══════════════════════════════════════════════════════════════════════
# SECTION 7: VISUALISATION WIDGETS
# ══════════════════════════════════════════════════════════════════════

class GlowLabel(QLabel):
    """Label with a soft neon glow painted behind the text."""

    def __init__(
        self, text: str = "", color: tuple = NEON_CYAN,
        font_size: int = 12, parent: QWidget | None = None,
    ) -> None:
        super().__init__(text, parent)
        self._color = QColor(*color)
        self._fs = font_size
        self.setFont(QFont("Consolas", font_size, QFont.Weight.Bold))
        self.setStyleSheet(
            f"color: rgb({color[0]},{color[1]},{color[2]}); background: transparent;"
        )
        self.setMinimumHeight(font_size + 12)

    def paintEvent(self, event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setFont(QFont("Consolas", self._fs, QFont.Weight.Bold))
        r = self.rect()
        txt = self.text()
        fl = int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        # Glow layers (outer → inner)
        for radius in (3, 2, 1):
            gc = QColor(self._color)
            gc.setAlpha(int(18 * (4 - radius)))
            p.setPen(QPen(gc, 0))
            for dx in range(-radius, radius + 1, radius or 1):
                for dy in range(-radius, radius + 1, radius or 1):
                    p.drawText(r.translated(dx, dy), fl, txt)

        # Main text
        p.setPen(QPen(self._color, 0))
        p.drawText(r, fl, txt)
        p.end()


# ─────────────────── Heatmap Widget ───────────────────

class HeatmapWidget(QWidget):
    """Membrane potential heatmap with refractory-period dimming.

    Neurons in refractory state are dimmed so you can visually
    distinguish recently-fired neurons.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(2)

        t = QLabel("⚡ MEMBRANE POTENTIAL")
        t.setStyleSheet("color: #00f0ff; font-weight: bold; font-size: 10px;")
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(t)

        self.plot = pg.PlotWidget()
        self.plot.setAspectLocked(True)
        self.plot.hideAxis("left"); self.plot.hideAxis("bottom")
        self.plot.setMouseEnabled(False, False)
        lay.addWidget(self.plot)

        self.img = pg.ImageItem()
        self.img.setLookupTable(create_cyan_lut())
        self.plot.addItem(self.img)

    def update_data(self, membrane: np.ndarray, refractory: np.ndarray) -> None:
        d = membrane.copy()
        d[refractory > 0] *= 0.3  # dim refractory neurons
        mx = max(np.max(np.abs(d)), 0.01)
        d = np.clip(d / mx, 0, 1)
        self.img.setImage(d.T, autoLevels=False, levels=[0, 1])


# ─────────────────── Weight Matrix Widget ───────────────────

class WeightMatrixWidget(QWidget):
    """STDP weight matrix with animated ripple overlays."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(2)

        t = QLabel("🧠 STDP WEIGHTS")
        t.setStyleSheet("color: #ff00e5; font-weight: bold; font-size: 10px;")
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(t)

        self.plot = pg.PlotWidget()
        self.plot.setAspectLocked(True)
        self.plot.hideAxis("left"); self.plot.hideAxis("bottom")
        self.plot.setMouseEnabled(False, False)
        lay.addWidget(self.plot)

        self.img = pg.ImageItem()
        self.img.setLookupTable(create_magenta_lut())
        self.plot.addItem(self.img)

        # Ripple overlay
        self.ripple_img = pg.ImageItem()
        self.ripple_img.setCompositionMode(
            QPainter.CompositionMode.CompositionMode_Plus
        )
        rip_lut = np.zeros((256, 4), np.ubyte)
        for i in range(256):
            rip_lut[i] = [i, int(i * 0.5), i, min(255, i * 2)]
        self.ripple_img.setLookupTable(rip_lut)
        self.plot.addItem(self.ripple_img)

    def update_data(
        self, weights: np.ndarray, ripple: Optional[np.ndarray]
    ) -> None:
        self.img.setImage(weights.T, autoLevels=False, levels=[0, 1])
        if ripple is not None:
            self.ripple_img.setImage(
                np.clip(ripple, 0, 1).T, autoLevels=False, levels=[0, 1]
            )
        else:
            self.ripple_img.setImage(
                np.zeros((2, 2), np.float64), autoLevels=False, levels=[0, 1]
            )


# ─────────────────── Particle Widget ───────────────────

class ParticleWidget(QWidget):
    """Glowing particle effect for incoming spikes.

    Renders particles with a two-layer scatter (glow halo + bright core).
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(2)

        t = QLabel("✨ SPIKE PARTICLES")
        t.setStyleSheet("color: #00ff88; font-weight: bold; font-size: 10px;")
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(t)

        self.plot = pg.PlotWidget()
        self.plot.setXRange(0, GRID_W, padding=0.1)
        self.plot.setYRange(0, GRID_H, padding=0.1)
        self.plot.hideAxis("left"); self.plot.hideAxis("bottom")
        self.plot.setMouseEnabled(False, False)
        lay.addWidget(self.plot)

        self.glow = pg.ScatterPlotItem(pxMode=True)
        self.core = pg.ScatterPlotItem(pxMode=True)
        self.plot.addItem(self.glow)
        self.plot.addItem(self.core)

    def update_particles(self, ps: ParticleSystem) -> None:
        data = ps.get_alive()
        if data is None:
            self.core.setData([], [])
            self.glow.setData([], [])
            return
        x, y, sz, brushes = data
        self.core.setData(x=x, y=y, size=sz, brush=brushes)
        # Glow layer — larger, dimmer
        glow_b = [
            pg.mkBrush(
                b.color().red(), b.color().green(), b.color().blue(),
                max(0, b.color().alpha() // 3),
            )
            for b in brushes
        ]
        self.glow.setData(x=x, y=y, size=sz * 2.5, brush=glow_b)


# ─────────────────── Spike Raster Widget ───────────────────

class SpikeRasterWidget(QWidget):
    """Scrolling spike raster plot (time vs neuron index)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(2)

        t = QLabel("📊 SPIKE RASTER")
        t.setStyleSheet("color: #ff8c00; font-weight: bold; font-size: 10px;")
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(t)

        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "Time (s)", color="#506070")
        self.plot.setLabel("left", "Neuron", color="#506070")
        self.plot.setMouseEnabled(True, False)
        lay.addWidget(self.plot)

        self.scatter = pg.ScatterPlotItem(size=2, pen=None)
        self.plot.addItem(self.scatter)

        self._ts: deque[float] = deque(maxlen=MAX_RASTER_POINTS)
        self._ns: deque[int] = deque(maxlen=MAX_RASTER_POINTS)
        self._t0 = time.time()

        # Pre-built gradient brushes (neuron-ID → colour)
        self._brushes_cache: dict[int, object] = {}

    def add_spikes(self, spikes: np.ndarray) -> None:
        coords = np.argwhere(spikes)
        if coords.shape[0] == 0:
            return
        t = time.time() - self._t0
        if coords.shape[0] > 100:
            coords = coords[np.random.choice(coords.shape[0], 100, replace=False)]
        for cy, cx in coords:
            self._ts.append(t)
            self._ns.append(cy * GRID_W + cx)

    def update_display(self) -> None:
        if not self._ts:
            return
        ts = np.array(self._ts)
        ns = np.array(self._ns)
        max_id = GRID_W * GRID_H
        brushes = []
        for n in ns:
            if n not in self._brushes_cache:
                ratio = n / max_id
                self._brushes_cache[n] = pg.mkBrush(
                    int(ratio * 255), int((1 - ratio) * 200), 255, 180
                )
            brushes.append(self._brushes_cache[n])
        self.scatter.setData(x=ts, y=ns, brush=brushes)
        latest = ts[-1]
        self.plot.setXRange(max(0, latest - 8), latest + 0.5, padding=0)


# ─────────────────── 3D Spike Viewer ───────────────────

class Spike3DWidget(QWidget):
    """Rotatable 3D point cloud of recent spikes in (x, y, t) space."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(2)

        t = QLabel("🌐 3D SPIKE VIEWER")
        t.setStyleSheet("color: #4488ff; font-weight: bold; font-size: 10px;")
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(t)

        self.gl_view: Optional[gl.GLViewWidget] = None  # type: ignore[name-defined]
        self.gl_scatter = None

        if HAS_3D:
            self.gl_view = gl.GLViewWidget()
            self.gl_view.setBackgroundColor(QColor(8, 8, 26))
            self.gl_view.setCameraPosition(distance=120, elevation=30, azimuth=45)
            lay.addWidget(self.gl_view)

            grid = gl.GLGridItem()
            grid.setSize(70, 70, 1)
            grid.setSpacing(10, 10, 10)
            grid.setColor(QColor(0, 240, 255, 20))
            self.gl_view.addItem(grid)

            self.gl_scatter = gl.GLScatterPlotItem()
            self.gl_view.addItem(self.gl_scatter)
        else:
            ph = QLabel("3D viewer requires PyOpenGL\npip install PyOpenGL")
            ph.setStyleSheet("color: #506070; font-size: 10px;")
            ph.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lay.addWidget(ph)

        self._buf: deque[Tuple[int, int, float]] = deque(maxlen=MAX_3D_SPIKES)
        self._t0 = time.time()

    def add_spikes(self, spikes: np.ndarray) -> None:
        if self.gl_view is None:
            return
        coords = np.argwhere(spikes)
        if coords.shape[0] == 0:
            return
        t = time.time() - self._t0
        if coords.shape[0] > 50:
            coords = coords[np.random.choice(coords.shape[0], 50, replace=False)]
        for cy, cx in coords:
            self._buf.append((int(cx), int(cy), t))

    def update_display(self) -> None:
        if self.gl_view is None or self.gl_scatter is None or len(self._buf) == 0:
            return
        data = np.array(list(self._buf))
        x, y, t = data[:, 0], data[:, 1], data[:, 2]
        t_range = max(t[-1] - t[0], 1.0)
        tn = (t - t[0]) / t_range * 60
        pos = np.column_stack([x - GRID_W / 2, y - GRID_H / 2, tn - 30])

        n = len(t)
        recency = np.linspace(0.1, 1.0, n)
        colors = np.zeros((n, 4))
        colors[:, 1] = recency * 0.94
        colors[:, 2] = recency
        colors[:, 3] = recency * 0.8
        self.gl_scatter.setData(pos=pos, color=colors, size=recency * 4 + 1)


# ─────────────────── Comparison Widget ───────────────────

class ComparisonWidget(QWidget):
    """Side-by-side: event-driven (neuromorphic) vs frame-based processing."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(2)

        t = QLabel("⚔ NEUROMORPHIC  vs  FRAME-BASED")
        t.setStyleSheet("color: #00ff88; font-weight: bold; font-size: 10px;")
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(t)

        row = QHBoxLayout()

        # ── Neuromorphic side ──
        nc = QVBoxLayout()
        self.neuro_plot = pg.PlotWidget()
        self.neuro_plot.setAspectLocked(True)
        self.neuro_plot.hideAxis("left"); self.neuro_plot.hideAxis("bottom")
        self.neuro_plot.setMouseEnabled(False, False)
        self.neuro_img = pg.ImageItem()
        self.neuro_img.setLookupTable(create_cyan_lut())
        self.neuro_plot.addItem(self.neuro_img)
        nc.addWidget(self.neuro_plot)
        self.neuro_lbl = QLabel("EVENT-DRIVEN: 0 events")
        self.neuro_lbl.setStyleSheet("color: #00f0ff; font-size: 9px;")
        self.neuro_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        nc.addWidget(self.neuro_lbl)
        row.addLayout(nc)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setStyleSheet("color: rgba(0, 240, 255, 0.15);")
        row.addWidget(sep)

        # ── Frame-based side ──
        fc = QVBoxLayout()
        self.frame_plot = pg.PlotWidget()
        self.frame_plot.setAspectLocked(True)
        self.frame_plot.hideAxis("left"); self.frame_plot.hideAxis("bottom")
        self.frame_plot.setMouseEnabled(False, False)
        self.frame_img = pg.ImageItem()
        self.frame_img.setLookupTable(create_warm_lut())
        self.frame_plot.addItem(self.frame_img)
        fc.addWidget(self.frame_plot)
        self.frame_lbl = QLabel("FRAME-BASED: 0 pixels")
        self.frame_lbl.setStyleSheet("color: #ff8c00; font-size: 9px;")
        self.frame_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        fc.addWidget(self.frame_lbl)
        row.addLayout(fc)

        lay.addLayout(row)

        self._accum = np.zeros((GRID_H, GRID_W), np.float64)

    def update_data(self, events: np.ndarray, frame: Optional[np.ndarray]) -> None:
        self._accum *= 0.90
        if events.shape[0] > 0:
            xc = np.clip(events[:, 0].astype(int), 0, GRID_W - 1)
            yc = np.clip(events[:, 1].astype(int), 0, GRID_H - 1)
            np.add.at(self._accum, (yc, xc), 0.3)
        self.neuro_img.setImage(
            np.clip(self._accum, 0, 1).T, autoLevels=False, levels=[0, 1]
        )
        self.neuro_lbl.setText(f"EVENT-DRIVEN: {events.shape[0]:,} events")

        if frame is not None:
            self.frame_img.setImage(frame.T, autoLevels=False, levels=[0, 1])
        self.frame_lbl.setText(f"FRAME-BASED: {GRID_W * GRID_H:,} pixels")


# ─────────────────── Neural Background ───────────────────

class NeuralBackgroundWidget(QWidget):
    """Subtle pulsing neural-network animation for ambient atmosphere."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

        rng = np.random.default_rng(42)
        self._neurons = [
            (rng.integers(20, 280), rng.integers(8, 48)) for _ in range(25)
        ]
        self._conns: list[tuple[int, int]] = []
        for i in range(len(self._neurons)):
            for j in range(i + 1, len(self._neurons)):
                dx = self._neurons[i][0] - self._neurons[j][0]
                dy = self._neurons[i][1] - self._neurons[j][1]
                if math.sqrt(dx * dx + dy * dy) < 120:
                    self._conns.append((i, j))

        self._phase = 0.0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(50)  # 20 fps – low overhead

    def _tick(self) -> None:
        self._phase += 0.05
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        sx = self.width() / 300.0
        sy = self.height() / 56.0

        for i, j in self._conns:
            x1, y1 = self._neurons[i]
            x2, y2 = self._neurons[j]
            a = int(12 + 8 * math.sin(self._phase + i * 0.4))
            p.setPen(QPen(QColor(0, 240, 255, a), 1))
            p.drawLine(int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy))

        for k, (nx, ny) in enumerate(self._neurons):
            pulse = math.sin(self._phase + k * 0.7)
            a = int(25 + 15 * pulse)
            sz = int(3 + 1.5 * pulse)
            p.setBrush(QBrush(QColor(0, 240, 255, a)))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(int(nx * sx) - sz, int(ny * sy) - sz, sz * 2, sz * 2)
        p.end()


# ══════════════════════════════════════════════════════════════════════
# SECTION 8: CONTROL PANEL & METRICS DASHBOARD
# ══════════════════════════════════════════════════════════════════════

class ControlPanel(QGroupBox):
    """Interactive controls for tuning neuromorphic parameters.

    Exposes sliders for threshold, decay, and STDP learning rate,
    toggle buttons for 3D view and audio, and action buttons for
    reset and export.
    """

    threshold_changed = pyqtSignal(float)
    decay_changed = pyqtSignal(float)
    stdp_lr_changed = pyqtSignal(float)
    reset_requested = pyqtSignal()
    export_requested = pyqtSignal()
    toggle_3d = pyqtSignal(bool)
    toggle_audio = pyqtSignal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("⚙ CONTROLS", parent)
        lay = QVBoxLayout(self)
        lay.setSpacing(8)

        # ── Threshold ──
        self.thr_lbl = QLabel("Threshold: 0.80")
        lay.addWidget(self.thr_lbl)
        self.thr_sl = QSlider(Qt.Orientation.Horizontal)
        self.thr_sl.setRange(10, 200); self.thr_sl.setValue(80)
        self.thr_sl.setToolTip(
            "LIF Neuron Firing Threshold\n"
            "Lower → more sensitive (more spikes)\n"
            "Higher → less sensitive (fewer spikes)"
        )
        self.thr_sl.valueChanged.connect(self._on_thr)
        lay.addWidget(self.thr_sl)

        # ── Decay ──
        self.dec_lbl = QLabel("Decay: 0.950")
        lay.addWidget(self.dec_lbl)
        self.dec_sl = QSlider(Qt.Orientation.Horizontal)
        self.dec_sl.setRange(800, 999); self.dec_sl.setValue(950)
        self.dec_sl.setToolTip(
            "Membrane Potential Decay Rate\n"
            "Lower → faster leak (less temporal memory)\n"
            "Higher → slower leak (more integration)"
        )
        self.dec_sl.valueChanged.connect(self._on_dec)
        lay.addWidget(self.dec_sl)

        # ── STDP LR ──
        self.stdp_lbl = QLabel("STDP LR: 0.010")
        lay.addWidget(self.stdp_lbl)
        self.stdp_sl = QSlider(Qt.Orientation.Horizontal)
        self.stdp_sl.setRange(0, 100); self.stdp_sl.setValue(10)
        self.stdp_sl.setToolTip(
            "STDP Learning Rate\n"
            "Controls synaptic weight adaptation speed\n"
            "Higher → faster learning, less stability"
        )
        self.stdp_sl.valueChanged.connect(self._on_stdp)
        lay.addWidget(self.stdp_sl)

        # ── Separator ──
        sep = QFrame(); sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("background-color: rgba(0,240,255,0.12); max-height:1px;")
        lay.addWidget(sep)

        # ── Toggles ──
        tog = QHBoxLayout()
        self.btn_3d = QPushButton("🌐 3D View")
        self.btn_3d.setCheckable(True)
        self.btn_3d.setObjectName("accentBtn")
        self.btn_3d.clicked.connect(lambda c: self.toggle_3d.emit(c))
        tog.addWidget(self.btn_3d)

        self.btn_audio = QPushButton("🔊 Audio")
        self.btn_audio.setCheckable(True)
        self.btn_audio.setObjectName("accentBtn")
        self.btn_audio.clicked.connect(lambda c: self.toggle_audio.emit(c))
        tog.addWidget(self.btn_audio)
        lay.addLayout(tog)

        # ── Actions ──
        acts = QHBoxLayout()
        self.btn_reset = QPushButton("↺ Reset")
        self.btn_reset.setObjectName("dangerBtn")
        self.btn_reset.clicked.connect(self.reset_requested.emit)
        acts.addWidget(self.btn_reset)

        self.btn_export = QPushButton("💾 Export")
        self.btn_export.clicked.connect(self.export_requested.emit)
        acts.addWidget(self.btn_export)
        lay.addLayout(acts)

        # ── Homeostatic toggle ──
        self.cb_homeo = QCheckBox("Homeostatic Plasticity")
        self.cb_homeo.setChecked(True)
        self.cb_homeo.setToolTip(
            "Homeostatic Plasticity\n"
            "Auto-adjusts per-neuron thresholds to maintain\n"
            "a target firing rate, preventing runaway excitation."
        )
        lay.addWidget(self.cb_homeo)
        lay.addStretch()

    def _on_thr(self, v: int) -> None:
        f = v / 100.0
        self.thr_lbl.setText(f"Threshold: {f:.2f}")
        self.threshold_changed.emit(f)

    def _on_dec(self, v: int) -> None:
        f = v / 1000.0
        self.dec_lbl.setText(f"Decay: {f:.3f}")
        self.decay_changed.emit(f)

    def _on_stdp(self, v: int) -> None:
        f = v / 1000.0
        self.stdp_lbl.setText(f"STDP LR: {f:.3f}")
        self.stdp_lr_changed.emit(f)


# ─────────────────── Metrics Dashboard ───────────────────

class MetricsDashboard(QGroupBox):
    """Live metrics: spike rate, event density, power savings, energy."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("📈 LIVE METRICS", parent)
        grid = QGridLayout(self)
        grid.setSpacing(6)

        self._vals: dict[str, QLabel] = {}
        infos = [
            ("spike_rate",    "⚡ Spike Rate",     "Hz",  NEON_CYAN),
            ("event_density", "📊 Event Density",   "%",   NEON_GREEN),
            ("power_savings", "🔋 Power Savings",   "%",   NEON_GREEN),
            ("active_neuron", "📍 Most Active",     "",    NEON_ORANGE),
            ("energy",        "⚡ Energy Est.",      "mJ",  NEON_MAGENTA),
            ("fps",           "🖥 Render FPS",      "",    NEON_CYAN),
        ]
        for row, (key, label, unit, color) in enumerate(infos):
            lbl = QLabel(label)
            lbl.setStyleSheet(
                f"color: rgb({color[0]},{color[1]},{color[2]});"
                " font-weight: bold; font-size: 10px;"
            )
            grid.addWidget(lbl, row, 0)

            val = QLabel("--")
            val.setStyleSheet("color: #ffffff; font-size: 13px; font-weight: bold;")
            val.setAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            grid.addWidget(val, row, 1)

            ulbl = QLabel(unit)
            ulbl.setStyleSheet("color: #506070; font-size: 9px;")
            grid.addWidget(ulbl, row, 2)

            self._vals[key] = val

        self.setToolTip(
            "═══ POWER SAVINGS CALCULATION ═══\n\n"
            "Frame-based energy:\n"
            f"  P_frame = W×H×FPS × E_mac\n"
            f"  = {GRID_W}×{GRID_H}×{TARGET_FPS} × {E_MAC_PJ} pJ\n"
            f"  = {GRID_W * GRID_H * TARGET_FPS * E_MAC_PJ / 1e6:.3f} µJ/s\n\n"
            "Neuromorphic energy:\n"
            f"  P_neuro = N_events × E_synop\n"
            f"  = N_events × {E_SYNOP_PJ} pJ\n\n"
            "Savings = (1 − P_neuro / P_frame) × 100%\n\n"
            f"E_mac   = {E_MAC_PJ} pJ  (45nm CMOS MAC)\n"
            f"E_synop = {E_SYNOP_PJ} pJ  (Loihi-class neuromorphic)"
        )

        self._spike_counts: deque[int] = deque(maxlen=TARGET_FPS)
        self._frame_times: deque[float] = deque(maxlen=TARGET_FPS)
        self._last_t = time.time()

    def update_metrics(
        self,
        proc: NeuromorphicProcessor,
        events: np.ndarray,
        spikes: np.ndarray,
    ) -> None:
        now = time.time()
        dt = now - self._last_t
        self._last_t = now

        sc = int(np.sum(spikes))
        self._spike_counts.append(sc)
        self._frame_times.append(now)

        # Spike rate
        if len(self._frame_times) >= 2:
            tw = self._frame_times[-1] - self._frame_times[0]
            sr = sum(self._spike_counts) / max(tw, 1e-9)
        else:
            sr = 0
        self._vals["spike_rate"].setText(f"{sr:.1f}")

        # Event density
        ne = events.shape[0]
        total = GRID_W * GRID_H
        density = ne / total * 100
        self._vals["event_density"].setText(f"{density:.1f}")

        # Power savings
        p_frame = total * TARGET_FPS * E_MAC_PJ
        p_neuro = ne * TARGET_FPS * E_SYNOP_PJ
        savings = max(0, min(99.99, (1 - p_neuro / max(p_frame, 1e-12)) * 100))
        self._vals["power_savings"].setText(f"{savings:.1f}")
        if savings > 90:
            self._vals["power_savings"].setStyleSheet(
                "color: #00ff88; font-size: 13px; font-weight: bold;"
            )
        elif savings > 70:
            self._vals["power_savings"].setStyleSheet(
                "color: #ffcc00; font-size: 13px; font-weight: bold;"
            )
        else:
            self._vals["power_savings"].setStyleSheet(
                "color: #ff6666; font-size: 13px; font-weight: bold;"
            )

        # Most active neuron
        if sc > 0:
            idx = np.unravel_index(
                np.argmax(proc.firing_rates), proc.firing_rates.shape
            )
            self._vals["active_neuron"].setText(f"({idx[1]}, {idx[0]})")

        # Energy estimate
        energy_mj = p_neuro / 1e9
        self._vals["energy"].setText(f"{energy_mj:.4f}")

        # FPS
        fps = 1.0 / max(dt, 1e-9)
        self._vals["fps"].setText(f"{fps:.0f}")


# ══════════════════════════════════════════════════════════════════════
# SECTION 9: SPIKE SONIFIER
# ══════════════════════════════════════════════════════════════════════

class SpikeSonifier:
    """Audio sonification: maps spike rate to beep frequency.

    Uses ``winsound.Beep`` on Windows in a background thread so the
    UI is never blocked.  On other platforms audio is silently disabled.
    """

    def __init__(self) -> None:
        self.enabled = False
        self._count = 0
        self._last = 0.0
        self._interval = 0.08  # minimum 80 ms between beeps

    def add_spikes(self, n: int) -> None:
        self._count += n

    def tick(self) -> None:
        if not self.enabled or not HAS_AUDIO or self._count == 0:
            self._count = 0
            return
        now = time.time()
        if now - self._last < self._interval:
            return
        self._last = now
        freq = min(2500, max(300, 300 + self._count * 3))
        self._count = 0
        threading.Thread(
            target=lambda f=freq: winsound.Beep(f, 15), daemon=True
        ).start()


# ══════════════════════════════════════════════════════════════════════
# SECTION 10: MAIN WINDOW
# ══════════════════════════════════════════════════════════════════════

class NeuromorphicStudio(QMainWindow):
    """Top-level window orchestrating the neuromorphic workstation.

    Connects the event source, neuromorphic processor, particle system,
    all visualisation widgets, and the control/metrics panels into a
    cohesive, real-time application running at ~60 fps.
    """

    def __init__(self, mode: str = "demo") -> None:
        super().__init__()
        self.setWindowTitle("⚡ NEUROMORPHIC STUDIO v1.0")
        self.setMinimumSize(1300, 850)
        self.resize(1500, 950)

        # ── Core ──
        self.processor = NeuromorphicProcessor(GRID_W, GRID_H)
        self.particles = ParticleSystem()
        self.sonifier = SpikeSonifier()
        self._event_buf: list[np.ndarray] = []
        self._cur_frame: Optional[np.ndarray] = None
        self._show_3d = False
        self._t0 = time.time()

        # ── Build UI ──
        self._build_ui()
        self.setStyleSheet(CYBERPUNK_STYLESHEET)

        # ── Event source ──
        self._init_source(mode)

        # ── Main update timer ──
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(TIMER_INTERVAL_MS)

        self.statusBar().showMessage(
            f"▸ MODE: {mode.upper()} │ NEURONS: {GRID_W * GRID_H} │ READY"
        )

    # ────────────────────────────────────────────
    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("centralWidget")
        self.setCentralWidget(central)
        ml = QVBoxLayout(central)
        ml.setContentsMargins(6, 6, 6, 6)
        ml.setSpacing(4)

        # ── Header ──
        hdr = QWidget()
        hdr.setFixedHeight(55)
        hl = QHBoxLayout(hdr)
        hl.setContentsMargins(10, 0, 10, 0)

        title = GlowLabel("⚡ NEUROMORPHIC STUDIO", NEON_CYAN, 16)
        title.setFixedWidth(320)
        hl.addWidget(title)

        self._neural_bg = NeuralBackgroundWidget()
        hl.addWidget(self._neural_bg, 1)

        ver = QLabel("v1.0  │  Event-Driven Processing")
        ver.setStyleSheet("color: #404860; font-size: 9px;")
        ver.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        hl.addWidget(ver)
        ml.addWidget(hdr)

        # ── Main splitter ──
        main_sp = QSplitter(Qt.Orientation.Vertical)
        main_sp.setHandleWidth(3)

        # Top row – visualisations
        top_sp = QSplitter(Qt.Orientation.Horizontal)
        top_sp.setHandleWidth(3)

        self.heatmap_w = HeatmapWidget()
        top_sp.addWidget(self.heatmap_w)

        self.weight_w = WeightMatrixWidget()
        top_sp.addWidget(self.weight_w)

        self.particle_w = ParticleWidget()
        top_sp.addWidget(self.particle_w)

        # Raster / 3D container
        r3 = QWidget()
        r3l = QVBoxLayout(r3)
        r3l.setContentsMargins(0, 0, 0, 0)
        self.raster_w = SpikeRasterWidget()
        r3l.addWidget(self.raster_w)
        self.spike3d_w = Spike3DWidget()
        self.spike3d_w.hide()
        r3l.addWidget(self.spike3d_w)
        top_sp.addWidget(r3)

        top_sp.setSizes([300, 300, 300, 300])
        main_sp.addWidget(top_sp)

        # Bottom row – controls, metrics, comparison
        bot_sp = QSplitter(Qt.Orientation.Horizontal)
        bot_sp.setHandleWidth(3)

        self.controls_w = ControlPanel()
        self.controls_w.setMaximumWidth(280)
        bot_sp.addWidget(self.controls_w)

        self.metrics_w = MetricsDashboard()
        self.metrics_w.setMaximumWidth(320)
        bot_sp.addWidget(self.metrics_w)

        self.comparison_w = ComparisonWidget()
        bot_sp.addWidget(self.comparison_w)

        bot_sp.setSizes([250, 280, 500])
        main_sp.addWidget(bot_sp)

        main_sp.setSizes([550, 350])
        ml.addWidget(main_sp)

        # ── Wire controls ──
        self.controls_w.threshold_changed.connect(self._set_thr)
        self.controls_w.decay_changed.connect(self._set_dec)
        self.controls_w.stdp_lr_changed.connect(self._set_stdp)
        self.controls_w.reset_requested.connect(self._reset)
        self.controls_w.export_requested.connect(self._export)
        self.controls_w.toggle_3d.connect(self._toggle_3d)
        self.controls_w.toggle_audio.connect(self._toggle_audio)

    # ────────────────────────────────────────────
    def _init_source(self, mode: str) -> None:
        if mode == "webcam":
            self._source = WebcamEventSource(GRID_W, GRID_H)
        elif mode == "synthetic":
            self._source = SyntheticEventSource(GRID_W, GRID_H)
        else:
            self._source = DemoEventSource(GRID_W, GRID_H)
        self._source.events_ready.connect(self._on_events)
        self._source.frame_ready.connect(self._on_frame)
        self._source.start()

    def _on_events(self, ev: np.ndarray) -> None:
        self._event_buf.append(ev)

    def _on_frame(self, fr: np.ndarray) -> None:
        self._cur_frame = fr

    # ────────────────────────────────────────────
    def _tick(self) -> None:
        """Main 60-fps update loop.

        1. Merge buffered events
        2. Process through neuromorphic processor
        3. Update all visualisations
        4. Update metrics & audio
        """
        # Merge events
        if self._event_buf:
            all_ev = np.vstack(self._event_buf)
            self._event_buf.clear()
        else:
            all_ev = np.empty((0, 4), np.float64)

        # Optionally disable homeostatic
        saved_lr = self.processor.homeostatic_lr
        if not self.controls_w.cb_homeo.isChecked():
            self.processor.homeostatic_lr = 0.0

        spikes = self.processor.process(all_ev)

        self.processor.homeostatic_lr = saved_lr

        # ── Update visuals ──
        self.heatmap_w.update_data(self.processor.membrane, self.processor.refractory)
        self.weight_w.update_data(
            self.processor.weights, self.processor.get_ripple_overlay()
        )

        spike_coords = np.argwhere(spikes)
        if spike_coords.shape[0] > 0:
            self.particles.spawn_batch(spike_coords)
        self.particles.update(1.0 / TARGET_FPS)
        self.particle_w.update_particles(self.particles)

        self.raster_w.add_spikes(spikes)
        self.raster_w.update_display()

        if self._show_3d:
            self.spike3d_w.add_spikes(spikes)
            self.spike3d_w.update_display()

        self.comparison_w.update_data(all_ev, self._cur_frame)
        self.metrics_w.update_metrics(self.processor, all_ev, spikes)

        # Audio
        self.sonifier.add_spikes(int(np.sum(spikes)))
        self.sonifier.tick()

        # Status bar (throttled to ~2 Hz)
        elapsed = time.time() - self._t0
        if int(elapsed * 2) != int((elapsed - 1.0 / TARGET_FPS) * 2):
            up = time.strftime("%H:%M:%S", time.gmtime(elapsed))
            self.statusBar().showMessage(
                f"▸ UPTIME: {up}  │  "
                f"TOTAL SPIKES: {self.processor.total_spikes:,}  │  "
                f"EVENTS/FRAME: {all_ev.shape[0]:,}  │  "
                f"NEURONS: {GRID_W * GRID_H}"
            )

    # ── Control handlers ──

    def _set_thr(self, v: float) -> None:
        self.processor.base_threshold = v
        self.processor.thresholds[:] = v

    def _set_dec(self, v: float) -> None:
        self.processor.decay = v

    def _set_stdp(self, v: float) -> None:
        self.processor.stdp_lr = v

    def _reset(self) -> None:
        self.processor.reset()
        self.particles = ParticleSystem()
        self.statusBar().showMessage("▸ PROCESSOR RESET", 3000)

    def _export(self) -> None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        fn = f"neuromorphic_recording_{ts}.npz"
        try:
            np.savez(
                fn,
                membrane_potential=self.processor.membrane,
                weights=self.processor.weights,
                thresholds=self.processor.thresholds,
                firing_rates=self.processor.firing_rates,
            )
            self.statusBar().showMessage(f"▸ EXPORTED: {fn}", 5000)
        except Exception as e:
            self.statusBar().showMessage(f"▸ EXPORT ERROR: {e}", 5000)

    def _toggle_3d(self, on: bool) -> None:
        self._show_3d = on
        if on:
            self.raster_w.hide()
            self.spike3d_w.show()
        else:
            self.spike3d_w.hide()
            self.raster_w.show()

    def _toggle_audio(self, on: bool) -> None:
        self.sonifier.enabled = on
        self.statusBar().showMessage(
            f"▸ AUDIO SONIFICATION: {'ON' if on else 'OFF'}", 2000
        )

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._source.stop()
        self._timer.stop()
        event.accept()


# ══════════════════════════════════════════════════════════════════════
# SECTION 11: ENTRY POINT
# ══════════════════════════════════════════════════════════════════════

def main() -> None:
    """Launch Neuromorphic Studio.

    CLI flags
    ---------
    --mode demo        Synthetic demo patterns (default)
    --mode webcam      Live webcam input via temporal contrast
    --mode synthetic   MNIST-like digit patterns
    """
    parser = argparse.ArgumentParser(
        description="⚡ Neuromorphic Studio – Event-Driven Neuromorphic Processing POC",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Modes:
              demo        Synthetic demo patterns (rotating bar, dots, rings)
              webcam      Live webcam input with temporal contrast detection
              synthetic   MNIST-like digit patterns scrolling across the grid

            Controls:
              Threshold   LIF neuron firing threshold (lower = more spikes)
              Decay       Membrane potential decay rate
              STDP LR     Spike-timing-dependent plasticity learning rate
              Reset       Reset all neuron states to initial conditions
              Export      Save current processor state to .npz file
              3D View     Toggle rotatable 3D spike point cloud
              Audio       Toggle spike sonification (Windows only)
        """),
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="demo",
        choices=["demo", "webcam", "synthetic"],
        help="Event source mode (default: demo)",
    )
    args = parser.parse_args()

    app = QApplication(sys.argv)

    # Dark palette
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor(8, 8, 26))
    pal.setColor(QPalette.ColorRole.WindowText, QColor(192, 216, 232))
    pal.setColor(QPalette.ColorRole.Base, QColor(12, 14, 36))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor(15, 18, 45))
    pal.setColor(QPalette.ColorRole.Text, QColor(192, 216, 232))
    pal.setColor(QPalette.ColorRole.Button, QColor(12, 14, 36))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor(0, 240, 255))
    pal.setColor(QPalette.ColorRole.Highlight, QColor(0, 240, 255))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor(0, 0, 0))
    app.setPalette(pal)

    print(
        "\n"
        "  ╔════════════════════════════════════════════╗\n"
        "  ║   ⚡  NEUROMORPHIC STUDIO v1.0  ⚡        ║\n"
        "  ║   Event-Driven Neuromorphic Processing     ║\n"
        "  ╠════════════════════════════════════════════╣\n"
        f"  ║   Mode     : {args.mode:<29s}║\n"
        f"  ║   Grid     : {GRID_W}×{GRID_H} = {GRID_W*GRID_H} neurons{' '*12}║\n"
        f"  ║   FPS      : {TARGET_FPS}{' '*28}║\n"
        f"  ║   3D       : {'Available' if HAS_3D else 'Unavailable':<29s}║\n"
        f"  ║   Webcam   : {'Available' if HAS_CV2 else 'Unavailable':<29s}║\n"
        f"  ║   Audio    : {'Available' if HAS_AUDIO else 'Unavailable':<29s}║\n"
        "  ╚════════════════════════════════════════════╝\n"
    )

    window = NeuromorphicStudio(mode=args.mode)
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
