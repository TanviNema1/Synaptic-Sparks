# ⚡ Synaptic Sparks — Neuromorphic Studio

A real-time, GPU-friendly **neuromorphic computing workstation** built with PyQt6 and pyqtgraph. It simulates a grid of **Leaky Integrate-and-Fire (LIF)** neurons with **Spike-Timing-Dependent Plasticity (STDP)** and **homeostatic plasticity**, driven by event streams from synthetic patterns, MNIST-like digits, or a live webcam — all wrapped in a cyberpunk-themed UI with rich, real-time visualizations.

---

## ✨ Features

- **LIF neuron simulation** — fully vectorized leaky integrate-and-fire dynamics over a 64×64 neuron grid
- **STDP learning** — trace-based spike-timing-dependent plasticity that adapts synaptic weights in real time
- **Homeostatic plasticity & refractory periods** — neurons self-regulate firing thresholds toward a target rate
- **Multiple event sources**
  - Synthetic demo patterns (rotating bar, orbiting dot, expanding rings, flash bursts, diagonal waves)
  - MNIST-like digit patterns
  - Live webcam input via OpenCV (with automatic fallback to demo mode)
- **Rich real-time visualizations**
  - Activity heatmap
  - Synaptic weight matrix with animated "ripple" effects on weight updates
  - Particle system for spike visualization
  - Raster plot of spiking activity
  - 3D rotatable spike viewer (x, y, t)
  - Side-by-side neuromorphic vs. frame-based processing comparison
- **Audio sonification** of spike activity (Windows only, via `winsound`)
- **Live metrics dashboard** with estimated power savings of event-driven (neuromorphic) processing vs. conventional frame-based processing

---

## 🧠 How It Works

Synaptic Sparks emulates a Dynamic Vision Sensor (DVS)-style pipeline:

1. **Event generation** — incoming frames (synthetic, digit, or webcam) are converted into sparse "events" by detecting per-pixel brightness changes (temporal contrast).
2. **Neuromorphic processing** — events drive a grid of LIF neurons. Each neuron integrates incoming input, leaks over time, and fires a spike when its membrane potential crosses an adaptive threshold.
3. **Learning** — STDP adjusts synaptic weights based on the relative timing of pre- and post-synaptic activity, while homeostatic plasticity keeps firing rates near a target level.
4. **Visualization** — spikes, weights, and activity are rendered live across multiple synchronized views.

### Power Savings Model

```
Frame-based:    P_frame = W × H × FPS × E_mac   (every pixel, every frame)
Neuromorphic:   P_neuro = N_events × E_synop    (only changed pixels)
Savings:        (1 − P_neuro / P_frame) × 100%
```

Where:
- `E_mac` = 4.6 pJ (energy per MAC operation at 45nm CMOS)
- `E_synop` = 0.02 pJ (energy per synaptic operation, Loihi-class neuromorphic hardware)

For low-motion scenes, `N_events << W×H×FPS`, yielding **>90% energy savings**.

---

## 📦 Requirements

- Python 3.9+
- [PyQt6](https://pypi.org/project/PyQt6/) >= 6.5.0
- [pyqtgraph](https://pypi.org/project/pyqtgraph/) >= 0.13.0
- [numpy](https://pypi.org/project/numpy/) >= 1.24.0
- [opencv-python](https://pypi.org/project/opencv-python/) >= 4.8.0 (optional, required for webcam mode)
- [PyOpenGL](https://pypi.org/project/PyOpenGL/) >= 3.1.7 (optional, required for the 3D spike viewer)

Install all dependencies with:

```bash
pip install -r requirements.txt
```

---

## 🚀 Usage

Run the studio in one of three modes:

```bash
# Synthetic demo patterns (rotating bar, rings, etc.)
python neuromorphic_studio.py --mode demo

# Live webcam input (falls back to demo mode if no camera/OpenCV available)
python neuromorphic_studio.py --mode webcam

# MNIST-like digit patterns
python neuromorphic_studio.py --mode synthetic
```

---

## 🗂 Project Structure

```
Synaptic-Sparks/
├── neuromorphic_studio.py   # Main application (UI, event sources, neuromorphic processor)
├── index.html                # Project landing page
└── requirements.txt           # Python dependencies
```

---

## 🔬 Status

This is a **proof of concept (POC)** intended for demonstration and exploration of neuromorphic computing concepts — event-driven processing, spiking neural networks, and synaptic plasticity — rather than a production-ready library.

---

## 📄 License

No license has been specified yet for this repository. Add a `LICENSE` file to clarify how others may use this code.
