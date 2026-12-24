# NEURAL — AI Neural Network Visualization

![NEURAL](https://img.shields.io/badge/NEURAL-Deep%20Learning%20Viz-00f0ff?style=flat-square)
![Zero Dependencies](https://img.shields.io/badge/dependencies-zero-8b5cf6?style=flat-square)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)

**NEURAL** is an interactive 60fps AI neural network visualization engine built on HTML5 Canvas, featuring live forward-propagation signal pulses, node/layer inspection, and an activation heatmap.

## Features
- **60fps Neural Graph & Signal Pulses**: Watch forward-propagation impulses travel across weighted synapses in real time.
- **Interactive Node & Layer Inspector**: Click any neuron to inspect its layer, bias, and live activation value.
- **Live Activation Heatmap**: Real-time visualization of layer-by-layer activation intensity.
- **Command Palette (`Ctrl+K`)**: Rapidly trigger inference pulses, reset weights, or toggle visualization modes.
- **Cursor-Following Spotlight & Kinetic Typography**: Responsive lighting and motion-first UI.

## Quick Start
Open `index.html` directly in any modern browser, or serve locally:
```bash
python -m http.server 8091
```
Then visit `http://127.0.0.1:8091`.
