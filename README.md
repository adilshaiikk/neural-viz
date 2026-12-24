# NEURAL — AI Neural Network Visualization

![NEURAL](https://img.shields.io/badge/NEURAL-Deep%20Learning%20Viz-00f0ff?style=flat-square)
![Zero Dependencies](https://img.shields.io/badge/dependencies-zero-8b5cf6?style=flat-square)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)

**NEURAL** is an interactive 60fps AI neural network visualization engine built on HTML5 Canvas, featuring a pure mathematical forward/backpropagation engine, live signal pulses, editable node/layer inspection, activation heatmap, and real-time training with numerical gradient verification.

## Features
- **Pure Neural Math Engine (`neural-engine.js`)**: Exact layerwise forward propagation (`z = W·a + b`, `a = act(z)`) supporting `Sigmoid`, `ReLU`, `Tanh`, and `Softmax` with deterministic seeded PRNG (`mulberry32`).
- **Backpropagation & Gradient Descent**: Train on built-in `XOR`, `2D Concentric Circle`, and `2D Two Moons` datasets using MSE loss with live **Loss & Accuracy** charting (`Step`, `Train`, `Pause`, `Reset`).
- **Numerical Gradient Verification**: Compare analytical backprop gradients against central-difference numerical gradients `(L(θ+ε) - L(θ-ε)) / (2ε)` with max relative error readout.
- **Interactive Inspector & Heatmap**: Click any neuron to inspect activations and edit biases or incoming synaptic weights in place; visualize `[-1, 1]` Tanh diverging and `[0, max]` ReLU dynamic scales on the canvas & heatmap.
- **Decoupled 60fps Signal Pulses**: Animation pulses visualize flow without mutating activations or overwriting user-edited input vectors (`Randomize Inputs` is explicit).
- **Command Palette (`Ctrl+K`)**: Rapidly trigger inference pulses, step training, verify gradients, or switch presets.

## Quick Start
Open `index.html` directly in any modern browser, or serve locally:
```bash
python -m http.server 8091
```
Then visit `http://127.0.0.1:8091`.

## Tests
```bash
node --check neural-engine.js
node --check app.js
node --test tests/smoke.test.mjs
```
