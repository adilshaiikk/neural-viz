# Changelog

## [1.4.0] - 2026-12-24

### Added
- Extracted pure mathematical `NeuralEngine` (`neural-engine.js`) with seeded PRNG (`mulberry32`), exact `z = W·a + b` forward propagation, and support for `sigmoid`, `relu`, `tanh`, and `softmax`.
- Added real Backpropagation & Gradient Descent (`MSE` loss), numerical gradient verification (`(L(θ+ε)-L(θ-ε))/(2ε)` max relative error readout), `XOR` / `2D Concentric Circle` / `2D Two Moons` datasets, training controls (`Step`, `Train`, `Pause`, `Reset`), and live Loss & Accuracy chart.
- Added editable bias and incoming weight inputs directly inside the Node & Layer Inspector.
- Added separate `Randomize Inputs` button so user-edited input vectors are preserved during forward passes.
- Added unit tests for seeded PRNG, exact forward propagation, numerical gradient checks across all activations, and XOR/2D training convergence.

### Fixed
- Decoupled animation pulses from neuron math so arriving pulses only animate glow without overwriting activations.
- Recomputes forward pass immediately when changing `#activation-select`.
- Fixed `Tanh [-1, 1]` diverging and `ReLU [0, max]` dynamic scaling on both node fills and the activation heatmap + legend.
- Dirty-flagged `updateInspector()` and `renderHeatmap()` instead of rebuilding DOM/canvas 60 times per second.
- Escaped/sanitized command palette rendering (`textContent` + `escapeHtml`) in `renderCommands()`.

## [1.3.0] - 2026-12-24

### Added
- Responsive mobile breakpoints (`@media (max-width: 768px)`) in `styles.css` for `.topbar`, `.topbar-actions`, `.workspace`, and `.inspector-panel`.
- `@media (prefers-reduced-motion: reduce)` support in `styles.css` to minimize animations and transitions.

## [1.2.0] - 2026-12-24

### Fixed
- Command Palette (`#cmd-input`) now supports `ArrowUp`, `ArrowDown`, and `Enter` keyboard navigation and selection.
- `buildNetwork` now clears stale `pulses` and resets the Node & Layer Inspector (`updateInspector(null)`) when switching architectures or randomizing weights.
- `Space` shortcut for triggering a forward pass now ignores events when an `INPUT`, `TEXTAREA`, or `SELECT` element is focused.

## [1.1.0] - 2026-12-24

### Added
- Network topology presets: Compact (3-5-3), Deep (4-8-8-4), and Classifier (4-6-4-2) in both the Network Controls selector and Command Palette.
- Pause/Resume propagation toggle (`btn-pause` and Command Palette entry) to freeze and resume signal pulses.
- Live pulse speed multiplier readout (`1.2x`) alongside the pulse speed slider.

## [1.0.0] - 2026-12-24

### Added
- 60fps neural graph and forward-propagation signal pulses across weighted synapses.
- Interactive node and layer inspector for viewing neuron layer, bias, and live activation values.
- Live activation heatmap for layer-by-layer activation intensity.
- Command Palette (`Ctrl+K`) to trigger inference pulses, reset weights, or toggle visualization modes.
- Cursor-following spotlight and kinetic typography UI.
