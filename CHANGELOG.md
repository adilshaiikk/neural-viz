# Changelog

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
