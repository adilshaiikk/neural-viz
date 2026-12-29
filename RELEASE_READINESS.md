# NEURAL — Release Readiness

**Status:** Draft PR preparation; no release or deployment performed.

## Version
- Current package metadata: **1.4.0**.
- Zero-dependency browser application.

## Build and test
```bash
npm test
python -m http.server 8091
```

## Release verification
- Validate forward-pass outputs against hand-computable reference cases.
- Run numerical gradient checks for supported activation/loss combinations.
- Verify deterministic initialization and dataset generation with fixed seeds.
- Test XOR and other datasets for convergence across multiple seeds and learning rates.
- Test NaN, Infinity, empty datasets, mismatched dimensions and invalid architectures.
- Test numerical stability for sigmoid, tanh, ReLU and softmax paths.
- Profile larger architectures and training workloads in browser environments.
- Verify visualization labels and educational explanations do not overstate simulated results.
- Check keyboard accessibility, contrast and reduced-motion behavior.

## Known release gates
- Mathematical correctness must be reviewed independently of UI tests.
- Performance claims must be measured in named browser/runtime conditions.
- Re-run CI against the latest PR head before promotion.

No merge, draft-to-ready transition, tag, release or deployment is authorized.
