import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const NeuralEngine = require('../neural-engine.js');

const root = path.resolve(import.meta.dirname, '..');

test('index.html has Simulated Weights / Real Forward Pass badge and activation selector', () => {
  const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
  assert.match(html, /Simulated Weights \/ Real Forward Pass/);
  assert.match(html, /id="activation-select"/);
  assert.match(html, /value="relu"/);
  assert.match(html, /value="sigmoid"/);
  assert.match(html, /value="tanh"/);
  assert.match(html, /value="softmax"/);
  assert.match(html, /id="btn-randomize-inputs"/);
  assert.match(html, /id="btn-grad-check"/);
});

test('NeuralEngine.applyActivation produces exact known-answer numerical outputs for relu, sigmoid, tanh, and linear', () => {
  // ReLU
  assert.equal(NeuralEngine.applyActivation(-3.5, 'relu'), 0);
  assert.equal(NeuralEngine.applyActivation(0, 'relu'), 0);
  assert.equal(NeuralEngine.applyActivation(2.75, 'relu'), 2.75);

  // Sigmoid
  assert.equal(NeuralEngine.applyActivation(0, 'sigmoid'), 0.5);
  assert.ok(Math.abs(NeuralEngine.applyActivation(2, 'sigmoid') - 1 / (1 + Math.exp(-2))) < 1e-12);
  assert.ok(Math.abs(NeuralEngine.applyActivation(-2, 'sigmoid') - 1 / (1 + Math.exp(2))) < 1e-12);

  // Tanh
  assert.equal(NeuralEngine.applyActivation(0, 'tanh'), 0);
  assert.ok(Math.abs(NeuralEngine.applyActivation(1.5, 'tanh') - Math.tanh(1.5)) < 1e-12);
  assert.ok(Math.abs(NeuralEngine.applyActivation(-1.5, 'tanh') - Math.tanh(-1.5)) < 1e-12);

  // Linear
  assert.equal(NeuralEngine.applyActivation(-4.25, 'linear'), -4.25);
  assert.equal(NeuralEngine.applyActivation(3.5, 'linear'), 3.5);
});

test('NeuralEngine seeded PRNG creates deterministic identical networks', () => {
  const netA = NeuralEngine.createNetwork([2, 4, 1], { seed: 777, activation: 'tanh' });
  const netB = NeuralEngine.createNetwork([2, 4, 1], { seed: 777, activation: 'tanh' });
  const netC = NeuralEngine.createNetwork([2, 4, 1], { seed: 778, activation: 'tanh' });

  assert.deepEqual(netA.weights, netB.weights);
  assert.deepEqual(netA.biases, netB.biases);
  assert.deepEqual(netA.activations, netB.activations);
  assert.notDeepEqual(netA.weights, netC.weights);
});

test('NeuralEngine forward computes exact z = W*a + b and activations for sigmoid, relu, tanh, softmax', () => {
  const net = NeuralEngine.createNetwork([2, 2, 2], { seed: 1 });
  net.weights[1] = [
    [0.5, -1.0],
    [1.5, 0.25],
  ];
  net.biases[1] = [0.1, -0.2];
  net.weights[2] = [
    [1.0, -0.5],
    [-0.5, 2.0],
  ];
  net.biases[2] = [0.0, 0.3];

  const x = [2.0, -1.0];
  // z1 = [0.5*2 + (-1)*(-1) + 0.1, 1.5*2 + 0.25*(-1) - 0.2] = [2.1, 2.55]
  const outRelu = NeuralEngine.forward(net, x, { hiddenActivation: 'relu', outputActivation: 'linear' });
  // a1 = [2.1, 2.55]
  // z2 = [1.0*2.1 - 0.5*2.55 + 0, -0.5*2.1 + 2.0*2.55 + 0.3] = [0.825, 4.35]
  assert.ok(Math.abs(outRelu[0] - 0.825) < 1e-12);
  assert.ok(Math.abs(outRelu[1] - 4.35) < 1e-12);

  const outSoftmax = NeuralEngine.forward(net, x, { hiddenActivation: 'relu', outputActivation: 'softmax' });
  const sumSoftmax = outSoftmax[0] + outSoftmax[1];
  assert.ok(Math.abs(sumSoftmax - 1) < 1e-12);
  assert.ok(outSoftmax[0] > 0 && outSoftmax[1] > 0);

  // Shift invariance of softmax
  const shifted = NeuralEngine.activateLayer([1000, 1002], 'softmax');
  const unshifted = NeuralEngine.activateLayer([0, 2], 'softmax');
  assert.ok(Math.abs(shifted[0] - unshifted[0]) < 1e-12);
  assert.ok(Math.abs(shifted[1] - unshifted[1]) < 1e-12);
});

test('NeuralEngine analytical backpropagation matches numerical gradients across all activations', () => {
  const dataset2to1 = [
    { input: [0.3, -0.7], target: [0.8] },
    { input: [-0.4, 0.9], target: [0.2] },
  ];
  const dataset2to2 = [
    { input: [0.3, -0.7], target: [1, 0] },
    { input: [-0.4, 0.9], target: [0, 1] },
  ];

  for (const act of ['sigmoid', 'tanh']) {
    const net = NeuralEngine.createNetwork([2, 3, 1], { seed: 99, activation: act });
    const res = NeuralEngine.checkGradients(net, dataset2to1, act, 1e-5);
    assert.ok(
      res.maxRelError < 1e-6,
      `${act} gradient check failed: maxRelError=${res.maxRelError}`
    );
  }

  // ReLU check with strictly positive biases so neurons stay away from z=0 kink
  const reluNet = NeuralEngine.createNetwork([2, 3, 2], { seed: 12, activation: 'relu' });
  reluNet.biases[1] = [1.5, 1.5, 1.5];
  reluNet.biases[2] = [1.5, 1.5];
  const reluRes = NeuralEngine.checkGradients(reluNet, dataset2to2, 'relu', 1e-5);
  assert.ok(
    reluRes.maxRelError < 1e-6,
    `relu gradient check failed: maxRelError=${reluRes.maxRelError}`
  );

  const smNet = NeuralEngine.createNetwork([2, 4, 2], { seed: 55, hiddenActivation: 'tanh', outputActivation: 'softmax' });
  const smRes = NeuralEngine.checkGradients(smNet, dataset2to2, undefined, 1e-5);
  assert.ok(
    smRes.maxRelError < 1e-6,
    `softmax gradient check failed: maxRelError=${smRes.maxRelError}`
  );
});

test('NeuralEngine trains XOR to 100% accuracy and reduces loss on 2D datasets', () => {
  const xor = NeuralEngine.getDataset('xor', 42);
  const xorNet = NeuralEngine.createNetwork(xor.recommendedArch, { seed: 7, activation: 'tanh' });
  const initialLoss = NeuralEngine.computeLoss(xorNet, xor.samples, 'tanh');
  const result = NeuralEngine.trainStep(xorNet, xor.samples, {
    learningRate: 0.4,
    epochs: 800,
    activation: 'tanh',
  });
  assert.ok(result.loss < initialLoss * 0.1, `Expected XOR loss to drop sharply: ${result.loss}`);
  assert.equal(result.accuracy, 1, 'Expected XOR accuracy to reach 100%');

  const circle = NeuralEngine.getDataset('circle', 42);
  const circleNet = NeuralEngine.createNetwork(circle.recommendedArch, {
    seed: 11,
    hiddenActivation: 'tanh',
    outputActivation: 'softmax',
  });
  const circleStart = NeuralEngine.computeLoss(circleNet, circle.samples);
  const circleEnd = NeuralEngine.trainStep(circleNet, circle.samples, {
    learningRate: 0.5,
    epochs: 300,
  });
  assert.ok(circleEnd.loss < circleStart, '2D Circle loss should decrease during training');
  assert.ok(circleEnd.accuracy >= 0.85, `Expected circle accuracy >= 85%, got ${circleEnd.accuracy}`);
});

test('NeuralEngine edge cases: empty dataset, invalid architecture, and moons dataset convergence', () => {
  assert.throws(() => NeuralEngine.createNetwork([4]), /at least 2 layers/);
  assert.throws(() => NeuralEngine.getDataset('unknown'), /Unknown dataset/);

  const net = NeuralEngine.createNetwork([2, 3, 1], { seed: 5 });
  assert.equal(NeuralEngine.computeLoss(net, []), 0);
  assert.equal(NeuralEngine.computeAccuracy(net, []), 0);
  const emptyStep = NeuralEngine.trainStep(net, [], { learningRate: 0.5, epochs: 1 });
  assert.equal(emptyStep.epochsRun, 0);
  const emptyGrads = NeuralEngine.computeGradients(net, []);
  assert.equal(emptyGrads.loss, 0);
  assert.equal(emptyGrads.accuracy, 0);
  const emptyCheck = NeuralEngine.checkGradients(net, []);
  assert.equal(emptyCheck.passed, false);
  assert.equal(emptyCheck.paramCount, 0);

  const moons = NeuralEngine.getDataset('moons', 42);
  const moonsNet = NeuralEngine.createNetwork(moons.recommendedArch, { seed: 21, activation: 'tanh' });
  const mStart = NeuralEngine.computeLoss(moonsNet, moons.samples, 'tanh');
  const mEnd = NeuralEngine.trainStep(moonsNet, moons.samples, {
    learningRate: 0.5,
    epochs: 300,
    activation: 'tanh',
  });
  assert.ok(mEnd.loss < mStart, 'Moons loss should decrease during training');
  assert.ok(mEnd.accuracy >= 0.85, `Expected moons accuracy >= 85%, got ${mEnd.accuracy}`);
});

test('P0 regressions: pulses decoupled from math, dirty flags used, renderCommands escaped', () => {
  const js = fs.readFileSync(path.join(root, 'app.js'), 'utf8');
  assert.match(js, /inspectorDirty/);
  assert.match(js, /heatmapDirty/);
  assert.doesNotMatch(js, /p\.edge\.dst\.activation\s*=/);
  assert.doesNotMatch(js, /li\.innerHTML\s*=\s*`<span>\$\{cmd\.name\}/);
});

test('Sprint 4: activation separation, validation, and softmax restrictions', () => {
  assert.throws(() => NeuralEngine.createNetwork([2, 4, 2], { hiddenActivation: 'softmax' }), /Invalid hidden activation/);
  assert.throws(() => NeuralEngine.createNetwork([2, 4, 2], { hiddenActivation: 'bogus' }), /Invalid hidden activation/);
  assert.throws(() => NeuralEngine.createNetwork([2, 4, 2], { outputActivation: 'bogus' }), /Invalid output activation/);
  assert.throws(() => NeuralEngine.createNetwork([2, 4, 1], { outputActivation: 'softmax' }), /outputDim > 1/);
  assert.throws(() => NeuralEngine.applyActivation(1, 'unknown'), /Unknown activation/);
});

test('Sprint 4: invalid architecture dimensions and dataset sample length validation', () => {
  assert.throws(() => NeuralEngine.createNetwork([2, 0, 1]), /Invalid layer dimension/);
  assert.throws(() => NeuralEngine.createNetwork([2, -3, 1]), /Invalid layer dimension/);
  assert.throws(() => NeuralEngine.createNetwork([2, 2.5, 1]), /Invalid layer dimension/);

  const net = NeuralEngine.createNetwork([2, 4, 1], { seed: 42 });
  assert.throws(() => NeuralEngine.computeLoss(net, [{ input: [1], target: [0] }]), /input length mismatch/);
  assert.throws(() => NeuralEngine.computeLoss(net, [{ input: [1, 0], target: [0, 1] }]), /target length mismatch/);
});

test('Sprint 4: NaN/Infinity guards in checkGradients and isSampleCorrect', () => {
  assert.equal(NeuralEngine.isSampleCorrect([NaN], [1]), false);
  assert.equal(NeuralEngine.isSampleCorrect([Infinity], [0]), false);
  assert.equal(NeuralEngine.isSampleCorrect([0.9, NaN], [1, 0]), false);

  const net = NeuralEngine.createNetwork([2, 3, 1], { seed: 42 });
  net.weights[1][0][0] = NaN;
  const ds = NeuralEngine.getDataset('xor').samples;
  const check = NeuralEngine.checkGradients(net, ds);
  assert.equal(check.passed, false);
});

test('Sprint 4: numerical gradient check passes for hidden+output combinations including softmax+CE and linear', () => {
  const circle = NeuralEngine.getDataset('circle', 42).samples.slice(0, 8);
  const combos = [
    { hiddenActivation: 'tanh', outputActivation: 'sigmoid' },
    { hiddenActivation: 'relu', outputActivation: 'sigmoid' },
    { hiddenActivation: 'tanh', outputActivation: 'softmax' },
    { hiddenActivation: 'sigmoid', outputActivation: 'linear' },
  ];
  for (const combo of combos) {
    const net = NeuralEngine.createNetwork([2, 4, 2], { seed: 123, ...combo });
    const check = NeuralEngine.checkGradients(net, circle);
    assert.equal(check.passed, true, `Gradient check failed for ${combo.hiddenActivation}+${combo.outputActivation}: maxRelError=${check.maxRelError}`);
  }
});

test('Sprint 4: default XOR and Circle configurations converge to >= 95% accuracy deterministically', () => {
  // XOR
  const xor = NeuralEngine.getDataset('xor', 42);
  const xorNet = NeuralEngine.createNetwork(xor.recommendedArch, {
    seed: 42,
    hiddenActivation: 'tanh',
    outputActivation: 'sigmoid',
  });
  const xorRes = NeuralEngine.trainStep(xorNet, xor.samples, { learningRate: 0.5, epochs: 400 });
  assert.ok(xorRes.accuracy >= 0.95, `XOR accuracy ${xorRes.accuracy} < 0.95`);

  // Circle
  const circle = NeuralEngine.getDataset('circle', 42);
  const circleNet = NeuralEngine.createNetwork(circle.recommendedArch, {
    seed: 42,
    hiddenActivation: 'tanh',
    outputActivation: 'softmax',
  });
  const circleRes = NeuralEngine.trainStep(circleNet, circle.samples, { learningRate: 0.5, epochs: 400 });
  assert.ok(circleRes.accuracy >= 0.95, `Circle accuracy ${circleRes.accuracy} < 0.95`);
});


test('NeuralEngine rejects non-finite dataset values and oversized browser workloads', () => {
  const net = NeuralEngine.createNetwork([2, 3, 1], { seed: 42 });
  assert.throws(
    () => NeuralEngine.computeLoss(net, [{ input: [0.2, NaN], target: [1] }]),
    /inputs must all be finite/
  );
  assert.throws(
    () => NeuralEngine.trainStep(net, [{ input: [0.2, 0.3], target: [Infinity] }]),
    /targets must all be finite/
  );
  assert.throws(
    () => NeuralEngine.createNetwork([2, 512, 512, 1]),
    /100000-parameter browser safety limit/
  );
  assert.throws(
    () => NeuralEngine.createNetwork([2, 1025, 1]),
    /allowed range: 1–1024/
  );
  assert.throws(
    () => NeuralEngine.createNetwork(Array(17).fill(2)),
    /cannot exceed 16 layers/
  );
});
