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

test('app.js implements applyActivation for relu, sigmoid, and tanh', () => {
  const js = fs.readFileSync(path.join(root, 'app.js'), 'utf8');
  assert.match(js, /function applyActivation/);
  assert.match(js, /Math\.max\(0,\s*z\)/);
  assert.match(js, /Math\.tanh\(z\)/);
  assert.match(js, /1 \/ \(1 \+ Math\.exp\(-z\)\)/);
});

test('applyActivation produces exact known-answer numerical outputs for relu, sigmoid, and tanh', () => {
  const js = fs.readFileSync(path.join(root, 'app.js'), 'utf8');
  const match = js.match(/function applyActivation\(z,\s*fn\s*=\s*activationFn\)\s*\{[\s\S]*?\n  \}/);
  assert.ok(match, 'applyActivation function should exist in app.js');
  const fnSource = match[0].replace('fn = activationFn', "fn = 'sigmoid'");
  const applyActivation = new Function(`${fnSource}; return applyActivation;`)();

  // ReLU
  assert.equal(applyActivation(-3.5, 'relu'), 0);
  assert.equal(applyActivation(0, 'relu'), 0);
  assert.equal(applyActivation(2.75, 'relu'), 2.75);

  // Sigmoid
  assert.equal(applyActivation(0, 'sigmoid'), 0.5);
  assert.ok(Math.abs(applyActivation(2, 'sigmoid') - 1 / (1 + Math.exp(-2))) < 1e-12);
  assert.ok(Math.abs(applyActivation(-2, 'sigmoid') - 1 / (1 + Math.exp(2))) < 1e-12);

  // Tanh
  assert.equal(applyActivation(0, 'tanh'), 0);
  assert.ok(Math.abs(applyActivation(1.5, 'tanh') - Math.tanh(1.5)) < 1e-12);
  assert.ok(Math.abs(applyActivation(-1.5, 'tanh') - Math.tanh(-1.5)) < 1e-12);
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
  const outRelu = NeuralEngine.forward(net, x, 'relu');
  // a1 = [2.1, 2.55]
  // z2 = [1.0*2.1 - 0.5*2.55 + 0, -0.5*2.1 + 2.0*2.55 + 0.3] = [0.825, 4.35]
  assert.ok(Math.abs(outRelu[0] - 0.825) < 1e-12);
  assert.ok(Math.abs(outRelu[1] - 4.35) < 1e-12);

  const outSoftmax = NeuralEngine.forward(net, x, 'softmax');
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

  const smNet = NeuralEngine.createNetwork([2, 4, 2], { seed: 55, activation: 'softmax' });
  const smRes = NeuralEngine.checkGradients(smNet, dataset2to2, 'softmax', 1e-5);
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
  const circleNet = NeuralEngine.createNetwork(circle.recommendedArch, { seed: 11, activation: 'tanh' });
  const circleStart = NeuralEngine.computeLoss(circleNet, circle.samples, 'tanh');
  const circleEnd = NeuralEngine.trainStep(circleNet, circle.samples, {
    learningRate: 0.5,
    epochs: 300,
    activation: 'tanh',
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
  assert.match(js, /function escapeHtml/);
  assert.doesNotMatch(js, /p\.edge\.dst\.activation\s*=/);
  assert.doesNotMatch(js, /li\.innerHTML\s*=\s*`<span>\$\{cmd\.name\}/);
});
