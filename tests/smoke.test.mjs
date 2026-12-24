import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

const root = path.resolve(import.meta.dirname, '..');

test('index.html has Simulated Weights / Real Forward Pass badge and activation selector', () => {
  const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
  assert.match(html, /Simulated Weights \/ Real Forward Pass/);
  assert.match(html, /id="activation-select"/);
  assert.match(html, /value="relu"/);
  assert.match(html, /value="sigmoid"/);
  assert.match(html, /value="tanh"/);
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
