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
