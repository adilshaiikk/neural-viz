(function (global) {
  'use strict';

  function createRng(seed = 42) {
    let s = seed >>> 0;
    return function nextRandom() {
      s = (s + 0x6d2b79f5) | 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  const HIDDEN_ACTIVATIONS = new Set(['tanh', 'relu', 'sigmoid']);
  const OUTPUT_ACTIVATIONS = new Set(['sigmoid', 'softmax', 'linear']);

  function validateActivations(hiddenActivation, outputActivation, outputDim) {
    if (!HIDDEN_ACTIVATIONS.has(hiddenActivation)) {
      throw new Error(
        `Invalid hidden activation "${hiddenActivation}". Allowed: tanh, relu, sigmoid`
      );
    }
    if (!OUTPUT_ACTIVATIONS.has(outputActivation)) {
      throw new Error(
        `Invalid output activation "${outputActivation}". Allowed: sigmoid, softmax, linear`
      );
    }
    if (outputActivation === 'softmax' && outputDim === 1) {
      throw new Error('softmax output activation requires outputDim > 1');
    }
  }

  function applyActivation(z, fn = 'sigmoid') {
    if (fn === 'linear') return z;
    if (fn === 'relu') return Math.max(0, z);
    if (fn === 'tanh') return Math.tanh(z);
    if (fn === 'sigmoid') {
      if (z >= 0) {
        return 1 / (1 + Math.exp(-z));
      }
      const ez = Math.exp(z);
      return ez / (1 + ez);
    }
    throw new Error(`Unknown activation: ${fn}`);
  }

  function activateLayer(zVec, fn = 'sigmoid') {
    if (fn === 'softmax') {
      let maxZ = -Infinity;
      for (let i = 0; i < zVec.length; i++) {
        if (zVec[i] > maxZ) maxZ = zVec[i];
      }
      const exps = new Array(zVec.length);
      let sum = 0;
      for (let i = 0; i < zVec.length; i++) {
        const e = Math.exp(zVec[i] - maxZ);
        exps[i] = e;
        sum += e;
      }
      const out = new Array(zVec.length);
      for (let i = 0; i < zVec.length; i++) {
        out[i] = exps[i] / sum;
      }
      return out;
    }
    const out = new Array(zVec.length);
    for (let i = 0; i < zVec.length; i++) {
      out[i] = applyActivation(zVec[i], fn);
    }
    return out;
  }

  function createNetwork(architecture, options = {}) {
    if (!Array.isArray(architecture) || architecture.length < 2) {
      throw new Error('Architecture must have at least 2 layers');
    }
    if (architecture.length > 16) {
      throw new RangeError('Architecture cannot exceed 16 layers.');
    }
    let parameterCount = 0;
    for (let i = 0; i < architecture.length; i++) {
      if (!Number.isInteger(architecture[i]) || architecture[i] <= 0 || architecture[i] > 1024) {
        throw new Error(`Invalid layer dimension at index ${i}: ${architecture[i]} (allowed range: 1–1024)`);
      }
      if (i > 0) parameterCount += architecture[i - 1] * architecture[i] + architecture[i];
    }
    if (parameterCount > 100000) {
      throw new RangeError(`Network exceeds the 100000-parameter browser safety limit (${parameterCount}).`);
    }
    const seed = Number.isFinite(options.seed) ? options.seed : 42;
    const hiddenActivation = options.hiddenActivation || options.activation || 'tanh';
    const outputActivation = options.outputActivation || 'sigmoid';
    const outDim = architecture[architecture.length - 1];
    validateActivations(hiddenActivation, outputActivation, outDim);
    const rng = createRng(seed);

    const numLayers = architecture.length;
    const weights = new Array(numLayers);
    const biases = new Array(numLayers);
    const z = new Array(numLayers);
    const activations = new Array(numLayers);

    weights[0] = null;
    biases[0] = null;
    z[0] = new Array(architecture[0]).fill(0);
    activations[0] = new Array(architecture[0]);
    for (let i = 0; i < architecture[0]; i++) {
      if (Array.isArray(options.inputs) && Number.isFinite(options.inputs[i])) {
        activations[0][i] = options.inputs[i];
      } else {
        activations[0][i] = +(0.2 + rng() * 0.7).toFixed(3);
      }
    }

    for (let l = 1; l < numLayers; l++) {
      const fanIn = architecture[l - 1];
      const fanOut = architecture[l];
      const layerAct = l === numLayers - 1 ? outputActivation : hiddenActivation;
      const scale = layerAct === 'relu' ? Math.sqrt(2 / fanIn) : Math.sqrt(1 / fanIn);
      const layerW = new Array(fanOut);
      const layerB = new Array(fanOut);
      for (let j = 0; j < fanOut; j++) {
        const row = new Array(fanIn);
        for (let i = 0; i < fanIn; i++) {
          row[i] = (rng() * 2 - 1) * scale;
        }
        layerW[j] = row;
        layerB[j] = (rng() * 2 - 1) * 0.5;
      }
      weights[l] = layerW;
      biases[l] = layerB;
      z[l] = new Array(fanOut).fill(0);
      activations[l] = new Array(fanOut).fill(0);
    }

    const net = {
      architecture: architecture.slice(),
      activation: hiddenActivation,
      hiddenActivation,
      outputActivation,
      seed,
      weights,
      biases,
      z,
      activations,
    };

    forward(net, activations[0]);
    return net;
  }

  function resolveActivations(net, activationOverride) {
    const outDim = net.architecture[net.architecture.length - 1];
    let hiddenAct = net.hiddenActivation || net.activation || 'tanh';
    let outputAct = net.outputActivation || 'sigmoid';
    if (typeof activationOverride === 'string') {
      hiddenAct = activationOverride;
    } else if (activationOverride && typeof activationOverride === 'object') {
      if (activationOverride.hiddenActivation) hiddenAct = activationOverride.hiddenActivation;
      if (activationOverride.outputActivation) outputAct = activationOverride.outputActivation;
    }
    validateActivations(hiddenAct, outputAct, outDim);
    return { hiddenAct, outputAct };
  }

  function forward(net, inputVec, activationOverride) {
    const numLayers = net.architecture.length;
    const { hiddenAct, outputAct } = resolveActivations(net, activationOverride);
    if (inputVec) {
      for (let i = 0; i < net.architecture[0]; i++) {
        net.activations[0][i] = Number.isFinite(inputVec[i]) ? inputVec[i] : 0;
        net.z[0][i] = net.activations[0][i];
      }
    }

    for (let l = 1; l < numLayers; l++) {
      const prevA = net.activations[l - 1];
      const layerW = net.weights[l];
      const layerB = net.biases[l];
      const layerZ = net.z[l];
      const fanOut = net.architecture[l];
      const fanIn = net.architecture[l - 1];

      for (let j = 0; j < fanOut; j++) {
        const wRow = layerW[j];
        let sum = layerB[j];
        for (let i = 0; i < fanIn; i++) {
          sum += wRow[i] * prevA[i];
        }
        layerZ[j] = sum;
      }
      const layerAct = l === numLayers - 1 ? outputAct : hiddenAct;
      net.activations[l] = activateLayer(layerZ, layerAct);
    }

    return net.activations[numLayers - 1].slice();
  }

  function isSampleCorrect(output, target) {
    if (!Array.isArray(output) || !Array.isArray(target) || output.length === 0) {
      return false;
    }
    for (let i = 0; i < output.length; i++) {
      if (!Number.isFinite(output[i]) || !Number.isFinite(target[i])) {
        return false;
      }
    }
    if (output.length === 1) {
      const pred = output[0] >= 0.5 ? 1 : 0;
      const expected = target[0] >= 0.5 ? 1 : 0;
      return pred === expected;
    }
    let predIdx = 0;
    let targetIdx = 0;
    for (let k = 1; k < output.length; k++) {
      if (output[k] > output[predIdx]) predIdx = k;
      if (target[k] > target[targetIdx]) targetIdx = k;
    }
    return predIdx === targetIdx;
  }

  function validateDataset(net, dataset) {
    if (!dataset || !dataset.length) return;
    if (!Array.isArray(dataset) || dataset.length > 50000) {
      throw new RangeError('Dataset must be an array containing no more than 50000 samples.');
    }
    const inDim = net.architecture[0];
    const outDim = net.architecture[net.architecture.length - 1];
    for (let s = 0; s < dataset.length; s++) {
      const sample = dataset[s];
      if (!sample || !Array.isArray(sample.input) || sample.input.length !== inDim) {
        throw new Error(
          `Dataset sample ${s} input length mismatch: expected ${inDim}, got ${sample && sample.input ? sample.input.length : 'invalid'}`
        );
      }
      if (!Array.isArray(sample.target) || sample.target.length !== outDim) {
        throw new Error(
          `Dataset sample ${s} target length mismatch: expected ${outDim}, got ${sample && sample.target ? sample.target.length : 'invalid'}`
        );
      }
      if (!sample.input.every(Number.isFinite)) {
        throw new TypeError(`Dataset sample ${s} inputs must all be finite numbers.`);
      }
      if (!sample.target.every(Number.isFinite)) {
        throw new TypeError(`Dataset sample ${s} targets must all be finite numbers.`);
      }
    }
  }

  function computeLoss(net, dataset, activationOverride) {
    if (!dataset || !dataset.length) return 0;
    validateDataset(net, dataset);
    const { outputAct } = resolveActivations(net, activationOverride);
    const savedInputs = net.activations[0].slice();
    const outDim = net.architecture[net.architecture.length - 1];
    let totalLoss = 0;

    for (let s = 0; s < dataset.length; s++) {
      const sample = dataset[s];
      const out = forward(net, sample.input, activationOverride);
      if (outputAct === 'softmax') {
        for (let k = 0; k < outDim; k++) {
          if (sample.target[k] > 0) {
            totalLoss -= sample.target[k] * Math.log(Math.max(out[k], 1e-15));
          }
        }
      } else {
        for (let k = 0; k < outDim; k++) {
          const diff = out[k] - sample.target[k];
          totalLoss += diff * diff;
        }
      }
    }

    forward(net, savedInputs, activationOverride);
    return outputAct === 'softmax'
      ? totalLoss / dataset.length
      : totalLoss / (dataset.length * outDim);
  }

  function computeAccuracy(net, dataset, activationOverride) {
    if (!dataset || !dataset.length) return 0;
    validateDataset(net, dataset);
    const savedInputs = net.activations[0].slice();
    let correct = 0;
    for (let s = 0; s < dataset.length; s++) {
      const out = forward(net, dataset[s].input, activationOverride);
      if (isSampleCorrect(out, dataset[s].target)) correct++;
    }
    forward(net, savedInputs, activationOverride);
    return correct / dataset.length;
  }

  function computeGradients(net, dataset, activationOverride) {
    const numLayers = net.architecture.length;
    const outDim = net.architecture[numLayers - 1];
    const nSamples = dataset ? dataset.length : 0;
    const { hiddenAct, outputAct } = resolveActivations(net, activationOverride);
    const savedInputs = net.activations[0].slice();

    const dWeights = new Array(numLayers);
    const dBiases = new Array(numLayers);
    dWeights[0] = null;
    dBiases[0] = null;
    for (let l = 1; l < numLayers; l++) {
      const fanOut = net.architecture[l];
      const fanIn = net.architecture[l - 1];
      dBiases[l] = new Array(fanOut).fill(0);
      dWeights[l] = Array.from({ length: fanOut }, () => new Array(fanIn).fill(0));
    }

    if (nSamples === 0) {
      return {
        loss: 0,
        accuracy: 0,
        dWeights,
        dBiases,
      };
    }

    validateDataset(net, dataset);

    let totalLoss = 0;
    let correct = 0;
    const mseScale = 2 / (nSamples * outDim);

    for (let s = 0; s < nSamples; s++) {
      const sample = dataset[s];
      const out = forward(net, sample.input, activationOverride);
      if (isSampleCorrect(out, sample.target)) correct++;

      let dA = new Array(outDim);
      if (outputAct === 'softmax') {
        for (let k = 0; k < outDim; k++) {
          if (sample.target[k] > 0) {
            totalLoss -= sample.target[k] * Math.log(Math.max(out[k], 1e-15));
          }
          dA[k] = (out[k] - sample.target[k]) / nSamples;
        }
      } else {
        for (let k = 0; k < outDim; k++) {
          const diff = out[k] - sample.target[k];
          totalLoss += diff * diff;
          dA[k] = mseScale * diff;
        }
      }

      for (let l = numLayers - 1; l >= 1; l--) {
        const fanOut = net.architecture[l];
        const fanIn = net.architecture[l - 1];
        const layerA = net.activations[l];
        const layerZ = net.z[l];
        const prevA = net.activations[l - 1];
        const layerW = net.weights[l];
        const layerAct = l === numLayers - 1 ? outputAct : hiddenAct;

        const delta = new Array(fanOut);
        if (layerAct === 'softmax') {
          for (let j = 0; j < fanOut; j++) {
            delta[j] = dA[j];
          }
        } else if (layerAct === 'linear') {
          for (let j = 0; j < fanOut; j++) {
            delta[j] = dA[j];
          }
        } else if (layerAct === 'tanh') {
          for (let j = 0; j < fanOut; j++) {
            const a = layerA[j];
            delta[j] = dA[j] * (1 - a * a);
          }
        } else if (layerAct === 'relu') {
          for (let j = 0; j < fanOut; j++) {
            delta[j] = layerZ[j] > 0 ? dA[j] : 0;
          }
        } else {
          for (let j = 0; j < fanOut; j++) {
            const a = layerA[j];
            delta[j] = dA[j] * a * (1 - a);
          }
        }

        for (let j = 0; j < fanOut; j++) {
          dBiases[l][j] += delta[j];
          const dwRow = dWeights[l][j];
          const d = delta[j];
          for (let i = 0; i < fanIn; i++) {
            dwRow[i] += d * prevA[i];
          }
        }

        if (l > 1) {
          const prevDA = new Array(fanIn).fill(0);
          for (let j = 0; j < fanOut; j++) {
            const wRow = layerW[j];
            const d = delta[j];
            for (let i = 0; i < fanIn; i++) {
              prevDA[i] += wRow[i] * d;
            }
          }
          dA = prevDA;
        }
      }
    }

    forward(net, savedInputs, activationOverride);

    return {
      loss: outputAct === 'softmax' ? totalLoss / nSamples : totalLoss / (nSamples * outDim),
      accuracy: correct / nSamples,
      dWeights,
      dBiases,
    };
  }

  function trainStep(net, dataset, options = {}) {
    if (!dataset || !dataset.length) {
      return { loss: 0, accuracy: 0, epochsRun: 0 };
    }
    validateDataset(net, dataset);
    const lr = Number.isFinite(options.learningRate) ? options.learningRate : 0.5;
    const epochs = Math.max(1, Math.floor(options.epochs || 1));
    const activationOverride = options.hiddenActivation || options.outputActivation
      ? {
          hiddenActivation: options.hiddenActivation || net.hiddenActivation || net.activation,
          outputActivation: options.outputActivation || net.outputActivation || 'sigmoid',
        }
      : options.activation;
    const numLayers = net.architecture.length;

    let lastMetrics = null;
    for (let ep = 0; ep < epochs; ep++) {
      const grads = computeGradients(net, dataset, activationOverride);
      for (let l = 1; l < numLayers; l++) {
        const fanOut = net.architecture[l];
        const fanIn = net.architecture[l - 1];
        for (let j = 0; j < fanOut; j++) {
          net.biases[l][j] -= lr * grads.dBiases[l][j];
          for (let i = 0; i < fanIn; i++) {
            net.weights[l][j][i] -= lr * grads.dWeights[l][j][i];
          }
        }
      }
      lastMetrics = grads;
    }

    const loss = computeLoss(net, dataset, activationOverride);
    const accuracy = computeAccuracy(net, dataset, activationOverride);

    return {
      loss,
      accuracy,
      epochsRun: epochs,
      prevLoss: lastMetrics.loss,
    };
  }

  function checkGradients(net, dataset, activationOverride, eps = 1e-5) {
    if (!dataset || !dataset.length) {
      return {
        maxRelError: 0,
        maxAbsError: 0,
        paramCount: 0,
        passed: false,
      };
    }
    validateDataset(net, dataset);
    const analytical = computeGradients(net, dataset, activationOverride);
    const numLayers = net.architecture.length;
    let maxRelError = 0;
    let maxAbsError = 0;
    let paramCount = 0;
    let hasNonFinite = !Number.isFinite(analytical.loss);

    function recordError(anal, num) {
      paramCount++;
      if (!Number.isFinite(anal) || !Number.isFinite(num)) {
        hasNonFinite = true;
        return;
      }
      const absErr = Math.abs(anal - num);
      const denom = Math.max(1e-8, Math.abs(anal) + Math.abs(num));
      const relErr = absErr / denom;
      if (!Number.isFinite(absErr) || !Number.isFinite(relErr)) {
        hasNonFinite = true;
        return;
      }
      if (absErr > maxAbsError) maxAbsError = absErr;
      if (relErr > maxRelError) maxRelError = relErr;
    }

    for (let l = 1; l < numLayers; l++) {
      const fanOut = net.architecture[l];
      const fanIn = net.architecture[l - 1];

      for (let j = 0; j < fanOut; j++) {
        const origB = net.biases[l][j];
        net.biases[l][j] = origB + eps;
        const lossPlus = computeLoss(net, dataset, activationOverride);
        net.biases[l][j] = origB - eps;
        const lossMinus = computeLoss(net, dataset, activationOverride);
        net.biases[l][j] = origB;
        const numB = (lossPlus - lossMinus) / (2 * eps);
        recordError(analytical.dBiases[l][j], numB);

        for (let i = 0; i < fanIn; i++) {
          const origW = net.weights[l][j][i];
          net.weights[l][j][i] = origW + eps;
          const lPlus = computeLoss(net, dataset, activationOverride);
          net.weights[l][j][i] = origW - eps;
          const lMinus = computeLoss(net, dataset, activationOverride);
          net.weights[l][j][i] = origW;
          const numW = (lPlus - lMinus) / (2 * eps);
          recordError(analytical.dWeights[l][j][i], numW);
        }
      }
    }

    const passed =
      paramCount > 0 &&
      !hasNonFinite &&
      Number.isFinite(maxRelError) &&
      Number.isFinite(maxAbsError) &&
      maxRelError < 1e-5;

    return {
      maxRelError: hasNonFinite ? NaN : maxRelError,
      maxAbsError: hasNonFinite ? NaN : maxAbsError,
      paramCount,
      passed,
    };
  }

  function getDataset(name = 'xor', seed = 42) {
    const rng = createRng(seed);
    if (name === 'xor') {
      return {
        name: 'xor',
        label: 'XOR Logic Gate',
        inputDim: 2,
        outputDim: 1,
        recommendedArch: [2, 4, 1],
        samples: [
          { input: [0, 0], target: [0] },
          { input: [0, 1], target: [1] },
          { input: [1, 0], target: [1] },
          { input: [1, 1], target: [0] },
        ],
      };
    }

    if (name === 'circle') {
      const samples = [];
      for (let i = 0; i < 24; i++) {
        const r = 0.1 + rng() * 0.35;
        const theta = (2 * Math.PI * i) / 24 + (rng() - 0.5) * 0.15;
        samples.push({
          input: [+(r * Math.cos(theta)).toFixed(3), +(r * Math.sin(theta)).toFixed(3)],
          target: [1, 0],
        });
      }
      for (let i = 0; i < 24; i++) {
        const r = 0.72 + rng() * 0.28;
        const theta = (2 * Math.PI * i) / 24 + (rng() - 0.5) * 0.15;
        samples.push({
          input: [+(r * Math.cos(theta)).toFixed(3), +(r * Math.sin(theta)).toFixed(3)],
          target: [0, 1],
        });
      }
      return {
        name: 'circle',
        label: '2D Concentric Circle',
        inputDim: 2,
        outputDim: 2,
        recommendedArch: [2, 6, 2],
        samples,
      };
    }

    if (name === 'moons') {
      const samples = [];
      for (let i = 0; i < 24; i++) {
        const angle = (Math.PI * i) / 23;
        const nx = (rng() - 0.5) * 0.14;
        const ny = (rng() - 0.5) * 0.14;
        samples.push({
          input: [+(Math.cos(angle) + nx).toFixed(3), +(Math.sin(angle) + ny).toFixed(3)],
          target: [1, 0],
        });
      }
      for (let i = 0; i < 24; i++) {
        const angle = (Math.PI * i) / 23;
        const nx = (rng() - 0.5) * 0.14;
        const ny = (rng() - 0.5) * 0.14;
        samples.push({
          input: [+(1 - Math.cos(angle) + nx).toFixed(3), +(0.5 - Math.sin(angle) + ny).toFixed(3)],
          target: [0, 1],
        });
      }
      return {
        name: 'moons',
        label: '2D Two Moons',
        inputDim: 2,
        outputDim: 2,
        recommendedArch: [2, 8, 2],
        samples,
      };
    }

    throw new Error(`Unknown dataset: ${name}`);
  }

  const NeuralEngine = {
    HIDDEN_ACTIVATIONS,
    OUTPUT_ACTIVATIONS,
    createRng,
    validateActivations,
    validateDataset,
    isSampleCorrect,
    applyActivation,
    activateLayer,
    createNetwork,
    forward,
    computeLoss,
    computeAccuracy,
    computeGradients,
    trainStep,
    checkGradients,
    getDataset,
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = NeuralEngine;
  } else {
    global.NeuralEngine = NeuralEngine;
  }
})(typeof globalThis !== 'undefined' ? globalThis : window);
