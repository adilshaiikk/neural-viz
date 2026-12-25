(() => {
  const Engine = window.NeuralEngine;
  if (!Engine) {
    throw new Error('NeuralEngine must be loaded before app.js');
  }

  const canvas = document.getElementById('neural-canvas');
  const ctx = canvas.getContext('2d');
  const heatmapCanvas = document.getElementById('heatmap-canvas');
  const hctx = heatmapCanvas.getContext('2d');
  const trainingChart = document.getElementById('training-chart');
  const tctx = trainingChart ? trainingChart.getContext('2d') : null;
  const spotlight = document.getElementById('spotlight');

  const inspectorContent = document.getElementById('inspector-content');
  const inspectorBadge = document.getElementById('inspector-badge');
  const archLabel = document.getElementById('arch-label');
  const fpsLabel = document.getElementById('fps-label');
  const presetSelect = document.getElementById('preset-select');
  const activationSelect = document.getElementById('activation-select');
  const speedSlider = document.getElementById('speed-slider');
  const speedValue = document.getElementById('speed-value');
  const btnPulse = document.getElementById('btn-pulse');
  const btnPause = document.getElementById('btn-pause');
  const btnAuto = document.getElementById('btn-auto');
  const btnRandomize = document.getElementById('btn-randomize');
  const btnRandomizeInputs = document.getElementById('btn-randomize-inputs');
  const btnCmd = document.getElementById('btn-cmd');

  const heatmapModeChip = document.getElementById('heatmap-mode-chip');
  const heatmapMinEl = document.getElementById('heatmap-min');
  const heatmapMaxEl = document.getElementById('heatmap-max');
  const heatmapLegendBar = document.getElementById('heatmap-legend-bar');

  // Training controls
  const datasetSelect = document.getElementById('dataset-select');
  const lrInput = document.getElementById('lr-input');
  const epochsInput = document.getElementById('epochs-input');
  const btnTrainStep = document.getElementById('btn-train-step');
  const btnTrainStart = document.getElementById('btn-train-start');
  const btnTrainPause = document.getElementById('btn-train-pause');
  const btnTrainReset = document.getElementById('btn-train-reset');
  const btnGradCheck = document.getElementById('btn-grad-check');
  const trainStatusChip = document.getElementById('train-status-chip');
  const trainEpochEl = document.getElementById('train-epoch');
  const trainLossEl = document.getElementById('train-loss');
  const trainAccEl = document.getElementById('train-acc');
  const gradCheckReadout = document.getElementById('grad-check-readout');

  const cmdBackdrop = document.getElementById('cmd-backdrop');
  const cmdInput = document.getElementById('cmd-input');
  const cmdList = document.getElementById('cmd-list');

  let architecture = [4, 8, 8, 6, 3];
  let activationFn = 'sigmoid';
  let weightSeed = 101;
  let inputSeed = 500;
  let net = null;
  let layers = [];
  let edges = [];
  let pulses = [];
  let selectedNode = null;
  let hoveredNode = null;

  let autoPulse = true;
  let isPaused = false;
  let pulseSpeed = 1.2;
  let lastAutoPulse = 0;

  let inspectorDirty = true;
  let heatmapDirty = true;

  // Training state
  let currentDataset = Engine.getDataset('xor', 42);
  let isTraining = false;
  let epochCount = 0;
  let targetEpochs = 400;
  let trainHistory = [];

  // Kinetic typography setup
  document.querySelectorAll('[data-kinetic]').forEach((el) => {
    const text = el.dataset.kinetic || el.textContent;
    el.textContent = '';
    [...text].forEach((ch, idx) => {
      const span = document.createElement('span');
      span.className = 'kinetic-char';
      span.textContent = ch;
      span.style.transitionDelay = `${idx * 25}ms`;
      el.appendChild(span);
    });
  });

  // Cursor-following spotlight
  window.addEventListener('pointermove', (e) => {
    spotlight.style.setProperty('--mx', `${e.clientX}px`);
    spotlight.style.setProperty('--my', `${e.clientY}px`);
  });

  function resizeCanvas() {
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    layoutNetwork(rect.width, rect.height);
  }

  function syncVisualFromNet() {
    if (!net) return;
    for (let l = 0; l < layers.length; l++) {
      for (let i = 0; i < layers[l].length; i++) {
        layers[l][i].activation = net.activations[l][i];
        layers[l][i].bias = l === 0 ? 0 : net.biases[l][i];
      }
    }
    for (const edge of edges) {
      edge.weight = net.weights[edge.dst.layer][edge.dst.index][edge.src.index];
    }
  }

  function buildNetwork(arch, seedOverride = weightSeed) {
    architecture = arch.slice();
    net = Engine.createNetwork(architecture, {
      seed: seedOverride,
      activation: activationFn,
    });

    layers = architecture.map((count, layerIdx) => {
      const nodes = [];
      for (let i = 0; i < count; i++) {
        nodes.push({
          id: `L${layerIdx}-N${i}`,
          layer: layerIdx,
          index: i,
          x: 0,
          y: 0,
          activation: net.activations[layerIdx][i],
          bias: layerIdx === 0 ? 0 : net.biases[layerIdx][i],
          glow: 0,
        });
      }
      return nodes;
    });

    edges = [];
    for (let l = 0; l < layers.length - 1; l++) {
      for (const src of layers[l]) {
        for (const dst of layers[l + 1]) {
          edges.push({
            src,
            dst,
            weight: net.weights[l + 1][dst.index][src.index],
          });
        }
      }
    }

    selectedNode = null;
    pulses = [];
    inspectorDirty = true;
    heatmapDirty = true;
    archLabel.textContent = `Architecture: ${architecture.join(' → ')}`;
    const rect = canvas.parentElement.getBoundingClientRect();
    layoutNetwork(rect.width, rect.height);
    renderInputVectorControls();
    runLiveForwardPass();
  }

  function runLiveForwardPass() {
    if (!net || !layers.length) return;
    Engine.forward(net, net.activations[0], activationFn);
    syncVisualFromNet();

    const outPreview = document.getElementById('output-preview');
    if (outPreview && layers.length) {
      const vals = layers[layers.length - 1].map((n) => n.activation.toFixed(2)).join(', ');
      outPreview.textContent = `Out: [${vals}]`;
    }

    heatmapDirty = true;
    if (selectedNode) {
      const actEl = document.getElementById('inspector-act-val');
      if (actEl) {
        actEl.textContent = selectedNode.activation.toFixed(4);
      } else {
        inspectorDirty = true;
      }
    }
  }

  function randomizeInputs() {
    if (!net || !layers.length) return;
    const rng = Engine.createRng(++inputSeed);
    for (let i = 0; i < net.architecture[0]; i++) {
      const v = +(0.1 + rng() * 0.85).toFixed(2);
      net.activations[0][i] = v;
      layers[0][i].glow = 1;
    }
    renderInputVectorControls();
    runLiveForwardPass();
    inspectorDirty = true;
  }

  function renderInputVectorControls() {
    const container = document.getElementById('input-vector-controls');
    if (!container || !layers.length) return;
    container.innerHTML = '';
    layers[0].forEach((node, idx) => {
      const row = document.createElement('label');
      row.className = 'control-row';
      const label = document.createElement('span');
      label.textContent = `x${idx} `;
      const valSpan = document.createElement('span');
      valSpan.className = 'muted';
      valSpan.textContent = net.activations[0][idx].toFixed(2);
      label.appendChild(valSpan);

      const input = document.createElement('input');
      input.type = 'number';
      input.step = '0.05';
      input.min = '-5';
      input.max = '5';
      input.value = net.activations[0][idx].toFixed(2);
      input.addEventListener('input', (e) => {
        const v = parseFloat(e.target.value);
        if (!Number.isFinite(v)) return;
        net.activations[0][idx] = v;
        node.activation = v;
        node.glow = 1;
        valSpan.textContent = v.toFixed(2);
        runLiveForwardPass();
      });

      row.appendChild(label);
      row.appendChild(input);
      container.appendChild(row);
    });
  }

  function layoutNetwork(width, height) {
    const padX = Math.max(70, width * 0.1);
    const padY = 64;
    const usableW = Math.max(200, width - padX * 2);
    const usableH = Math.max(200, height - padY * 2);

    layers.forEach((layer, lIdx) => {
      const x = padX + (usableW * lIdx) / Math.max(1, layers.length - 1);
      layer.forEach((node, nIdx) => {
        const step = usableH / Math.max(1, layer.length + 1);
        node.x = x;
        node.y = padY + step * (nIdx + 1);
      });
    });
  }

  // Decoupled visual pulse animation: preserves input vectors & runs exact forward pass
  function triggerForwardPass() {
    if (!layers.length) return;
    runLiveForwardPass();
    layers[0].forEach((n) => {
      n.glow = 1;
    });

    for (let l = 0; l < layers.length - 1; l++) {
      const layerEdges = edges.filter((e) => e.src.layer === l);
      layerEdges.forEach((edge) => {
        if (Math.random() < 0.75) {
          pulses.push({
            edge,
            progress: 0,
            delay: l * 0.22,
          });
        }
      });
    }
  }

  function getMaxReluActivation() {
    let maxVal = 1;
    for (const layer of layers) {
      for (const node of layer) {
        if (node.activation > maxVal) maxVal = node.activation;
      }
    }
    return maxVal;
  }

  function getActivationColors(val, fn, maxRelu) {
    if (fn === 'tanh') {
      const t = Math.max(-1, Math.min(1, val));
      const mag = Math.abs(t);
      if (t >= 0) {
        const r = Math.round(30 + (56 - 30) * mag);
        const g = Math.round(41 + (189 - 41) * mag);
        const b = Math.round(59 + (248 - 59) * mag);
        return {
          nodeFill: `rgb(${r}, ${g}, ${b})`,
          heatFill: `rgb(${r}, ${g}, ${b})`,
        };
      }
      const r = Math.round(30 + (168 - 30) * mag);
      const g = Math.round(41 + (85 - 41) * mag);
      const b = Math.round(59 + (247 - 59) * mag);
      return {
        nodeFill: `rgb(${r}, ${g}, ${b})`,
        heatFill: `rgb(${r}, ${g}, ${b})`,
      };
    }

    const v = fn === 'relu'
      ? Math.max(0, Math.min(1, val / Math.max(1, maxRelu)))
      : Math.max(0, Math.min(1, val));
    const intensity = 0.22 + v * 0.78;
    const hue = 200 + v * 100;
    const light = 16 + v * 48;
    return {
      nodeFill: `rgba(56, 189, 248, ${intensity.toFixed(3)})`,
      heatFill: `hsl(${hue.toFixed(1)}, 88%, ${light.toFixed(1)}%)`,
    };
  }

  function updateInspector(node) {
    if (!node) {
      inspectorBadge.textContent = 'Ready';
      inspectorContent.innerHTML =
        '<p class="muted">Select a neuron on the canvas to inspect or edit its bias and synaptic weights.</p>';
      return;
    }

    const layerNames = ['Input', ...Array(Math.max(0, layers.length - 2)).fill('Hidden'), 'Output'];
    const incomingEdges = edges.filter((e) => e.dst === node);
    const outgoingCount = edges.filter((e) => e.src === node).length;

    inspectorBadge.textContent = node.id;
    inspectorContent.innerHTML = '';

    const headerDiv = document.createElement('div');
    const strong = document.createElement('strong');
    strong.textContent = 'Layer: ';
    headerDiv.appendChild(strong);
    headerDiv.appendChild(
      document.createTextNode(`${layerNames[node.layer] || 'Hidden'} (L${node.layer})`)
    );
    inspectorContent.appendChild(headerDiv);

    const grid = document.createElement('div');
    grid.className = 'stat-grid';

    const stats = [
      { label: 'Activation', value: node.activation.toFixed(4), id: 'inspector-act-val' },
      { label: 'Bias', value: node.layer === 0 ? '—' : node.bias.toFixed(4), id: 'inspector-bias-val' },
      { label: 'Incoming', value: String(incomingEdges.length) },
      { label: 'Outgoing', value: String(outgoingCount) },
    ];

    stats.forEach((st) => {
      const box = document.createElement('div');
      box.className = 'stat-box';
      const lbl = document.createElement('div');
      lbl.className = 'stat-label';
      lbl.textContent = st.label;
      const val = document.createElement('div');
      val.className = 'stat-value';
      if (st.id) val.id = st.id;
      val.textContent = st.value;
      box.appendChild(lbl);
      box.appendChild(val);
      grid.appendChild(box);
    });
    inspectorContent.appendChild(grid);

    if (node.layer > 0) {
      const editList = document.createElement('div');
      editList.className = 'inspector-edit-list';

      const biasRow = document.createElement('label');
      biasRow.className = 'inspector-edit-row';
      const biasLbl = document.createElement('span');
      biasLbl.textContent = `Bias b[${node.layer}][${node.index}]`;
      const biasInput = document.createElement('input');
      biasInput.type = 'number';
      biasInput.step = '0.05';
      biasInput.className = 'inspector-input';
      biasInput.dataset.paramType = 'bias';
      biasInput.value = net.biases[node.layer][node.index].toFixed(3);
      biasInput.addEventListener('input', (e) => {
        const v = parseFloat(e.target.value);
        if (!Number.isFinite(v)) return;
        net.biases[node.layer][node.index] = v;
        node.bias = v;
        const bValEl = document.getElementById('inspector-bias-val');
        if (bValEl) bValEl.textContent = v.toFixed(4);
        runLiveForwardPass();
        refreshDatasetMetricsIfCompatible();
      });
      biasRow.appendChild(biasLbl);
      biasRow.appendChild(biasInput);
      editList.appendChild(biasRow);

      incomingEdges.forEach((edge) => {
        const wRow = document.createElement('label');
        wRow.className = 'inspector-edit-row';
        const wLbl = document.createElement('span');
        wLbl.textContent = `w(${edge.src.id} → ${node.id})`;
        const wInput = document.createElement('input');
        wInput.type = 'number';
        wInput.step = '0.05';
        wInput.className = 'inspector-input';
        wInput.dataset.paramType = 'weight';
        wInput.dataset.srcIndex = String(edge.src.index);
        wInput.value = net.weights[node.layer][node.index][edge.src.index].toFixed(3);
        wInput.addEventListener('input', (e) => {
          const v = parseFloat(e.target.value);
          if (!Number.isFinite(v)) return;
          net.weights[node.layer][node.index][edge.src.index] = v;
          edge.weight = v;
          runLiveForwardPass();
          refreshDatasetMetricsIfCompatible();
        });
        wRow.appendChild(wLbl);
        wRow.appendChild(wInput);
        editList.appendChild(wRow);
      });

      inspectorContent.appendChild(editList);
    }
  }

  function syncInspectorValuesInPlace() {
    if (!selectedNode || !net) return;
    if (inspectorBadge.textContent !== selectedNode.id) {
      inspectorDirty = true;
      return;
    }
    const actEl = document.getElementById('inspector-act-val');
    if (actEl) actEl.textContent = selectedNode.activation.toFixed(4);
    if (selectedNode.layer > 0) {
      const bValEl = document.getElementById('inspector-bias-val');
      if (bValEl) bValEl.textContent = selectedNode.bias.toFixed(4);
      const inputs = inspectorContent.querySelectorAll('.inspector-input');
      inputs.forEach((inp) => {
        if (document.activeElement === inp) return;
        if (inp.dataset.paramType === 'bias') {
          inp.value = net.biases[selectedNode.layer][selectedNode.index].toFixed(3);
        } else if (inp.dataset.paramType === 'weight') {
          const srcIdx = Number(inp.dataset.srcIndex);
          if (Number.isInteger(srcIdx)) {
            inp.value = net.weights[selectedNode.layer][selectedNode.index][srcIdx].toFixed(3);
          }
        }
      });
    }
  }

  function renderHeatmap() {
    const w = heatmapCanvas.width;
    const h = heatmapCanvas.height;
    hctx.clearRect(0, 0, w, h);

    const cols = layers.length;
    const maxRows = Math.max(...layers.map((l) => l.length));
    const cellW = w / cols;
    const cellH = h / maxRows;
    const maxRelu = activationFn === 'relu' ? getMaxReluActivation() : 1;

    if (heatmapModeChip && heatmapMinEl && heatmapMaxEl && heatmapLegendBar) {
      if (activationFn === 'tanh') {
        heatmapModeChip.textContent = 'Tanh [-1, 1]';
        heatmapMinEl.textContent = '-1.00';
        heatmapMaxEl.textContent = '1.00';
        heatmapLegendBar.classList.add('diverging');
      } else if (activationFn === 'relu') {
        heatmapModeChip.textContent = `ReLU [0, ${maxRelu.toFixed(2)}]`;
        heatmapMinEl.textContent = '0.00';
        heatmapMaxEl.textContent = maxRelu.toFixed(2);
        heatmapLegendBar.classList.remove('diverging');
      } else if (activationFn === 'softmax') {
        heatmapModeChip.textContent = 'Softmax [0, 1]';
        heatmapMinEl.textContent = '0.00';
        heatmapMaxEl.textContent = '1.00';
        heatmapLegendBar.classList.remove('diverging');
      } else {
        heatmapModeChip.textContent = 'Sigmoid [0, 1]';
        heatmapMinEl.textContent = '0.00';
        heatmapMaxEl.textContent = '1.00';
        heatmapLegendBar.classList.remove('diverging');
      }
    }

    layers.forEach((layer, c) => {
      layer.forEach((node, r) => {
        const colors = getActivationColors(node.activation, activationFn, maxRelu);
        hctx.fillStyle = colors.heatFill;
        hctx.fillRect(c * cellW + 2, r * cellH + 2, cellW - 4, cellH - 4);
      });
    });
  }

  function renderTrainingChart() {
    if (!tctx || !trainingChart) return;
    const w = trainingChart.width;
    const h = trainingChart.height;
    tctx.clearRect(0, 0, w, h);

    // Subtle grid
    tctx.strokeStyle = 'rgba(120, 160, 255, 0.12)';
    tctx.lineWidth = 1;
    for (let i = 1; i < 4; i++) {
      const y = (h / 4) * i;
      tctx.beginPath();
      tctx.moveTo(0, y);
      tctx.lineTo(w, y);
      tctx.stroke();
    }

    if (trainHistory.length === 0) {
      tctx.fillStyle = '#8b9bb4';
      tctx.font = '11px ui-monospace, monospace';
      tctx.fillText('Run Step or Train to plot Loss & Accuracy', 12, h / 2 + 4);
      return;
    }

    let maxLoss = 0.25;
    let minEpoch = Infinity;
    let maxEpoch = -Infinity;
    for (const pt of trainHistory) {
      if (Number.isFinite(pt.loss) && pt.loss > maxLoss) maxLoss = pt.loss;
      if (Number.isFinite(pt.epoch)) {
        if (pt.epoch < minEpoch) minEpoch = pt.epoch;
        if (pt.epoch > maxEpoch) maxEpoch = pt.epoch;
      }
    }
    if (!Number.isFinite(minEpoch)) minEpoch = 0;
    if (!Number.isFinite(maxEpoch)) maxEpoch = 1;
    const epochSpan = Math.max(1, maxEpoch - minEpoch);

    const padLeft = 38;
    const padRight = 8;
    const padY = 10;
    const plotW = Math.max(1, w - padLeft - padRight);
    const plotH = Math.max(1, h - padY * 2);

    // Y-axis scale labels
    tctx.fillStyle = '#8b9bb4';
    tctx.font = '10px ui-monospace, monospace';
    tctx.fillText(maxLoss.toFixed(2), 4, padY + 8);
    tctx.fillText('0.00', 4, h - padY);

    const getX = (pt) =>
      trainHistory.length === 1
        ? padLeft + plotW / 2
        : padLeft + ((pt.epoch - minEpoch) / epochSpan) * plotW;

    if (trainHistory.length === 1) {
      const pt = trainHistory[0];
      const x = getX(pt);
      if (Number.isFinite(pt.loss)) {
        const yLoss = padY + plotH - Math.min(1, Math.max(0, pt.loss / maxLoss)) * plotH;
        tctx.fillStyle = '#38bdf8';
        tctx.beginPath();
        tctx.arc(x, yLoss, 3, 0, Math.PI * 2);
        tctx.fill();
      }
      if (Number.isFinite(pt.accuracy)) {
        const yAcc = padY + plotH - Math.min(1, Math.max(0, pt.accuracy)) * plotH;
        tctx.fillStyle = '#34d399';
        tctx.beginPath();
        tctx.arc(x, yAcc, 3, 0, Math.PI * 2);
        tctx.fill();
      }
      return;
    }

    // Loss curve (blue/cyan)
    tctx.strokeStyle = '#38bdf8';
    tctx.lineWidth = 1.8;
    tctx.beginPath();
    let penDown = false;
    trainHistory.forEach((pt) => {
      if (!Number.isFinite(pt.loss) || !Number.isFinite(pt.epoch)) {
        penDown = false;
        return;
      }
      const x = getX(pt);
      const y = padY + plotH - Math.min(1, Math.max(0, pt.loss / maxLoss)) * plotH;
      if (!penDown) {
        tctx.moveTo(x, y);
        penDown = true;
      } else {
        tctx.lineTo(x, y);
      }
    });
    tctx.stroke();

    // Accuracy curve (emerald)
    tctx.strokeStyle = '#34d399';
    tctx.lineWidth = 1.8;
    tctx.beginPath();
    penDown = false;
    trainHistory.forEach((pt) => {
      if (!Number.isFinite(pt.accuracy) || !Number.isFinite(pt.epoch)) {
        penDown = false;
        return;
      }
      const x = getX(pt);
      const y = padY + plotH - Math.min(1, Math.max(0, pt.accuracy)) * plotH;
      if (!penDown) {
        tctx.moveTo(x, y);
        penDown = true;
      } else {
        tctx.lineTo(x, y);
      }
    });
    tctx.stroke();
  }

  function isArchitectureCompatibleWithDataset() {
    return (
      architecture[0] === currentDataset.inputDim &&
      architecture[architecture.length - 1] === currentDataset.outputDim
    );
  }

  function ensureDatasetArchitecture() {
    if (!isArchitectureCompatibleWithDataset()) {
      const arch = currentDataset.recommendedArch.slice();
      presetSelect.value = arch.join(',');
      buildNetwork(arch, ++weightSeed);
      return true;
    }
    return false;
  }

  function updateTrainingMetrics(loss, accuracy) {
    if (trainEpochEl) trainEpochEl.textContent = String(epochCount);
    if (trainLossEl) trainLossEl.textContent = Number.isFinite(loss) ? loss.toFixed(4) : '—';
    if (trainAccEl) trainAccEl.textContent = Number.isFinite(accuracy) ? `${(accuracy * 100).toFixed(1)}%` : '—';
  }

  function clearGradCheckReadout() {
    if (gradCheckReadout) {
      gradCheckReadout.textContent = '—';
      gradCheckReadout.className = 'stat-value grad-value';
    }
  }

  function refreshDatasetMetricsIfCompatible() {
    if (!net) return;
    if (isArchitectureCompatibleWithDataset()) {
      const loss = Engine.computeLoss(net, currentDataset.samples, activationFn);
      const acc = Engine.computeAccuracy(net, currentDataset.samples, activationFn);
      updateTrainingMetrics(loss, acc);
    } else {
      updateTrainingMetrics(NaN, NaN);
    }
  }

  function performTrainingEpochs(epochsPerBatch) {
    ensureDatasetArchitecture();
    const parsedLr = parseFloat(lrInput?.value);
    const lr = Number.isFinite(parsedLr) ? Math.max(0.0001, parsedLr) : 0.6;
    const res = Engine.trainStep(net, currentDataset.samples, {
      learningRate: lr,
      epochs: epochsPerBatch,
      activation: activationFn,
    });
    epochCount += res.epochsRun;
    trainHistory.push({ epoch: epochCount, loss: res.loss, accuracy: res.accuracy });
    if (trainHistory.length > 300) trainHistory.shift();

    syncVisualFromNet();
    runLiveForwardPass();
    syncInspectorValuesInPlace();
    heatmapDirty = true;
    clearGradCheckReadout();
    updateTrainingMetrics(res.loss, res.accuracy);
    renderTrainingChart();
  }

  function resetTraining() {
    isTraining = false;
    epochCount = 0;
    trainHistory = [];
    if (trainStatusChip) trainStatusChip.textContent = 'Idle';
    clearGradCheckReadout();
    const rebuilt = ensureDatasetArchitecture();
    if (!rebuilt) {
      buildNetwork(architecture, ++weightSeed);
    }
    refreshDatasetMetricsIfCompatible();
    renderTrainingChart();
  }

  function selectPresetArchitecture(arch) {
    isTraining = false;
    epochCount = 0;
    trainHistory = [];
    if (trainStatusChip) trainStatusChip.textContent = 'Idle';
    clearGradCheckReadout();
    presetSelect.value = arch.join(',');
    buildNetwork(arch, ++weightSeed);
    refreshDatasetMetricsIfCompatible();
    renderTrainingChart();
  }

  function runGradientVerification() {
    if (isTraining) {
      isTraining = false;
      if (trainStatusChip) trainStatusChip.textContent = 'Idle';
    }
    ensureDatasetArchitecture();
    const check = Engine.checkGradients(net, currentDataset.samples, activationFn, 1e-5);
    if (gradCheckReadout) {
      const label = Number.isFinite(check.maxRelError)
        ? `${check.maxRelError.toExponential(2)} (${check.passed ? 'PASS' : 'FAIL'})`
        : 'NaN (FAIL)';
      gradCheckReadout.textContent = label;
      gradCheckReadout.className = `stat-value grad-value ${check.passed ? 'grad-pass' : 'grad-fail'}`;
    }
  }

  let frameCount = 0;
  let lastFpsTime = performance.now();
  let lastTime = performance.now();

  function animate(now) {
    const dt = Math.min(0.05, (now - lastTime) / 1000);
    lastTime = now;

    frameCount++;
    if (now - lastFpsTime >= 500) {
      const fps = Math.round((frameCount * 1000) / (now - lastFpsTime));
      fpsLabel.textContent = `${fps} FPS`;
      frameCount = 0;
      lastFpsTime = now;
    }

    if (isTraining) {
      const remaining = targetEpochs - epochCount;
      if (remaining > 0) {
        const batch = Math.min(remaining, currentDataset.samples.length > 10 ? 2 : 5);
        performTrainingEpochs(batch);
      } else {
        isTraining = false;
        if (trainStatusChip) trainStatusChip.textContent = 'Done';
      }
    }

    if (!isPaused && autoPulse && now - lastAutoPulse > 1800 / pulseSpeed) {
      triggerForwardPass();
      lastAutoPulse = now;
    }

    const rect = canvas.parentElement.getBoundingClientRect();
    ctx.clearRect(0, 0, rect.width, rect.height);

    // Draw edges
    for (const edge of edges) {
      const isHighlighted =
        selectedNode && (edge.src === selectedNode || edge.dst === selectedNode);
      const alpha = isHighlighted ? 0.55 : 0.16;
      ctx.strokeStyle =
        edge.weight >= 0
          ? `rgba(56, 189, 248, ${alpha})`
          : `rgba(168, 85, 247, ${alpha})`;
      ctx.lineWidth = isHighlighted ? 1.8 : 1;
      ctx.beginPath();
      ctx.moveTo(edge.src.x, edge.src.y);
      ctx.lineTo(edge.dst.x, edge.dst.y);
      ctx.stroke();
    }

    // Update & draw visual-only pulses (never mutate neuron activations!)
    for (let i = pulses.length - 1; i >= 0; i--) {
      const p = pulses[i];
      if (!isPaused) {
        if (p.delay > 0) {
          p.delay -= dt * pulseSpeed;
          continue;
        }
        p.progress += dt * 1.4 * pulseSpeed;
        if (p.progress >= 1) {
          p.edge.dst.glow = 1;
          pulses.splice(i, 1);
          continue;
        }
      } else if (p.delay > 0) {
        continue;
      }

      const x = p.edge.src.x + (p.edge.dst.x - p.edge.src.x) * p.progress;
      const y = p.edge.src.y + (p.edge.dst.y - p.edge.src.y) * p.progress;
      ctx.beginPath();
      ctx.arc(x, y, 3.2, 0, Math.PI * 2);
      ctx.fillStyle = '#38bdf8';
      ctx.shadowColor = '#38bdf8';
      ctx.shadowBlur = 10;
      ctx.fill();
      ctx.shadowBlur = 0;
    }

    // Draw nodes
    const maxRelu = activationFn === 'relu' ? getMaxReluActivation() : 1;
    for (const layer of layers) {
      for (const node of layer) {
        node.glow = Math.max(0, node.glow - dt * 1.8);
        const radius = node === selectedNode ? 13 : node === hoveredNode ? 12 : 10;

        ctx.beginPath();
        ctx.arc(node.x, node.y, radius, 0, Math.PI * 2);
        const colors = getActivationColors(node.activation, activationFn, maxRelu);
        ctx.fillStyle = colors.nodeFill;
        ctx.fill();

        ctx.lineWidth = node === selectedNode ? 2.5 : 1.4;
        ctx.strokeStyle =
          node === selectedNode ? '#f472b6' : `rgba(226, 232, 240, ${0.4 + node.glow * 0.6})`;
        ctx.stroke();
      }
    }

    if (inspectorDirty) {
      updateInspector(selectedNode);
      inspectorDirty = false;
    }
    if (heatmapDirty) {
      renderHeatmap();
      heatmapDirty = false;
    }

    requestAnimationFrame(animate);
  }

  function findNodeAt(x, y) {
    for (const layer of layers) {
      for (const node of layer) {
        const dx = node.x - x;
        const dy = node.y - y;
        if (dx * dx + dy * dy <= 16 * 16) return node;
      }
    }
    return null;
  }

  canvas.addEventListener('pointermove', (e) => {
    const rect = canvas.getBoundingClientRect();
    hoveredNode = findNodeAt(e.clientX - rect.left, e.clientY - rect.top);
    canvas.style.cursor = hoveredNode ? 'pointer' : 'crosshair';
  });

  canvas.addEventListener('click', (e) => {
    const rect = canvas.getBoundingClientRect();
    selectedNode = findNodeAt(e.clientX - rect.left, e.clientY - rect.top);
    inspectorDirty = true;
  });

  btnPulse.addEventListener('click', triggerForwardPass);
  btnPause.addEventListener('click', () => {
    isPaused = !isPaused;
    btnPause.textContent = isPaused ? 'Resume' : 'Pause';
  });
  btnAuto.addEventListener('click', () => {
    autoPulse = !autoPulse;
    btnAuto.textContent = `Auto-Pulse: ${autoPulse ? 'ON' : 'OFF'}`;
  });
  btnRandomize.addEventListener('click', () => {
    selectPresetArchitecture(architecture);
  });
  if (btnRandomizeInputs) {
    btnRandomizeInputs.addEventListener('click', randomizeInputs);
  }

  presetSelect.addEventListener('change', (e) => {
    selectPresetArchitecture(e.target.value.split(',').map(Number));
  });

  if (activationSelect) {
    activationSelect.addEventListener('change', (e) => {
      activationFn = e.target.value;
      if (net) net.activation = activationFn;
      runLiveForwardPass();
      heatmapDirty = true;
      if (selectedNode) inspectorDirty = true;
      clearGradCheckReadout();
      if (epochCount > 0 || isArchitectureCompatibleWithDataset()) {
        refreshDatasetMetricsIfCompatible();
      }
    });
  }

  speedSlider.addEventListener('input', (e) => {
    pulseSpeed = parseFloat(e.target.value);
    if (speedValue) speedValue.textContent = `${pulseSpeed.toFixed(1)}x`;
  });

  if (datasetSelect) {
    datasetSelect.addEventListener('change', (e) => {
      currentDataset = Engine.getDataset(e.target.value, 42);
      resetTraining();
    });
  }
  if (btnTrainStep) {
    btnTrainStep.addEventListener('click', () => {
      isTraining = false;
      if (trainStatusChip) trainStatusChip.textContent = 'Stepped';
      performTrainingEpochs(1);
    });
  }
  if (btnTrainStart) {
    btnTrainStart.addEventListener('click', () => {
      ensureDatasetArchitecture();
      const parsedEpochs = parseInt(epochsInput?.value, 10);
      const requested = Number.isFinite(parsedEpochs) ? Math.max(1, parsedEpochs) : 400;
      targetEpochs = epochCount >= requested ? epochCount + requested : requested;
      isTraining = true;
      if (trainStatusChip) trainStatusChip.textContent = 'Training';
    });
  }
  if (btnTrainPause) {
    btnTrainPause.addEventListener('click', () => {
      isTraining = false;
      if (trainStatusChip) trainStatusChip.textContent = 'Paused';
    });
  }
  if (btnTrainReset) {
    btnTrainReset.addEventListener('click', resetTraining);
  }
  if (btnGradCheck) {
    btnGradCheck.addEventListener('click', runGradientVerification);
  }

  // Command Palette
  const commands = [
    { name: 'Trigger Forward Pass', hint: 'Space', run: triggerForwardPass },
    { name: 'Randomize Input Vector', hint: 'Inputs', run: randomizeInputs },
    { name: 'Train 1 Epoch (Backprop Step)', hint: 'Training', run: () => btnTrainStep?.click() },
    { name: 'Start / Resume Training', hint: 'Training', run: () => btnTrainStart?.click() },
    { name: 'Verify Gradients (Numerical)', hint: 'Grad Check', run: runGradientVerification },
    {
      name: 'Pause / Resume Propagation',
      hint: 'Playback',
      run: () => btnPause.click(),
    },
    {
      name: 'Toggle Auto-Pulse',
      hint: 'Animation',
      run: () => btnAuto.click(),
    },
    {
      name: 'Randomize Synaptic Weights',
      hint: 'Reset',
      run: () => btnRandomize.click(),
    },
    {
      name: 'Preset: XOR MLP (2-4-1)',
      hint: 'Architecture',
      run: () => selectPresetArchitecture([2, 4, 1]),
    },
    {
      name: 'Preset: Compact (3-5-3)',
      hint: 'Architecture',
      run: () => selectPresetArchitecture([3, 5, 3]),
    },
    {
      name: 'Preset: Deep (4-8-8-4)',
      hint: 'Architecture',
      run: () => selectPresetArchitecture([4, 8, 8, 4]),
    },
    {
      name: 'Preset: Classifier (4-6-4-2)',
      hint: 'Architecture',
      run: () => selectPresetArchitecture([4, 6, 4, 2]),
    },
    {
      name: 'Preset: Deep Classifier (4-8-8-6-3)',
      hint: 'Architecture',
      run: () => selectPresetArchitecture([4, 8, 8, 6, 3]),
    },
    {
      name: 'Preset: Wide Encoder (6-10-12-8-4)',
      hint: 'Architecture',
      run: () => selectPresetArchitecture([6, 10, 12, 8, 4]),
    },
  ];

  let cmdSelectedIndex = 0;

  function openCmd() {
    cmdBackdrop.classList.remove('hidden');
    cmdInput.value = '';
    cmdSelectedIndex = 0;
    renderCommands('');
    cmdInput.focus();
  }

  function closeCmd() {
    cmdBackdrop.classList.add('hidden');
  }

  function renderCommands(query) {
    const q = query.trim().toLowerCase();
    const filtered = commands.filter((c) => c.name.toLowerCase().includes(q));
    if (cmdSelectedIndex >= filtered.length) {
      cmdSelectedIndex = Math.max(0, filtered.length - 1);
    }
    cmdList.innerHTML = '';
    filtered.forEach((cmd, idx) => {
      const li = document.createElement('li');
      li.className = `cmd-item ${idx === cmdSelectedIndex ? 'active' : ''}`;
      const nameSpan = document.createElement('span');
      nameSpan.textContent = cmd.name;
      const hintSpan = document.createElement('span');
      hintSpan.className = 'cmd-hint';
      hintSpan.textContent = cmd.hint;
      li.appendChild(nameSpan);
      li.appendChild(hintSpan);
      li.addEventListener('click', () => {
        cmd.run();
        closeCmd();
      });
      cmdList.appendChild(li);
    });
  }

  btnCmd.addEventListener('click', openCmd);
  cmdBackdrop.addEventListener('click', (e) => {
    if (e.target === cmdBackdrop) closeCmd();
  });
  cmdInput.addEventListener('input', (e) => {
    cmdSelectedIndex = 0;
    renderCommands(e.target.value);
  });
  cmdInput.addEventListener('keydown', (e) => {
    const q = cmdInput.value.trim().toLowerCase();
    const filtered = commands.filter((c) => c.name.toLowerCase().includes(q));
    if (!filtered.length) return;
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      cmdSelectedIndex = (cmdSelectedIndex + 1) % filtered.length;
      renderCommands(cmdInput.value);
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      cmdSelectedIndex = (cmdSelectedIndex - 1 + filtered.length) % filtered.length;
      renderCommands(cmdInput.value);
    } else if (e.key === 'Enter') {
      e.preventDefault();
      const selected = filtered[cmdSelectedIndex];
      if (selected) {
        selected.run();
        closeCmd();
      }
    }
  });

  window.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      cmdBackdrop.classList.contains('hidden') ? openCmd() : closeCmd();
    } else if (e.key === 'Escape' && !cmdBackdrop.classList.contains('hidden')) {
      closeCmd();
    } else if (e.code === 'Space' && cmdBackdrop.classList.contains('hidden')) {
      const tag = document.activeElement?.tagName;
      if (tag !== 'INPUT' && tag !== 'TEXTAREA' && tag !== 'SELECT') {
        e.preventDefault();
        triggerForwardPass();
      }
    }
  });

  window.addEventListener('resize', resizeCanvas);
  buildNetwork(architecture, weightSeed);
  resizeCanvas();
  renderTrainingChart();
  requestAnimationFrame(animate);
})();
