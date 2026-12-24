(() => {
  const canvas = document.getElementById('neural-canvas');
  const ctx = canvas.getContext('2d');
  const heatmapCanvas = document.getElementById('heatmap-canvas');
  const hctx = heatmapCanvas.getContext('2d');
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
  const btnCmd = document.getElementById('btn-cmd');

  const cmdBackdrop = document.getElementById('cmd-backdrop');
  const cmdInput = document.getElementById('cmd-input');
  const cmdList = document.getElementById('cmd-list');

  let architecture = [4, 8, 8, 6, 3];
  let layers = [];
  let edges = [];
  let pulses = [];
  let selectedNode = null;
  let hoveredNode = null;
  let activationFn = 'sigmoid';

  function applyActivation(z, fn = activationFn) {
    if (fn === 'relu') return Math.max(0, z);
    if (fn === 'tanh') return Math.tanh(z);
    return 1 / (1 + Math.exp(-z));
  }
  let autoPulse = true;
  let isPaused = false;
  let pulseSpeed = 1.2;
  let lastAutoPulse = 0;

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

  function buildNetwork(arch) {
    architecture = arch;
    layers = arch.map((count, layerIdx) => {
      const nodes = [];
      for (let i = 0; i < count; i++) {
        nodes.push({
          id: `L${layerIdx}-N${i}`,
          layer: layerIdx,
          index: i,
          x: 0,
          y: 0,
          activation: Math.random(),
          bias: +(Math.random() * 2 - 1).toFixed(3),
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
            weight: +(Math.random() * 2 - 1).toFixed(3),
          });
        }
      }
    }

    selectedNode = null;
    pulses = [];
    updateInspector(null);
    archLabel.textContent = `Architecture: ${arch.join(' → ')}`;
    const rect = canvas.parentElement.getBoundingClientRect();
    layoutNetwork(rect.width, rect.height);
    renderInputVectorControls();
    runLiveForwardPass();
  }

  function runLiveForwardPass() {
    if (!layers.length) return;
    for (let l = 1; l < layers.length; l++) {
      for (const dst of layers[l]) {
        const incoming = edges.filter((e) => e.dst === dst);
        const z = incoming.reduce((sum, e) => sum + e.src.activation * e.weight, dst.bias);
        dst.activation = +applyActivation(z).toFixed(3);
      }
    }
    const outPreview = document.getElementById('output-preview');
    if (outPreview && layers.length) {
      const vals = layers[layers.length - 1].map((n) => n.activation.toFixed(2)).join(', ');
      outPreview.textContent = `Out: [${vals}]`;
    }
    renderHeatmap();
    if (selectedNode) updateInspector(selectedNode);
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
      valSpan.textContent = node.activation.toFixed(2);
      label.appendChild(valSpan);

      const input = document.createElement('input');
      input.type = 'number';
      input.step = '0.05';
      input.min = '-2';
      input.max = '2';
      input.value = node.activation.toFixed(2);
      input.addEventListener('input', (e) => {
        const v = parseFloat(e.target.value);
        if (!Number.isFinite(v)) return;
        node.activation = +v.toFixed(3);
        node.glow = 1;
        valSpan.textContent = node.activation.toFixed(2);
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

  function triggerForwardPass() {
    if (!layers.length) return;
    layers[0].forEach((n) => {
      n.activation = +(0.25 + Math.random() * 0.75).toFixed(3);
      n.glow = 1;
    });

    for (let l = 0; l < layers.length - 1; l++) {
      const layerEdges = edges.filter((e) => e.src.layer === l);
      layerEdges.forEach((edge) => {
        if (Math.random() < 0.7) {
          pulses.push({
            edge,
            progress: 0,
            delay: l * 0.22,
          });
        }
      });
    }
  }

  function updateInspector(node) {
    if (!node) {
      inspectorBadge.textContent = 'Ready';
      inspectorContent.innerHTML =
        '<p class="muted">Select a neuron on the canvas to inspect its activation, bias, and synaptic weights.</p>';
      return;
    }

    const layerNames = ['Input', ...Array(Math.max(0, layers.length - 2)).fill('Hidden'), 'Output'];
    const incoming = edges.filter((e) => e.dst === node).length;
    const outgoing = edges.filter((e) => e.src === node).length;

    inspectorBadge.textContent = node.id;
    inspectorContent.innerHTML = `
      <div><strong>Layer:</strong> ${layerNames[node.layer] || 'Hidden'} (L${node.layer})</div>
      <div class="stat-grid">
        <div class="stat-box">
          <div class="stat-label">Activation</div>
          <div class="stat-value">${node.activation.toFixed(3)}</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">Bias</div>
          <div class="stat-value">${node.bias.toFixed(3)}</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">Incoming</div>
          <div class="stat-value">${incoming}</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">Outgoing</div>
          <div class="stat-value">${outgoing}</div>
        </div>
      </div>
    `;
  }

  function renderHeatmap() {
    const w = heatmapCanvas.width;
    const h = heatmapCanvas.height;
    hctx.clearRect(0, 0, w, h);

    const cols = layers.length;
    const maxRows = Math.max(...layers.map((l) => l.length));
    const cellW = w / cols;
    const cellH = h / maxRows;

    layers.forEach((layer, c) => {
      layer.forEach((node, r) => {
        const v = Math.max(0, Math.min(1, node.activation));
        const hue = 200 + v * 100;
        const light = 16 + v * 48;
        hctx.fillStyle = `hsl(${hue}, 88%, ${light}%)`;
        hctx.fillRect(c * cellW + 2, r * cellH + 2, cellW - 4, cellH - 4);
      });
    });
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
      const alpha = isHighlighted ? 0.55 : 0.14;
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

    // Update & draw pulses
    for (let i = pulses.length - 1; i >= 0; i--) {
      const p = pulses[i];
      if (!isPaused) {
        if (p.delay > 0) {
          p.delay -= dt * pulseSpeed;
          continue;
        }
        p.progress += dt * 1.4 * pulseSpeed;
        if (p.progress >= 1) {
          p.edge.dst.activation = +applyActivation(
            p.edge.src.activation * p.edge.weight + p.edge.dst.bias
          ).toFixed(3);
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
    for (const layer of layers) {
      for (const node of layer) {
        node.glow = Math.max(0, node.glow - dt * 1.8);
        const radius = node === selectedNode ? 13 : node === hoveredNode ? 12 : 10;

        ctx.beginPath();
        ctx.arc(node.x, node.y, radius, 0, Math.PI * 2);
        const intensity = 0.25 + node.activation * 0.75;
        ctx.fillStyle = `rgba(56, 189, 248, ${intensity})`;
        ctx.fill();

        ctx.lineWidth = node === selectedNode ? 2.5 : 1.4;
        ctx.strokeStyle =
          node === selectedNode ? '#f472b6' : `rgba(226, 232, 240, ${0.4 + node.glow * 0.6})`;
        ctx.stroke();
      }
    }

    if (selectedNode) updateInspector(selectedNode);
    renderHeatmap();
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
    updateInspector(selectedNode);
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
  btnRandomize.addEventListener('click', () => buildNetwork(architecture));
  presetSelect.addEventListener('change', (e) => {
    buildNetwork(e.target.value.split(',').map(Number));
  });
  if (activationSelect) {
    activationSelect.addEventListener('change', (e) => {
      activationFn = e.target.value;
    });
  }
  speedSlider.addEventListener('input', (e) => {
    pulseSpeed = parseFloat(e.target.value);
    if (speedValue) speedValue.textContent = `${pulseSpeed.toFixed(1)}x`;
  });

  // Command Palette
  const commands = [
    { name: 'Trigger Forward Pass', hint: 'Space', run: triggerForwardPass },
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
      run: () => buildNetwork(architecture),
    },
    {
      name: 'Preset: Compact (3-5-3)',
      hint: 'Architecture',
      run: () => {
        presetSelect.value = '3,5,3';
        buildNetwork([3, 5, 3]);
      },
    },
    {
      name: 'Preset: Deep (4-8-8-4)',
      hint: 'Architecture',
      run: () => {
        presetSelect.value = '4,8,8,4';
        buildNetwork([4, 8, 8, 4]);
      },
    },
    {
      name: 'Preset: Classifier (4-6-4-2)',
      hint: 'Architecture',
      run: () => {
        presetSelect.value = '4,6,4,2';
        buildNetwork([4, 6, 4, 2]);
      },
    },
    {
      name: 'Preset: Deep Classifier (4-8-8-6-3)',
      hint: 'Architecture',
      run: () => {
        presetSelect.value = '4,8,8,6,3';
        buildNetwork([4, 8, 8, 6, 3]);
      },
    },
    {
      name: 'Preset: Wide Encoder (6-10-12-8-4)',
      hint: 'Architecture',
      run: () => {
        presetSelect.value = '6,10,12,8,4';
        buildNetwork([6, 10, 12, 8, 4]);
      },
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
      li.innerHTML = `<span>${cmd.name}</span><span class="cmd-hint">${cmd.hint}</span>`;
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
  buildNetwork(architecture);
  resizeCanvas();
  requestAnimationFrame(animate);
})();
