/**
 * MicroGrad Visual — Interactive Neural Network Playground
 *
 * Mirrors the Python engine (`engine/autograd.py` & `engine/nn.py`) directly
 * in the browser so you can watch backpropagation sculpt the decision boundary
 * in real time with zero external libraries.
 */

(function () {
  "use strict";

  // ---------------------------------------------------------------------------
  // 1. Minimal From-Scratch Neural Network (Forward + Manual Backprop)
  // ---------------------------------------------------------------------------

  function activate(x, kind) {
    if (kind === "relu") return x > 0 ? x : 0;
    return Math.tanh(x);
  }

  function activateDeriv(preAct, postAct, kind) {
    if (kind === "relu") return preAct > 0 ? 1 : 0;
    return 1 - postAct * postAct; // d(tanh(x))/dx = 1 - tanh(x)^2
  }

  class MLP {
    constructor(layerSizes, hiddenActivation) {
      this.layerSizes = layerSizes.slice();
      this.hiddenActivation = hiddenActivation;
      this.weights = [];
      this.biases = [];

      // Xavier / He-scaled random initialization for smooth convergence
      for (let l = 0; l < layerSizes.length - 1; l++) {
        const fanIn = layerSizes[l];
        const fanOut = layerSizes[l + 1];
        const scale = Math.sqrt(2 / (fanIn + fanOut));
        const W = [];
        const b = [];
        for (let o = 0; o < fanOut; o++) {
          const row = [];
          for (let i = 0; i < fanIn; i++) {
            row.push((Math.random() * 2 - 1) * scale * 1.4);
          }
          W.push(row);
          b.push(0);
        }
        this.weights.push(W);
        this.biases.push(b);
      }
    }

    parameterCount() {
      let total = 0;
      for (let l = 0; l < this.weights.length; l++) {
        total += this.weights[l].length * (this.weights[l][0].length + 1);
      }
      return total;
    }

    // Forward pass returning output AND cached pre/post activations for backprop
    forward(input) {
      const activations = [input.slice()];
      const preActivations = [];
      let current = input;

      for (let l = 0; l < this.weights.length; l++) {
        const isLast = l === this.weights.length - 1;
        const kind = isLast ? "tanh" : this.hiddenActivation;
        const W = this.weights[l];
        const b = this.biases[l];
        const z = new Array(W.length);
        const a = new Array(W.length);

        for (let o = 0; o < W.length; o++) {
          let sum = b[o];
          const row = W[o];
          for (let i = 0; i < row.length; i++) {
            sum += row[i] * current[i];
          }
          z[o] = sum;
          a[o] = activate(sum, kind);
        }
        preActivations.push(z);
        activations.push(a);
        current = a;
      }

      return { output: current[0], activations, preActivations };
    }

    predict(x, y) {
      return this.forward([x, y]).output;
    }

    // One full-batch epoch of Gradient Descent (with light L2 regularization)
    trainEpoch(points, learningRate) {
      if (points.length === 0) return { loss: 0, accuracy: 0 };

      const L = this.weights.length;
      const gradW = this.weights.map((W) => W.map((row) => new Array(row.length).fill(0)));
      const gradB = this.biases.map((b) => new Array(b.length).fill(0));

      let totalLoss = 0;
      let correct = 0;

      for (let p = 0; p < points.length; p++) {
        const pt = points[p];
        const { output, activations, preActivations } = this.forward([pt.x, pt.y]);
        const diff = output - pt.yLabel;
        totalLoss += diff * diff;
        if ((output >= 0 ? 1 : -1) === pt.yLabel) correct++;

        // dLoss/dOutput for MSE: 2 * (pred - target) / N
        const lastIdx = L - 1;
        const outDeriv = activateDeriv(
          preActivations[lastIdx][0],
          activations[L][0],
          "tanh"
        );
        let delta = [((2 * diff) / points.length) * outDeriv];

        // Backpropagate layer by layer from output -> input
        for (let l = L - 1; l >= 0; l--) {
          const prevAct = activations[l];
          for (let o = 0; o < delta.length; o++) {
            gradB[l][o] += delta[o];
            for (let i = 0; i < prevAct.length; i++) {
              gradW[l][o][i] += delta[o] * prevAct[i];
            }
          }

          if (l > 0) {
            const prevDelta = new Array(prevAct.length).fill(0);
            const W = this.weights[l];
            for (let i = 0; i < prevAct.length; i++) {
              let sum = 0;
              for (let o = 0; o < delta.length; o++) {
                sum += W[o][i] * delta[o];
              }
              prevDelta[i] =
                sum *
                activateDeriv(
                  preActivations[l - 1][i],
                  activations[l][i],
                  this.hiddenActivation
                );
            }
            delta = prevDelta;
          }
        }
      }

      // Gradient descent step with tiny L2 decay + clipping for stability
      const l2 = 0.0005;
      for (let l = 0; l < L; l++) {
        for (let o = 0; o < this.weights[l].length; o++) {
          const db = Math.max(-2, Math.min(2, gradB[l][o]));
          this.biases[l][o] -= learningRate * db;
          for (let i = 0; i < this.weights[l][o].length; i++) {
            const dw = Math.max(-2, Math.min(2, gradW[l][o][i] + l2 * this.weights[l][o][i]));
            this.weights[l][o][i] -= learningRate * dw;
          }
        }
      }

      return {
        loss: totalLoss / points.length,
        accuracy: (correct / points.length) * 100,
      };
    }
  }

  // ---------------------------------------------------------------------------
  // 2. Classic 2D Classification Datasets (Coordinates in [-1, 1])
  // ---------------------------------------------------------------------------

  function generateDataset(name) {
    const pts = [];
    const randn = () => {
      // Box-Muller approximate Gaussian noise
      let u = 0;
      let v = 0;
      while (u === 0) u = Math.random();
      while (v === 0) v = Math.random();
      return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
    };

    if (name === "xor") {
      const centers = [
        { x: -0.5, y: -0.5, label: -1 },
        { x: 0.5, y: 0.5, label: -1 },
        { x: -0.5, y: 0.5, label: 1 },
        { x: 0.5, y: -0.5, label: 1 },
      ];
      for (const c of centers) {
        for (let i = 0; i < 18; i++) {
          pts.push({
            x: Math.max(-0.95, Math.min(0.95, c.x + randn() * 0.14)),
            y: Math.max(-0.95, Math.min(0.95, c.y + randn() * 0.14)),
            yLabel: c.label,
          });
        }
      }
    } else if (name === "circle") {
      for (let i = 0; i < 45; i++) {
        const r = Math.random() * 0.36;
        const angle = Math.random() * Math.PI * 2;
        pts.push({ x: r * Math.cos(angle), y: r * Math.sin(angle), yLabel: 1 });
      }
      for (let i = 0; i < 55; i++) {
        const r = 0.62 + Math.random() * 0.25;
        const angle = Math.random() * Math.PI * 2;
        pts.push({ x: r * Math.cos(angle), y: r * Math.sin(angle), yLabel: -1 });
      }
    } else if (name === "moons") {
      for (let i = 0; i < 45; i++) {
        const t = (i / 45) * Math.PI;
        pts.push({
          x: Math.cos(t) * 0.52 - 0.22 + randn() * 0.06,
          y: Math.sin(t) * 0.52 - 0.12 + randn() * 0.06,
          yLabel: 1,
        });
      }
      for (let i = 0; i < 45; i++) {
        const t = (i / 45) * Math.PI;
        pts.push({
          x: 0.22 - Math.cos(t) * 0.52 + randn() * 0.06,
          y: 0.12 - Math.sin(t) * 0.52 + randn() * 0.06,
          yLabel: -1,
        });
      }
    } else if (name === "spiral") {
      const n = 50;
      for (let i = 0; i < n; i++) {
        const r = (i / n) * 0.85 + 0.06;
        const t = (i / n) * 2.5 * Math.PI + randn() * 0.12;
        pts.push({ x: r * Math.sin(t), y: r * Math.cos(t), yLabel: 1 });
        pts.push({
          x: r * Math.sin(t + Math.PI),
          y: r * Math.cos(t + Math.PI),
          yLabel: -1,
        });
      }
    }

    return pts;
  }

  // ---------------------------------------------------------------------------
  // 3. UI State & DOM Bindings
  // ---------------------------------------------------------------------------

  const boundaryCanvas = document.getElementById("boundary-canvas");
  const bCtx = boundaryCanvas.getContext("2d");
  const netCanvas = document.getElementById("network-canvas");
  const nCtx = netCanvas.getContext("2d");
  const lossCanvas = document.getElementById("loss-canvas");
  const lCtx = lossCanvas.getContext("2d");

  const btnPlay = document.getElementById("btn-play");
  const btnStep = document.getElementById("btn-step");
  const btnReset = document.getElementById("btn-reset");
  const datasetSelect = document.getElementById("dataset-select");
  const activationSelect = document.getElementById("activation-select");
  const lrSlider = document.getElementById("lr-slider");
  const lrValue = document.getElementById("lr-value");
  const h1Slider = document.getElementById("h1-slider");
  const h1Value = document.getElementById("h1-value");
  const h2Slider = document.getElementById("h2-slider");
  const h2Value = document.getElementById("h2-value");
  const brushPosBtn = document.getElementById("brush-pos");
  const brushNegBtn = document.getElementById("brush-neg");

  const statEpoch = document.getElementById("stat-epoch");
  const statLoss = document.getElementById("stat-loss");
  const statAcc = document.getElementById("stat-acc");
  const statParams = document.getElementById("stat-params");

  let model = null;
  let dataset = [];
  let epoch = 0;
  let lossHistory = [];
  let isTraining = false;
  let rafId = null;
  let brushLabel = 1;

  function buildLayerSizes() {
    const h1 = parseInt(h1Slider.value, 10);
    const h2 = parseInt(h2Slider.value, 10);
    return h2 > 0 ? [2, h1, h2, 1] : [2, h1, 1];
  }

  function evaluateCurrent() {
    if (dataset.length === 0) return { loss: 0, accuracy: 0 };
    let totalLoss = 0;
    let correct = 0;
    for (const pt of dataset) {
      const pred = model.predict(pt.x, pt.y);
      totalLoss += (pred - pt.yLabel) ** 2;
      if ((pred >= 0 ? 1 : -1) === pt.yLabel) correct++;
    }
    return {
      loss: totalLoss / dataset.length,
      accuracy: (correct / dataset.length) * 100,
    };
  }

  function resetAll(regenerateData = true) {
    stopTraining();
    if (regenerateData) {
      dataset = generateDataset(datasetSelect.value);
    }
    model = new MLP(buildLayerSizes(), activationSelect.value);
    epoch = 0;
    const initial = evaluateCurrent();
    lossHistory = [initial.loss];
    updateStats(initial.loss, initial.accuracy);
    renderAll();
  }

  function updateStats(loss, acc) {
    statEpoch.textContent = String(epoch);
    statLoss.textContent = loss.toFixed(4);
    statAcc.textContent = `${acc.toFixed(1)}%`;
    statParams.textContent = String(model.parameterCount());
  }

  // ---------------------------------------------------------------------------
  // 4. Canvas Rendering (Decision Boundary, Network Topology, Loss Curve)
  // ---------------------------------------------------------------------------

  function renderBoundary() {
    const w = boundaryCanvas.width;
    const h = boundaryCanvas.height;
    const resolution = 92; // fast smooth heatmap grid
    const cellW = w / resolution;
    const cellH = h / resolution;

    for (let gx = 0; gx < resolution; gx++) {
      const x = ((gx + 0.5) / resolution) * 2 - 1;
      for (let gy = 0; gy < resolution; gy++) {
        const y = 1 - ((gy + 0.5) / resolution) * 2;
        const val = model.predict(x, y); // in [-1, 1]

        // Smoothly interpolate coral (-1) -> dark slate (0) -> teal (+1)
        const t = Math.max(-1, Math.min(1, val));
        let r, g, b;
        if (t >= 0) {
          r = Math.round(18 + (45 - 18) * t);
          g = Math.round(26 + (195 - 26) * t);
          b = Math.round(46 + (180 - 46) * t);
        } else {
          const u = -t;
          r = Math.round(18 + (235 - 18) * u);
          g = Math.round(26 + (82 - 26) * u);
          b = Math.round(46 + (112 - 46) * u);
        }

        // Subtle highlight near decision boundary (val ≈ 0)
        if (Math.abs(t) < 0.045) {
          r = Math.min(255, r + 45);
          g = Math.min(255, g + 45);
          b = Math.min(255, b + 45);
        }

        bCtx.fillStyle = `rgb(${r},${g},${b})`;
        bCtx.fillRect(gx * cellW, gy * cellH, Math.ceil(cellW), Math.ceil(cellH));
      }
    }

    // Subtle axes
    bCtx.strokeStyle = "rgba(255,255,255,0.12)";
    bCtx.lineWidth = 1;
    bCtx.beginPath();
    bCtx.moveTo(w / 2, 0);
    bCtx.lineTo(w / 2, h);
    bCtx.moveTo(0, h / 2);
    bCtx.lineTo(w, h / 2);
    bCtx.stroke();

    // Draw data points
    for (const pt of dataset) {
      const px = ((pt.x + 1) / 2) * w;
      const py = ((1 - pt.y) / 2) * h;

      bCtx.beginPath();
      bCtx.arc(px, py, 5.5, 0, Math.PI * 2);
      bCtx.fillStyle = pt.yLabel > 0 ? "#2dd4bf" : "#fb7185";
      bCtx.fill();
      bCtx.lineWidth = 2;
      bCtx.strokeStyle = "#09101f";
      bCtx.stroke();
    }
  }

  function renderNetwork() {
    const w = netCanvas.width;
    const h = netCanvas.height;
    nCtx.clearRect(0, 0, w, h);

    const sizes = model.layerSizes;
    const padX = 44;
    const padY = 26;
    const layerX = sizes.map((_, idx) =>
      padX + (idx / (sizes.length - 1)) * (w - padX * 2)
    );

    const nodePositions = sizes.map((count, lIdx) => {
      const pts = [];
      const usableH = h - padY * 2;
      for (let i = 0; i < count; i++) {
        const y = count === 1 ? h / 2 : padY + (i / (count - 1)) * usableH;
        pts.push({ x: layerX[lIdx], y });
      }
      return pts;
    });

    // Draw weighted connections
    for (let l = 0; l < model.weights.length; l++) {
      const W = model.weights[l];
      for (let o = 0; o < W.length; o++) {
        for (let i = 0; i < W[o].length; i++) {
          const weight = W[o][i];
          const mag = Math.min(1, Math.abs(weight) / 2.2);
          const from = nodePositions[l][i];
          const to = nodePositions[l + 1][o];

          nCtx.beginPath();
          nCtx.moveTo(from.x, from.y);
          nCtx.lineTo(to.x, to.y);
          nCtx.strokeStyle =
            weight >= 0
              ? `rgba(45, 212, 191, ${0.15 + mag * 0.8})`
              : `rgba(251, 113, 133, ${0.15 + mag * 0.8})`;
          nCtx.lineWidth = 0.8 + mag * 3.0;
          nCtx.stroke();
        }
      }
    }

    // Draw neurons
    const inputLabels = ["x₁", "x₂"];
    for (let l = 0; l < nodePositions.length; l++) {
      for (let i = 0; i < nodePositions[l].length; i++) {
        const pos = nodePositions[l][i];
        nCtx.beginPath();
        nCtx.arc(pos.x, pos.y, 9, 0, Math.PI * 2);
        nCtx.fillStyle = "#18233d";
        nCtx.fill();
        nCtx.lineWidth = 2;
        nCtx.strokeStyle =
          l === 0 ? "#94a3b8" : l === sizes.length - 1 ? "#818cf8" : "#2dd4bf";
        nCtx.stroke();

        if (l === 0) {
          nCtx.fillStyle = "#cbd5e1";
          nCtx.font = "11px ui-monospace, monospace";
          nCtx.textAlign = "right";
          nCtx.textBaseline = "middle";
          nCtx.fillText(inputLabels[i], pos.x - 14, pos.y);
        } else if (l === sizes.length - 1) {
          nCtx.fillStyle = "#cbd5e1";
          nCtx.font = "11px ui-monospace, monospace";
          nCtx.textAlign = "left";
          nCtx.textBaseline = "middle";
          nCtx.fillText("ŷ", pos.x + 14, pos.y);
        }
      }
    }
  }

  function renderLoss() {
    const w = lossCanvas.width;
    const h = lossCanvas.height;
    lCtx.clearRect(0, 0, w, h);

    const pad = { left: 42, right: 16, top: 18, bottom: 26 };
    const plotW = w - pad.left - pad.right;
    const plotH = h - pad.top - pad.bottom;

    // Grid lines
    lCtx.strokeStyle = "rgba(143, 161, 194, 0.14)";
    lCtx.lineWidth = 1;
    const maxLoss = Math.max(1.0, ...lossHistory);
    for (let i = 0; i <= 4; i++) {
      const y = pad.top + (i / 4) * plotH;
      lCtx.beginPath();
      lCtx.moveTo(pad.left, y);
      lCtx.lineTo(w - pad.right, y);
      lCtx.stroke();

      const labelVal = (maxLoss * (1 - i / 4)).toFixed(2);
      lCtx.fillStyle = "#8fa1c2";
      lCtx.font = "10px ui-monospace, monospace";
      lCtx.textAlign = "right";
      lCtx.textBaseline = "middle";
      lCtx.fillText(labelVal, pad.left - 6, y);
    }

    if (lossHistory.length < 2) {
      lCtx.fillStyle = "#8fa1c2";
      lCtx.font = "12px sans-serif";
      lCtx.textAlign = "center";
      lCtx.fillText("Press Train to watch loss drop", w / 2, h / 2);
      return;
    }

    // Loss polyline
    lCtx.beginPath();
    for (let i = 0; i < lossHistory.length; i++) {
      const x = pad.left + (i / (lossHistory.length - 1)) * plotW;
      const y = pad.top + (1 - lossHistory[i] / maxLoss) * plotH;
      if (i === 0) lCtx.moveTo(x, y);
      else lCtx.lineTo(x, y);
    }
    lCtx.strokeStyle = "#2dd4bf";
    lCtx.lineWidth = 2.2;
    lCtx.stroke();

    // Axis label
    lCtx.fillStyle = "#8fa1c2";
    lCtx.font = "10px ui-monospace, monospace";
    lCtx.textAlign = "right";
    lCtx.fillText(`Epoch ${epoch}`, w - pad.right, h - 8);
  }

  function renderAll() {
    renderBoundary();
    renderNetwork();
    renderLoss();
  }

  // ---------------------------------------------------------------------------
  // 5. Training Loop & Event Listeners
  // ---------------------------------------------------------------------------

  function stepEpochs(count) {
    const lr = parseFloat(lrSlider.value);
    let metrics = { loss: 0, accuracy: 0 };
    for (let i = 0; i < count; i++) {
      epoch++;
      metrics = model.trainEpoch(dataset, lr);
      lossHistory.push(metrics.loss);
      if (lossHistory.length > 350) lossHistory.shift();
    }
    updateStats(metrics.loss, metrics.accuracy);
    renderAll();
  }

  function tick() {
    if (!isTraining) return;
    stepEpochs(3);
    rafId = requestAnimationFrame(tick);
  }

  function startTraining() {
    if (isTraining) return;
    isTraining = true;
    btnPlay.textContent = "⏸ Pause";
    rafId = requestAnimationFrame(tick);
  }

  function stopTraining() {
    isTraining = false;
    btnPlay.textContent = "▶ Train";
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  }

  btnPlay.addEventListener("click", () => {
    if (isTraining) stopTraining();
    else startTraining();
  });

  btnStep.addEventListener("click", () => {
    stopTraining();
    stepEpochs(1);
  });

  btnReset.addEventListener("click", () => resetAll(true));

  datasetSelect.addEventListener("change", () => resetAll(true));
  activationSelect.addEventListener("change", () => resetAll(false));

  lrSlider.addEventListener("input", () => {
    lrValue.textContent = parseFloat(lrSlider.value).toFixed(3);
  });

  h1Slider.addEventListener("input", () => {
    h1Value.textContent = h1Slider.value;
    resetAll(false);
  });

  h2Slider.addEventListener("input", () => {
    h2Value.textContent = h2Slider.value;
    resetAll(false);
  });

  brushPosBtn.addEventListener("click", () => {
    brushLabel = 1;
    brushPosBtn.className = "pill active-pos";
    brushNegBtn.className = "pill";
  });

  brushNegBtn.addEventListener("click", () => {
    brushLabel = -1;
    brushNegBtn.className = "pill active-neg";
    brushPosBtn.className = "pill";
  });

  boundaryCanvas.addEventListener("click", (evt) => {
    const rect = boundaryCanvas.getBoundingClientRect();
    const cx = ((evt.clientX - rect.left) / rect.width) * 2 - 1;
    const cy = 1 - ((evt.clientY - rect.top) / rect.height) * 2;
    dataset.push({ x: cx, y: cy, yLabel: brushLabel });
    const metrics = evaluateCurrent();
    updateStats(metrics.loss, metrics.accuracy);
    renderAll();
  });

  // Boot!
  resetAll(true);
})();
