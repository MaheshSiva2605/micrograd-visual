# MicroGrad Visual

A from-scratch **automatic differentiation (backpropagation) engine** and **neural network library** in pure Python — paired with an **interactive browser playground** that visualizes how neural networks bend decision boundaries in real time.

> Built with **zero third-party dependencies** (no PyTorch, TensorFlow, or NumPy) to deeply understand how modern deep learning works under the hood.

---

## What It Does

1. **Scalar Autograd Engine (`engine/autograd.py`):** Tracks every arithmetic operation in a computational graph and runs reverse-mode automatic differentiation (`.backward()`) using topological sort and the chain rule.
2. **PyTorch-Style Neural Network API (`engine/nn.py`):** Implements `Module`, `Neuron`, `Layer`, and `MLP` on top of `Value`.
3. **Interactive Browser Playground (`web/index.html`):** Train a neural network live on **XOR**, **Concentric Circles**, **Two Moons**, or **Two Spirals**, click to drop your own custom data points, and watch:
   * The **decision boundary heatmap** reshape every epoch
   * Every **neuron weight** update live (teal = positive, coral = negative)
   * The **MSE loss curve** drop in real time

```mermaid
flowchart LR
    A["Input Data (x₁, x₂)"] --> B["Forward Pass (MLP)"]
    B --> C["MSE Loss"]
    C --> D["Backward Pass (Chain Rule)"]
    D --> E["Gradient Descent (w ← w - lr · grad)"]
    E --> B
```

---

## Project Structure

```text
micrograd-visual/
├── engine/
│   ├── __init__.py
│   ├── autograd.py      # Value class + reverse-mode backpropagation
│   └── nn.py            # Module, Neuron, Layer, MLP
├── examples/
│   └── train_xor.py     # Train an MLP from scratch on XOR
├── tests/
│   └── test_engine.py   # Gradient checks & convergence tests
└── web/
    ├── index.html       # Interactive Neural Network Playground
    ├── style.css
    └── app.js
```

---

## Quick Start

### 1. Run the Python XOR Training Example
```bash
python examples/train_xor.py
# or with uv:
uv run python examples/train_xor.py
```

### 2. Run the Unit Tests (Includes Numerical Gradient Checks)
```bash
python -m unittest discover -s tests -v
# or with uv:
uv run python -m unittest discover -s tests -v
```

### 3. Open the Interactive Visualizer
Simply double-click **`web/index.html`** in your browser — no build step or server required!

---

## Fun Experiments to Try in the Playground

* **Why hidden layers matter:** Select **Concentric Circles** or **Two Spirals**, set **Hidden Layer 2** to `0` and **Hidden Layer 1** to `2` — watch why a tiny network struggles, then increase neurons and see the boundary curve cleanly!
* **Learning rate intuition:** Crank the learning rate up to `0.30` and watch the loss curve oscillate, then lower it to `0.05` for smooth convergence.
* **ReLU vs. `tanh`:** Switch between `ReLU` (sharper polygonal boundaries) and `tanh` (smooth curved boundaries).
* **Custom data:** Click directly on the decision canvas to add new `+1` or `-1` points mid-training and watch the network adapt!

---

## Host the Visualizer Live on GitHub Pages

1. Push this repository to GitHub.
2. Go to **Settings → Pages → Build and deployment**.
3. Deploy from your `main` branch (or place `web/` at your Pages root) so anyone visiting your GitHub profile can test your neural network live in their browser.
