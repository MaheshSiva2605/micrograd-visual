"""Train our from-scratch MLP on the classic XOR problem.

Why XOR?
A single linear classifier (straight line) CANNOT separate XOR:
    (0, 0) -> -1
    (0, 1) -> +1
    (1, 0) -> +1
    (1, 1) -> -1
Solving it proves our hidden layers + backpropagation actually work!
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly via `uv run python examples/train_xor.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import MLP, Value


def train_xor(epochs: int = 120, learning_rate: float = 0.15, seed: int = 42) -> None:
    # Dataset: 4 XOR examples using -1 / +1 targets to match tanh output range
    xs = [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ]
    ys = [-1.0, 1.0, 1.0, -1.0]

    # 2 inputs -> hidden layer of 4 neurons -> 1 output neuron
    model = MLP(nin=2, nouts=[4, 1], hidden_activation="tanh", output_activation="tanh", seed=seed)
    print(f"Model: {model}")
    print(f"Total trainable parameters: {len(model.parameters())}\n")

    for epoch in range(1, epochs + 1):
        # 1. Forward pass: make predictions for all 4 inputs
        preds = [model(x) for x in xs]

        # 2. Compute Mean Squared Error (MSE) loss
        loss: Value = sum(((pred - target) ** 2 for pred, target in zip(preds, ys)), Value(0.0)) / len(ys)

        # 3. Backward pass: clear old gradients, then compute new gradients
        model.zero_grad()
        loss.backward()

        # 4. Gradient Descent update: nudge each parameter opposite its gradient
        for p in model.parameters():
            p.data -= learning_rate * p.grad

        if epoch == 1 or epoch % 20 == 0:
            print(f"Epoch {epoch:3d} | Loss: {loss.data:.6f}")

    print("\nFinal Predictions:")
    for x, target in zip(xs, ys):
        pred = model(x)
        assert isinstance(pred, Value)
        label = "+1" if pred.data >= 0 else "-1"
        print(f"  Input {x} -> predicted {pred.data:+.4f} (class {label}) | target {target:+.0f}")


if __name__ == "__main__":
    train_xor()
