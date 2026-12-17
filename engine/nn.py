"""Minimal neural network building blocks (PyTorch-style API, from scratch).

Every Neuron, Layer, and MLP is built purely out of `Value` objects from
`engine.autograd`, so calling `loss.backward()` automatically computes the
gradient for every weight and bias in the entire network.
"""

from __future__ import annotations

import random
from typing import Literal, Sequence

from .autograd import Value

Activation = Literal["tanh", "relu", "linear"]


class Module:
    """Base class for neural network components (mirrors `torch.nn.Module`)."""

    def zero_grad(self) -> None:
        """Reset all parameter gradients to 0 before the next backward pass."""
        for p in self.parameters():
            p.grad = 0.0

    def parameters(self) -> list[Value]:
        return []


class Neuron(Module):
    """A single artificial neuron: activation(w1*x1 + w2*x2 + ... + b)."""

    def __init__(
        self,
        nin: int,
        activation: Activation = "tanh",
        rng: random.Random | None = None,
    ) -> None:
        generator = rng or random
        # Small random weights break symmetry so neurons learn different features
        self.w: list[Value] = [Value(generator.uniform(-1.0, 1.0)) for _ in range(nin)]
        self.b: Value = Value(0.0)
        self.activation: Activation = activation

    def __call__(self, x: Sequence[Value | float]) -> Value:
        # Weighted sum: w · x + b
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        if self.activation == "tanh":
            return act.tanh()
        if self.activation == "relu":
            return act.relu()
        return act  # "linear" (no squashing)

    def parameters(self) -> list[Value]:
        return self.w + [self.b]

    def __repr__(self) -> str:
        return f"Neuron(nin={len(self.w)}, act={self.activation})"


class Layer(Module):
    """A fully connected layer of parallel Neurons."""

    def __init__(
        self,
        nin: int,
        nout: int,
        activation: Activation = "tanh",
        rng: random.Random | None = None,
    ) -> None:
        self.neurons: list[Neuron] = [
            Neuron(nin, activation=activation, rng=rng) for _ in range(nout)
        ]

    def __call__(self, x: Sequence[Value | float]) -> Value | list[Value]:
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self) -> list[Value]:
        return [p for neuron in self.neurons for p in neuron.parameters()]

    def __repr__(self) -> str:
        return f"Layer({len(self.neurons)}x {self.neurons[0]})"


class MLP(Module):
    """Multi-Layer Perceptron (feedforward neural network)."""

    def __init__(
        self,
        nin: int,
        nouts: Sequence[int],
        hidden_activation: Activation = "tanh",
        output_activation: Activation = "tanh",
        seed: int | None = None,
    ) -> None:
        rng = random.Random(seed) if seed is not None else None
        sizes = [nin, *nouts]
        self.layers: list[Layer] = [
            Layer(
                sizes[i],
                sizes[i + 1],
                activation=(
                    output_activation if i == len(nouts) - 1 else hidden_activation
                ),
                rng=rng,
            )
            for i in range(len(nouts))
        ]

    def __call__(self, x: Sequence[Value | float]) -> Value | list[Value]:
        out: Value | list[Value] | Sequence[Value | float] = x
        for layer in self.layers:
            if isinstance(out, Value):
                out = [out]
            out = layer(out)
        assert isinstance(out, (Value, list))
        return out

    def parameters(self) -> list[Value]:
        return [p for layer in self.layers for p in layer.parameters()]

    def __repr__(self) -> str:
        return f"MLP([{', '.join(repr(layer) for layer in self.layers)}])"
