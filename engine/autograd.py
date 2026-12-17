"""Scalar automatic differentiation (autograd) engine.

Every `Value` wraps a single floating-point number and remembers which
operations created it. Calling `.backward()` on a final loss Value walks
backward through the computational graph using the chain rule to compute
the gradient (dLoss / dValue) for every node.
"""

from __future__ import annotations

import math


class Value:
    """A scalar number that tracks its computational graph and gradient."""

    def __init__(
        self,
        data: float,
        _children: tuple[Value, ...] = (),
        _op: str = "",
        label: str = "",
    ) -> None:
        self.data: float = float(data)
        self.grad: float = 0.0  # Derivative of final output with respect to this Value
        self._backward = lambda: None
        self._prev: set[Value] = set(_children)
        self._op: str = _op
        self.label: str = label

    def __repr__(self) -> str:
        name = f"{self.label}=" if self.label else ""
        return f"Value({name}{self.data:.4f}, grad={self.grad:.4f})"

    # --- Basic Arithmetic Operations ---

    def __add__(self, other: Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward() -> None:
            # d(a + b)/da = 1, d(a + b)/db = 1 -> addition routes gradients equally
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad

        out._backward = _backward
        return out

    def __mul__(self, other: Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward() -> None:
            # d(a * b)/da = b, d(a * b)/db = a -> multiplication swaps values
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, exponent: int | float) -> Value:
        if not isinstance(exponent, (int, float)):
            raise TypeError("Only int/float exponents are supported.")
        out = Value(self.data**exponent, (self,), f"**{exponent}")

        def _backward() -> None:
            # Power rule: d(x^n)/dx = n * x^(n - 1)
            self.grad += (exponent * (self.data ** (exponent - 1))) * out.grad

        out._backward = _backward
        return out

    def __neg__(self) -> Value:
        return self * -1.0

    def __sub__(self, other: Value | float) -> Value:
        return self + (-other)

    def __truediv__(self, other: Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        return self * (other**-1)

    # Reverse operators so expressions like `2 + Value(3)` or `1 - Value(0.5)` work
    def __radd__(self, other: float) -> Value:
        return self + other

    def __rsub__(self, other: float) -> Value:
        return Value(other) - self

    def __rmul__(self, other: float) -> Value:
        return self * other

    def __rtruediv__(self, other: float) -> Value:
        return Value(other) / self

    # --- Activation Functions ---

    def tanh(self) -> Value:
        """Squashes any number smoothly into (-1, 1)."""
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward() -> None:
            # d(tanh(x))/dx = 1 - tanh(x)^2
            self.grad += (1.0 - t**2) * out.grad

        out._backward = _backward
        return out

    def relu(self) -> Value:
        """Rectified Linear Unit: max(0, x)."""
        out = Value(self.data if self.data > 0 else 0.0, (self,), "ReLU")

        def _backward() -> None:
            # Slope is 1 when x > 0, and 0 otherwise
            self.grad += (1.0 if out.data > 0 else 0.0) * out.grad

        out._backward = _backward
        return out

    # --- Backpropagation ---

    def backward(self) -> None:
        """Compute gradients for all ancestor Values using reverse-mode autodiff."""
        topo: list[Value] = []
        visited: set[Value] = set()

        def build_topo(node: Value) -> None:
            if node not in visited:
                visited.add(node)
                for child in node._prev:
                    build_topo(child)
                topo.append(node)

        build_topo(self)

        # d(output)/d(output) = 1.0
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()
