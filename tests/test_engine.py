"""Unit tests verifying autograd gradients and neural network training."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import Layer, MLP, Neuron, Value


class TestAutograd(unittest.TestCase):
    def test_basic_expression_gradients(self) -> None:
        a = Value(2.0)
        b = Value(-3.0)
        c = Value(10.0)
        loss = a * b + c
        loss.backward()

        self.assertAlmostEqual(loss.data, 4.0, places=6)
        self.assertAlmostEqual(a.grad, -3.0, places=6)
        self.assertAlmostEqual(b.grad, 2.0, places=6)
        self.assertAlmostEqual(c.grad, 1.0, places=6)

    def test_variable_reuse_accumulates_gradients(self) -> None:
        a = Value(3.0)
        y = a * a + a  # dy/da = 2a + 1 = 7
        y.backward()

        self.assertAlmostEqual(y.data, 12.0, places=6)
        self.assertAlmostEqual(a.grad, 7.0, places=6)

    def test_numerical_gradient_check_tanh_and_ops(self) -> None:
        """Compare analytical `.backward()` against finite-difference slope."""
        def expr(x_val: float, w_val: float) -> Value:
            x = Value(x_val)
            w = Value(w_val)
            return ((x * w + 0.5).tanh() ** 2) / 2.0 - x

        x0, w0 = 1.2, -0.7
        x = Value(x0)
        w = Value(w0)
        out = ((x * w + 0.5).tanh() ** 2) / 2.0 - x
        out.backward()

        eps = 1e-6
        num_dx = (expr(x0 + eps, w0).data - expr(x0 - eps, w0).data) / (2 * eps)
        num_dw = (expr(x0, w0 + eps).data - expr(x0, w0 - eps).data) / (2 * eps)

        self.assertAlmostEqual(x.grad, num_dx, places=5)
        self.assertAlmostEqual(w.grad, num_dw, places=5)

    def test_relu_positive_and_negative(self) -> None:
        pos = Value(2.5)
        out_pos = pos.relu()
        out_pos.backward()
        self.assertAlmostEqual(out_pos.data, 2.5)
        self.assertAlmostEqual(pos.grad, 1.0)

        neg = Value(-1.5)
        out_neg = neg.relu()
        out_neg.backward()
        self.assertAlmostEqual(out_neg.data, 0.0)
        self.assertAlmostEqual(neg.grad, 0.0)


class TestNeuralNetwork(unittest.TestCase):
    def test_parameter_counts(self) -> None:
        neuron = Neuron(3)
        self.assertEqual(len(neuron.parameters()), 4)  # 3 weights + 1 bias

        layer = Layer(3, 4)
        self.assertEqual(len(layer.parameters()), 16)  # 4 * (3 + 1)

        mlp = MLP(2, [4, 1], seed=1)
        self.assertEqual(len(mlp.parameters()), 4 * 3 + 1 * 5)  # 17

    def test_xor_training_converges(self) -> None:
        xs = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
        ys = [-1.0, 1.0, 1.0, -1.0]

        model = MLP(2, [4, 1], seed=42)
        for _ in range(120):
            preds = [model(x) for x in xs]
            loss = sum(((p - y) ** 2 for p, y in zip(preds, ys)), Value(0.0)) / len(ys)
            model.zero_grad()
            loss.backward()
            for p in model.parameters():
                p.data -= 0.15 * p.grad

        self.assertLess(loss.data, 0.1)
        for x, target in zip(xs, ys):
            pred = model(x)
            assert isinstance(pred, Value)
            self.assertEqual(1.0 if pred.data >= 0 else -1.0, target)


if __name__ == "__main__":
    unittest.main()
