"""A tiny reverse-mode automatic differentiation engine over NumPy.

This is the bedrock ARISE is built on: nothing here depends on PyTorch,
TensorFlow, JAX, or any ML framework. Just NumPy arrays and the chain rule.

A `Tensor` wraps a float32 NumPy array and records the operations performed on
it. Calling `.backward()` on a scalar walks that graph in reverse topological
order and accumulates a gradient into every Tensor that fed into it.

Everything the transformer needs - matmul, broadcasting add/mul, softmax,
layernorm, GELU, cross-entropy - is built from these primitives.
"""
from __future__ import annotations

import numpy as np

# Global switch. When False (inside a `with no_grad():` block) operations skip
# building the backward graph, which makes inference faster and leak-free.
_GRAD_ENABLED = True


class no_grad:
    """Context manager that disables gradient tracking (for generation)."""

    def __enter__(self) -> "no_grad":
        global _GRAD_ENABLED
        self._prev = _GRAD_ENABLED
        _GRAD_ENABLED = False
        return self

    def __exit__(self, *exc: object) -> None:
        global _GRAD_ENABLED
        _GRAD_ENABLED = self._prev


def _unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum `grad` back down to `shape`, undoing NumPy broadcasting."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for i, dim in enumerate(shape):
        if dim == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad


class Tensor:
    """A node in the computation graph holding a float32 array and its grad."""

    __slots__ = ("data", "grad", "_backward", "_prev", "_op")

    def __init__(self, data: object, _children: tuple["Tensor", ...] = (), _op: str = ""):
        self.data = np.asarray(data, dtype=np.float32)
        self.grad = np.zeros_like(self.data)
        self._backward = lambda: None
        self._prev = _children if _GRAD_ENABLED else ()
        self._op = _op

    # -- construction helpers ------------------------------------------------
    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    def __repr__(self) -> str:
        return f"Tensor(shape={self.data.shape}, op={self._op!r})"

    def _make(self, data: np.ndarray, parents: tuple["Tensor", ...], op: str,
              backward) -> "Tensor":
        """Build a result Tensor, wiring its backward only if grad is enabled."""
        out = Tensor(data, parents, op)
        if _GRAD_ENABLED:
            out._backward = backward
        return out

    @staticmethod
    def _as_tensor(x: object) -> "Tensor":
        return x if isinstance(x, Tensor) else Tensor(x)

    # -- elementwise ops -----------------------------------------------------
    def __add__(self, other: object) -> "Tensor":
        other = self._as_tensor(other)
        out_data = self.data + other.data

        def _backward() -> None:
            self.grad += _unbroadcast(out.grad, self.data.shape)
            other.grad += _unbroadcast(out.grad, other.data.shape)

        out = self._make(out_data, (self, other), "+", _backward)
        return out

    def __mul__(self, other: object) -> "Tensor":
        other = self._as_tensor(other)
        out_data = self.data * other.data

        def _backward() -> None:
            self.grad += _unbroadcast(other.data * out.grad, self.data.shape)
            other.grad += _unbroadcast(self.data * out.grad, other.data.shape)

        out = self._make(out_data, (self, other), "*", _backward)
        return out

    def __sub__(self, other: object) -> "Tensor":
        return self + (-self._as_tensor(other))

    def __truediv__(self, other: object) -> "Tensor":
        other = self._as_tensor(other)
        out_data = self.data / other.data

        def _backward() -> None:
            self.grad += _unbroadcast(out.grad / other.data, self.data.shape)
            other.grad += _unbroadcast(
                -self.data / (other.data ** 2) * out.grad, other.data.shape)

        out = self._make(out_data, (self, other), "/", _backward)
        return out

    def __neg__(self) -> "Tensor":
        out_data = -self.data

        def _backward() -> None:
            self.grad += -out.grad

        out = self._make(out_data, (self,), "neg", _backward)
        return out

    def __pow__(self, p: float) -> "Tensor":
        assert isinstance(p, (int, float)), "only scalar powers supported"
        out_data = self.data ** p

        def _backward() -> None:
            self.grad += (p * self.data ** (p - 1)) * out.grad

        out = self._make(out_data, (self,), f"**{p}", _backward)
        return out

    def __radd__(self, other: object) -> "Tensor":
        return self + other

    def __rmul__(self, other: object) -> "Tensor":
        return self * other

    def __rsub__(self, other: object) -> "Tensor":
        return self._as_tensor(other) + (-self)

    def __rtruediv__(self, other: object) -> "Tensor":
        return self._as_tensor(other) / self

    # -- matmul --------------------------------------------------------------
    def __matmul__(self, other: object) -> "Tensor":
        other = self._as_tensor(other)
        out_data = self.data @ other.data

        def _backward() -> None:
            da = out.grad @ np.swapaxes(other.data, -1, -2)
            db = np.swapaxes(self.data, -1, -2) @ out.grad
            self.grad += _unbroadcast(da, self.data.shape)
            other.grad += _unbroadcast(db, other.data.shape)

        out = self._make(out_data, (self, other), "@", _backward)
        return out

    # -- reductions ----------------------------------------------------------
    def sum(self, axis: int | None = None, keepdims: bool = False) -> "Tensor":
        out_data = self.data.sum(axis=axis, keepdims=keepdims)

        def _backward() -> None:
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self.grad += np.broadcast_to(g, self.data.shape)

        out = self._make(out_data, (self,), "sum", _backward)
        return out

    def mean(self, axis: int | None = None, keepdims: bool = False) -> "Tensor":
        n = self.data.size if axis is None else self.data.shape[axis]
        out_data = self.data.mean(axis=axis, keepdims=keepdims)

        def _backward() -> None:
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self.grad += np.broadcast_to(g, self.data.shape) / n

        out = self._make(out_data, (self,), "mean", _backward)
        return out

    # -- shape ops -----------------------------------------------------------
    def reshape(self, *shape: int) -> "Tensor":
        old = self.data.shape
        out_data = self.data.reshape(*shape)

        def _backward() -> None:
            self.grad += out.grad.reshape(old)

        out = self._make(out_data, (self,), "reshape", _backward)
        return out

    def transpose(self, *axes: int) -> "Tensor":
        perm = axes if axes else tuple(reversed(range(self.data.ndim)))
        out_data = np.transpose(self.data, perm)
        inv = np.argsort(perm)

        def _backward() -> None:
            self.grad += np.transpose(out.grad, inv)

        out = self._make(out_data, (self,), "transpose", _backward)
        return out

    # -- unary maths ---------------------------------------------------------
    def exp(self) -> "Tensor":
        out_data = np.exp(self.data)

        def _backward() -> None:
            self.grad += out_data * out.grad

        out = self._make(out_data, (self,), "exp", _backward)
        return out

    def log(self) -> "Tensor":
        out_data = np.log(self.data)

        def _backward() -> None:
            self.grad += out.grad / self.data

        return self._make(out_data, (self,), "log", _backward)

    def tanh(self) -> "Tensor":
        t = np.tanh(self.data)

        def _backward() -> None:
            self.grad += (1.0 - t * t) * out.grad

        out = self._make(t, (self,), "tanh", _backward)
        return out

    def relu(self) -> "Tensor":
        out_data = np.maximum(self.data, 0.0)

        def _backward() -> None:
            self.grad += (self.data > 0) * out.grad

        out = self._make(out_data, (self,), "relu", _backward)
        return out

    # -- backprop ------------------------------------------------------------
    def backward(self) -> None:
        """Reverse-mode autodiff from this (scalar) node through the graph."""
        topo: list[Tensor] = []
        visited: set[int] = set()

        def build(node: "Tensor") -> None:
            if id(node) in visited:
                return
            visited.add(id(node))
            for child in node._prev:
                build(child)
            topo.append(node)

        build(self)
        self.grad = np.ones_like(self.data)
        for node in reversed(topo):
            node._backward()


# ---------------------------------------------------------------------------
# Functional ops that need their own (numerically careful) backward passes.
# ---------------------------------------------------------------------------
def embedding(weight: Tensor, idx: np.ndarray) -> Tensor:
    """Look up rows of `weight` (V, C) at integer indices `idx` -> (*idx, C)."""
    idx = np.asarray(idx, dtype=np.int64)
    out_data = weight.data[idx]

    def _backward() -> None:
        np.add.at(weight.grad, idx, out.grad)

    out = weight._make(out_data, (weight,), "embedding", _backward)
    return out


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    """Numerically stable softmax with an analytic Jacobian-vector backward."""
    shifted = x.data - x.data.max(axis=axis, keepdims=True)
    e = np.exp(shifted)
    p = e / e.sum(axis=axis, keepdims=True)

    def _backward() -> None:
        dot = (out.grad * p).sum(axis=axis, keepdims=True)
        x.grad += p * (out.grad - dot)

    out = x._make(p, (x,), "softmax", _backward)
    return out


def gelu(x: Tensor) -> Tensor:
    """Gaussian Error Linear Unit (tanh approximation), built from primitives."""
    c = 0.7978845608028654  # sqrt(2/pi)
    inner = (x + (x ** 3) * 0.044715) * c
    return (x * 0.5) * (inner.tanh() + 1.0)


def layernorm(x: Tensor, gamma: Tensor, beta: Tensor, eps: float = 1e-5) -> Tensor:
    """Layer normalization over the last dimension, from primitives."""
    mu = x.mean(axis=-1, keepdims=True)
    xmu = x - mu
    var = (xmu * xmu).mean(axis=-1, keepdims=True)
    inv = (var + eps) ** -0.5
    xhat = xmu * inv
    return xhat * gamma + beta


def softmax_cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """Mean cross-entropy over a batch of (N, V) logits and integer targets.

    Folds softmax and the log-loss into one op so the backward is the clean,
    stable `(softmax - onehot) / N`.
    """
    targets = np.asarray(targets, dtype=np.int64)
    n = logits.data.shape[0]
    shifted = logits.data - logits.data.max(axis=-1, keepdims=True)
    e = np.exp(shifted)
    probs = e / e.sum(axis=-1, keepdims=True)
    log_probs = shifted - np.log(e.sum(axis=-1, keepdims=True))
    loss_val = -log_probs[np.arange(n), targets].mean()

    def _backward() -> None:
        grad = probs.copy()
        grad[np.arange(n), targets] -= 1.0
        grad /= n
        logits.grad += grad * out.grad

    out = logits._make(np.asarray(loss_val, dtype=np.float32),
                       (logits,), "cross_entropy", _backward)
    return out
