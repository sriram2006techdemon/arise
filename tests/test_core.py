"""Tests for ARISE's from-scratch neural core.

Run with:  python -m pytest tests/  (or: python tests/test_core.py)

The autograd tests are numerical gradient checks: they compare the analytic
gradients the engine produces against finite-difference estimates. If these
pass, backprop is correct and everything built on top of it can train.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make the project root importable whether run as `python tests/test_core.py`
# or under pytest from any directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from arise.autograd import (
    Tensor,
    embedding,
    gelu,
    layernorm,
    softmax,
    softmax_cross_entropy,
)
from arise.nn import GPT, GPTConfig
from arise.tokenizer import BPETokenizer


def _numgrad(f, x, eps=1e-3):
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps
        a = f()
        x[i] = old - eps
        b = f()
        x[i] = old
        g[i] = (a - b) / (2 * eps)
        it.iternext()
    return g


def _check(build, params, tol=2e-2):
    for p in params:
        p.grad = np.zeros_like(p.data)
    build().backward()
    for p in params:
        ana = p.grad.copy()
        num = _numgrad(lambda: float(build().data), p.data)
        err = np.abs(ana - num).max() / (np.abs(num).max() + 1e-6)
        assert err < tol, f"gradient mismatch: relerr={err:.4f}"


def test_grad_matmul_add():
    rng = np.random.default_rng(0)
    A = Tensor(rng.normal(size=(3, 4)))
    B = Tensor(rng.normal(size=(4, 2)))
    b = Tensor(rng.normal(size=(2,)))
    _check(lambda: ((A @ B) + b).sum(), [A, B, b])


def test_grad_div_pow_mean():
    rng = np.random.default_rng(1)
    X = Tensor(rng.normal(size=(3, 4)) + 3)
    _check(lambda: ((X ** 2) / (X + 5.0)).mean(), [X])


def test_grad_softmax():
    rng = np.random.default_rng(2)
    S = Tensor(rng.normal(size=(2, 5)))
    c = Tensor(rng.normal(size=(2, 5)))
    _check(lambda: (softmax(S) * c).sum(), [S])


def test_grad_layernorm():
    rng = np.random.default_rng(3)
    L = Tensor(rng.normal(size=(2, 6)))
    g = Tensor(rng.normal(size=(6,)) + 1)
    be = Tensor(rng.normal(size=(6,)))
    c = Tensor(rng.normal(size=(2, 6)))
    _check(lambda: (layernorm(L, g, be) * c).sum(), [L, g, be])


def test_grad_gelu():
    rng = np.random.default_rng(4)
    G = Tensor(rng.normal(size=(3, 4)))
    _check(lambda: gelu(G).sum(), [G])


def test_grad_cross_entropy():
    rng = np.random.default_rng(5)
    Z = Tensor(rng.normal(size=(4, 7)))
    t = np.array([0, 3, 6, 1])
    _check(lambda: softmax_cross_entropy(Z, t), [Z])


def test_grad_embedding():
    rng = np.random.default_rng(6)
    W = Tensor(rng.normal(size=(5, 3)))
    ix = np.array([[0, 2], [4, 1]])
    c = Tensor(rng.normal(size=(2, 2, 3)))
    _check(lambda: (embedding(W, ix) * c).sum(), [W])


def test_tokenizer_roundtrip_and_lossless():
    text = "U: hello there\nA: Hi! I am ARISE.\n\n" * 50
    tok = BPETokenizer().train(text, vocab_size=400)
    s = "U: hello ARISE\nA: Hi!"
    assert tok.decode(tok.encode(s)) == s
    # Byte-level BPE encodes ANY unicode losslessly (no unknown token).
    weird = "cafe — \U0001f600 test"
    assert tok.decode(tok.encode(weird)) == weird
    assert 10 in tok.newline_ids()  # the '\n' byte


def test_gpt_shapes_and_init_loss():
    cfg = GPTConfig(vocab_size=40, block_size=16, n_layer=2, n_head=2,
                    n_embd=32, dropout=0.0)
    m = GPT(cfg, seed=1)
    rng = np.random.default_rng(0)
    x = rng.integers(0, cfg.vocab_size, size=(4, 12))
    y = rng.integers(0, cfg.vocab_size, size=(4, 12))
    logits, loss = m.forward(x, y, train=True)
    assert logits.shape == (4, 12, 40)
    # An untrained model should sit near uniform: loss ~ ln(vocab_size).
    assert abs(float(loss.data) - np.log(cfg.vocab_size)) < 0.5


def test_gpt_can_overfit():
    """The real test of an autodiff engine: can the model actually learn?"""
    cfg = GPTConfig(vocab_size=40, block_size=16, n_layer=2, n_head=2,
                    n_embd=32, dropout=0.0)
    m = GPT(cfg, seed=1)
    rng = np.random.default_rng(0)
    data = rng.integers(0, cfg.vocab_size, size=(4, 13))
    x, y = data[:, :-1], data[:, 1:]

    state = {k: [np.zeros_like(p.data), np.zeros_like(p.data)]
             for k, p in m.params.items()}
    lr, b1, b2, eps = 5e-3, 0.9, 0.999, 1e-8
    loss_val = 99.0
    for step in range(1, 151):
        for p in m.params.values():
            p.grad = np.zeros_like(p.data)
        _, loss = m.forward(x, y, train=True)
        loss.backward()
        for k, p in m.params.items():
            mvec, vvec = state[k]
            mvec[:] = b1 * mvec + (1 - b1) * p.grad
            vvec[:] = b2 * vvec + (1 - b2) * (p.grad ** 2)
            mhat = mvec / (1 - b1 ** step)
            vhat = vvec / (1 - b2 ** step)
            p.data -= lr * mhat / (np.sqrt(vhat) + eps)
        loss_val = float(loss.data)
    assert loss_val < 0.5, f"model failed to overfit (loss {loss_val:.3f})"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {fn.__name__}: {exc}")
    print(f"\n{len(fns) - failed}/{len(fns)} tests passed")
    raise SystemExit(1 if failed else 0)
