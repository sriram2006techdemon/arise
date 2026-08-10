"""A decoder-only GPT transformer, assembled from the autograd primitives.

Token + positional embeddings, a stack of pre-norm transformer blocks (causal
multi-head self-attention + GELU MLP, with residual connections), a final
layer-norm, and a weight-tied language-model head. Every matmul, softmax and
norm routes through `autograd.Tensor`, so a single `loss.backward()` trains the
whole thing. No PyTorch anywhere.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .autograd import (
    Tensor,
    embedding,
    gelu,
    layernorm,
    no_grad,
    softmax,
    softmax_cross_entropy,
)


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1


class GPT:
    """A small GPT. Parameters live in `self.params` keyed by readable names."""

    def __init__(self, cfg: GPTConfig, seed: int = 0):
        assert cfg.n_embd % cfg.n_head == 0, "n_embd must divide by n_head"
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.params: dict[str, Tensor] = {}

        C = cfg.n_embd
        # Embeddings.
        self._param("wte", (cfg.vocab_size, C), std=0.02)
        self._param("wpe", (cfg.block_size, C), std=0.01)

        # Residual projections get a smaller init (GPT-2 scaling) for stability.
        resid_std = 0.02 / np.sqrt(2 * cfg.n_layer)
        for i in range(cfg.n_layer):
            p = f"h.{i}."
            self._param(p + "ln1.g", (C,), const=1.0)
            self._param(p + "ln1.b", (C,), const=0.0)
            self._param(p + "attn.q.w", (C, C), std=0.02)
            self._param(p + "attn.q.b", (C,), const=0.0)
            self._param(p + "attn.k.w", (C, C), std=0.02)
            self._param(p + "attn.k.b", (C,), const=0.0)
            self._param(p + "attn.v.w", (C, C), std=0.02)
            self._param(p + "attn.v.b", (C,), const=0.0)
            self._param(p + "attn.proj.w", (C, C), std=resid_std)
            self._param(p + "attn.proj.b", (C,), const=0.0)
            self._param(p + "ln2.g", (C,), const=1.0)
            self._param(p + "ln2.b", (C,), const=0.0)
            self._param(p + "mlp.fc.w", (C, 4 * C), std=0.02)
            self._param(p + "mlp.fc.b", (4 * C,), const=0.0)
            self._param(p + "mlp.proj.w", (4 * C, C), std=resid_std)
            self._param(p + "mlp.proj.b", (C,), const=0.0)

        self._param("ln_f.g", (C,), const=1.0)
        self._param("ln_f.b", (C,), const=0.0)

        # Precompute a (block_size, block_size) additive causal mask.
        mask = np.triu(np.full((cfg.block_size, cfg.block_size), -1e9, np.float32), k=1)
        self._causal = mask  # plain numpy constant, added before softmax

    # -- init helpers --------------------------------------------------------
    def _param(self, name: str, shape: tuple[int, ...],
               std: float | None = None, const: float | None = None) -> None:
        if const is not None:
            data = np.full(shape, const, dtype=np.float32)
        else:
            data = self.rng.normal(0.0, std, size=shape).astype(np.float32)
        self.params[name] = Tensor(data)

    def num_params(self) -> int:
        return sum(int(p.data.size) for p in self.params.values())

    def _dropout(self, x: Tensor, train: bool) -> Tensor:
        p = self.cfg.dropout
        if not train or p <= 0.0:
            return x
        keep = 1.0 - p
        mask = (self.rng.random(x.data.shape) < keep).astype(np.float32) / keep
        return x * Tensor(mask)

    # -- transformer blocks --------------------------------------------------
    def _attn(self, x: Tensor, i: int, T: int, train: bool) -> Tensor:
        cfg = self.cfg
        B = x.data.shape[0]
        nh, hd = cfg.n_head, cfg.n_embd // cfg.n_head
        p = f"h.{i}."

        def proj(name: str) -> Tensor:
            w = self.params[p + f"attn.{name}.w"]
            b = self.params[p + f"attn.{name}.b"]
            y = x @ w + b                                  # (B,T,C)
            y = y.reshape(B, T, nh, hd).transpose(0, 2, 1, 3)  # (B,nh,T,hd)
            return y

        q, k, v = proj("q"), proj("k"), proj("v")
        att = (q @ k.transpose(0, 1, 3, 2)) * (1.0 / np.sqrt(hd))  # (B,nh,T,T)
        att = att + Tensor(self._causal[:T, :T])
        att = softmax(att, axis=-1)
        att = self._dropout(att, train)
        y = att @ v                                        # (B,nh,T,hd)
        y = y.transpose(0, 2, 1, 3).reshape(B, T, cfg.n_embd)
        y = y @ self.params[p + "attn.proj.w"] + self.params[p + "attn.proj.b"]
        return self._dropout(y, train)

    def _mlp(self, x: Tensor, i: int, train: bool) -> Tensor:
        p = f"h.{i}."
        h = x @ self.params[p + "mlp.fc.w"] + self.params[p + "mlp.fc.b"]
        h = gelu(h)
        h = h @ self.params[p + "mlp.proj.w"] + self.params[p + "mlp.proj.b"]
        return self._dropout(h, train)

    def _block(self, x: Tensor, i: int, T: int, train: bool) -> Tensor:
        p = f"h.{i}."
        x = x + self._attn(layernorm(x, self.params[p + "ln1.g"],
                                     self.params[p + "ln1.b"]), i, T, train)
        x = x + self._mlp(layernorm(x, self.params[p + "ln2.g"],
                                    self.params[p + "ln2.b"]), i, train)
        return x

    # -- forward -------------------------------------------------------------
    def forward(self, idx: np.ndarray, targets: np.ndarray | None = None,
                train: bool = False) -> tuple[Tensor, Tensor | None]:
        cfg = self.cfg
        idx = np.asarray(idx, dtype=np.int64)
        B, T = idx.shape
        if T > cfg.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {cfg.block_size}")

        tok = embedding(self.params["wte"], idx)                 # (B,T,C)
        pos = embedding(self.params["wpe"], np.arange(T)[None, :])  # (1,T,C)
        x = self._dropout(tok + pos, train)

        for i in range(cfg.n_layer):
            x = self._block(x, i, T, train)

        x = layernorm(x, self.params["ln_f.g"], self.params["ln_f.b"])
        # Weight-tied head: reuse the token embedding matrix as the output proj.
        logits = x @ self.params["wte"].transpose()             # (B,T,V)

        loss = None
        if targets is not None:
            targets = np.asarray(targets, dtype=np.int64)
            V = cfg.vocab_size
            loss = softmax_cross_entropy(logits.reshape(B * T, V),
                                         targets.reshape(B * T))
        return logits, loss

    # -- generation ----------------------------------------------------------
    def generate(self, idx: np.ndarray, max_new_tokens: int = 120,
                 temperature: float = 0.8, top_k: int | None = 40,
                 rng: np.random.Generator | None = None,
                 stop_ids: set[int] | None = None) -> np.ndarray:
        """Autoregressively sample `max_new_tokens` ids, appending to `idx`."""
        rng = rng or np.random.default_rng()
        idx = np.asarray(idx, dtype=np.int64)
        with no_grad():
            for _ in range(max_new_tokens):
                cond = idx[:, -self.cfg.block_size:]
                logits, _ = self.forward(cond, train=False)
                row = logits.data[0, -1, :].astype(np.float64)  # (V,)
                row = row / max(temperature, 1e-6)
                if top_k is not None and top_k < row.shape[0]:
                    kth = np.partition(row, -top_k)[-top_k]
                    row[row < kth] = -np.inf
                row -= row.max()
                probs = np.exp(row)
                probs /= probs.sum()
                nxt = int(rng.choice(len(probs), p=probs))
                idx = np.concatenate([idx, np.array([[nxt]], dtype=np.int64)], axis=1)
                if stop_ids and nxt in stop_ids:
                    break
        return idx
