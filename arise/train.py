"""Train an ARISE brain from scratch.

Reads `data/corpus.txt`, learns (or reuses) a BPE tokenizer, encodes the corpus
to a token-id stream (cached at `data/ids.npy`), then trains the GPT with a
hand-written Adam optimizer, global-norm gradient clipping, and a warmup +
cosine learning-rate schedule. Checkpoints land in `models/`.

    python -m arise.train --steps 3000 --dim 192 --layers 4 --block 128
    python -m arise.train --resume --minutes 20      # keep growing the brain
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .ckpt import load_model, save_model
from .nn import GPT, GPTConfig
from .tokenizer import BPETokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


class Adam:
    """Plain Adam with bias correction, over a dict of parameter Tensors."""

    def __init__(self, params: dict, lr: float = 3e-4,
                 betas: tuple[float, float] = (0.9, 0.95), eps: float = 1e-8):
        self.params = params
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.t = 0
        self.m = {k: np.zeros_like(p.data) for k, p in params.items()}
        self.v = {k: np.zeros_like(p.data) for k, p in params.items()}

    def zero_grad(self) -> None:
        for p in self.params.values():
            p.grad = np.zeros_like(p.data)

    def clip_global_norm(self, max_norm: float) -> float:
        total = 0.0
        for p in self.params.values():
            total += float((p.grad ** 2).sum())
        norm = float(np.sqrt(total))
        if norm > max_norm:
            scale = max_norm / (norm + 1e-6)
            for p in self.params.values():
                p.grad *= scale
        return norm

    def step(self, lr: float) -> None:
        self.t += 1
        bc1 = 1 - self.b1 ** self.t
        bc2 = 1 - self.b2 ** self.t
        for k, p in self.params.items():
            g = p.grad
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * (g * g)
            mhat = self.m[k] / bc1
            vhat = self.v[k] / bc2
            p.data -= lr * mhat / (np.sqrt(vhat) + self.eps)


def lr_at(step: int, total: int, base_lr: float, warmup: int) -> float:
    """Linear warmup then cosine decay to 10% of base_lr."""
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    if total <= warmup:
        return base_lr
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(1.0, progress)
    return base_lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * progress)))


def get_batch(ids: np.ndarray, block: int, batch: int,
              rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    ix = rng.integers(0, len(ids) - block - 1, size=batch)
    x = np.stack([ids[i:i + block] for i in ix])
    y = np.stack([ids[i + 1:i + 1 + block] for i in ix])
    return x, y


@np.errstate(all="ignore")
def estimate_loss(model: GPT, ids: np.ndarray, block: int, batch: int,
                  rng: np.random.Generator, iters: int = 8) -> float:
    losses = []
    for _ in range(iters):
        x, y = get_batch(ids, block, batch, rng)
        _, loss = model.forward(x, y, train=False)
        losses.append(float(loss.data))
    return float(np.mean(losses))


def encode_corpus(tokenizer: BPETokenizer, text: str, cache: Path,
                  fingerprint: str) -> np.ndarray:
    """Encode the corpus, caching the id stream so resumes are instant."""
    meta = cache.with_suffix(".meta.json")
    if cache.exists() and meta.exists():
        info = json.loads(meta.read_text(encoding="utf-8"))
        if info.get("fingerprint") == fingerprint:
            return np.load(cache)
    print("  encoding corpus with the tokenizer (one-time)...", flush=True)
    ids = np.array(tokenizer.encode(text), dtype=np.int64)
    np.save(cache, ids)
    meta.write_text(json.dumps({"fingerprint": fingerprint, "n": int(len(ids))}),
                    encoding="utf-8")
    return ids


def main() -> None:
    ap = argparse.ArgumentParser(description="Train ARISE from scratch")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--dim", type=int, default=192, help="embedding size (n_embd)")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--block", type=int, default=128, help="context length")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--vocab", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--minutes", type=float, default=0.0,
                    help="wall-clock cap; 0 = no cap, just --steps")
    ap.add_argument("--resume", action="store_true",
                    help="continue training the existing checkpoint")
    ap.add_argument("--ckpt-secs", type=float, default=180.0,
                    help="also checkpoint at least this often (seconds)")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    corpus_path = DATA / "corpus.txt"
    if not corpus_path.exists():
        print("No data/corpus.txt found. Generate it first:\n"
              "    python data/make_corpus.py", file=sys.stderr)
        sys.exit(1)
    text = corpus_path.read_text(encoding="utf-8", errors="replace")
    print(f"corpus: {len(text)/1024:.0f} KB", flush=True)

    rng = np.random.default_rng(args.seed)
    start_step = 0
    existing = load_model(ROOT) if args.resume else None

    if existing is not None:
        model, tokenizer, start_step = existing
        cfg = model.cfg
        print(f"resuming from step {start_step} "
              f"(dim={cfg.n_embd}, layers={cfg.n_layer}, block={cfg.block_size})",
              flush=True)
    else:
        print(f"training tokenizer (vocab target {args.vocab})...", flush=True)
        tokenizer = BPETokenizer().train(text, vocab_size=args.vocab)
        cfg = GPTConfig(vocab_size=tokenizer.vocab_size, block_size=args.block,
                        n_layer=args.layers, n_head=args.heads, n_embd=args.dim,
                        dropout=args.dropout)
        model = GPT(cfg, seed=args.seed)
        print(f"new model: {model.num_params()/1e6:.2f}M params, "
              f"vocab {tokenizer.vocab_size}", flush=True)

    fp = f"{tokenizer.vocab_size}:{len(text)}"
    ids = encode_corpus(tokenizer, text, DATA / "ids.npy", fp)
    if len(ids) < cfg.block_size + 2:
        print("corpus too small for this block size.", file=sys.stderr)
        sys.exit(1)
    split = int(len(ids) * 0.9)
    train_ids, val_ids = ids[:split], ids[split:]
    print(f"tokens: {len(ids)} (train {len(train_ids)}, val {len(val_ids)})",
          flush=True)

    opt = Adam(model.params, lr=args.lr, betas=(0.9, 0.95))
    total = args.steps
    warmup = max(20, total // 20)
    deadline = time.time() + args.minutes * 60 if args.minutes > 0 else None
    save_every = max(100, total // 10)

    t0 = time.time()
    last_ckpt = time.time()
    best_val = float("inf")
    for step in range(1, total + 1):
        lr = lr_at(step, total, args.lr, warmup)
        x, y = get_batch(train_ids, cfg.block_size, args.batch, rng)
        opt.zero_grad()
        _, loss = model.forward(x, y, train=True)
        loss.backward()
        gnorm = opt.clip_global_norm(1.0)
        opt.step(lr)

        if step % 50 == 0 or step == 1:
            dt = time.time() - t0
            ips = step / dt if dt > 0 else 0.0
            print(f"step {step:5d}/{total}  loss {float(loss.data):.4f}  "
                  f"lr {lr:.2e}  |g| {gnorm:5.2f}  {ips:4.1f} it/s", flush=True)

        # Checkpoint on a step cadence OR at least every --ckpt-secs seconds,
        # so a long background run never loses much progress to interruption.
        if step % save_every == 0 or (time.time() - last_ckpt) >= args.ckpt_secs:
            val = estimate_loss(model, val_ids, cfg.block_size, args.batch, rng)
            print(f"  [checkpoint] step {start_step+step}  val_loss {val:.4f}",
                  flush=True)
            save_model(ROOT, model, tokenizer, start_step + step)
            best_val = min(best_val, val)
            last_ckpt = time.time()

        if deadline is not None and time.time() > deadline:
            print(f"hit time cap ({args.minutes} min) at step {step}", flush=True)
            total = step
            break

    val = estimate_loss(model, val_ids, cfg.block_size, args.batch, rng)
    save_model(ROOT, model, tokenizer, start_step + total)
    print(f"\ndone. final val_loss {val:.4f}. saved to models/. "
          f"chat with:  python -m arise", flush=True)


if __name__ == "__main__":
    main()
