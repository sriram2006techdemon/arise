"""Saving and loading ARISE brains.

A checkpoint is three files under `<root>/models/`:
  - arise.npz        : every parameter array, in `params` insertion order
  - arise.meta.json  : the GPTConfig, the training step, and the param-name list
  - tokenizer.json   : the BPE merges (so encode/decode survive a reload)

Param names contain dots, which are not valid `np.savez` keyword identifiers,
so arrays are stored as p0..pN and the real names live in the meta file.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .nn import GPT, GPTConfig
from .tokenizer import BPETokenizer


def _paths(root: Path) -> tuple[Path, Path, Path]:
    models = Path(root) / "models"
    return (models / "arise.npz", models / "arise.meta.json", models / "tokenizer.json")


def save_model(root: Path, model: GPT, tokenizer: BPETokenizer, step: int) -> None:
    """Persist model weights, config/step, and the tokenizer under <root>/models."""
    npz_path, meta_path, tok_path = _paths(root)
    npz_path.parent.mkdir(parents=True, exist_ok=True)

    names = list(model.params.keys())
    arrays = {f"p{i}": model.params[n].data for i, n in enumerate(names)}
    np.savez(npz_path, **arrays)

    cfg = model.cfg
    meta = {
        "config": {
            "vocab_size": cfg.vocab_size,
            "block_size": cfg.block_size,
            "n_layer": cfg.n_layer,
            "n_head": cfg.n_head,
            "n_embd": cfg.n_embd,
            "dropout": cfg.dropout,
        },
        "step": int(step),
        "param_names": names,
    }
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    tokenizer.save(tok_path)


def load_model(root: Path) -> tuple[GPT, BPETokenizer, int] | None:
    """Rebuild (model, tokenizer, step) from <root>/models, or None if absent."""
    npz_path, meta_path, tok_path = _paths(root)
    if not (npz_path.exists() and meta_path.exists() and tok_path.exists()):
        return None

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    cfg = GPTConfig(**meta["config"])
    model = GPT(cfg)

    data = np.load(npz_path)
    for i, name in enumerate(meta["param_names"]):
        arr = data[f"p{i}"].astype(np.float32)
        if name not in model.params:
            continue
        if model.params[name].data.shape != arr.shape:
            return None  # config drift; treat as no usable checkpoint
        model.params[name].data = arr

    tokenizer = BPETokenizer.load(tok_path)
    return model, tokenizer, int(meta.get("step", 0))
