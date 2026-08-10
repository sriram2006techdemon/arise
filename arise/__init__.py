"""ARISE - a small AI built entirely from scratch, living on your laptop.

Every layer is hand-written on top of NumPy: a reverse-mode autograd engine
(`autograd`), a byte-level BPE tokenizer (`tokenizer`), a GPT transformer
(`nn`), an Adam trainer (`train`), plus a stdlib skill router, TF-IDF memory,
and a retrieval-augmented chat orchestrator (`assistant`). No external AI APIs.
"""
from __future__ import annotations

__version__ = "0.1.0"

from .autograd import Tensor, no_grad  # noqa: F401
from .tokenizer import BPETokenizer  # noqa: F401
from .nn import GPT, GPTConfig  # noqa: F401
