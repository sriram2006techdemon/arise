"""Orchestrator for ARISE: routes input to skills, memory, and the neural core.

The :class:`Assistant` is the front door of the whole system.  Every user
utterance flows through it:

1. The skill router gets first crack (calculator, notes, memory, ...).
2. If a trained neural checkpoint exists, the GPT core generates a reply,
   optionally augmented with facts retrieved from long-term memory.
3. Otherwise a friendly fallback explains how to train the brain.

Every exchange is appended to ``data/chat_log.txt`` in the canonical chat
format (``U:``/``A:`` lines, blank line between dialogs) so that
:meth:`Assistant.learn` can later fold real conversations back into the
training corpus.

This module is import-safe without numpy: the neural core is loaded inside
a ``try``/``except`` and numpy itself is only imported lazily on the neural
generation path.
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Deque, Tuple

from .memory import Memory
from .skills import SkillRouter

# Rotating lines used while the neural core has not been trained yet.
_UNTRAINED_LINES: tuple[str, ...] = (
    "My neural brain isn't trained yet, so I can't chat freely — run "
    "train.bat and it will start growing. My skills already work though: "
    "try some math, a note, or 'remember ...'.",
    "There's no trained model on disk yet. Kick off train.bat to grow my "
    "neural core; until then I can still help with skills like the "
    "calculator, notes, time, and memory.",
    "I'd love to answer that, but my language brain is still a blank "
    "slate. Run train.bat to teach me — meanwhile the built-in skills "
    "are wide awake.",
    "Neural core: untrained. Translation: I can't freestyle yet, but "
    "train.bat fixes that. Skills (math, notes, memory, time) work "
    "right now.",
)

# Used when the model generates nothing useful (empty / punctuation only).
_CANNED_LINE: str = (
    "Hmm, I don't quite have the words for that yet — my brain is still "
    "young. Keep chatting and use train.bat to help me grow."
)


def _flatten(text: str) -> str:
    """Collapse all whitespace runs (incl. newlines) into single spaces.

    Keeps the chat-log format intact: one turn must occupy exactly one line.
    """
    return " ".join(text.split())


def _hit_text(hit: object) -> str:
    """Best-effort extraction of the fact string from a memory search hit.

    Memory implementations may return plain strings, (score, fact) tuples,
    or small dicts; normalise them all to a string.
    """
    if isinstance(hit, str):
        return hit
    if isinstance(hit, dict):
        for key in ("fact", "text", "value", "content"):
            value = hit.get(key)
            if isinstance(value, str):
                return value
    if isinstance(hit, (list, tuple)):
        strings = [item for item in hit if isinstance(item, str)]
        if strings:
            return strings[-1]
    return str(hit)


class Assistant:
    """Top-level conversational agent tying skills, memory and GPT together.

    Parameters
    ----------
    root:
        Project root — the directory that contains ``data/`` and ``models/``.
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.memory = Memory(self.root / "data" / "memory.json")
        self.skills = SkillRouter(self.memory, self.root)

        # Short-term conversational context: last 8 (user, reply) turns.
        self.history: Deque[Tuple[str, str]] = deque(maxlen=8)
        self._fallback_idx: int = 0

        # Neural core — optional.  numpy may not be installed, and the
        # checkpoint may not have been trained yet; both are fine.
        self.gpt = None
        self.tokenizer = None
        self.neural_available: bool = False
        self.model_step: int = 0
        try:
            from .ckpt import load_model  # imports numpy transitively

            loaded = load_model(self.root)
            if loaded is not None:
                self.gpt, self.tokenizer, self.model_step = loaded
                self.neural_available = True
        except Exception:  # ImportError (no numpy) or any load failure
            self.neural_available = False
            self.model_step = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def respond(self, text: str) -> str:
        """Produce a reply for ``text`` and log the exchange."""
        text = text.strip()
        if not text:
            return (
                "Say something and I'll do my best — ask a question, try "
                "some math, or type 'help' to see what I can do."
            )

        # 1) Skills get first crack.
        handled = None
        try:
            handled = self.skills.try_handle(text)
        except Exception:
            handled = None
        if handled is not None:
            self._log_turn(text, handled)
            return handled

        # 2) Neural path (retrieval-augmented), else friendly fallback.
        if self.neural_available:
            reply = self._neural_reply(text)
        else:
            reply = _UNTRAINED_LINES[self._fallback_idx % len(_UNTRAINED_LINES)]
            self._fallback_idx += 1

        self._log_turn(text, reply)
        return reply

    def status(self) -> str:
        """One short paragraph describing the assistant's current state."""
        fact_count = self._memory_fact_count()
        if self.neural_available:
            cfg = self._config()
            config_bits = (
                f"{getattr(cfg, 'n_layer', '?')} layers, "
                f"{getattr(cfg, 'n_head', '?')} heads, "
                f"{getattr(cfg, 'n_embd', '?')}-dim embeddings, "
                f"vocab {getattr(cfg, 'vocab_size', '?')}, "
                f"context {getattr(cfg, 'block_size', '?')}"
            )
            return (
                f"Neural brain: trained to step {self.model_step} "
                f"({config_bits}). Long-term memory holds {fact_count} "
                f"fact(s). Skills layer: active."
            )
        return (
            "Neural brain: not trained yet — run train.bat to grow it. "
            f"Long-term memory holds {fact_count} fact(s). Skills layer: "
            "active (works fine without the model)."
        )

    def learn(self) -> str:
        """Fold the chat log into the training corpus for the next run.

        Appends ``data/chat_log.txt`` onto ``data/corpus.txt`` (separated by
        a blank line) and truncates the chat log.
        """
        data_dir = self.root / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        log_path = data_dir / "chat_log.txt"
        corpus_path = data_dir / "corpus.txt"

        log_text = ""
        if log_path.exists():
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            # Normalise line endings so no \r bytes ever reach the
            # byte-level tokenizer's training corpus.
            log_text = log_text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not log_text:
            return (
                "The chat log is empty — talk with me a little first, then "
                "ask me to learn again."
            )

        existing = ""
        if corpus_path.exists():
            existing = corpus_path.read_text(encoding="utf-8", errors="replace")
            existing = existing.replace("\r\n", "\n").replace("\r", "\n").rstrip()
        # newline="\n" keeps the corpus LF-only on Windows; stray \r bytes
        # would otherwise leak into the byte-level tokenizer's vocabulary.
        if existing:
            corpus_path.write_text(
                existing + "\n\n" + log_text + "\n",
                encoding="utf-8",
                newline="\n",
            )
        else:
            corpus_path.write_text(log_text + "\n", encoding="utf-8", newline="\n")

        log_path.write_text("", encoding="utf-8")

        line_count = sum(1 for line in log_text.splitlines() if line.strip())
        return (
            f"Absorbed {line_count} chat line(s) into the training corpus. "
            "Run train.bat --resume to bake them into my neural brain."
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _neural_reply(self, text: str) -> str:
        """Generate a reply with the GPT core, augmented by memory recall."""
        try:
            import numpy as np  # lazy: only the neural path needs it

            # Retrieval-augmented generation, from scratch: surface the top
            # memory hits as if they were an earlier exchange.
            try:
                hits = self.memory.search(text, k=2)
            except Exception:
                hits = []
            facts = [
                _hit_text(hit).strip() for hit in (hits or [])
            ]
            facts = [fact for fact in facts if fact]

            clean = _flatten(text)
            parts: list[str] = []
            if facts:
                joined = ". ".join(fact.rstrip(".") for fact in facts)
                parts.append(
                    f"U: tell me what you remember\nA: I remember: {joined}\n"
                )
            for user_turn, reply_turn in list(self.history)[-4:]:
                parts.append(f"U: {user_turn}\nA: {reply_turn}\n")
            parts.append(f"U: {clean}\nA:")
            prompt = "".join(parts)

            cfg = self._config()
            block_size = int(getattr(cfg, "block_size", 128))
            keep = max(block_size - 80, 8)

            ids = self.tokenizer.encode(prompt)
            ids = ids[-keep:]
            idx = np.asarray([ids], dtype=np.int64)

            out = self.gpt.generate(
                idx,
                max_new_tokens=80,
                temperature=0.8,
                top_k=40,
                stop_ids=self.tokenizer.newline_ids(),
            )
            new_ids = [int(i) for i in out[0, len(ids):]]
            reply = self.tokenizer.decode(new_ids)
            reply = reply.split("\n", 1)[0].strip()

            if not reply or not any(ch.isalnum() for ch in reply):
                return _CANNED_LINE
            return reply
        except Exception as exc:
            return (
                "Ouch — my neural brain hiccupped on that one "
                f"({type(exc).__name__}). My skills still work, though; "
                "try me again."
            )

    def _config(self):
        """Return the loaded model's config object (or ``None``)."""
        return getattr(self.gpt, "cfg", None) or getattr(self.gpt, "config", None)

    def _memory_fact_count(self) -> int:
        """Best-effort count of facts in long-term memory."""
        try:
            return len(self.memory)  # type: ignore[arg-type]
        except TypeError:
            pass
        for attr in ("facts", "entries", "data"):
            value = getattr(self.memory, attr, None)
            if value is not None and not callable(value):
                try:
                    return len(value)
                except TypeError:
                    continue
        counter = getattr(self.memory, "count", None)
        if callable(counter):
            try:
                return int(counter())
            except Exception:
                pass
        # Last resort: read the JSON file directly.
        try:
            raw = (self.root / "data" / "memory.json").read_text(
                encoding="utf-8", errors="replace"
            )
            data = json.loads(raw)
            if isinstance(data, list):
                return len(data)
            if isinstance(data, dict):
                facts = data.get("facts")
                if isinstance(facts, list):
                    return len(facts)
                return len(data)
        except Exception:
            pass
        return 0

    def _log_turn(self, user: str, reply: str) -> None:
        """Record a turn in short-term history and the on-disk chat log."""
        flat_user = _flatten(user)
        flat_reply = _flatten(reply)
        self.history.append((flat_user, flat_reply))

        log_path = self.root / "data" / "chat_log.txt"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        # newline="\n" keeps the log LF-only (it gets folded into the corpus).
        with log_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(f"U: {flat_user}\nA: {flat_reply}\n\n")
