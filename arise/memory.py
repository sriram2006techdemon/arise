"""Long-term memory for ARISE.

A tiny persistent fact store.  Facts are kept as a JSON list of
``{"text": str, "time": float}`` records and retrieved with a
from-scratch TF-IDF cosine-similarity search -- pure stdlib, no
numpy/sklearn, so it works even before the neural core is trained.
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """Return lowercase word tokens (letters/digits runs) from *text*."""
    return _WORD_RE.findall(text.lower())


class Memory:
    """Persistent fact memory with TF-IDF cosine-similarity search.

    The backing file is a JSON list of ``{"text": str, "time": float}``
    objects.  A missing or corrupt file is treated as an empty memory.
    """

    def __init__(self, path: Path | str) -> None:
        """Create a memory backed by the JSON file at *path*."""
        self.path = Path(path)
        self._items: list[dict] = []
        self._load()

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------
    def _load(self) -> None:
        """Load facts from disk, tolerating missing/corrupt files."""
        self._items = []
        try:
            raw = self.path.read_text(encoding="utf-8", errors="replace")
            data = json.loads(raw)
        except (OSError, ValueError):
            return
        if not isinstance(data, list):
            return
        for entry in data:
            if isinstance(entry, dict) and isinstance(entry.get("text"), str):
                try:
                    stamp = float(entry.get("time", 0.0))
                except (TypeError, ValueError):
                    stamp = 0.0
                self._items.append({"text": entry["text"], "time": stamp})
            elif isinstance(entry, str):
                # be forgiving about older/hand-edited formats
                self._items.append({"text": entry, "time": 0.0})

    def _save(self) -> None:
        """Write all facts back to disk (creating parent dirs)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self._items, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def add(self, text: str) -> None:
        """Store *text* as a new fact and persist immediately."""
        text = text.strip()
        if not text:
            return
        self._items.append({"text": text, "time": time.time()})
        self._save()

    def all(self) -> list[str]:
        """Return every stored fact, oldest first."""
        return [item["text"] for item in self._items]

    def count(self) -> int:
        """Return the number of stored facts."""
        return len(self._items)

    def search(self, query: str, k: int = 3) -> list[str]:
        """Return up to *k* facts most similar to *query*.

        Uses hand-rolled TF-IDF vectors with cosine similarity:
        ``idf = log((1 + N) / (1 + df)) + 1`` over the stored facts.
        Only facts scoring above 0.05 are returned, best first.
        """
        docs = self.all()
        if not docs:
            return []
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        doc_tokens = [_tokenize(doc) for doc in docs]
        n_docs = len(docs)

        # document frequency per term
        df: dict[str, int] = {}
        for tokens in doc_tokens:
            for term in set(tokens):
                df[term] = df.get(term, 0) + 1

        def idf(term: str) -> float:
            return math.log((1 + n_docs) / (1 + df.get(term, 0))) + 1.0

        def tfidf(tokens: list[str]) -> dict[str, float]:
            tf: dict[str, int] = {}
            for term in tokens:
                tf[term] = tf.get(term, 0) + 1
            return {term: count * idf(term) for term, count in tf.items()}

        query_vec = tfidf(query_tokens)
        query_norm = math.sqrt(sum(w * w for w in query_vec.values()))
        if query_norm == 0.0:
            return []

        scored: list[tuple[float, str]] = []
        for text, tokens in zip(docs, doc_tokens):
            doc_vec = tfidf(tokens)
            doc_norm = math.sqrt(sum(w * w for w in doc_vec.values()))
            if doc_norm == 0.0:
                continue
            dot = sum(w * doc_vec.get(term, 0.0) for term, w in query_vec.items())
            sim = dot / (query_norm * doc_norm)
            if sim > 0.05:
                scored.append((sim, text))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [text for _, text in scored[:k]]
