"""A byte-level Byte-Pair-Encoding tokenizer, written from scratch.

No `tiktoken`, no `tokenizers`, no `sentencepiece`. Training starts from the 256
raw bytes and greedily merges the most frequent adjacent pair until the vocab
reaches the requested size. Because the base alphabet is the full byte range,
*any* text encodes losslessly - there is no unknown token.

For speed, merges are learned over unique whitespace/word chunks weighted by
their frequency (the GPT-2 trick) rather than over the raw byte stream, so
training on a few-MB corpus takes seconds.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

# Splits text into word-ish and punctuation-ish chunks, keeping a leading space
# attached to the following word. Whitespace runs become their own chunks.
_CHUNK_RE = re.compile(r" ?[A-Za-z0-9]+| ?[^\sA-Za-z0-9]+|\s+")


class BPETokenizer:
    """Byte-level BPE. `merges` maps an ordered (a, b) pair to its new token id."""

    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    # -- properties ----------------------------------------------------------
    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    # -- training ------------------------------------------------------------
    @staticmethod
    def _chunks(text: str) -> list[str]:
        return _CHUNK_RE.findall(text)

    def train(self, text: str, vocab_size: int = 512) -> "BPETokenizer":
        """Learn merges from `text` until the vocabulary reaches `vocab_size`."""
        if vocab_size < 256:
            raise ValueError("vocab_size must be >= 256 (the byte alphabet)")

        # Represent the corpus as {chunk_as_id_tuple: frequency}.
        freqs: Counter[tuple[int, ...]] = Counter()
        for chunk in self._chunks(text):
            freqs[tuple(chunk.encode("utf-8"))] += 1
        words: list[list[int]] = [list(k) for k in freqs]
        counts: list[int] = list(freqs.values())

        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        next_id = 256

        while next_id < vocab_size:
            # Count adjacent pairs across all chunks, weighted by frequency.
            pair_counts: Counter[tuple[int, int]] = Counter()
            for word, c in zip(words, counts):
                for a, b in zip(word, word[1:]):
                    pair_counts[(a, b)] += c
            if not pair_counts:
                break
            (a, b), best = pair_counts.most_common(1)[0]
            if best < 2:
                break  # nothing worth merging anymore

            self.merges[(a, b)] = next_id
            self.vocab[next_id] = self.vocab[a] + self.vocab[b]
            # Apply the merge to every chunk in place.
            words = [self._merge_word(word, a, b, next_id) for word in words]
            next_id += 1

        return self

    @staticmethod
    def _merge_word(word: list[int], a: int, b: int, new_id: int) -> list[int]:
        out: list[int] = []
        i = 0
        n = len(word)
        while i < n:
            if i < n - 1 and word[i] == a and word[i + 1] == b:
                out.append(new_id)
                i += 2
            else:
                out.append(word[i])
                i += 1
        return out

    # -- encode / decode -----------------------------------------------------
    def _encode_chunk(self, chunk: str) -> list[int]:
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            # Find the adjacent pair with the lowest (earliest-learned) merge rank.
            best_pair = None
            best_rank = None
            for pair in zip(ids, ids[1:]):
                rank = self.merges.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            ids = self._merge_word(ids, a, b, self.merges[best_pair])
        return ids

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for chunk in self._chunks(text):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids: list[int]) -> str:
        data = b"".join(self.vocab.get(int(i), b"") for i in ids)
        return data.decode("utf-8", errors="replace")

    def newline_ids(self) -> set[int]:
        """Token ids whose byte expansion contains a newline (0x0A)."""
        return {tid for tid, b in self.vocab.items() if b"\n" in b}

    # -- persistence ---------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Store merges as an ordered list so ranks are reproducible.
        ordered = sorted(self.merges.items(), key=lambda kv: kv[1])
        payload = {
            "vocab_size": self.vocab_size,
            "merges": [[a, b] for (a, b), _ in ordered],
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls()
        tok.merges = {}
        tok.vocab = {i: bytes([i]) for i in range(256)}
        next_id = 256
        for a, b in payload["merges"]:
            tok.merges[(a, b)] = next_id
            tok.vocab[next_id] = tok.vocab[a] + tok.vocab[b]
            next_id += 1
        return tok
