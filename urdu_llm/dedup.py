"""Exact + near-duplicate removal (MinHash-LSH) and n-gram decontamination.

Pure numpy/stdlib implementation so it runs on Windows/Kaggle/Colab without
compiling anything. Deterministic: no use of Python's salted ``hash``.
"""
from __future__ import annotations

import hashlib
import re
import zlib
from collections import defaultdict
from typing import Iterable, Iterator

import numpy as np

from .text_clean import words


def exact_key(text: str) -> str:
    """Hash of the text with case/punctuation/whitespace stripped."""
    t = re.sub(r"[\W_]+", "", text.lower())
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


class MinHashLSH:
    """MinHash signatures over word shingles with banded LSH lookup.

    num_perm = bands * rows. With 128 perms, 16 bands x 8 rows the S-curve has
    its 50 % point near Jaccard 0.71 and ~95 % recall at Jaccard 0.8; candidates
    are then verified with the signature-estimated Jaccard >= ``threshold``.
    """

    def __init__(self, threshold: float = 0.8, num_perm: int = 128, bands: int = 16, shingle: int = 5, seed: int = 1):
        assert num_perm % bands == 0
        self.threshold, self.num_perm, self.bands, self.rows, self.shingle = threshold, num_perm, bands, num_perm // bands, shingle
        rng = np.random.RandomState(seed)
        # Universal-style hash h(x) = (a*x + b) mod 2^64 >> 32 on 32-bit shingle ids (a odd). Wrap-around
        # arithmetic in uint64 is cheap and sufficient for LSH purposes.
        self.a64 = rng.randint(1, 2**62, size=num_perm, dtype=np.int64).astype(np.uint64) | np.uint64(1)
        self.b64 = rng.randint(0, 2**62, size=num_perm, dtype=np.int64).astype(np.uint64)
        self.tables: list[dict[bytes, list[int]]] = [defaultdict(list) for _ in range(bands)]
        self.sigs: list[np.ndarray] = []

    # ------------------------------------------------------------------ #
    def signature(self, text: str) -> np.ndarray | None:
        ws = words(text.lower())
        k = self.shingle
        if len(ws) < k:
            grams = [" ".join(ws)] if ws else []
        else:
            grams = [" ".join(ws[i : i + k]) for i in range(len(ws) - k + 1)]
        if not grams:
            return None
        h = np.fromiter((zlib.crc32(g.encode("utf-8")) for g in set(grams)), dtype=np.uint64)
        with np.errstate(over="ignore"):
            # shape (num_perm, n_shingles); min over shingles
            mat = (self.a64[:, None] * h[None, :] + self.b64[:, None]) >> np.uint64(32)
        return mat.min(axis=1).astype(np.uint32)

    def _band_keys(self, sig: np.ndarray) -> list[bytes]:
        r = self.rows
        return [sig[i * r : (i + 1) * r].tobytes() for i in range(self.bands)]

    def add_if_new(self, text: str) -> bool:
        """Insert document; return True if it is NOT a near-duplicate of a stored one."""
        sig = self.signature(text)
        if sig is None:
            return False
        keys = self._band_keys(sig)
        cands: set[int] = set()
        for t, k in zip(self.tables, keys):
            cands.update(t.get(k, ()))
        for c in cands:
            if float(np.mean(self.sigs[c] == sig)) >= self.threshold:
                return False
        idx = len(self.sigs)
        self.sigs.append(sig)
        for t, k in zip(self.tables, keys):
            t[k].append(idx)
        return True


def dedup_stream(
    docs: Iterable[dict],
    text_key: str = "text",
    near: bool = True,
    threshold: float = 0.8,
    stats: dict | None = None,
) -> Iterator[dict]:
    """Yield docs after exact then near-duplicate removal. Order preserved (first wins)."""
    seen: set[str] = set()
    lsh = MinHashLSH(threshold=threshold) if near else None
    stats = stats if stats is not None else {}
    stats.setdefault("in", 0)
    stats.setdefault("exact_dup", 0)
    stats.setdefault("near_dup", 0)
    stats.setdefault("out", 0)
    for d in docs:
        stats["in"] += 1
        k = exact_key(d[text_key])
        if k in seen:
            stats["exact_dup"] += 1
            continue
        seen.add(k)
        if lsh is not None and not lsh.add_if_new(d[text_key]):
            stats["near_dup"] += 1
            continue
        stats["out"] += 1
        yield d


# --------------------------------------------------------------------------- #
# Decontamination
# --------------------------------------------------------------------------- #

def _ngram_hashes(text: str, n: int) -> set[int]:
    ws = words(text.lower())
    if len(ws) < n:
        return set()
    return {zlib.crc32(" ".join(ws[i : i + n]).encode("utf-8")) for i in range(len(ws) - n + 1)}


class Decontaminator:
    """Drops training texts that share any word n-gram with held-out evaluation text."""

    def __init__(self, n: int = 10):
        self.n = n
        self.grams: set[int] = set()
        self.n_eval_texts = 0

    def add_eval_texts(self, texts: Iterable[str]) -> None:
        for t in texts:
            if not t:
                continue
            self.grams |= _ngram_hashes(t, self.n)
            self.n_eval_texts += 1

    def contaminated(self, text: str) -> bool:
        if not self.grams:
            return False
        return not self.grams.isdisjoint(_ngram_hashes(text, self.n))
