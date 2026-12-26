"""Token streams on disk + fixed-length block datasets for continual pre-training.

* Each language is stored as a single uint32 stream (documents joined by <|endoftext|>) in a ``.bin`` file.
* A *CPT arm* is defined by (total_tokens, urdu_share, seed). Urdu/English blocks are drawn from fixed seeded
  permutations, so arms are **nested**: the Urdu blocks of a 50 % arm are a prefix of those of an 80 % arm. This
  gives a clean controlled experiment for the "Urdu proportion" research question.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

DTYPE = np.uint32


def write_stream(path: str | Path, arrays) -> int:
    """Append-write token arrays (iterable of 1-D int arrays) to ``path``. Returns #tokens."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "wb") as f:
        for a in arrays:
            a = np.asarray(a, dtype=DTYPE)
            f.write(a.tobytes())
            n += a.size
    return n


def open_stream(path: str | Path) -> np.memmap:
    return np.memmap(path, dtype=DTYPE, mode="r")


def n_blocks(stream: np.ndarray, seq_len: int) -> int:
    return len(stream) // seq_len


class BlockDataset(Dataset):
    """Map-style dataset of ``seq_len`` token blocks (labels == inputs; the model shifts internally)."""

    def __init__(self, parts: list[tuple[np.ndarray, int]], order: np.ndarray, seq_len: int):
        # parts: list of (stream, ...) ; order: array of shape (N, 2) = (part_idx, block_idx)
        self.parts = [p[0] for p in parts]
        self.order = order
        self.seq_len = seq_len

    def __len__(self) -> int:
        return len(self.order)

    def __getitem__(self, i: int) -> dict:
        part, blk = self.order[i]
        s = self.parts[int(part)]
        ids = np.asarray(s[int(blk) * self.seq_len : (int(blk) + 1) * self.seq_len], dtype=np.int64)
        return {"input_ids": ids, "labels": ids.copy()}


def build_arm(
    ur_stream: np.ndarray,
    en_stream: np.ndarray,
    seq_len: int,
    total_tokens: int,
    urdu_share: float,
    seed: int = 0,
) -> tuple[BlockDataset, dict]:
    """Construct the mixed CPT dataset for one experimental arm."""
    total_blocks = total_tokens // seq_len
    n_ur = int(round(total_blocks * urdu_share))
    n_en = total_blocks - n_ur
    info = {"total_blocks": total_blocks, "ur_blocks": n_ur, "en_blocks": n_en, "urdu_share": urdu_share, "seq_len": seq_len}

    def draw(stream: np.ndarray, n: int, salt: int, name: str) -> np.ndarray:
        avail = n_blocks(stream, seq_len)
        if n == 0:
            return np.zeros(0, dtype=np.int64)
        if avail == 0:
            raise ValueError(f"{name} stream has no full block")
        rng = np.random.RandomState(seed + salt)
        perm = rng.permutation(avail)
        reps = int(np.ceil(n / avail))
        if reps > 1:
            warnings.warn(f"{name}: need {n} blocks but only {avail} unique -> {reps} epochs over the data")
            perm = np.concatenate([rng.permutation(avail) if r else perm for r in range(reps)])
        info[f"{name}_epochs"] = round(n / avail, 3)
        return perm[:n]

    ur_ids = draw(ur_stream, n_ur, 1, "ur")
    en_ids = draw(en_stream, n_en, 2, "en")
    order = np.concatenate(
        [np.stack([np.zeros_like(ur_ids), ur_ids], 1), np.stack([np.ones_like(en_ids), en_ids], 1)], axis=0
    )
    rng = np.random.RandomState(seed + 3)
    order = order[rng.permutation(len(order))]
    return BlockDataset([(ur_stream, 0), (en_stream, 1)], order, seq_len), info


def single_stream_dataset(stream: np.ndarray, seq_len: int, max_blocks: int | None = None) -> BlockDataset:
    nb = n_blocks(stream, seq_len)
    if max_blocks:
        nb = min(nb, max_blocks)
    order = np.stack([np.zeros(nb, dtype=np.int64), np.arange(nb, dtype=np.int64)], 1)
    return BlockDataset([(stream, 0)], order, seq_len)
