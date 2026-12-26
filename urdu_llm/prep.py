"""Data preparation helpers: parallel cleaning, tokenisation, stats."""
from __future__ import annotations

import collections
import itertools
from concurrent.futures import ProcessPoolExecutor
from typing import Iterable, Iterator

import numpy as np

from .text_clean import clean_document, words


def _clean_job(args):
    text, lang, cfg = args
    t, why = clean_document(text, lang, cfg)
    return t, why


def clean_stream(
    docs: Iterable[dict],
    lang: str,
    workers: int = 1,
    cfg: dict | None = None,
    stats: dict | None = None,
    chunk: int = 1000,
) -> Iterator[dict]:
    """Clean + filter docs (order-preserving). `stats` receives funnel counters."""
    stats = stats if stats is not None else {}
    reasons = stats.setdefault("reasons", collections.Counter())
    stats.setdefault("raw_docs", 0)
    stats.setdefault("raw_chars", 0)
    stats.setdefault("kept_docs", 0)
    it = iter(docs)
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        while True:
            batch = list(itertools.islice(it, chunk))
            if not batch:
                break
            jobs = [(d["text"], lang, cfg) for d in batch]
            res = pool.map(_clean_job, jobs, chunksize=16) if pool else map(_clean_job, jobs)
            for d, (t, why) in zip(batch, res):
                stats["raw_docs"] += 1
                stats["raw_chars"] += len(d["text"]) if isinstance(d["text"], str) else 0
                reasons[why] += 1
                if t is not None:
                    stats["kept_docs"] += 1
                    nd = dict(d)
                    nd["text"] = t
                    yield nd
    finally:
        if pool:
            pool.shutdown()


def tokenize_docs(tok, texts: Iterable[str], eos_id: int, batch: int = 256) -> Iterator[np.ndarray]:
    """Yield one int array per document (document tokens followed by EOS)."""
    buf: list[str] = []

    def flush():
        enc = tok(buf, add_special_tokens=False)["input_ids"]
        return [np.asarray(ids + [eos_id], dtype=np.uint32) for ids in enc]

    for t in texts:
        buf.append(t)
        if len(buf) >= batch:
            yield from flush()
            buf = []
    if buf:
        yield from flush()


def text_stats(texts: list[str]) -> dict:
    n = len(texts)
    if n == 0:
        return {"docs": 0}
    chars = sum(len(t) for t in texts)
    ws = sum(len(words(t)) for t in texts)
    return {"docs": n, "chars": chars, "words": ws, "avg_chars": chars // n, "avg_words": ws // n}


# --------------------------------------------------------------------------- #
# corpus-level helpers used for the Assignment-1 sources
# --------------------------------------------------------------------------- #

def remove_boilerplate_lines(docs: list[dict], min_df: float = 0.02, min_count: int = 10, min_chars: int = 2) -> tuple[list[dict], dict]:
    """Drop lines that occur in >= max(min_count, min_df * N) documents of the *same* source (site navigation menus,
    'read more' links, subscription banners, disclaimers). Returns (docs, stats). Operates on raw text lines."""
    n = len(docs)
    thr = max(min_count, int(n * min_df))
    df: collections.Counter = collections.Counter()
    for d in docs:
        df.update({ln.strip() for ln in d["text"].split("\n") if len(ln.strip()) >= min_chars})
    boiler = {ln for ln, c in df.items() if c >= thr}
    removed = 0
    out = []
    for d in docs:
        kept = []
        for ln in d["text"].split("\n"):
            if ln.strip() in boiler:
                removed += 1
            else:
                kept.append(ln)
        nd = dict(d)
        nd["text"] = "\n".join(kept)
        out.append(nd)
    top = [(k[:60], v) for k, v in df.most_common(8) if v >= thr]
    return out, {"docs": n, "threshold_docs": thr, "boilerplate_lines": len(boiler), "removed_line_occurrences": removed, "top": top}


def cap_by_tokens(docs: list[dict], max_tokens: int | None, chars_per_token: float = 1.56, seed: int = 0) -> list[dict]:
    """Randomly subsample documents until the (estimated) token budget is filled. None -> keep everything."""
    if not max_tokens:
        return docs
    import random

    rnd = random.Random(seed)
    idx = list(range(len(docs)))
    rnd.shuffle(idx)
    out, total = [], 0.0
    for i in idx:
        out.append(docs[i])
        total += len(docs[i]["text"]) / chars_per_token
        if total >= max_tokens:
            break
    return out


def write_val_sets(val_named: dict, tok, out_dir, max_tokens: int, seq_len: int, stats: dict | None = None, fixed_docs: dict | None = None) -> dict:
    """Tokenise validation documents into 1024-token block streams + meta.json (token / block / scored-byte counts).

    `fixed_docs` = {set_name: n_docs}: use exactly the first n documents (so a different tokenizer sees the *same text*)."""
    from pathlib import Path

    from .blocks import write_stream
    from .common import write_json

    out_dir = Path(out_dir)
    meta = {}
    (out_dir / "val").mkdir(parents=True, exist_ok=True)
    for name, texts in val_named.items():
        if fixed_docs is not None:
            texts = texts[: fixed_docs.get(name, len(texts))]
        arrs, total = [], 0
        for a in tokenize_docs(tok, texts, tok.eos_token_id):
            arrs.append(a)
            total += a.size
            if fixed_docs is None and total >= max_tokens:
                break
        if total < seq_len * 2:
            print(f"[val] {name}: only {total} tokens, skipped")
            continue
        write_stream(out_dir / "val" / f"{name}.bin", arrs)
        nblocks = total // seq_len
        flat = np.concatenate(arrs)[: nblocks * seq_len]
        # bytes are computed over *decoded blocks* so BPB denominators match exactly what is scored
        nbytes = sum(len(tok.decode(flat[i * seq_len + 1 : (i + 1) * seq_len]).encode("utf-8")) for i in range(nblocks))
        meta[name] = {"docs": len(texts), "docs_used": len(arrs), "tokens": int(total), "blocks": int(nblocks), "scored_bytes": int(nbytes)}
    write_json(out_dir / "val" / "meta.json", meta)
    if stats is not None:
        stats["val_sets"] = meta
    print("[val]", meta)
    return meta
