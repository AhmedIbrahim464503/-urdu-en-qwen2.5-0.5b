"""Corpus readers. Every reader yields dicts with at least: text, source, split_key."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Iterator
from urllib.parse import urlparse

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

NL = chr(10)
TEXT_FIELDS = ("text", "content", "body", "article", "raw_text", "document", "sentence", "story", "news")


def domain_of(url: str) -> str:
    try:
        host = urlparse(url).netloc.lower()
    except Exception:
        return ""
    return host[4:] if host.startswith("www.") else host


def stable_bucket(key: str, n: int = 1000) -> int:
    """Deterministic bucket in [0, n) - used for leak-free train/val splitting."""
    return int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) % n


def _pick_text(row: dict) -> str | None:
    for k in TEXT_FIELDS:
        if k in row and isinstance(row[k], str) and row[k].strip():
            return row[k]
    # fall back to the longest string field
    cands = [(len(v), v) for v in row.values() if isinstance(v, str)]
    return max(cands)[1] if cands else None


# --------------------------------------------------------------------------- #
# Assignment 1 (user supplied) corpus
# --------------------------------------------------------------------------- #

def iter_assignment1(root: str | Path, lines_per_doc: int = 8) -> Iterator[dict]:
    """Read the student-collected Urdu corpus from ``root`` (produced by scripts/00_import_assignment1.py, or any folder).

    * ``*.jsonl`` / ``*.json`` / ``*.csv`` / ``*.parquet``: one document per row (text column auto-detected).
    * ``*lines*.txt``: sentence-per-line files (e.g. UFAL) -> every ``lines_per_doc`` consecutive lines form one pseudo-document.
    * other ``*.txt`` / ``*.md``: one document per file, or several when separated by ``<|endoftext|>`` / ``====``.
    The `source` of a document is the file stem (``a1_wikipedia``, ``a1_news``, ``a1_ufal`` ...). Nothing is assumed about
    cleanliness - everything goes through the full cleaning pipeline.
    """
    root = Path(root)
    if not root.exists():
        return
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name == "MANIFEST.json":
            continue
        ext = p.suffix.lower()
        stem = p.stem.replace("_lines", "")
        source = stem if stem.startswith("a1_") else f"a1_{stem}"
        base = {"source": source}
        try:
            if ext == ".txt" and "lines" in p.stem:
                buf, k = [], 0
                with open(p, "r", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        buf.append(line)
                        if len(buf) >= lines_per_doc:
                            yield {**base, "text": NL.join(buf), "split_key": f"{p.name}:{k}"}
                            buf, k = [], k + 1
                if buf:
                    yield {**base, "text": NL.join(buf), "split_key": f"{p.name}:{k}"}
            elif ext in (".txt", ".md"):
                raw = p.read_text(encoding="utf-8", errors="replace")
                parts = [raw]
                for sep in ("<|endoftext|>", NL + "====" + NL, NL + "<doc>" + NL, NL * 4):
                    if sep in raw:
                        parts = raw.split(sep)
                        break
                for i, t in enumerate(parts):
                    if t.strip():
                        yield {**base, "text": t, "split_key": f"{p.name}:{i}"}
            elif ext in (".jsonl", ".json"):
                with open(p, "r", encoding="utf-8", errors="replace") as f:
                    if ext == ".jsonl":
                        rows = (json.loads(l) for l in f if l.strip())
                    else:
                        obj = json.load(f)
                        rows = obj if isinstance(obj, list) else obj.get("data", [obj])
                    for i, r in enumerate(rows):
                        t = r if isinstance(r, str) else _pick_text(r)
                        if t:
                            # document-level split key (a whole news *site* must not land in validation)
                            key = (r.get("url") if isinstance(r, dict) else None) or f"{p.name}:{i}"
                            yield {**base, "text": t, "split_key": key, "origin": (r.get("site") if isinstance(r, dict) else None)}
            elif ext in (".csv", ".tsv"):
                with open(p, "r", encoding="utf-8", errors="replace", newline="") as f:
                    for i, r in enumerate(csv.DictReader(f, delimiter=chr(9) if ext == ".tsv" else ",")):
                        t = _pick_text(r)
                        if t:
                            yield {**base, "text": t, "split_key": r.get("url") or f"{p.name}:{i}"}
            elif ext == ".parquet":
                import pandas as pd

                for i, r in enumerate(pd.read_parquet(p).to_dict("records")):
                    t = _pick_text(r)
                    if t:
                        yield {**base, "text": t, "split_key": str(r.get("url", "")) or f"{p.name}:{i}"}
        except Exception as e:  # keep going: one bad file must not kill the corpus build
            print(f"[assignment1] skipped {p}: {e}", file=sys.stderr)


# --------------------------------------------------------------------------- #
# Public web / encyclopedia sources
# --------------------------------------------------------------------------- #

def iter_fineweb2_urdu(n_docs: int, seed: int = 0, buffer_size: int = 20_000, skip_wikipedia: bool = True) -> Iterator[dict]:
    """HuggingFaceFW/fineweb-2 (urd_Arab). Wikipedia URLs are skipped: Urdu Wikipedia is added as its own
    source so train/val do not leak through mirrored pages."""
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceFW/fineweb-2", "urd_Arab", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=min(buffer_size, max(500, 10 * n_docs)))
    n = 0
    for ex in ds:
        url = ex.get("url", "")
        if skip_wikipedia and "wikipedia.org" in url:
            continue
        yield {"text": ex["text"], "source": "fineweb2_ur", "url": url, "split_key": domain_of(url) or url}
        n += 1
        if n >= n_docs:
            break


def iter_wikipedia(lang: str, n_docs: int, seed: int = 0, buffer_size: int = 20_000) -> Iterator[dict]:
    from datasets import load_dataset

    ds = load_dataset("wikimedia/wikipedia", f"20231101.{lang}", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=min(buffer_size, max(500, 10 * n_docs)))
    for i, ex in enumerate(ds):
        if i >= n_docs:
            break
        yield {"text": ex["text"], "source": f"wiki_{lang}", "url": ex.get("url", ""), "split_key": ex.get("id", str(i))}


def iter_fineweb_edu(n_docs: int, seed: int = 0, buffer_size: int = 20_000) -> Iterator[dict]:
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=min(buffer_size, max(500, 10 * n_docs)))
    for i, ex in enumerate(ds):
        if i >= n_docs:
            break
        url = ex.get("url", "")
        yield {"text": ex["text"], "source": "fineweb_edu_en", "url": url, "split_key": domain_of(url) or url}


def iter_belebele(lang_cfg: str) -> Iterator[dict]:
    """Belebele passages / questions: used both as OOD perplexity text and as decontamination targets."""
    from datasets import load_dataset

    ds = load_dataset("facebook/belebele", lang_cfg, split="test")
    seen = set()
    for ex in ds:
        p = ex["flores_passage"]
        if p in seen:
            continue
        seen.add(p)
        yield {"text": p, "source": f"belebele_{lang_cfg}", "split_key": p[:50]}
