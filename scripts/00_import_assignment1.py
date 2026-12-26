#!/usr/bin/env python
"""Import the Assignment-1 corpus (RAW data, not the cleaned splits) into data/assignment1/ as a compact, uploadable bundle.

Why raw?  The semester project says to *clean, deduplicate and normalise the raw corpus from Assignment 1*; starting from the
raw scrape keeps the source labels / URLs and lets our own cleaning funnel (and its statistics) be reported.

  python scripts/00_import_assignment1.py --src D:/Downloads/llm_assignment --ufal_lines 600000

Output (data/assignment1/):
  a1_wikipedia.jsonl     16,185 Urdu-Wikipedia articles (raw wikitext!)           ~43 MB
  a1_news.jsonl          ARY / BBC Urdu / Express / Jang / Dawn articles            ~8 MB
  a1_ufal_lines.txt      first N lines of the UFAL monolingual file (one *sentence* per line, shuffled, pre-tokenised)
  MANIFEST.json          provenance, licences, counts

UFAL is NOT a document corpus: it is ~5.46 M unrelated sentences (forums, poetry, Quran lines, ...). Assignment 1 glued them into
5,465 pseudo-documents, which is fine for tokenizer training but poor for next-token prediction, so here it is down-weighted.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from urdu_llm.common import ROOT, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Assignment-1 folder containing raw_data/")
    ap.add_argument("--out", default=str(ROOT / "data" / "assignment1"))
    ap.add_argument("--ufal_lines", type=int, default=600_000)
    args = ap.parse_args()
    src, out = Path(args.src) / "raw_data", Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"source_folder": str(args.src), "files": {}}

    # ---- Wikipedia ----------------------------------------------------------------------------------
    n = 0
    with open(out / "a1_wikipedia.jsonl", "w", encoding="utf-8") as fo, open(src / "wikipedia" / "wikipedia_articles.jsonl", encoding="utf-8") as fi:
        for line in fi:
            r = json.loads(line)
            fo.write(json.dumps({"title": r.get("title"), "url": r.get("url"), "text": r["text"]}, ensure_ascii=False) + "\n")
            n += 1
    manifest["files"]["a1_wikipedia.jsonl"] = {"docs": n, "licence": "CC BY-SA 3.0/4.0", "origin": "ur.wikipedia.org via MediaWiki API (Assignment 1 scraper)"}

    # ---- news sites ----------------------------------------------------------------------------------
    n, per = 0, {}
    with open(out / "a1_news.jsonl", "w", encoding="utf-8") as fo:
        for site in ("ary", "bbc_urdu", "express", "jang", "dawn"):
            f = src / site / f"{site}_articles.jsonl"
            if not f.exists():
                continue
            for line in open(f, encoding="utf-8"):
                r = json.loads(line)
                fo.write(json.dumps({"site": site, "title": r.get("title"), "url": r.get("url"), "text": r["text"]}, ensure_ascii=False) + "\n")
                n += 1
                per[site] = per.get(site, 0) + 1
    manifest["files"]["a1_news.jsonl"] = {"docs": n, "per_site": per, "licence": "academic / fair use (as stated in the Assignment-1 data card)"}

    # ---- UFAL ----------------------------------------------------------------------------------------
    n = 0
    with open(out / "a1_ufal_lines.txt", "w", encoding="utf-8") as fo, open(src / "ufal" / "urdu-monolingual.txt", encoding="utf-8", errors="replace") as fi:
        for line in fi:
            line = line.strip()
            if line:
                fo.write(line + "\n")
                n += 1
                if n >= args.ufal_lines:
                    break
    manifest["files"]["a1_ufal_lines.txt"] = {"lines": n, "licence": "CC BY-NC-SA 4.0 (LINDAT UFAL Urdu monolingual)", "note": "sentence-per-line, shuffled, pre-tokenised"}
    write_json(out / "MANIFEST.json", manifest)
    for f in sorted(out.iterdir()):
        print(f"{f.name:<22} {f.stat().st_size/1e6:8.1f} MB")


if __name__ == "__main__":
    main()
