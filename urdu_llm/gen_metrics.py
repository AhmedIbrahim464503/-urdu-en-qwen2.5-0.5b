"""Judge-free, deterministic metrics on generated answers (complement the LLM judge).

* language adherence  - script-based: does the answer use the expected language?
* code-switching      - Latin-letter share inside Urdu answers (and Arabic-script share inside English answers)
* repetition          - share of repeated word 4-grams (degenerate loops), plus hit-max-length rate
* chrF++              - translation & summarisation vs the reference (character n-gram F-score, robust for Urdu)
"""
from __future__ import annotations

from .text_clean import detect_lang, script_stats, words


def repetition_rate(text: str, n: int = 4) -> float:
    ws = words(text)
    if len(ws) < n + 1:
        return 0.0
    grams = [tuple(ws[i : i + n]) for i in range(len(ws) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def language_adherence(text: str, expected: str) -> float:
    """1.0 = in expected language, 0.5 = mixed script, 0.0 = other language / empty."""
    if not text.strip():
        return 0.0
    lang = detect_lang(text)
    if lang == expected:
        return 1.0
    if lang == "mixed":
        return 0.5
    return 0.0


def foreign_script_fraction(text: str, expected: str) -> float:
    st = script_stats(text)
    if st["letters"] == 0:
        return 0.0
    return st["latin"] if expected == "ur" else st["arabic"]


_chrf = None


def chrf(hyp: str, ref: str) -> float:
    global _chrf
    if _chrf is None:
        from sacrebleu.metrics import CHRF

        _chrf = CHRF(word_order=2)  # chrF++
    return float(_chrf.sentence_score(hyp, [ref]).score)


def row_metrics(row: dict) -> dict:
    resp = row["response"]
    exp = row["expected_lang"]
    m = {
        "lang_adherence": language_adherence(resp, exp),
        "foreign_script_frac": foreign_script_fraction(resp, exp),
        "repetition_4gram": repetition_rate(resp),
        "hit_max": bool(row.get("hit_max", False)),
        "n_words": len(words(resp)),
        "empty": not resp.strip(),
    }
    if row["task"] in ("translation", "summarization") and row.get("reference"):
        m["chrf"] = chrf(resp, row["reference"]) if resp.strip() else 0.0
    return m
