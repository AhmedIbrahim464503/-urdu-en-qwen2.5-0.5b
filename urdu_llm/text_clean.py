"""Urdu / English text cleaning, normalisation and quality filtering.

Design notes
------------
* Urdu is normalised with NFKC (folds Arabic presentation forms, composes
  letter+hamza sequences) followed by an explicit Arabic->Urdu character map
  (Arabic yeh/kaf/heh -> Urdu yeh/kaf/heh-goal), removal of diacritics,
  tatweel, bidi/zero-width controls (ZWNJ U+200C is *kept*: it is meaningful
  in Urdu orthography) and digit canonicalisation to ASCII.
* English replay text only receives NFC + control-char removal; we never want
  to mangle the data that is meant to *protect* English ability.
* Quality filters follow Gopher / C4 / FineWeb style heuristics, plus an
  Urdu-specific function-word test which separates Urdu from Arabic / Persian /
  Pashto / Sindhi (all share the Arabic script).
"""
from __future__ import annotations

import html
import re
import unicodedata
from collections import Counter
from typing import Iterable

# --------------------------------------------------------------------------- #
# Character tables
# --------------------------------------------------------------------------- #
_ARABIC_TO_URDU = {
    "ي": "ی",  # ARABIC YEH            -> FARSI YEH (Urdu yeh)
    "ى": "ی",  # ALEF MAKSURA          -> FARSI YEH
    "ك": "ک",  # ARABIC KAF            -> KEHEH (Urdu kaf)
    "ه": "ہ",  # ARABIC HEH            -> HEH GOAL (Urdu he)
    "ة": "ۃ",  # TEH MARBUTA           -> TEH MARBUTA GOAL
    "ٱ": "ا",  # ALEF WASLA            -> ALEF
    "ە": "ہ",  # AE                    -> HEH GOAL
}
# Arabic-Indic (U+0660..) and Extended Arabic-Indic (U+06F0..) digits -> ASCII
_DIGITS = {ord(c): str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")}
_DIGITS.update({ord(c): str(i) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")})

_REMOVE_CODEPOINTS = (
    # tatweel
    "ـ"
    # zero-width space / joiner, LRM, RLM, bidi embeddings/overrides/isolates, word joiner, BOM, soft hyphen
    "​‍‎‏‪‫‬‭‮⁠⁦⁧⁨⁩﻿­"
)
_DELETE_TABLE = {ord(c): None for c in _REMOVE_CODEPOINTS}
# Arabic diacritics (harakat), superscript alef, Quranic annotation marks
_DIACRITICS_RE = re.compile("[ً-ٰٟۖ-ۜ۟-۪ۨ-ۭ]")

_URDU_TABLE = {ord(k): v for k, v in _ARABIC_TO_URDU.items()}
_URDU_TABLE.update(_DIGITS)
_URDU_TABLE.update(_DELETE_TABLE)

_SCRIPT_TAG_RE = re.compile(r"<(script|style|noscript)\b.*?</\1\s*>", re.I | re.S)
_TAG_RE = re.compile(r"</?[a-zA-Z][^<>]{0,300}?>|<!--.*?-->", re.S)
_URL_RE = re.compile(r"(?:https?://|ftp://|www\.)\S+", re.I)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_MULTISPACE_RE = re.compile(r"[ \t   -   　]+")
_MULTINL_RE = re.compile(r"\n{3,}")
_REPEAT_PUNCT_RE = re.compile(r"([!?.،۔؟*_=~\-#|•·])\1{3,}")
_ZWNJ_EDGE_RE = re.compile(r"‌*(?=\s)|(?<=\s)‌*|‌{2,}")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")

# --------------------------------------------------------------------------- #
# Script helpers
# --------------------------------------------------------------------------- #

def is_arabic_script(ch: str) -> bool:
    o = ord(ch)
    return (
        0x0600 <= o <= 0x06FF
        or 0x0750 <= o <= 0x077F
        or 0x08A0 <= o <= 0x08FF
        or 0xFB50 <= o <= 0xFDFF
        or 0xFE70 <= o <= 0xFEFF
    )


def is_latin_letter(ch: str) -> bool:
    return ch.isalpha() and ord(ch) < 0x250


def script_stats(text: str) -> dict:
    """Return fractions of Arabic-script / Latin letters among all letters."""
    arab = latin = other = 0
    for ch in text:
        if not ch.isalpha():
            continue
        if is_arabic_script(ch):
            arab += 1
        elif is_latin_letter(ch):
            latin += 1
        else:
            other += 1
    n = arab + latin + other
    if n == 0:
        return {"letters": 0, "arabic": 0.0, "latin": 0.0, "other": 0.0}
    return {"letters": n, "arabic": arab / n, "latin": latin / n, "other": other / n}


# Highest-frequency Urdu function words. Arabic / Persian / Pashto text almost never hits these.
URDU_FUNCTION_WORDS = frozenset(
    "ہے اور کے کی کا کو سے میں نے پر ہیں تھا تھی تھے ہو کہ یہ وہ بھی ایک جو لیے کر اس ان ہی تو جا گیا گئی گئے سکتا سکتے کیا کرنے ہوتا ہوتی ہوئی ہوئے".split()
)
# Urdu-specific letters absent from Arabic and Persian
URDU_ONLY_LETTERS = frozenset("ٹڈڑںےھ")

_WORD_SPLIT_RE = re.compile(r"[\s‌.,;:!?()\[\]{}\"'«»“”‘’،۔؟؛…\-–—/\\|]+")


def words(text: str) -> list[str]:
    return [w for w in _WORD_SPLIT_RE.split(text) if w]


def urdu_function_word_rate(ws: list[str]) -> float:
    if not ws:
        return 0.0
    return sum(1 for w in ws if w in URDU_FUNCTION_WORDS) / len(ws)


def detect_lang(text: str) -> str:
    """Cheap script-based language id used for SFT language-consistency checks.

    Returns 'ur', 'en', 'mixed' or 'other'. Good enough because we only need to
    separate Urdu-script from Latin-script text, not Urdu from Persian.
    """
    st = script_stats(text)
    if st["letters"] == 0:
        return "other"
    if st["arabic"] >= 0.7:
        return "ur"
    if st["latin"] >= 0.8:
        return "en"
    if st["other"] >= 0.5:
        return "other"
    return "mixed"


# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
# MediaWiki markup (raw Wikipedia dumps scraped via the API still contain it)
# --------------------------------------------------------------------------- #
_WIKI_REF_RE = re.compile(r"<ref\b[^>/]*?/>|<ref\b[^>]*>.*?</ref\s*>", re.S | re.I)
_WIKI_TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}")
_WIKI_TABLE_RE = re.compile(r"\{\|.*?\|\}", re.S)
_WIKI_NS_LINE_RE = re.compile(r"^\s*\[\[\s*(?:زمرہ|تصویر|فائل|ملف|زمرہ جات|Category|File|Image|Media)\s*:.*$", re.I | re.M)
_WIKI_LINK_RE = re.compile(r"\[\[(?:[^\[\]|]*\|)?([^\[\]]*)\]\]")
_WIKI_EXTLINK_RE = re.compile(r"\[(?:https?:)?//\S+(?:\s+([^\]]*))?\]")
_WIKI_HEADING_RE = re.compile(r"^\s*=+\s*(.*?)\s*=+\s*$")
_WIKI_LIST_RE = re.compile(r"^[\*#:;]+\s*", re.M)
_WIKI_MARKERS = ("{{", "[[", "'''", "==", "<ref", "{|")
# section titles whose bodies are link/reference lists, not prose (Urdu Wikipedia names)
_WIKI_DROP_SECTIONS = ("حوالہ جات", "بیرونی روابط", "مزید دیکھیے", "مزید دیکھیں", "ماخذ", "حواشی", "کتابیات", "بیرونی ربط")


def strip_wikitext(text: str) -> str:
    """Remove MediaWiki markup, keeping the prose. Idempotent and a no-op when no markup is present."""
    if not any(m in text for m in _WIKI_MARKERS):
        return text
    text = _WIKI_REF_RE.sub(" ", text)
    text = _WIKI_TABLE_RE.sub(" ", text)
    for _ in range(6):  # nested templates: peel the innermost first
        new = _WIKI_TEMPLATE_RE.sub(" ", text)
        if new == text:
            break
        text = new
    text = _WIKI_NS_LINE_RE.sub("", text)
    for _ in range(3):
        text = _WIKI_LINK_RE.sub(r"\1", text)
    text = _WIKI_EXTLINK_RE.sub(lambda m: m.group(1) or " ", text)
    # drop reference-like sections (heading + everything until the next heading)
    out, skipping = [], False
    for ln in text.split("\n"):
        m = _WIKI_HEADING_RE.match(ln) if ln.lstrip().startswith("=") else None
        if m:
            skipping = any(m.group(1).startswith(x) for x in _WIKI_DROP_SECTIONS)
            if not skipping and m.group(1):
                out.append(m.group(1))
            continue
        if not skipping:
            out.append(ln)
    text = "\n".join(out)
    text = text.replace("'''", "").replace("''", "")
    return _WIKI_LIST_RE.sub("", text)


def drop_non_urdu_lines(text: str, min_arabic: float = 0.3, min_letters: int = 8) -> str:
    """Remove lines that are (almost) pure Latin/other script: photo credits, social-media embeds, English nav items."""
    keep = []
    for ln in text.split("\n"):
        st = script_stats(ln)
        if st["letters"] >= min_letters and st["arabic"] < min_arabic:
            continue
        keep.append(ln)
    return "\n".join(keep)


_DETOK_RE = re.compile(r"\s+([۔،؟؛!])")
_DETOK_OPEN_RE = re.compile(r"([(\[«“])\s+")
_DETOK_CLOSE_RE = re.compile(r"\s+([)\]»”])")


def detokenize_urdu(text: str) -> str:
    """Undo space-before-punctuation tokenisation ('ہے ۔' -> 'ہے۔') found in pre-tokenised corpora such as UFAL."""
    text = _DETOK_RE.sub(r"\1", text)
    text = _DETOK_OPEN_RE.sub(r"\1", text)
    return _DETOK_CLOSE_RE.sub(r"\1", text)


def strip_markup(text: str) -> str:
    """Remove HTML tags / entities / URLs / e-mails / control characters."""
    # Entities may be double-escaped in scraped corpora -> unescape twice.
    text = html.unescape(html.unescape(text))
    text = strip_wikitext(text)
    text = _SCRIPT_TAG_RE.sub(" ", text)
    text = _TAG_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_RE.sub(" ", text)
    return text


def _tidy_whitespace(text: str) -> str:
    text = _MULTISPACE_RE.sub(" ", text)
    lines = [ln.strip() for ln in text.split("\n")]
    text = "\n".join(lines)
    text = _MULTINL_RE.sub("\n\n", text)
    return text.strip()


def normalize_urdu(text: str, remove_diacritics: bool = True) -> str:
    text = strip_markup(text)
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_URDU_TABLE)
    if remove_diacritics:
        text = _DIACRITICS_RE.sub("", text)
    text = _ZWNJ_EDGE_RE.sub("", text)
    text = _REPEAT_PUNCT_RE.sub(lambda m: m.group(1) * 3, text)
    # Latin '?' / ';' / ',' directly after Arabic-script letters -> Urdu punctuation
    text = re.sub(r"(?<=[؀-ۿ])\s*\?", "؟", text)
    text = re.sub(r"(?<=[؀-ۿ])\s*;", "؛", text)
    text = detokenize_urdu(text)
    text = drop_non_urdu_lines(text)
    return _tidy_whitespace(text)


def normalize_english(text: str) -> str:
    text = strip_markup(text)
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_DELETE_TABLE)
    text = _REPEAT_PUNCT_RE.sub(lambda m: m.group(1) * 3, text)
    return _tidy_whitespace(text)


def normalize_sft(text: str) -> str:
    """Gentle normalisation for instruction data: keeps URLs/code/markdown, only fixes Unicode.

    Arabic-script-heavy text gets the same character canonicalisation as the CPT corpus so that the SFT model
    sees exactly the same code points it was continually pre-trained on.
    """
    if not isinstance(text, str):
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    st = script_stats(text)
    if st["arabic"] >= 0.2:
        text = unicodedata.normalize("NFKC", text).translate(_URDU_TABLE)
        text = _DIACRITICS_RE.sub("", text)
        text = _ZWNJ_EDGE_RE.sub("", text)
    else:
        text = unicodedata.normalize("NFC", text).translate(_DELETE_TABLE)
    text = _CONTROL_RE.sub(" ", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = _MULTINL_RE.sub("\n\n", text)
    return text.strip()


def normalize(text: str, lang: str) -> str:
    return normalize_urdu(text) if lang == "ur" else normalize_english(text)


# --------------------------------------------------------------------------- #
# Quality filtering
# --------------------------------------------------------------------------- #

def _dup_line_fraction(lines: list[str]) -> float:
    lines = [ln for ln in lines if ln.strip()]
    if not lines:
        return 0.0
    c = Counter(lines)
    dup_chars = sum(len(k) * (v - 1) for k, v in c.items() if v > 1)
    total = sum(len(k) * v for k, v in c.items())
    return dup_chars / max(total, 1)


def _top_ngram_char_fraction(ws: list[str], n: int) -> float:
    """Fraction of characters covered by the most frequent word n-gram (Gopher)."""
    if len(ws) < n * 3:
        return 0.0
    grams = Counter(tuple(ws[i : i + n]) for i in range(len(ws) - n + 1))
    gram, cnt = grams.most_common(1)[0]
    if cnt < 2:
        return 0.0
    covered = sum(len(w) for w in gram) * cnt
    return covered / max(sum(len(w) for w in ws), 1)


def _dup_ngram_char_fraction(ws: list[str], n: int) -> float:
    """Fraction of characters that sit inside any repeated word n-gram (Gopher)."""
    if len(ws) < n * 3:
        return 0.0
    grams = [tuple(ws[i : i + n]) for i in range(len(ws) - n + 1)]
    cnt = Counter(grams)
    covered = [False] * len(ws)
    for i, g in enumerate(grams):
        if cnt[g] > 1:
            for j in range(i, i + n):
                covered[j] = True
    tot = sum(len(w) for w in ws)
    dup = sum(len(w) for w, c in zip(ws, covered) if c)
    return dup / max(tot, 1)


DEFAULT_UR_FILTER = dict(
    min_chars=200,
    max_chars=300_000,
    min_words=40,
    min_arabic_frac=0.75,
    max_latin_frac=0.25,
    min_func_word_rate=0.06,
    min_mean_word_len=2.5,
    max_mean_word_len=9.0,
    max_digit_frac=0.25,
    max_symbol_frac=0.15,
    max_dup_line_frac=0.30,
    max_top2gram=0.20,
    max_top3gram=0.18,
    max_dup5gram=0.30,
    max_replacement_chars=3,
)

DEFAULT_EN_FILTER = dict(
    min_chars=200,
    max_chars=300_000,
    min_words=50,
    min_latin_frac=0.85,
    min_mean_word_len=3.0,
    max_mean_word_len=10.0,
    max_digit_frac=0.25,
    max_symbol_frac=0.15,
    max_dup_line_frac=0.30,
    max_top2gram=0.20,
    max_top3gram=0.18,
    max_dup5gram=0.30,
    max_replacement_chars=3,
)


def quality_filter(text: str, lang: str, cfg: dict | None = None) -> tuple[bool, str]:
    """Return (keep, reason). `text` must already be normalised."""
    c = dict(DEFAULT_UR_FILTER if lang == "ur" else DEFAULT_EN_FILTER)
    if cfg:
        c.update(cfg)
    n = len(text)
    if n < c["min_chars"]:
        return False, "too_short_chars"
    if n > c["max_chars"]:
        return False, "too_long"
    if text.count("�") > c["max_replacement_chars"]:
        return False, "replacement_chars"
    if sum(text.count(m) for m in ("{{", "}}", "[[", "]]", "<ref")) >= 3:
        return False, "residual_markup"
    ws = words(text)
    if len(ws) < c["min_words"]:
        return False, "too_few_words"
    mwl = sum(len(w) for w in ws) / len(ws)
    if not (c["min_mean_word_len"] <= mwl <= c["max_mean_word_len"]):
        return False, "mean_word_len"
    st = script_stats(text)
    if st["letters"] == 0:
        return False, "no_letters"
    if lang == "ur":
        if st["arabic"] < c["min_arabic_frac"]:
            return False, "low_arabic_script"
        if st["latin"] > c["max_latin_frac"]:
            return False, "too_much_latin"
        if urdu_function_word_rate(ws) < c["min_func_word_rate"]:
            return False, "not_urdu_function_words"
    else:
        if st["latin"] < c["min_latin_frac"]:
            return False, "low_latin_script"
    non_space = sum(1 for ch in text if not ch.isspace())
    digits = sum(1 for ch in text if ch.isdigit())
    if digits / max(non_space, 1) > c["max_digit_frac"]:
        return False, "too_many_digits"
    symbols = sum(1 for ch in text if unicodedata.category(ch)[0] in "SP" and ch not in "۔،؟.,!?;:'\"()-")
    if symbols / max(non_space, 1) > c["max_symbol_frac"]:
        return False, "too_many_symbols"
    if _dup_line_fraction(text.split("\n")) > c["max_dup_line_frac"]:
        return False, "dup_lines"
    if _top_ngram_char_fraction(ws, 2) > c["max_top2gram"]:
        return False, "top_2gram"
    if _top_ngram_char_fraction(ws, 3) > c["max_top3gram"]:
        return False, "top_3gram"
    if _dup_ngram_char_fraction(ws, 5) > c["max_dup5gram"]:
        return False, "dup_5gram"
    return True, "ok"


def clean_document(text: str, lang: str, cfg: dict | None = None) -> tuple[str | None, str]:
    """normalise + filter. Returns (clean_text or None, reason)."""
    if not isinstance(text, str) or not text.strip():
        return None, "empty"
    t = normalize(text, lang)
    ok, why = quality_filter(t, lang, cfg)
    return (t if ok else None), why
