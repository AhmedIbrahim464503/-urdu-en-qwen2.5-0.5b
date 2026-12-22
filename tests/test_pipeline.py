import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from urdu_llm import blocks, dedup, gen_metrics, judge, sources, text_clean as tc

URDU = ("پاکستان جنوبی ایشیا کا ایک اہم ملک ہے اور اس کا دارالحکومت اسلام آباد ہے۔ " * 1) + (
    "یہ ملک چار صوبوں پر مشتمل ہے اور اس میں کئی زبانیں بولی جاتی ہیں۔ اردو یہاں کی قومی زبان ہے اور "
    "لوگ اسے بہت شوق سے پڑھتے اور لکھتے ہیں۔ تعلیم کے میدان میں بھی ملک نے کافی ترقی کی ہے اور "
    "نئی یونیورسٹیاں قائم کی گئی ہیں جہاں طلبہ مختلف مضامین پڑھتے ہیں۔ حکومت کی کوشش ہے کہ ہر بچہ اسکول جا سکے۔ "
    "دیہی علاقوں میں بھی اب تعلیم کی سہولیات پہلے سے بہتر ہو رہی ہیں اور لوگ اپنے بچوں کو اسکول بھیجتے ہیں۔"
)


# ----------------------------------------------------------------------------- normalisation
def test_arabic_to_urdu_chars_and_digits():
    s = "كيف ٱلحال ٢٠٢٤ ۱۲۳"
    n = tc.normalize_urdu(s)
    assert "ك" not in n and "ي" not in n
    assert "کیف" in n
    assert "2024" in n and "123" in n


def test_diacritics_tatweel_zerowidth_removed_but_zwnj_kept_inside_word():
    s = "مُحَمَّدـ ہے​‎"
    n = tc.normalize_urdu(s)
    assert n == "محمد ہے"
    assert "a‌b" == tc.normalize_urdu("a‌b")  # ZWNJ between letters is preserved


def test_html_urls_entities_removed():
    s = "<p>یہ ایک &amp; جملہ ہے</p> <script>alert(1)</script> http://x.com/a?b=1 مزید متن info@site.com"
    n = tc.normalize_urdu(s)
    assert "<" not in n and "http" not in n and "alert" not in n and "@" not in n and "&amp;" not in n
    assert "&" in n


def test_nfkc_folds_presentation_forms():
    assert tc.normalize_urdu("ﺱﺮ") == "سر"  # isolated seen + reh


def test_question_mark_after_urdu_becomes_urdu_question_mark():
    assert tc.normalize_urdu("کیا حال ہے?").endswith("؟")


def test_english_normalisation_keeps_text():
    assert tc.normalize_english("Hello,  world!!!!!!!!") == "Hello, world!!!"


def test_sft_normalisation_keeps_urls_and_code():
    s = "See https://example.com and run `print(1)`"
    assert tc.normalize_sft(s) == s


# ----------------------------------------------------------------------------- quality filter
def test_good_urdu_passes():
    ok, why = tc.quality_filter(tc.normalize_urdu(URDU), "ur")
    assert ok, why


def test_short_and_wrong_script_rejected():
    assert tc.quality_filter("چھوٹا سا متن", "ur")[0] is False
    english = "This is an English paragraph. " * 40
    ok, why = tc.quality_filter(english, "ur")
    assert not ok and why in ("low_arabic_script",)


def test_persian_like_text_rejected_by_function_words():
    persian = "این یک متن فارسی است که برای آزمایش نوشته شده و در آن کلمات فارسی بسیار استفاده می شود " * 8
    ok, why = tc.quality_filter(persian, "ur")
    assert not ok and why == "not_urdu_function_words"


def test_repetitive_spam_rejected():
    spam = "خریدیں سستا مال آج ہی " * 120
    assert tc.quality_filter(tc.normalize_urdu(spam), "ur")[0] is False


def test_detect_lang():
    assert tc.detect_lang("یہ اردو ہے") == "ur"
    assert tc.detect_lang("This is English") == "en"
    assert tc.detect_lang("12345 !!") == "other"


# ----------------------------------------------------------------------------- dedup / decontam
def test_exact_and_near_dedup():
    a = tc.normalize_urdu(URDU)
    b = a + " ایک اضافی جملہ جو آخر میں شامل کیا گیا ہے۔"  # near duplicate
    c = tc.normalize_urdu("بالکل مختلف موضوع پر بات کرتے ہیں کہ کرکٹ میں کھلاڑی کیسے کھیلتے ہیں اور میدان میں کیا ہوتا ہے " * 6)
    docs = [{"text": a}, {"text": a}, {"text": b}, {"text": c}]
    st = {}
    out = list(dedup.dedup_stream(docs, stats=st))
    assert st["exact_dup"] == 1 and st["near_dup"] == 1 and len(out) == 2


def test_decontamination_ngram():
    d = dedup.Decontaminator(n=5)
    d.add_eval_texts(["one two three four five six seven"])
    assert d.contaminated("xx one two three four five yy")
    assert not d.contaminated("one two three four x five six")


# ----------------------------------------------------------------------------- split determinism
def test_stable_bucket_deterministic_and_group_level():
    assert sources.stable_bucket("a.com") == sources.stable_bucket("a.com")
    assert sources.domain_of("https://www.Example.com/x") == "example.com"


# ----------------------------------------------------------------------------- blocks / arms
def test_arms_have_exact_share_and_nested_urdu_blocks(tmp_path):
    L = 8
    ur = np.arange(0, 8 * 100, dtype=np.uint32)  # 100 blocks
    en = np.arange(10_000, 10_000 + 8 * 100, dtype=np.uint32)
    ds50, i50 = blocks.build_arm(ur, en, L, total_tokens=L * 40, urdu_share=0.5, seed=1)
    ds80, i80 = blocks.build_arm(ur, en, L, total_tokens=L * 40, urdu_share=0.8, seed=1)
    assert len(ds50) == len(ds80) == 40
    assert i50["ur_blocks"] == 20 and i80["ur_blocks"] == 32
    ur50 = {int(b) for p, b in ds50.order if p == 0}
    ur80 = {int(b) for p, b in ds80.order if p == 0}
    assert ur50 <= ur80  # nested -> controlled comparison
    x = ds50[0]
    assert x["input_ids"].shape == (L,) and (x["input_ids"] == x["labels"]).all()


def test_arm_warns_on_multiple_epochs():
    ur = np.arange(0, 8 * 4, dtype=np.uint32)
    en = np.arange(100, 100 + 8 * 4, dtype=np.uint32)
    with pytest.warns(UserWarning):
        ds, info = blocks.build_arm(ur, en, 8, total_tokens=8 * 20, urdu_share=1.0)
    assert info["ur_epochs"] == 5.0 and len(ds) == 20


# ----------------------------------------------------------------------------- generation metrics / judge parsing
def test_language_adherence_and_repetition():
    assert gen_metrics.language_adherence("یہ ایک جملہ ہے", "ur") == 1.0
    assert gen_metrics.language_adherence("This is a sentence", "ur") == 0.0
    assert gen_metrics.repetition_rate("a b c d e " * 10) > 0.7
    assert gen_metrics.repetition_rate("one two three four five six seven eight nine ten") == 0.0


def test_chrf_identical_is_100():
    assert gen_metrics.chrf("Tokyo is the capital", "Tokyo is the capital") == pytest.approx(100.0)


def test_judge_parsers_robust():
    good = 'Sure! {"correctness":4,"fluency":5,"instruction_following":4,"language_consistency":5,"overall":8,"reason":"ok"} done'
    assert judge.parse_abs(good)["overall"] == 8
    assert judge.parse_abs('{"correctness":9,"fluency":5,"instruction_following":4,"language_consistency":5,"overall":8}') is None
    assert judge.parse_pair('```json\n{"winner": "b", "reason": "x"}\n```') == "B"
    assert judge.parse_pair("no json") is None


def test_judge_cache_roundtrip(tmp_path):
    j = judge.JudgeClient("mock", "m", tmp_path / "c.jsonl")
    item = {"task": "qa", "expected_lang": "en", "prompt": "q", "reference": None}
    p = judge.abs_user_prompt(item, "a" * 400)
    r1 = j.complete_parsed(judge.ABS_SYSTEM, p, judge.parse_abs)
    n = j.calls
    j2 = judge.JudgeClient("mock", "m", tmp_path / "c.jsonl")
    r2 = j2.complete_parsed(judge.ABS_SYSTEM, p, judge.parse_abs)
    assert r1 == r2 and j2.calls == 0 and n == 1


def test_judge_prompts_file_is_wellformed():
    p = Path(__file__).resolve().parents[1] / "eval_data" / "judge_prompts.jsonl"
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
    assert len(rows) >= 50
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        assert r["expected_lang"] in ("ur", "en") and r["task"] in ("qa", "summarization", "translation")
    # prompts that expect Urdu answers must not themselves be unanswerable: reference language matches expectation
    for r in rows:
        if r["reference"] and r["task"] == "translation":
            assert tc.detect_lang(r["reference"]) == r["expected_lang"]


# ----------------------------------------------------------------------------- Assignment-1 specific cleaning
from urdu_llm import prep as _prep


def test_wikitext_infobox_refs_categories_removed():
    raw = ("{{Infobox football club | clubname = X | founded = {{Start date|1906|1|20}} }}\n"
           "'''یونین برلن''' ایک [[جرمن|جرمنی]] کا فٹ بال کلب ہے۔<ref>{{حوالہ ویب|عنوان=x}}</ref>\n\n"
           "== تاریخ ==\nکلب 1966ء میں قائم ہوا۔\n\n== حوالہ جات ==\n{{حوالہ جات}}\n*ایک حوالہ\n\n[[زمرہ:فٹ بال]]")
    out = tc.normalize_urdu(raw)
    for bad in ("{{", "}}", "[[", "]]", "<ref", "'''", "Infobox", "زمرہ", "ایک حوالہ"):
        assert bad not in out, (bad, out)
    assert "یونین برلن ایک جرمنی کا فٹ بال کلب ہے۔" in out and "کلب 1966ء میں قائم ہوا۔" in out
    assert "تاریخ" in out  # ordinary section heading text is kept


def test_non_urdu_lines_dropped_but_codemixed_kept():
    t = "یہ ایک اردو جملہ ہے جس میں کافی الفاظ ہیں۔\nView this post on Instagram\nاس کمپنی کا نام Microsoft Corporation ہے اور یہ بہت بڑی ہے۔"
    out = tc.drop_non_urdu_lines(t)
    assert "Instagram" not in out and "Microsoft" in out


def test_detokenize_punctuation():
    assert tc.detokenize_urdu("یہ کیا ہے ؟ ( میرا نام ) ہے ۔") == "یہ کیا ہے؟ (میرا نام) ہے۔"


def test_boilerplate_removal_per_source():
    docs = [{"text": "کھیل\nصحت\nخبر نمبر %d میں کچھ نیا ہے" % i} for i in range(40)]
    out, st = _prep.remove_boilerplate_lines(docs)
    assert all("کھیل" not in d["text"] and "صحت" not in d["text"] for d in out)
    assert all("خبر نمبر" in d["text"] for d in out) and st["boilerplate_lines"] == 2


def test_cap_by_tokens_is_deterministic_and_bounded():
    docs = [{"text": "x" * 1560, "i": i} for i in range(100)]  # ~1000 est. tokens each
    a = _prep.cap_by_tokens(docs, 10_000, seed=3)
    b = _prep.cap_by_tokens(docs, 10_000, seed=3)
    assert [d["i"] for d in a] == [d["i"] for d in b] and 9 <= len(a) <= 11
    assert len(_prep.cap_by_tokens(docs, None)) == 100


def test_assignment1_loader_roundtrip(tmp_path):
    (tmp_path / "a1_wikipedia.jsonl").write_text(json.dumps({"title": "t", "url": "http://x/1", "text": URDU}, ensure_ascii=False) + "\n", encoding="utf-8")
    (tmp_path / "a1_news.jsonl").write_text(json.dumps({"site": "ary", "url": "http://y/2", "text": URDU}, ensure_ascii=False) + "\n", encoding="utf-8")
    (tmp_path / "a1_ufal_lines.txt").write_text("\n".join(["جملہ نمبر %d ۔" % i for i in range(20)]), encoding="utf-8")
    (tmp_path / "extra.txt").write_text("پہلا دستاویز<|endoftext|>دوسرا دستاویز", encoding="utf-8")
    docs = list(sources.iter_assignment1(tmp_path, lines_per_doc=8))
    by = {}
    for d in docs:
        by.setdefault(d["source"], []).append(d)
    assert set(by) == {"a1_wikipedia", "a1_news", "a1_ufal", "a1_extra"}
    assert len(by["a1_ufal"]) == 3 and len(by["a1_extra"]) == 2
    assert by["a1_news"][0]["origin"] == "ary" and by["a1_news"][0]["split_key"] == "http://y/2"


# ----------------------------------------------------------------------------- vocabulary extension (needs the cached Qwen tokenizer)
import glob as _glob
import os as _os

_QWEN_SNAPS = _glob.glob(_os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B/snapshots/*"))
_A1_TOK = Path(__file__).resolve().parents[1] / "assets" / "a1_tokenizer" / "tokenizer.json"


def test_bytes_to_unicode_is_bijective_and_matches_gpt2():
    from urdu_llm import vocab_ext as V

    m = V.bytes_to_unicode()
    assert len(m) == 256 and len(set(m.values())) == 256
    assert m[ord(" ")] == "Ġ" and m[ord("a")] == "a" and m[10] == "Ċ"


@pytest.mark.skipif(not _QWEN_SNAPS or not _A1_TOK.exists(), reason="Qwen tokenizer / Assignment-1 tokenizer not available offline")
def test_vocab_extension_keeps_english_and_special_ids_and_shrinks_urdu(tmp_path):
    from transformers import AutoTokenizer

    from urdu_llm import vocab_ext as V

    snap = Path(_QWEN_SNAPS[0])
    orig = AutoTokenizer.from_pretrained(snap)
    new_json, info = V.extend_tokenizer_json(json.loads((snap / "tokenizer.json").read_text(encoding="utf-8")), _A1_TOK, 2000)
    ext = V.load_hf_tokenizer_from_json(new_json, snap, tmp_path / "ext")
    r = info["report"]
    assert r["new_tokens"] > 1000 and r["first_new_id"] == 151665 and r["position"] == "back"
    ids = [i for _, i in info["added"]]
    assert len(set(ids)) == len(ids) and min(ids) >= 151665
    urdu = [tc.normalize_urdu(URDU)]
    other = ["Hello world, this is English text with numbers 12345 and code `x = [1,2,3]`.", "def f(x):\n    return x*2", "你好，世界 😀", "<|im_start|>user\nHi<|im_end|>\n"]
    rep = V.verify_extension(orig, ext, urdu, other)
    assert rep["roundtrip_failures"] == [] and rep["non_urdu_texts_changed"] == [] and rep["special_token_ids_unchanged"]
    assert V.fertility(ext, urdu)["tokens"] < 0.75 * V.fertility(orig, urdu)["tokens"]
    assert len(ext) == max(ids) + 1


def test_embedding_init_is_mean_of_original_subtokens():
    import torch

    from urdu_llm import vocab_ext as V

    class FakeBPE:
        def tokenize(self, s):
            class T:  # noqa: D401
                def __init__(self, i):
                    self.id = i

            return [T(0), T(1)]

    class FakeTok:
        class backend_tokenizer:  # noqa: N801
            model = FakeBPE()

    class FakeModel:
        def __init__(self):
            self.emb = torch.nn.Embedding(5, 4)

        def get_input_embeddings(self):
            return self.emb

        def get_output_embeddings(self):
            return None

    m = FakeModel()
    V.init_new_embeddings(m, FakeTok(), [("x", 3)])
    assert torch.allclose(m.emb.weight[3], (m.emb.weight[0] + m.emb.weight[1]) / 2)
