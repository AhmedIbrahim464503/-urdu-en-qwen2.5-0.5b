#!/usr/bin/env python
"""Stage 1b: curate the bilingual (Urdu/English) instruction-response dataset.

Every example is emitted in TRL's *conversational prompt-completion* format::

    {"prompt": [{"role":"system",...}, {"role":"user",...}], "completion": [{"role":"assistant",...}], ...}

Quality controls: Unicode normalisation, length limits, language-consistency check (reply language must match the
prompt language except for translation tasks), exact de-duplication, n-gram decontamination against the evaluation
prompts, per-source caps and a stratified held-out validation split.
"""
from __future__ import annotations

import argparse
import collections
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from urdu_llm.common import SYSTEM_PROMPT, ROOT, chat_messages, load_config, read_jsonl, write_json, write_jsonl
from urdu_llm.dedup import Decontaminator, exact_key
from urdu_llm.text_clean import detect_lang, normalize_sft, script_stats

# Instruction templates for synthetic translation / summarisation tasks (both languages).
TR_TO_UR = [
    "Translate the following text into Urdu:\n\n{x}",
    "Translate this sentence to Urdu.\n\n{x}",
    "{x}\n\nPlease translate the above into Urdu.",
    "اس جملے کا اردو میں ترجمہ کریں:\n\n{x}",
    "درج ذیل متن کو اردو میں ترجمہ کیجیے:\n\n{x}",
]
TR_TO_EN = [
    "Translate the following text into English:\n\n{x}",
    "Translate this sentence to English.\n\n{x}",
    "{x}\n\nPlease translate the above into English.",
    "اس جملے کا انگریزی میں ترجمہ کریں:\n\n{x}",
    "درج ذیل متن کو انگریزی میں ترجمہ کیجیے:\n\n{x}",
]
SUM_UR = ["درج ذیل متن کا مختصر خلاصہ لکھیں:\n\n{x}", "اس خبر کا ایک یا دو جملوں میں خلاصہ بیان کریں:\n\n{x}", "خلاصہ کریں:\n\n{x}"]
SUM_EN = ["Summarize the following article in one or two sentences:\n\n{x}", "Write a short summary of this text:\n\n{x}", "Summarize:\n\n{x}"]


def mk(source, task, user, resp, lang_user=None):
    user, resp = normalize_sft(user), normalize_sft(resp)
    return {
        "source": source,
        "task": task,
        "lang": lang_user or detect_lang(user),
        "prompt": chat_messages(user),
        "completion": [{"role": "assistant", "content": resp}],
    }


# --------------------------------------------------------------------------- #
# per-source loaders (each yields raw example dicts: source, task, user, resp)
# --------------------------------------------------------------------------- #

def load_hf(name, **kw):
    from datasets import load_dataset

    return load_dataset(name, **kw)


def src_urdu_instruct(spec):
    ds = load_hf(spec["hf"], split="train")
    for ex in ds:
        yield "urdu_instruct", ex.get("category") or "general", ex["instruction"], ex["output"]


def src_aya(spec, code):
    ds = load_hf(spec["hf"], split="train")
    for ex in ds:
        if ex["language_code"] == code:
            yield f"aya_{'ur' if code == 'urd' else 'en'}", "general", ex["inputs"], ex["targets"]


_TACO_RE = re.compile(r"Response in Urdu:\s*(.*)$", re.S)


def src_alpaca_urdu_taco(spec):
    ds = load_hf(spec["hf"], split="train")
    for ex in ds:
        m = _TACO_RE.search(ex["output"] or "")
        if not m:
            continue
        resp = m.group(1).strip().rstrip(".").strip()
        inp = ex.get("input")
        inp = "" if inp is None or str(inp).strip().lower() == "nan" else str(inp).strip()
        user = (ex["instruction"] or "").strip() + (("\n\n" + inp) if inp else "")
        if "```" in resp:  # machine-translated code blocks are unreliable
            continue
        yield "alpaca_urdu_taco", "general", user, resp


def src_alpaca_cleaned(spec):
    for ex in load_hf(spec["hf"], split="train"):
        user = ex["instruction"] + (("\n\n" + ex["input"]) if ex.get("input") else "")
        yield "alpaca_cleaned", "general", user, ex["output"]


def src_dolly(spec):
    for ex in load_hf(spec["hf"], split="train"):
        user = ex["instruction"] + (("\n\n" + ex["context"]) if ex.get("context") else "")
        yield "dolly", "general", user, ex["response"]


def src_xlsum(spec, lang_cfg, tag, templates, n):
    # XL-Sum is a script-based dataset (unsupported by recent `datasets`); read its auto-converted parquet shard.
    ds = None
    try:
        ds = load_hf(
            "parquet",
            data_files={"train": f"hf://datasets/{spec['hf']}@refs%2Fconvert%2Fparquet/{lang_cfg}/train/0000.parquet"},
            split="train",
        )
    except Exception as e:  # noqa: BLE001
        print(f"[xlsum:{lang_cfg}] load failed: {str(e)[:160]}", file=sys.stderr)
    if ds is None:
        print(f"[xlsum:{lang_cfg}] unavailable -> skipped", file=sys.stderr)
        return
    rnd = random.Random(0)
    for i, ex in enumerate(ds):
        if i >= n * 3:
            break
        art, summ = ex["text"], ex["summary"]
        if not (400 <= len(art) <= 2500 and 40 <= len(summ) <= 500):
            continue
        yield tag, "summarization", rnd.choice(templates).format(x=art), summ


_RELIGIOUS_EN = re.compile(r"\b(allah|god|lord|messenger|prophet|satan|devil|hell|paradise|garden[s]?|believ\w*|disbeliev\w*|faith|angel[s]?|pharaoh|moses|jesus|muhammad|quran|judg(e)?ment|resurrection|punish\w*|wrath|mercy|righteous\w*|wrongdo\w*|sinner[s]?|creed|worship\w*|pray\w*|ye|thou|thee|thy|unto|hath)\b", re.I)
_RELIGIOUS_UR = re.compile(r"اللہ|رب|جنت|جہنم|دوزخ|رسول|ایمان|کافر|قیامت|موسیٰ|فرعون|نبی|عذاب|فرشت|گناہ|توبہ|شیطان|آیت|قرآن|اور جب|اے لوگو|اے ایمان")


def src_opus(spec, n):
    ds = load_hf(spec["hf"], "en-ur", split="train")
    rnd = random.Random(1)
    idx = list(range(min(len(ds), 400_000)))
    rnd.shuffle(idx)
    got = 0
    for i in idx:
        t = ds[i]["translation"]
        en, ur = t["en"].strip(), t["ur"].strip()
        if not (40 <= len(en) <= 260 and 30 <= len(ur) <= 300):
            continue
        if re.search(r"\d|http|www|@|[<>{}\[\]_=#/\\]", en + ur):
            continue
        # OPUS-100 en-ur is dominated by Tanzil (Quran) lines; drop scripture/religious register so the translation
        # skill learnt is everyday language (verified on a sample: ~1/3 of raw pairs were Quranic).
        if _RELIGIOUS_EN.search(en) or _RELIGIOUS_UR.search(ur):
            continue
        if detect_lang(ur) != "ur" or detect_lang(en) != "en":
            continue
        r = len(ur) / len(en)
        if not (0.6 <= r <= 1.5):
            continue
        if rnd.random() < 0.5:
            yield "opus_en_ur", "translation", rnd.choice(TR_TO_UR).format(x=en), ur
        else:
            yield "opus_en_ur", "translation", rnd.choice(TR_TO_EN).format(x=ur), en
        got += 1
        if got >= n * 2:
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "sft_data.yaml"))
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    rnd = random.Random(cfg["seed"])
    S = cfg["sources"]

    gens = {
        "urdu_instruct": lambda: src_urdu_instruct(S["urdu_instruct"]),
        "aya_ur": lambda: src_aya(S["aya_ur"], "urd"),
        "alpaca_urdu_taco": lambda: src_alpaca_urdu_taco(S["alpaca_urdu_taco"]),
        "xlsum_ur": lambda: src_xlsum(S["xlsum_ur"], "urdu", "xlsum_ur", SUM_UR, S["xlsum_ur"]["cap"]),
        "opus_en_ur": lambda: src_opus(S["opus_en_ur"], S["opus_en_ur"]["cap"]),
        "alpaca_cleaned": lambda: src_alpaca_cleaned(S["alpaca_cleaned"]),
        "dolly": lambda: src_dolly(S["dolly"]),
        "aya_en": lambda: src_aya(S["aya_en"], "eng"),
        "xlsum_en": lambda: src_xlsum(S["xlsum_en"], "english", "xlsum_en", SUM_EN, S["xlsum_en"]["cap"]),
    }

    decon = Decontaminator(cfg["decontam_ngram"])
    eval_prompts = set()
    for f in cfg.get("extra_eval_files", []):
        p = ROOT / f
        if p.exists():
            for r in read_jsonl(p):
                decon.add_eval_texts([r.get("prompt", ""), r.get("reference") or ""])
                eval_prompts.add(exact_key(r.get("prompt", "")))

    funnel: dict = {}
    pools: dict[str, list[dict]] = {}
    seen: set[str] = set()
    for name, g in gens.items():
        spec = S[name]
        if spec["cap"] <= 0:
            print(f"[{name}] disabled (cap=0)")
            continue
        f = collections.Counter()
        out = []
        try:
            it = list(g())
        except Exception as e:  # noqa: BLE001
            print(f"!! source {name} failed to load: {e}", file=sys.stderr)
            funnel[name] = {"error": str(e)[:200]}
            continue
        rnd.shuffle(it)
        for source, task, user, resp in it:
            f["raw"] += 1
            if not isinstance(user, str) or not isinstance(resp, str) or len(user.strip()) < 3 or len(resp.strip()) < 3:
                f["empty"] += 1
                continue
            if len(user) > cfg["max_chars_prompt"] or len(resp) > cfg["max_chars_response"]:
                f["too_long"] += 1
                continue
            ex = mk(source, task, user, resp)
            u_lang, r_lang = detect_lang(ex["prompt"][-1]["content"]), detect_lang(resp)
            ex["lang"] = u_lang
            is_tr = task == "translation" or (task not in ("summarization",) and re.search(r"translat|ترجمہ", user[:200], re.I) is not None)
            if not is_tr and {u_lang, r_lang} <= {"ur", "en"} and u_lang != r_lang:
                f["lang_mismatch"] += 1
                continue
            if r_lang == "mixed" and script_stats(resp)["arabic"] > 0.3 and u_lang == "ur" and script_stats(resp)["latin"] > 0.4:
                f["codeswitched_response"] += 1
                continue
            if is_tr:
                ex["lang"] = u_lang  # instruction language; response language is the *target*
            k = exact_key(user + "||" + resp)
            if k in seen:
                f["duplicate"] += 1
                continue
            if exact_key(user) in eval_prompts or decon.contaminated(user + " " + resp):
                f["decontaminated"] += 1
                continue
            seen.add(k)
            out.append(ex)
            f["kept"] += 1
            if len(out) >= spec["cap"]:
                break
        funnel[name] = dict(f)
        print(f"[{name}] {dict(f)}")
        pools[name] = out

    # ---- stratified validation split ------------------------------------------------------------
    all_ex = []
    val = []
    total = sum(len(v) for v in pools.values())
    for name, exs in pools.items():
        n_val = max(1, round(cfg["val_size"] * len(exs) / max(total, 1))) if exs else 0
        rnd.shuffle(exs)
        val += exs[:n_val]
        train = exs[n_val:]
        all_ex += train * int(S[name].get("repeat", 1))
    rnd.shuffle(all_ex)
    rnd.shuffle(val)
    out_dir = ROOT / cfg["out_dir"]
    write_jsonl(out_dir / "train.jsonl", all_ex)
    write_jsonl(out_dir / "val.jsonl", val)

    def summary(rows):
        return {
            "n": len(rows),
            "by_source": dict(collections.Counter(r["source"] for r in rows)),
            "by_task": dict(collections.Counter(r["task"] for r in rows)),
            "by_prompt_lang": dict(collections.Counter(r["lang"] for r in rows)),
            "avg_response_chars": sum(len(r["completion"][0]["content"]) for r in rows) // max(len(rows), 1),
        }

    stats = {"funnel": funnel, "train": summary(all_ex), "val": summary(val), "system_prompt": SYSTEM_PROMPT}
    write_json(out_dir / "stats.json", stats)
    print(stats["train"])


if __name__ == "__main__":
    main()
