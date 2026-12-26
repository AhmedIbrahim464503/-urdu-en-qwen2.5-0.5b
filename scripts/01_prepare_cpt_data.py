#!/usr/bin/env python
"""Stage 1a: build the CPT corpus (Urdu + English replay) with full cleaning / dedup / decontamination stats.

Outputs (in out_dir):
  ur_train.bin / en_train.bin        uint32 token streams (docs joined with <|endoftext|>)
  val/<set>.bin                      held-out validation streams  (+ val/meta.json with token & byte counts)
  texts/*.jsonl                      cleaned texts (for inspection / report)
  stats.json                         the full data funnel used in the report
"""
from __future__ import annotations

import argparse
import collections
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from transformers import AutoTokenizer

from urdu_llm import sources
from urdu_llm.blocks import write_stream
from urdu_llm.common import ROOT, load_config, read_jsonl, seed_everything, write_json, write_jsonl
from urdu_llm.dedup import Decontaminator, dedup_stream
from urdu_llm.prep import cap_by_tokens, clean_stream, remove_boilerplate_lines, text_stats, tokenize_docs, write_val_sets


def eval_texts(lang: str, extra_files: list[str]) -> list[str]:
    """Texts that must never appear in training data."""
    out: list[str] = []
    cfg = "urd_Arab" if lang == "ur" else "eng_Latn"
    try:
        from datasets import load_dataset

        ds = load_dataset("facebook/belebele", cfg, split="test")
        for ex in ds:
            out += [ex["flores_passage"], ex["question"]] + [ex[f"mc_answer{i}"] for i in range(1, 5)]
    except Exception as e:
        print(f"[decontam] belebele {cfg} unavailable: {e}", file=sys.stderr)
    for f in extra_files:
        p = ROOT / f
        if p.exists():
            for r in read_jsonl(p):
                out += [r.get("prompt", ""), r.get("reference", "") or ""]
    return out


def run_source(name, docs, lang, workers, filt_cfg, stats):
    s = stats.setdefault(name, {})
    t0 = time.time()
    out = list(clean_stream(docs, lang, workers=workers, cfg=filt_cfg, stats=s))
    s["reasons"] = dict(s["reasons"])
    s["clean_seconds"] = round(time.time() - t0, 1)
    print(f"[{name}] raw={s['raw_docs']} kept={s['kept_docs']} reasons={s['reasons']}")
    return out


def process_language(lang, pools, cfg, tok, stats, out_dir: Path, decon: Decontaminator, thr: float, val_exclude=()):
    """pools: list of (source_name, cleaned docs) in *priority* order (first wins on duplicates)."""
    seed = cfg["seed"]
    # ---- dedup across all sources ---------------------------------------
    flat = [d for _, docs in pools for d in docs]
    dstats: dict = {}
    flat = list(dedup_stream(flat, near=True, threshold=thr, stats=dstats))
    stats[f"{lang}_dedup"] = dstats
    print(f"[{lang}] dedup {dstats}")
    # ---- decontaminate --------------------------------------------------
    n0 = len(flat)
    flat = [d for d in flat if not decon.contaminated(d["text"])]
    stats[f"{lang}_decontam"] = {"removed": n0 - len(flat), "eval_texts": decon.n_eval_texts, "ngram": decon.n}
    print(f"[{lang}] decontaminated {n0 - len(flat)} docs")
    # ---- group-level split ---------------------------------------------
    pm = cfg["val"]["permille"]
    train, val = [], collections.defaultdict(list)
    for d in flat:
        if d["source"] not in val_exclude and sources.stable_bucket(f"{d['source']}|{d['split_key']}", 1000) < pm:
            val[d["source"]].append(d)
        else:
            train.append(d)
    rng = np.random.RandomState(seed)
    train = [train[i] for i in rng.permutation(len(train))]
    # ---- tokenise -------------------------------------------------------
    eos = tok.eos_token_id
    src_tok: collections.Counter = collections.Counter()

    def _stream():
        for d, a in zip(train, tokenize_docs(tok, (x["text"] for x in train), eos)):
            src_tok[d["source"]] += a.size
            yield a

    n_tok = write_stream(out_dir / f"{lang}_train.bin", _stream())
    per_src = collections.Counter(d["source"] for d in train)
    summ = {
        "train": text_stats([d["text"] for d in train]),
        "train_tokens": n_tok,
        "train_docs_per_source": dict(per_src),
        "train_tokens_per_source": dict(src_tok),
        "train_token_share_per_source": {k: round(v / max(n_tok, 1), 4) for k, v in src_tok.items()},
        "val_docs_per_source": {k: len(v) for k, v in val.items()},
    }
    stats[f"{lang}_final"] = summ
    write_jsonl(out_dir / "texts" / f"{lang}_train.jsonl", ({"source": d["source"], "text": d["text"]} for d in train))
    return val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "data.yaml"))
    ap.add_argument("--set", nargs="*", default=[], help="override, e.g. urdu.fineweb2_docs=2000")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    seed_everything(cfg["seed"])
    out_dir = ROOT / cfg["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(cfg["tokenizer"])
    tok.model_max_length = 10**9
    stats: dict = {"config": cfg}
    w = cfg["workers"]
    extra = cfg["decontam"].get("extra_eval_files", [])

    # ======================= URDU =======================================
    ur = cfg["urdu"]
    pools = []
    caps = ur.get("caps") or {}
    a1_all = list(sources.iter_assignment1(ROOT / ur["assignment1_dir"], lines_per_doc=ur.get("ufal_lines_per_doc", 8)))
    stats["assignment1_files_found"] = len(a1_all) > 0
    if a1_all:
        by_src: dict[str, list] = collections.defaultdict(list)
        for d in a1_all:
            by_src[d["source"]].append(d)
        for src in sorted(by_src, key=lambda k: (k != "a1_wikipedia", k != "a1_news", k)):  # priority for dedup
            docs = by_src[src]
            if src in (ur.get("boilerplate_sources") or []):
                groups: dict = collections.defaultdict(list)
                for d in docs:
                    groups[d.get("origin") or "all"].append(d)
                docs, bstats = [], {}
                for g, gd in groups.items():
                    gd2, st = remove_boilerplate_lines(gd)
                    docs += gd2
                    bstats[g] = st
                stats.setdefault("boilerplate", {})[src] = bstats
                print(f"[{src}] boilerplate removed: " + ", ".join(f"{g}:{v['boilerplate_lines']} lines/{v['removed_line_occurrences']} occ" for g, v in bstats.items()))
            cleaned = run_source(src, docs, "ur", w, None, stats)
            n_before = len(cleaned)
            cleaned = cap_by_tokens(cleaned, caps.get(src), seed=cfg["seed"])
            stats[src]["after_cap_docs"] = len(cleaned)
            stats[src]["cap_tokens"] = caps.get(src)
            print(f"[{src}] cap={caps.get(src)} -> {len(cleaned)}/{n_before} docs")
            pools.append((src, cleaned))
    else:
        print("!! No Assignment-1 corpus found in", ur["assignment1_dir"], "- continuing with public Urdu data only")
    if ur.get("fineweb2_docs", 0) > 0:
        cleaned = run_source("fineweb2_ur", sources.iter_fineweb2_urdu(ur["fineweb2_docs"], cfg["seed"]), "ur", w, None, stats)
        cleaned = cap_by_tokens(cleaned, caps.get("fineweb2_ur"), seed=cfg["seed"])
        stats["fineweb2_ur"]["after_cap_docs"] = len(cleaned)
        pools.append(("fineweb2_ur", cleaned))
    if ur.get("wiki_docs", 0) > 0:
        pools.append(("wiki_ur", run_source("wiki_ur", sources.iter_wikipedia("ur", ur["wiki_docs"], cfg["seed"]), "ur", w, None, stats)))
    dec_ur = Decontaminator(cfg["decontam"]["ngram_ur"])
    dec_ur.add_eval_texts(eval_texts("ur", extra))
    val_ur = process_language("ur", pools, cfg, tok, stats, out_dir, dec_ur, ur["dedup_threshold"], val_exclude=tuple(ur.get("val_exclude_sources") or ()))

    # ======================= ENGLISH ====================================
    en = cfg["english"]
    val_en = {}
    pools = []
    if en.get("wiki_docs", 0) > 0:
        pools.append(("wiki_en", run_source("wiki_en", sources.iter_wikipedia("en", en["wiki_docs"], cfg["seed"]), "en", w, None, stats)))
    if en.get("fineweb_edu_docs", 0) > 0:
        pools.append(("fineweb_edu_en", run_source("fineweb_edu_en", sources.iter_fineweb_edu(en["fineweb_edu_docs"], cfg["seed"]), "en", w, None, stats)))
    if pools:
        dec_en = Decontaminator(cfg["decontam"]["ngram_en"])
        dec_en.add_eval_texts(eval_texts("en", extra))
        val_en = process_language("en", pools, cfg, tok, stats, out_dir, dec_en, en["dedup_threshold"])
    else:
        print("!! English replay disabled (no docs requested)")

    # ======================= VALIDATION SETS ============================
    from urdu_llm.common import ROOT as _R  # noqa

    named: dict[str, list[str]] = {}
    for src, docs in val_ur.items():
        named[f"val_ur_{src.removesuffix('_ur')}"] = [d["text"] for d in docs]
    for src, docs in val_en.items():
        named[f"val_en_{src.replace('_en', '')}"] = [d["text"] for d in docs]
    # out-of-distribution Urdu / English text never used for training (FLORES passages via Belebele)
    from urdu_llm.text_clean import normalize

    named["ood_ur_belebele"] = [normalize(d["text"], "ur") for d in sources.iter_belebele("urd_Arab")]
    if pools:
        named["ood_en_belebele"] = [normalize(d["text"], "en") for d in sources.iter_belebele("eng_Latn")]
    for name, texts in named.items():
        write_jsonl(out_dir / "texts" / f"{name}.jsonl", ({"text": t} for t in texts))
    write_val_sets(named, tok, out_dir, cfg["val"]["max_tokens_per_set"], cfg["seq_len"], stats)

    # fertility on the final Urdu/English training texts
    for lang in ("ur", "en"):
        if not (out_dir / "texts" / f"{lang}_train.jsonl").exists():
            continue
        tr = [r["text"] for r in list(read_jsonl(out_dir / "texts" / f"{lang}_train.jsonl"))[:500]]
        toks = sum(a.size - 1 for a in tokenize_docs(tok, tr, tok.eos_token_id))
        nw = sum(len(t.split()) for t in tr)
        stats[f"{lang}_fertility_tokens_per_word"] = round(toks / max(nw, 1), 3)
    write_json(out_dir / "stats.json", stats)
    print("done ->", out_dir)


if __name__ == "__main__":
    main()
