#!/usr/bin/env python
"""Collect every result file into the tables + figures used in the technical report.

Writes  results/report_tables.md,  results/figures/*.png,  results/selected_arm.json
Everything is optional: missing inputs are skipped, so you can run it after each stage.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from urdu_llm.common import ROOT, read_json, write_json

_ap = argparse.ArgumentParser()
_ap.add_argument("--results_dir", default="results")
_ap.add_argument("--runs_dir", default="runs")
_ap.add_argument("--data_dir", default="data")
_args, _ = _ap.parse_known_args()
R = ROOT / _args.results_dir
RUNS = ROOT / _args.runs_dir
DATA = ROOT / _args.data_dir
FIG = R / "figures"
FIG.mkdir(parents=True, exist_ok=True)
MD: list[str] = []


def md(s=""):
    MD.append(s)


def table(header, rows):
    md("| " + " | ".join(header) + " |")
    md("|" + "|".join("---" for _ in header) + "|")
    for r in rows:
        md("| " + " | ".join(str(x) for x in r) + " |")
    md()


def fmt(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def ci(v, nd=2):
    return f"{v[0]:.{nd}f} [{v[1]:.{nd}f}, {v[2]:.{nd}f}]"


def load_json_glob(pattern):
    out = {}
    for f in sorted(glob.glob(pattern)):
        out[Path(f).stem] = read_json(f)
    return out


# ============================================================ 1. data statistics
def data_section():
    p = DATA / "cpt" / "stats.json"
    if p.exists():
        s = read_json(p)
        md("## 1. Dataset statistics")
        md("### 1.1 CPT corpus cleaning funnel")
        rows = []
        for src, x in s.items():
            if isinstance(x, dict) and "raw_docs" in x and "reasons" in x:
                top = ", ".join(f"{k}:{v}" for k, v in sorted(x["reasons"].items(), key=lambda kv: -kv[1]) if k != "ok")[:80]
                rows.append([src, x["raw_docs"], x["kept_docs"], f"{100*x['kept_docs']/max(x['raw_docs'],1):.1f}%", x.get("after_cap_docs", x["kept_docs"]), top])
        table(["source", "raw docs", "after clean/filter", "pass rate", "after token cap", "top reject reasons"], rows)
        for lang in ("ur", "en"):
            f = s.get(f"{lang}_final")
            if f and f.get("train_tokens_per_source"):
                md(f"Final **{lang}** training stream - tokens per source: " + ", ".join(f"`{k}` {v/1e6:.2f}M ({100*f['train_token_share_per_source'][k]:.0f}%)" for k, v in f["train_tokens_per_source"].items()) + ".")
                md()
        for src, b in (s.get("boilerplate") or {}).items():
            md(f"Boilerplate removal (`{src}`): " + "; ".join(f"{g}: {v['boilerplate_lines']} distinct lines / {v['removed_line_occurrences']} occurrences" for g, v in b.items()) + ".")
            md()
        rows = []
        for lang in ("ur", "en"):
            d, c, f = s.get(f"{lang}_dedup"), s.get(f"{lang}_decontam"), s.get(f"{lang}_final")
            if d and f:
                rows.append([lang, d["in"], d["exact_dup"], d["near_dup"], c["removed"], f["train"]["docs"], f"{f['train_tokens']/1e6:.2f}M", f["train"].get("avg_words", "")])
        table(["lang", "docs in", "exact dup", "near dup", "decontaminated", "train docs", "train tokens", "avg words/doc"], rows)
        md(f"Tokenizer fertility (Qwen2.5): Urdu **{s.get('ur_fertility_tokens_per_word')}** tokens/word vs English **{s.get('en_fertility_tokens_per_word')}**.")
        md()
        if "val_sets" in s:
            table(["validation set", "docs", "tokens", "1024-blocks"], [[k, v["docs"], v["tokens"], v["blocks"]] for k, v in s["val_sets"].items()])
    p = DATA / "sft" / "stats.json"
    if p.exists():
        s = read_json(p)
        md("### 1.2 SFT mixture")
        table(["source", "raw", "kept", "dropped (reason:count)"],
              [[k, v.get("raw", "-"), v.get("kept", "-"), ", ".join(f"{a}:{b}" for a, b in v.items() if a not in ("raw", "kept"))] for k, v in s["funnel"].items()])
        tr = s["train"]
        md(f"Train examples: **{tr['n']}**; by prompt language {tr['by_prompt_lang']}; by task {tr['by_task']}; validation {s['val']['n']}.")
        md()


# ============================================================ 2. CPT training curves
def cpt_runs():
    runs = {}
    for d in sorted(glob.glob(str(RUNS / "cpt" / "*"))):
        n = Path(d).name
        if (Path(d) / "train_info.json").exists():
            info = read_json(Path(d) / "train_info.json")
            logs = read_json(Path(d) / "log_history.json") if (Path(d) / "log_history.json").exists() else []
            runs[n] = {"info": info, "logs": logs, "share": info["cfg"]["urdu_share"], "method": info["cfg"]["method"]}
    return runs


def curves(runs):
    if not runs:
        return
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for n, r in sorted(runs.items(), key=lambda kv: kv[1]["share"]):
        L = r["logs"]
        tr = [(x["step"], x["loss"]) for x in L if "loss" in x]
        ur_by_step: dict[int, list[float]] = {}
        en_by_step: dict[int, list[float]] = {}
        for x in L:
            st = x.get("step")
            if st is None:
                continue
            uv = [v for k, v in x.items() if re.fullmatch(r"eval_val_ur_.*_loss", k)]
            ev = [v for k, v in x.items() if re.fullmatch(r"eval_val_en_.*_loss", k)]
            if uv:
                ur_by_step.setdefault(st, []).extend(uv)
            if ev:
                en_by_step.setdefault(st, []).extend(ev)
        ur = sorted((st, float(np.mean(vs))) for st, vs in ur_by_step.items())
        en = sorted((st, float(np.mean(vs))) for st, vs in en_by_step.items())
        lab = f"{n} (Urdu {int(100*r['share'])}%)"
        if tr: ax[0].plot(*zip(*tr), label=lab, lw=1.2)
        if ur: ax[1].plot(*zip(*ur), marker="o", ms=3.5, label=lab)
        if en: ax[2].plot(*zip(*en), marker="o", ms=3.5, label=lab)
    for a, t in zip(ax, ["training loss (mixed batch)", "validation loss - Urdu (mean held-out)", "validation loss - English (mean replay val)"]):
        a.set_title(t); a.set_xlabel("optimiser step"); a.set_ylabel("cross-entropy (nats/token)"); a.grid(alpha=.3)
    ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(FIG / "cpt_curves.png", dpi=160); plt.close()


# ============================================================ 3. perplexity
def paired_rel_change(npz_m, npz_b, keys, n=2000, seed=0):
    """Relative change (%) in total NLL of model vs base over the given sets, bootstrap over blocks (paired).
    Returns None when the two models used different tokenisations (block counts differ) - use BPB instead."""
    if any(k in npz_m and k in npz_b and npz_m[k].shape != npz_b[k].shape for k in keys):
        return None
    a = np.concatenate([npz_m[k] for k in keys if k in npz_m and k in npz_b])
    b = np.concatenate([npz_b[k] for k in keys if k in npz_m and k in npz_b])
    rng = np.random.RandomState(seed)
    idx = [rng.randint(0, len(a), len(a)) for _ in range(n)]
    ch = np.array([100 * (a[i].sum() - b[i].sum()) / b[i].sum() for i in idx])
    return 100 * (a.sum() - b.sum()) / b.sum(), np.percentile(ch, 2.5), np.percentile(ch, 97.5)


def ppl_section(runs):
    ppl = load_json_glob(str(R / "ppl" / "*.json"))
    if not ppl:
        return None
    md("## 2. Perplexity / bits-per-byte (held-out)")
    sets = sorted({k for v in ppl.values() for k in v["sets"] if not k.startswith("AGG")})
    order = sorted(ppl, key=lambda n: (0 if n == "base" else 1, runs.get(n, {}).get("share", 9), n))
    table(["model"] + [f"{s}<br>PPL / BPB" for s in sets], [[n] + [f"{ppl[n]['sets'][s]['ppl']:.2f} / {ppl[n]['sets'][s]['bpb']:.3f}" if s in ppl[n]["sets"] else "-" for s in sets] for n in order])
    aggs = ["AGG_ur_val", "AGG_ur_ood", "AGG_en_val", "AGG_en_ood"]
    table(["model"] + [a.replace("AGG_", "") + " PPL / BPB" for a in aggs],
          [[n] + [f"{ppl[n]['sets'][a]['ppl']:.2f} / {ppl[n]['sets'][a]['bpb']:.3f}" if a in ppl[n]["sets"] else "-" for a in aggs] for n in order])
    # paired bootstrap vs base
    if "base" in ppl and (R / "ppl" / "base.npz").exists():
        nb = np.load(R / "ppl" / "base.npz")
        rows = []
        for n in order:
            if n == "base" or not (R / "ppl" / f"{n}.npz").exists():
                continue
            nm = np.load(R / "ppl" / f"{n}.npz")
            row = [n]
            for lab, pre in (("Urdu val", "val_ur"), ("Urdu OOD", "ood_ur"), ("English val", "val_en"), ("English OOD", "ood_en")):
                keys = [k for k in nm.files if k.startswith(pre)]
                if not keys:
                    row.append("-")
                    continue
                pr = None if n.startswith(("cpt_ext", "ext_init")) else paired_rel_change(nm, nb, keys)  # other tokenizer -> BPB only
                if pr is not None:
                    row.append("{:+.1f}% [{:+.1f}, {:+.1f}]".format(*pr))
                else:  # different tokenizer -> compare tokenizer-independent bits-per-byte (no paired CI possible)
                    agg = "AGG_" + {"val_ur": "ur_val", "ood_ur": "ur_ood", "val_en": "en_val", "ood_en": "en_ood"}[pre]
                    a_, b_ = ppl[n]["sets"].get(agg), ppl["base"]["sets"].get(agg)
                    row.append("{:+.1f}% (BPB, no CI)".format(100 * (a_["bpb"] / b_["bpb"] - 1)) if a_ and b_ else "-")
            rows.append(row)
        md("**Relative change in held-out NLL vs the untouched base model** (negative = better; paired bootstrap 95 % CI over blocks):")
        md()
        table(["model", "Urdu val", "Urdu OOD (Belebele/FLORES)", "English val", "English OOD"], rows)

    ext_section(ppl, runs)

    # Q1 figure
    arms = [(runs[n]["share"], n) for n in ppl if n in runs and runs[n]["method"] == "full" and not n.startswith("cpt_ext")]
    arms.sort()
    if arms and "base" in ppl:
        fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
        for a, (key, ttl) in zip(ax, [("AGG_ur_val", "Urdu val BPB"), ("AGG_ur_ood", "Urdu OOD BPB"), ("AGG_en_val", "English val BPB")]):
            if key not in ppl["base"]["sets"]:
                continue
            xs = [s * 100 for s, _ in arms if key in ppl[_]["sets"]]
            ys = [ppl[n]["sets"][key]["bpb"] for s, n in arms if key in ppl[n]["sets"]]
            a.plot(xs, ys, "o-", label="CPT arms")
            a.axhline(ppl["base"]["sets"][key]["bpb"], color="r", ls="--", label="base (no CPT)")
            a.axvspan(70, 80, color="g", alpha=.12, label="assignment range (20-30% EN)")
            a.set_xlabel("Urdu share of CPT tokens (%)"); a.set_ylabel("bits per byte (lower = better)"); a.set_title(ttl); a.grid(alpha=.3)
        ax[0].legend(fontsize=7)
        plt.tight_layout(); plt.savefig(FIG / "q1_urdu_share.png", dpi=160); plt.close()
    return ppl


def ext_section(ppl, runs):
    """Vocabulary-extension ablation: vanilla Qwen tokenizer vs Qwen + Assignment-1 Urdu merges (tokenizer-independent BPB)."""
    names = [n for n in ("base", "ext_init") if n in ppl] + [n for n in ppl if n.startswith("cpt_ext")]
    if len(names) < 2 or "ext_init" not in ppl and not any(n.startswith("cpt_ext") for n in ppl):
        return
    sel = R / "selected_arm.json"
    vanilla = read_json(sel)["arm"] if sel.exists() else None
    if vanilla and vanilla in ppl:
        names.insert(1, vanilla)
    md("### 2.1 Vocabulary-extension ablation (Assignment-1 BPE merges grafted onto Qwen's tokenizer)")
    rep = ROOT / "runs" / "qwen_urdu_ext" / "extension_report.json"
    if rep.exists():
        e = read_json(rep)
        f0, f1 = e["fertility_belebele_urdu"]["original"], e["fertility_belebele_urdu"]["extended"]
        md(f"Parallel-text fertility (Belebele/FLORES, Urdu): **{f0['tokens_per_word']:.2f} -> {f1['tokens_per_word']:.2f} tokens/word** "
           f"({100*e['token_reduction_urdu']:.0f} % fewer tokens), {f0['chars_per_token']:.2f} -> {f1['chars_per_token']:.2f} chars/token; "
           f"{e['extension']['new_tokens']:,} new tokens from {e['extension']['merge_rules_added']:,} merge rules; English/code tokenisation verified unchanged.")
        md()
    rows = []
    for n in names:
        sets = ppl[n]["sets"]
        g = lambda k: f"{sets[k]['bpb']:.3f}" if k in sets else "-"  # noqa: E731
        info = runs.get(n, {}).get("info", {})
        rows.append([n, g("AGG_ur_val"), g("AGG_ur_ood"), g("AGG_en_val"), g("AGG_en_ood"),
                     f"{info['train_tokens']/1e6:.1f}M" if info else "-", info.get("tokens_per_second", "-"),
                     f"{info['wall_seconds']/3600:.2f}" if info else "-"])
    table(["model", "Urdu val BPB", "Urdu OOD BPB", "English val BPB", "English OOD BPB", "train tokens", "tok/s", "wall h"], rows)
    md("*Bits-per-byte is tokenizer-independent; `ext_init` = extended model before any training (embedding-initialisation quality). "
       "The extended arm is data-matched: it reads the same text as the vanilla arm with fewer tokens (see `01b_retokenize.py`).*")
    md()


def select_arm(ppl, runs):
    """Pre-registered rule: among arms with 20-30 % English (Urdu share 0.70-0.80) pick the lowest Urdu-val BPB whose English-val BPB
    regresses by <= 3 % relative to base; fall back to smallest English regression."""
    if not ppl or "base" not in ppl:
        return None
    b = ppl["base"]["sets"]
    cands = []
    for n, r in runs.items():
        if n in ppl and not n.startswith("cpt_ext") and 0.70 - 1e-9 <= r["share"] <= 0.80 + 1e-9 and r["method"] == "full" and "AGG_ur_val" in ppl[n]["sets"] and "AGG_en_val" in ppl[n]["sets"]:
            ur, en = ppl[n]["sets"]["AGG_ur_val"]["bpb"], ppl[n]["sets"]["AGG_en_val"]["bpb"]
            cands.append((n, ur, 100 * (en / b["AGG_en_val"]["bpb"] - 1)))
    if not cands:
        return None
    ok = [c for c in cands if c[2] <= 3.0]
    best = min(ok, key=lambda c: c[1]) if ok else min(cands, key=lambda c: c[2])
    sel = {"arm": best[0], "ur_val_bpb": best[1], "en_val_bpb_regression_pct": best[2], "rule": "min Urdu-val BPB s.t. English-val BPB regression <= 3 % among 70-80 % Urdu arms", "candidates": cands}
    write_json(R / "selected_arm.json", sel)
    md(f"**Selected CPT arm: `{best[0]}`** ({sel['rule']}).")
    md()
    return sel


# ============================================================ 4. benchmarks
def bench_section():
    b = load_json_glob(str(R / "bench" / "*.json"))
    if not b:
        return
    md("## 3. Downstream benchmarks (0-shot, log-likelihood; accuracy %, ± stderr)")
    tasks = sorted({t for v in b.values() for t in v["results"]})
    main = [t for t in tasks if "alias" not in t and not re.search(r"^(mmlu_|include_base_44_urdu_|arc_.*_)", t)] or tasks
    def cell(v, t):
        r = v["results"].get(t)
        if not r: return "-"
        k = "acc_norm,none" if "acc_norm,none" in r and t in ("hellaswag", "arc_challenge") else "acc,none"
        se = r.get(k.replace(",none", "_stderr,none"))
        return f"{100*r[k]:.1f}" + (f" ± {100*se:.1f}" if se else "")
    table(["model"] + main, [[n] + [cell(b[n], t) for t in main] for n in sorted(b)])


# ============================================================ 5. SFT + judge
def sft_section():
    runs = {}
    for d in sorted(glob.glob(str(RUNS / "sft" / "*"))):
        n = Path(d).name
        if (Path(d) / "log_history.json").exists():
            runs[n] = read_json(Path(d) / "log_history.json")
    if runs:
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        for n, L in runs.items():
            tr = [(x["step"], x["loss"]) for x in L if "loss" in x]
            ev = [(x["step"], x["eval_loss"]) for x in L if "eval_loss" in x]
            if tr: ax[0].plot(*zip(*tr), label=n, lw=1)
            if ev: ax[1].plot(*zip(*ev), marker="o", ms=3, label=n)
        ax[0].set_title("SFT training loss (assistant tokens)"); ax[1].set_title("SFT validation loss")
        for a in ax: a.set_xlabel("step"); a.grid(alpha=.3)
        ax[0].legend(fontsize=7)
        plt.tight_layout(); plt.savefig(FIG / "sft_curves.png", dpi=160); plt.close()
    p = R / "judge" / "summary.json"
    if not p.exists():
        return
    s = read_json(p)
    md(f"## 4. LLM-as-a-Judge (judge: {s['judge']['provider']}/{s['judge']['model']}; 60 prompts)")
    md("### 4.1 Absolute rubric scores (mean [95 % bootstrap CI over prompts])")
    models = list(s["absolute"])
    table(["model", "overall (1-10)", "correctness", "fluency", "instr. following", "language consistency"],
          [[m] + [ci(s["absolute"][m]["all"][d]) for d in ("overall", "correctness", "fluency", "instruction_following", "language_consistency")] for m in models])
    cells = ["task=qa", "task=summarization", "task=translation", "lang=ur", "lang=en"]
    table(["model (overall 1-10)"] + cells, [[m] + [ci(s["absolute"][m][c]["overall"]) if s["absolute"][m].get(c) else "-" for c in cells] for m in models])
    if s["pairwise"]:
        md("### 4.2 Pairwise preference (both answer orders; 0.5 = parity; score of the first model)")
        table(["pair (A:B)", "score_A [95 % CI]", "W/T/L", "order consistency", "QA", "summ.", "transl.", "Urdu", "English"],
              [[k, ci(v["score_A"], 3), f"{v['wins']}/{v['ties']}/{v['losses']}", f"{v['order_consistency']:.2f}"] +
               [fmt(v[c][0], 2) for c in ("task=qa", "task=summarization", "task=translation", "lang=ur", "lang=en")] for k, v in s["pairwise"].items()])
    md("### 4.3 Judge-free metrics")
    table(["model", "lang adherence", "foreign-script frac.", "4-gram repetition", "hit max-len", "chrF++ (transl.+summ.)", "words"],
          [[m, fmt(v["all"]["lang_adherence"], 3), fmt(v["all"]["foreign_script_frac"], 3), fmt(v["all"]["repetition_4gram"], 3),
            fmt(v["all"]["hit_max"], 3), fmt(v["all"].get("chrf"), 1), fmt(v["all"]["n_words"], 0)] for m, v in s["free_metrics"].items()])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.8 / max(len(models), 1)
    for i, m in enumerate(models):
        ys = [s["absolute"][m][c]["overall"][0] if s["absolute"][m].get(c) else 0 for c in cells]
        err = [[(s["absolute"][m][c]["overall"][0] - s["absolute"][m][c]["overall"][1]) if s["absolute"][m].get(c) else 0 for c in cells],
               [(s["absolute"][m][c]["overall"][2] - s["absolute"][m][c]["overall"][0]) if s["absolute"][m].get(c) else 0 for c in cells]]
        ax.bar(np.arange(len(cells)) + i * w, ys, w, yerr=err, capsize=2, label=m)
    ax.set_xticks(np.arange(len(cells)) + 0.4 - w / 2); ax.set_xticklabels(cells); ax.set_ylabel("judge overall (1-10)"); ax.legend(fontsize=7); ax.grid(axis="y", alpha=.3)
    plt.tight_layout(); plt.savefig(FIG / "judge_overall.png", dpi=160); plt.close()


def main():
    md("# Auto-generated results tables")
    md()
    data_section()
    runs = cpt_runs()
    curves(runs)
    if runs:
        md("## 1.3 CPT runs")
        table(["run", "Urdu share", "method", "tokens", "steps", "tok/s", "peak GPU GB", "wall h"],
              [[n, r["share"], r["method"], f"{r['info']['train_tokens']/1e6:.1f}M", r["info"]["optimiser_steps"] if "optimiser_steps" in r["info"] else r["info"].get("optimizer_steps"),
                r["info"]["tokens_per_second"], r["info"]["peak_gpu_mem_gb"], f"{r['info']['wall_seconds']/3600:.2f}"] for n, r in sorted(runs.items(), key=lambda kv: kv[1]["share"])])
    ppl = ppl_section(runs)
    select_arm(ppl, runs)
    bench_section()
    sft_section()
    (R / "report_tables.md").write_text("\n".join(MD), encoding="utf-8")
    print("wrote", R / "report_tables.md", "and figures in", FIG)


if __name__ == "__main__":
    main()
