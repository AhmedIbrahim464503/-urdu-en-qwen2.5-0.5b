# Project Plan — Bilingual (Urdu–English) Qwen2.5-0.5B via CPT + SFT

*Everything below was checked against the assignment PDF, the real datasets (sizes, schemas, licences verified through the Hugging Face API) and the installed library versions. Items that are estimates are marked **(est.)** — the pipeline logs the real numbers.*

## 0. What the grader will look at → where it lives

| Assignment requirement | Implementation | Evidence produced |
|---|---|---|
| Clean / dedup / normalise Urdu corpus (HTML, noisy chars, malformed Unicode) | `urdu_llm/text_clean.py`, `dedup.py`, `scripts/01_prepare_cpt_data.py` | cleaning funnel table, reject reasons, dedup counts (`data/cpt/stats.json`) |
| 20–30 % English replay buffer (FineWeb / Wikipedia) | FineWeb-Edu + Wikipedia-en; arms at 70 % / 80 % Urdu tokens | `results/…` Q1 sweep |
| Bilingual SFT dataset | `scripts/02_prepare_sft_data.py` (9 sources, language-consistency filter) | `data/sft/stats.json` |
| CPT with next-token prediction, loss curves | `scripts/03_train_cpt.py` (full FT default, LoRA option) | `results/figures/cpt_curves.png` |
| SFT with ChatML, turn taking, language consistency | `scripts/04_train_sft.py` (TRL, assistant-only loss) | SFT curves, language-adherence metric |
| Benchmark vs base **and** Qwen2.5-0.5B-Instruct | `05–08` scripts | tables in `results/report_tables.md` |
| PPL on held-out Urdu before/after CPT | `scripts/05_eval_ppl.py` (PPL **and** bits-per-byte, paired bootstrap) | Table 2 of report |
| LLM-as-a-Judge, ≥ 50 bilingual prompts (QA / summ. / translation) | `eval_data/judge_prompts.jsonl` (60) + `scripts/08_judge.py` | rubric scores, pairwise win-rate with CI |
| "Three dimensions" (3rd is missing in the PDF) | `scripts/06_eval_benchmarks.py` — Urdu + English benchmarks, plus judge-free metrics (chrF++, language adherence) | benchmark table |
| Q1: Urdu proportion vs English | 5-arm sweep (50/70/80/90/100 % Urdu), identical budget, nested data | `q1_urdu_share.png` |
| Q2: CPT→SFT vs direct SFT | `sft_direct` vs `sft_from_<arm>`, same data/HP/seed (+ 2nd seed) | pairwise judge + benchmarks |
| Repo / HF weights / 4–6 page report / live demo | this repo, `scripts/09_push_to_hub.py`, `report/report_template.md`, `app/demo.py` | links |

## 1. Research findings that shaped the design

1. **Qwen's tokenizer is expensive for Urdu: 3.15 tokens/word on parallel Belebele/FLORES passages (English 1.26), 1.5 chars/token.** Consequences: (a) Urdu is ≈ 2.5–3× costlier per word to train on and fits less context; (b) token-level perplexity is *not* comparable across tokenizers, so we report **bits-per-byte** next to PPL; (c) the semester brief asks CPT to expand *vocabulary representation* using the Assignment-1 corpus, and Assignment 1 produced a 50 k Urdu byte-level BPE (1.16 tokens/word). **We graft its merges onto Qwen's tokenizer** (`scripts/03a_extend_vocab.py`, `urdu_llm/vocab_ext.py`) as a controlled ablation arm. Measured, offline, on real data: appending the first 24 k merges *after* Qwen's own merges gives **1.25 tokens/word (−60 % Urdu tokens)** with English/code/special tokens verified byte-identical; all 49.7 k merges give 1.20. Inserting them at the *front* instead was tested and rejected (1.90 at 8 k merges and non-monotonic — rare rules steal pairs from better Qwen merges). New embedding rows start as the mean of their original sub-token embeddings.
2. **The Assignment-1 corpus is large but lopsided** (inspected in `d:/Downloads/llm_assignment`): 22,854 cleaned documents / 717 MB / 98.9 M words, but **95 % of the bytes are UFAL, which is not documents at all** — 5.46 M shuffled, unrelated, pre-tokenised sentences (`ہے ۔`) that Assignment 1 glued into 5,465 pseudo-documents (fine for tokenizer training, poor for next-token prediction). The real, coherent self-scraped part is Wikipedia (16 k articles, raw **wikitext**: `{{infobox}}`, `[[links]]`, `<ref>` in 70 % of them) + 2.4 k news articles (ARY/BBC/Express/Jang/Dawn, with site-navigation boilerplate). We therefore start from the **raw** Assignment-1 data (`scripts/00_import_assignment1.py`), add wikitext stripping, per-site boilerplate removal, punctuation de-tokenisation and Latin-line filtering, cap UFAL at 5 M tokens, and exclude it from validation. Measured on the real files: 83 % of Wikipedia and 98 % of news survive cleaning; the cleaned corpus is 6.1 M (Wikipedia) + 2.3 M (news) + 5.2 M (UFAL) = **13.6 M Qwen tokens**, so FineWeb-2 (4.86 M Urdu documents available, ≈ 1,650 tokens each, 98.6 % pass rate) supplies the remaining ≈ 14 M tokens a 25 M-token arm needs. Assignment-1 data ≈ 50 % of the Urdu stream (exact shares are written to `data/cpt/stats.json`).
3. **FineWeb-2 contains `ur.wikipedia.org` pages (5.6 % of the sample).** If Urdu Wikipedia were used as a validation set this would leak. We drop Wikipedia URLs from the FineWeb-2 stream and split validation by *group* (web domain / article id).
4. **Forgetting.** Continued pre-training on a new language degrades the old ones, replay helps, and LoRA forgets less *but also learns less* (Biderman et al. 2024); Gupta et al. 2023 / Ibrahim et al. 2024 show re-warming + cosine decay and replay are the key levers. Adding adapters to the new-language setting still forgets noticeably (arXiv:2509.11414). → default **full fine-tuning** (0.5B fits a 16 GB T4 with fp32 master weights), small LR (3e-5), 3 % warm-up, cosine to 10 %, replay 20–30 %, and a LoRA arm as an ablation.
5. **Instruction data for Urdu**: `large-traversaal/urdu-instruct` (52.8 k, CC-BY-SA-4.0, instruction/output/category incl. translation), `CohereLabs/aya_dataset` (654 human-written Urdu + 3,944 English, Apache-2.0), `saillab/alpaca_urdu_taco` (62 k **machine-translated** Alpaca; its `output` field is a messy mix "Instruction in English … Response in English … Response in Urdu: …", so we parse out the Urdu response and drop code answers), XL-Sum (BBC summaries; script-based dataset, so read from its auto-converted parquet), OPUS-100 en-ur (noisy → filtered by length ratio, script, no digits/URLs). English: Alpaca-cleaned, Dolly-15k, Aya-en.
6. **Evaluation tasks that actually exist in lm-eval-harness 0.4.13 for Urdu**: `belebele_urd_Arab`, `xnli_ur`, `global_piqa_parallel_cloze_urd_arab` (parallel to `…_eng_latn` → same questions in both languages, ideal for measuring Urdu gain vs English loss), `include_base_44_urdu`. A 0.5B model is near chance on several of them, so perplexity/BPB, chrF++ and the judge carry most of the signal; we report standard errors and say so.
7. **LLM-as-a-judge is only credible with controls** (Zheng et al. 2023): both answer orders (position bias), reference-guided scoring, rubric anchors, temperature 0, JSON output, bootstrap CIs over prompts, and a **human audit sheet** (30 items) to report agreement.

## 2. Key design decisions (and rejected alternatives)

| Decision | Why | Rejected |
|---|---|---|
| Vanilla Qwen tokenizer for the main sweep **plus** one vocabulary-extended arm | The sweep stays comparable with base/Instruct; the extension (Assignment-1 merges, back-inserted) is a clean tokenizer-only ablation, data-matched, compared in BPB | extension for every arm (5× the compute); front-insertion of merges (measured worse) |
| Start from Assignment-1 **raw** data, own cleaning, UFAL down-weighted | The brief says to clean the raw corpus; UFAL is shuffled sentences | using `corpus/train.txt` (no provenance, 95 % UFAL) |
| Full FT for CPT, fp32 master weights + autocast | Learning a language needs capacity; pure-bf16 AdamW drops small updates | LoRA-only (kept as ablation) |
| Nested arms with fixed total tokens | Arms differ **only** in Urdu share → clean answer to Q1 | Fixed Urdu tokens (confounds total compute) |
| Group-level validation split + OOD sets (Belebele/FLORES) | Prevents domain/template leakage; OOD shows generalisation, not memorisation | random doc split |
| 8/13-gram decontamination vs Belebele + judge prompts | Evaluation integrity | none |
| TRL `SFTTrainer`, prompt/completion format | Loss only on assistant tokens; standard library per spec | custom loop |
| Same system prompt for every model at eval | Fair; isolates the weights, not prompt luck | model-specific prompts |
| Greedy decoding + repetition_penalty 1.1 for all | Small models loop in Urdu otherwise; deterministic & reproducible | sampling |
| Pre-registered selection rule for the final arm (min Urdu-val BPB s.t. English BPB regression ≤ 3 %, among 70–80 % Urdu arms) | No test-set picking; satisfies the 20–30 % English requirement | picking by judge score |

## 3. Experiment matrix

**CPT (Q1)** — total_tokens identical per arm (`lite` 10 M / `standard` 25 M / `full` 80 M), seed 42:

| arm | Urdu / English | purpose |
|---|---|---|
| `cpt_u50` | 50 / 50 | below the assignment range: how much does extra replay buy? |
| `cpt_u70` | 70 / 30 | assignment-compliant |
| `cpt_u80` | 80 / 20 | assignment-compliant |
| `cpt_u90` | 90 / 10 | beyond range: forgetting appears? |
| `cpt_u100` | 100 / 0 | control: worst-case forgetting |
| (optional) `cpt_u80_lora` | 80 / 20 | LoRA vs full FT ablation (`--method lora`) |
| `cpt_ext_u80` | 80 % Urdu *text* (data-matched) | **vocabulary-extension ablation**: same documents as `cpt_u80`, Qwen + 24 k Assignment-1 merges; ≈ 0.57× the tokens, so ≈ 0.57× the compute. Compared on BPB (+ `ext_init` = before any training) |

Metrics per arm: Urdu val / OOD BPB+PPL, English val / OOD BPB+PPL (paired bootstrap vs base), English benchmarks (HellaSwag, ARC-e/c, MMLU, PIQA-en, Belebele-en), Urdu benchmarks (Belebele-ur, XNLI-ur, PIQA-ur, INCLUDE-ur).

**SFT (Q2)** — identical data/hyper-parameters/seed(s); only `init_model` differs:
`sft_direct` (Qwen2.5-0.5B → SFT) vs `sft_from_<selected arm>` (CPT → SFT). Systems judged: `base`, `qwen_instruct`, `sft_direct`, `sft_from_<arm>` (+ CPT-only for failure analysis).
Statistics: paired bootstrap over the 60 prompts; pairwise score = mean over both answer orders; seeds 42 & 43 reported separately.

**Hypotheses stated before running** (so the report cannot cherry-pick):
H1: Urdu BPB improves monotonically with Urdu share but English BPB/benchmarks degrade, with 100 % Urdu clearly worst; the 70–80 % arms keep English within ≈ 3 %.
H2: CPT→SFT beats direct SFT on Urdu prompts (fluency, language consistency) and is ≈ equal on English; the gap is larger for summarisation/translation than for short factual QA.
Either could fail — a null result with CIs is a valid, reportable finding.

## 4. Compute plan (free GPU) and timeline

This machine has an NVIDIA Quadro P620 (4 GB) and CPU-only PyTorch, so **training runs on Kaggle (T4×2 / P100, 30 GPU-h/week) or Colab**; the code was smoke-tested locally on CPU. Throughput **(est.)** 3–5 k tokens/s on a T4 for full FT with gradient checkpointing (logged exactly in `train_info.json`):

| tier | tokens / arm | CPT time, 5 arms (est., T4) | use |
|---|---|---|---|
| `lite` | 10 M | ≈ 3–4 h | dry run of the whole pipeline, safe fallback |
| `standard` | 25 M | ≈ 8–11 h | **recommended deliverable** |
| `full` | 80 M | ≈ 25–35 h (or ~6 h on A100) | only with spare quota |

Plus SFT (≈ 1–2 h per run (est.), 2 systems × 2 seeds), perplexity/benchmark evals (≈ 1–1.5 h total), generations (minutes), judge (≈ 3,000 API calls (est.)).
Suggested split over 3–4 Kaggle sessions: (1) data + tokenizer study + `lite` dry run; (2) CPT arms 0.7/0.8; (3) CPT arms 0.5/0.9/1.0; (4) SFT ×2 + evals; (5) judge + report on the laptop.

## 5. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Session dies mid-run | Every stage idempotent; Trainer checkpoints every 100 steps; re-run the same command |
| OOM on T4 | `per_device_batch_size` 8→4→2 (gradient-accumulation is derived automatically); gradient checkpointing is on |
| fp16 instability on T4 | fp32 master weights + GradScaler; LR 3e-5; clip 1.0; if loss spikes use `--set precision=bf16` on L4/A100 |
| Assignment-1 corpus is small / dirty | Reported as its own source; public data supplements; cleaning funnel shows the effect |
| Judge cannot read Urdu well / API cost | Reference-guided scoring, human audit sheet, any OpenAI-compatible endpoint works (`--provider openai --base_url …`) |
| Urdu benchmarks at chance | Say so; lean on BPB, chrF++, judge; report stderr |
| Licences | XL-Sum is CC-BY-NC-SA and `alpaca_urdu_taco` research-only → academic use; weights card states this |
| Model "wins" only by luck (60 prompts) | CIs, two seeds, order-consistency, human audit; conclusions worded to the evidence |

## 6. What the team must supply / decide

1. **Assignment-1 corpus: received** (`d:/Downloads/llm_assignment`). `python scripts/00_import_assignment1.py --src D:/Downloads/llm_assignment` writes a 132 MB bundle to `data/assignment1/` (zip it, ≈ 40 MB, and upload as a *private* Kaggle dataset; **do not publish it** — UFAL is CC BY-NC-SA and the news text is scraped under 'academic use'). Check with your group that the Assignment-1 members are fine with the reuse; the model card states the non-commercial restriction.
2. **A GPU session** (Kaggle/Colab) and a **Hugging Face write token** (`HF_TOKEN`).
3. **A judge API key** (`ANTHROPIC_API_KEY`, or `JUDGE_API_KEY` for an OpenAI-compatible endpoint). Without a key, run everything except `judge` and the report still has PPL, benchmarks, chrF++, language adherence.
4. **Ask the instructor**: (a) what is the missing *third* evaluation dimension (we cover it with benchmarks); (b) the missing research question 3; (c) group size/deadline/rubric; (d) whether the Assignment-1 corpus may be redistributed (affects whether `data/` can be public).
5. 30 minutes of human labelling of `results/judge/human_audit_sheet.csv` (split across group members) to validate the judge.
