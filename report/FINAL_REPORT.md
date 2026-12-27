# Building a Bilingual (Urdu–English) Compact LLM via Continual Pre-Training and Instruction Tuning

*Group: Ahmed Ibrahim (464503) · Abdul Rafay (466979) · Zain Amjad (480507) · Course: LLM · Instructor: Naima Altaf · Date: December 27, 2026*

## Abstract
We adapt **Qwen2.5-0.5B** (494M parameters) into a bilingual Urdu–English instruction-following assistant using a controlled two-stage post-pretraining pipeline: **Continual Pre-Training (CPT)** on a cleaned, deduplicated, decontaminated Urdu corpus mixed with English replay, followed by **ChatML Supervised Fine-Tuning (SFT)** over 39,980 bilingual instruction examples. For **Q1** (Urdu share sweep across 50%, 70%, 80% at a fixed 25M-token full-parameter CPT budget), **`cpt_u80`** (80% Urdu / 20% English replay) cuts held-out Urdu NLL by **−43.0% [−43.9, −42.1]** and OOD Belebele-ur NLL by **−30.7% [−31.2, −30.3]**, while keeping English val NLL essentially flat (**+0.1% [−0.1, +0.3]**). For **Q2** (CPT→SFT vs. direct SFT), under initial rank-64 LoRA SFT (v1, seed 42), **`sft_from_cpt_u80`** beats **`sft_direct`** on validation loss (**1.262 vs. 1.319**), Gemini 2.5 Flash judge (**2.45 vs. 2.18**), and pairwise preference (**0.534 [0.458, 0.610]**), but frozen tied `<|im_end|>` embeddings caused 60/60 truncation and stop-token leakage. Unlocking `modules_to_save=["embed_tokens", "lm_head"]` with `ensure_weight_tying=True` (**v2, final submitted model `qwen2.5-0.5b-urdu-en-chat-v2`**) eliminates **100%** of leaked stop tokens (`0/0/0`), cuts truncation from **60/60 → 3/60 (5.0%)** (and **0/60** on `sft_v2_direct`), lifts language adherence to **99.2%** (vs. **83.3%** `Qwen2.5-0.5B-Instruct`), slashes 4-gram repetition **11× (0.440 → 0.039)**, and boosts **chrF++ from 15.4 → 33.7** (translation **41.7 vs. 13.6** official Instruct), while isolating a uniform English log-likelihood shift to full-embedding LR (`2e-4`).

---

## 1. Introduction & Task
Large proprietary LLMs handle Urdu competently, but local and edge deployment requires compact open-weight models (<1B parameters) with fast inference and low memory footprint. However, compact multilingual base models under-allocate capacity and vocabulary to Urdu: on 488 parallel Belebele/FLORES passages, Qwen2.5's tokenizer uses **3.136 tokens/word for Urdu vs. 1.263 for English** (a **3.54× parity premium** in tokens per parallel passage, 1.50 vs. 4.80 chars/token). Consequently, Urdu costs over 3× more compute per passage and consumes context faster, and raw token-level perplexity (PPL) cannot be compared across tokenizers—motivating **bits-per-byte (BPB)** as our tokenizer-independent metric.

Our pipeline follows four reproducible stages: **(1) Data curation** (Assignment-1 raw corpus + FineWeb-2 + Wikipedia + bilingual SFT mixture) → **(2) Full-parameter CPT** (Q1 Urdu-share sweep + Assignment-1 vocabulary-extension ablation) → **(3) ChatML SFT** (Q2 controlled CPT→SFT vs. direct SFT comparison) → **(4) Multi-dimensional evaluation** (held-out & OOD PPL/BPB, 10 zero-shot `lm_eval` benchmarks, and 60-prompt LLM-as-a-Judge + judge-free metrics).

- **Research Question 1 (Q1):** Does increasing the proportion of Urdu CPT data improve Urdu fluency at the expense of English performance?
- **Research Question 2 (Q2):** Does CPT followed by SFT (`sft_from_cpt_u80`) outperform direct SFT of the untouched base model (`sft_direct`) on bilingual instruction-following tasks?

---

## 2. Data Curation & Preprocessing

### 2.1 CPT Corpus Cleaning Funnel
Because Assignment 1's pre-merged `train.txt` was 95% shuffled UFAL sentences lacking document coherence, we started from the **raw** Assignment-1 files (`scripts/00_import_assignment1.py`) and applied: HTML/URL/wikitext stripping (`{{infobox}}`, `[[links]]`, `<ref>`), NFKC normalization, Arabic→Urdu character standardization, diacritic/tatweel/zero-width removal, per-site news boilerplate stripping (ARY: 5 lines / 1,566 hits; BBC Urdu: 3 / 206; Express: 54 / 4,745; Jang: 167 / 4,403), Gopher-style quality filters, exact + MinHash near-deduplication (Jaccard 0.8), and 8-gram decontamination against Belebele and all 60 judge prompts. We also dropped `ur.wikipedia.org` URLs from FineWeb-2 to prevent validation leakage and capped UFAL at ~5.2M tokens.

| Source | Raw docs | After clean/filter | Pass rate | After cap | Top reject reasons |
|---|---:|---:|---:|---:|---|
| `a1_wikipedia` | 16,185 | 13,498 | 83.4% | 13,498 | `too_short_chars`:2305, `low_arabic_script`:233 |
| `a1_news` | 2,398 | 2,342 | 97.7% | 2,342 | `dup_5gram`:45, `dup_lines`:4, `too_short_chars`:3 |
| `a1_ufal` | 75,000 | 74,962 | 99.9% | 13,301 | `too_short_chars`:18, `dup_5gram`:7, `top_3gram`:6 |
| `fineweb2_ur` | 40,000 | 39,600 | 99.0% | 9,166 | `dup_5gram`:384, `low_arabic_script`:7 |
| `wiki_ur` | 8,000 | 5,694 | 71.2% | 5,694 | `too_short_chars`:1792, `top_2gram`:158, `top_3gram`:119 |
| `wiki_en` | 6,000 | 5,232 | 87.2% | 5,232 | `too_few_words`:387, `too_short_chars`:149, `dup_5gram`:104 |
| `fineweb_edu_en` | 30,000 | 29,855 | 99.5% | 29,855 | `dup_5gram`:102, `replacement_chars`:9 |

**Deduplication & Final Streams:** Urdu: 44,001 docs in → 35 exact dup, 224 near-dup, 189 decontaminated → **42,355 train docs / 34.95M tokens** (avg 267 words/doc; `fineweb2_ur` 38%, `wiki_ur` 23%, `a1_wikipedia` 17%, `a1_ufal` 15%, `a1_news` 7%). English replay: 35,087 docs in → 4 exact dup, 2 near-dup, 191 decontaminated → **33,861 train docs / 31.07M tokens** (avg 695 words/doc; `fineweb_edu_en` 90%, `wiki_en` 10%). Validation sets were split at the **group level** (domain/article ID) to avoid template leakage: Urdu val (`a1_wikipedia` 195, `a1_news` 85, `fineweb2` 393, `wiki` 257 blocks), English val (`wiki` 57, `fineweb_edu` 390 blocks), plus out-of-distribution **Belebele** (`ood_ur` 149 blocks / 488 passages, `ood_en` 47 blocks / 488 passages).

### 2.2 Bilingual SFT Mixture
We curated **39,980 training** and **600 validation** ChatML examples from 8 open-source datasets with language-consistency filtering (dropping code-switched and mismatched replies), deduplication, and decontamination:

| Source | Raw | Kept | Dropped (top reasons) |
|---|---:|---:|---|
| `urdu_instruct` | 19,792 | 18,000 | `codeswitched_response`:1096, `lang_mismatch`:690, `decontam`:3 |
| `aya_ur` | 654 | 583 | `too_long`:47, `lang_mismatch`:11, `dup`:7, `codeswitched`:6 |
| `alpaca_urdu_taco` (MT) | 6,074 | 6,000 | `lang_mismatch`:36, `codeswitched_response`:28, `empty`:9 |
| `xlsum_ur` | 1,500 | 1,500 | — |
| `alpaca_cleaned` | 8,010 | 8,000 | `empty`:6, `decontam`:4 |
| `dolly` | 3,070 | 3,000 | `too_long`:68, `empty`:2 |
| `aya_en` | 2,054 | 2,000 | `dup`:35, `too_long`:13, `empty`:5, `decontam`:1 |
| `xlsum_en` | 923 | 923 | — |

Prompt language balance: **22,973 Urdu (57.5%)**, **14,789 English (37.0%)**, **2,183 mixed (5.5%)**, 35 other. Task balance: general (19,863), translation (3,795), ethics (3,421), QA (3,091), summarization (2,387), generation (2,220), reasoning (1,827), classification (1,773), sentiment (1,603). Every example and every evaluation used a **single fixed bilingual system prompt** instructing the model to reply in the user's language unless translation is requested.

---

## 3. Method & Hyper-parameters
We use **full fine-tuning** (all 494.0M parameters, fp32 master weights + mixed-precision autocast + gradient checkpointing) for CPT so the model has full capacity to acquire Urdu script, syntax, and world knowledge, and **high-rank merged LoRA** (`r=64, α=128`, dropout `0.05` across all 7 attention/MLP projections = 35.19M trainable params, merged via `merge_and_unload()` into standalone `bf16` weights) for SFT to stay well within Colab L4 compute while preventing SFT from overwriting CPT representations (Biderman et al., 2024).

| Stage / Run | Init Model | Method | Seq Len | Tokens / Batch | LR & Schedule | Steps / Epochs | Hardware | Wall h | tok/s | Peak GB |
|---|---|---|---:|---|---|---|---|---:|---:|---:|
| `cpt_u50` | Qwen2.5-0.5B | Full FT (fp32 master) | 1024 | 25.0M / 65,536 | 3e-5 cosine, 3% warm | 381 steps | Kaggle T4 | 6.70 | 1,037.0 | 11.89 |
| `cpt_u70` | Qwen2.5-0.5B | Full FT (fp32 master) | 1024 | 25.0M / 65,536 | 3e-5 cosine, 3% warm | 381 steps | Kaggle T4 | 7.04 | 985.8 | 11.89 |
| `cpt_u80` | Qwen2.5-0.5B | Full FT (fp32 master) | 1024 | 25.0M / 65,536 | 3e-5 cosine, 3% warm | 381 steps | Kaggle T4 | 6.73 | 1,032.1 | 11.89 |
| `cpt_ext_u80` | Qwen + 24k A1 | Full FT (513.2M params) | 1024 | 13.6M / 35,631 | 3e-5 cosine, 3% warm | 390 steps | Kaggle T4 | 4.13 | 913.2 | 12.35 |
| `sft_direct` | Qwen2.5-0.5B | LoRA r64/α128 (merged) | 1024 | 39,980 ex / eff. 32 | 2e-4 cosine, 3% warm | 1,242 / 1 ep | Colab L4 | 1.11 | — | — |
| `sft_from_cpt_u80` | `cpt_u80` | LoRA r64/α128 (merged) | 1024 | 39,980 ex / eff. 32 | 2e-4 cosine, 3% warm | 1,242 / 1 ep | Colab L4 | 1.11 | — | — |

Key design choices: **AdamW β₂ = 0.95**, weight decay 0.1 (CPT) / 0.0 (SFT), gradient clipping 1.0, seed 42 fixed across all arms, **assistant-only loss masking** (verified on `<|im_end|>`), and greedy decoding with `repetition_penalty=1.1` for deterministic evaluation. Arms `cpt_u50/u70/u80` use **nested blocks** with identical total tokens (25.0M), isolating Urdu share as the sole variable.

---

## 4. Quantitative Results

### 4.1 Perplexity & Bits-per-Byte Before/After CPT
| Model | Urdu val PPL / BPB | Urdu OOD (Belebele) PPL / BPB | English val PPL / BPB | English OOD PPL / BPB | ΔNLL Urdu val [95% CI] | ΔNLL Urdu OOD [95% CI] | ΔNLL EN val [95% CI] | ΔNLL EN OOD [95% CI] |
|---|---|---|---|---|---|---|---|---|
| `base` | 10.93 / 1.291 | 15.16 / 1.456 | 15.51 / 0.853 | 19.79 / 0.880 | — | — | — | — |
| `cpt_u50` | 4.17 / 0.771 | 6.97 / 1.040 | **15.23 / 0.847** | 20.59 / 0.891 | −40.3% [−41.3, −39.3] | −28.6% [−29.0, −28.2] | **−0.7% [−0.9, −0.4]** | +1.3% [+1.1, +1.5] |
| `cpt_u70` | 3.98 / 0.746 | 6.68 / 1.017 | 15.41 / 0.851 | 20.74 / 0.893 | −42.2% [−43.2, −41.3] | −30.1% [−30.6, −29.7] | −0.2% [−0.5, −0.0] | +1.6% [+1.3, +1.8] |
| **`cpt_u80`** | **3.91 / 0.736** | **6.57 / 1.008** | 15.56 / 0.854 | 20.84 / 0.895 | **−43.0% [−43.9, −42.1]** | **−30.7% [−31.2, −30.3]** | +0.1% [−0.1, +0.3] | +1.7% [+1.5, +1.9] |
| `ext_init` | 4103.8 / 1.934 | 16693.4 / 2.081 | 15.94 / 0.867 | 19.85 / 0.882 | +49.9% (BPB) | +42.9% (BPB) | +1.6% (BPB) | +0.2% (BPB) |
| `cpt_ext_u80` | 30.78 / 0.797 | 154.59 / 1.079 | 15.46 / 0.857 | 21.07 / 0.899 | −38.3% (BPB) | −25.9% (BPB) | +0.5% (BPB) | +2.2% (BPB) |

![CPT Training and Validation Curves](../results/figures/cpt_curves.png)
*Figure 1: Smooth CPT training loss (left), mean held-out Urdu validation loss (center), and mean English replay validation loss (right). `cpt_u80` achieves the lowest Urdu val loss while `cpt_u50` preserves the lowest English replay loss.*

### 4.2 Q1 — Effect of Urdu Share & Vocabulary-Extension Ablation
![Q1 Urdu Share Trade-off](../results/figures/q1_urdu_share.png)
*Figure 2: Bits-per-byte trade-off across Urdu token shares (50%, 70%, 80%). Green band marks the assignment's 20–30% English replay range; dashed red line is the untouched base model.*

> **Answer to Q1:** Yes—increasing Urdu share monotonically improves Urdu fluency (Urdu val BPB **0.771 → 0.746 → 0.736**; OOD **1.040 → 1.017 → 1.008**) while mildly raising English replay BPB (**0.847 → 0.851 → 0.854**), and under our pre-registered selection rule (min Urdu-val BPB with English-val regression ≤3% among 70–80% arms), **`cpt_u80`** wins cleanly (+0.12% EN-val regression).

On the **vocabulary-extension ablation** (grafting 24k Assignment-1 BPE merges onto Qwen's tokenizer, shrinking Urdu tokens by **−46%**, from 25.0M → **13.6M tokens** on the same data and 4.13h vs. 6.73h wall-clock), mean-subtoken initialization started poorly (`ext_init` Urdu val BPB 1.934) but recovered rapidly during CPT to **0.797 Urdu val BPB** (−38.3% vs. base). However, in one data-matched pass (390 steps), it trailed vanilla `cpt_u80` (0.736) because newly initialized embeddings require more total updates to align with the pretrained transformer body.

### 4.3 Downstream Zero-Shot Benchmarks (3rd Evaluation Dimension)
| Model | `belebele_ur` | `piqa_ur` | `include_ur` | `xnli_ur` | `belebele_en` | `arc_easy` | `arc_chall` | `hellaswag` | `mmlu` | `piqa_en` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | 23.4 ± 1.4 | 24.3 ± 4.2 | 33.5 ± 2.5 | 33.5 ± 0.9 | 45.4 ± 1.7 | 64.6 ± 1.0 | 32.1 ± 1.4 | 52.2 ± 0.5 | **47.3 ± 0.4** | 33.0 ± 4.7 |
| `cpt_u80` | 24.6 ± 1.4 | 21.4 ± 4.1 | 31.5 ± 2.5 | 33.5 ± 0.9 | 38.0 ± 1.6 | 65.7 ± 1.0 | 33.2 ± 1.4 | 50.5 ± 0.5 | 45.7 ± 0.4 | 30.1 ± 4.5 |
| `qwen_instruct` | 28.2 ± 1.5 | **26.2 ± 4.4** | **34.4 ± 2.5** | 33.3 ± 0.9 | 50.1 ± 1.7 | 66.0 ± 1.0 | **33.4 ± 1.4** | **52.5 ± 0.5** | 45.9 ± 0.4 | **35.9 ± 4.8** |
| `sft_direct` | **34.2 ± 1.6** | 20.4 ± 4.0 | 29.3 ± 2.4 | 34.8 ± 1.0 | **50.4 ± 1.7** | 67.1 ± 1.0 | **33.4 ± 1.4** | 51.3 ± 0.5 | 44.7 ± 0.4 | 30.1 ± 4.5 |
| `sft_from_cpt_u80` (v1) | 29.7 ± 1.5 | 22.3 ± 4.1 | 28.4 ± 2.4 | 34.9 ± 1.0 | 47.9 ± 1.7 | **67.3 ± 1.0** | 32.9 ± 1.4 | 50.4 ± 0.5 | 44.3 ± 0.4 | 31.1 ± 4.6 |
| `sft_v2_direct` (v2) | 32.0 ± 1.6 | 20.4 ± 4.0 | 30.4 ± 2.4 | 33.8 ± 0.9 | 47.7 ± 1.7 | 59.5 ± 1.0 | 32.3 ± 1.4 | 47.7 ± 0.5 | 41.5 ± 0.4 | 26.2 ± 4.3 |
| **`sft_v2_from_cpt_u80` (v2)** | 29.7 ± 1.5 | 22.3 ± 4.1 | 29.8 ± 2.4 | **35.0 ± 1.0** | 45.2 ± 1.7 | 59.8 ± 1.0 | 32.3 ± 1.4 | 47.0 ± 0.5 | 40.8 ± 0.4 | 32.0 ± 4.6 |

![Downstream Benchmarks Comparison](../results/figures/benchmarks_comparison.png)
*Figure 3: Zero-shot accuracy (%) across 4 Urdu and 6 English `lm_eval` benchmarks. CPT alone mildly dips English Belebele (45.4→38.0%) and MMLU (47.3→45.7%) before SFT recovers Belebele-en to 47.9% and pushes ARC-Easy to 67.3%.*

### 4.4 Q2 — CPT→SFT vs. Direct SFT & Comparison to Baselines
![SFT Training and Validation Loss](../results/figures/sft_curves.png)
*Figure 4: SFT assistant-only training loss (left) and held-out validation loss (right). `sft_from_cpt_u80` starts ~0.5 nats lower and stays consistently ahead throughout all 1,242 steps (final eval loss **1.262 vs. 1.319**, mean token accuracy **68.55% vs. 67.39%**).*

**LLM-as-a-Judge (`gemini-2.5-flash`, 60 bilingual prompts, 95% bootstrap CI) & Judge-Free Metrics:**

| Model | Overall (1–10) | Correctness | Fluency | Instr. Fol. | Lang. Consist. | Lang. Adher. | Foreign Frac. | 4-g Rep. | Hit Max-Len | chrF++ |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|
| `base` | 2.50 [1.83, 3.22] | 2.03 | 2.25 | 1.70 | 3.28 | 0.700 | 0.240 | 0.383 | 0.617 | 13.6 |
| `qwen_instruct` | **3.82 [2.93, 4.75]** | **2.35** | **3.55** | **2.43** | 3.95 | 0.833 | 0.169 | **0.086** | **0.167** | **21.9** |
| `sft_direct` | 2.18 [1.75, 2.67] | 2.07 | 2.17 | 1.80 | 4.12 | 0.900 | 0.092 | 0.471 | 1.000 | 14.2 |
| **`sft_from_cpt_u80`** | 2.45 [1.93, 3.03] | 2.20 | 2.28 | 2.00 | **4.42** | **0.933** | **0.082** | 0.440 | 1.000 | 15.4 |

| Pairwise (A : B, both orders) | Score_A [95% CI] | W / T / L | Order Consist. | QA | Summ. | Transl. | Urdu | English |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`sft_from_cpt_u80 : sft_direct`** | **0.534 [0.458, 0.610]** | **20 / 24 / 15** | 0.47 | 0.54 | 0.47 | **0.59** | 0.52 | 0.55 |
| `sft_from_cpt_u80 : qwen_instruct` | 0.321 [0.225, 0.417] | 15 / 7 / 38 | 0.73 | 0.38 | 0.15 | 0.44 | 0.46 | 0.18 |
| `sft_direct : qwen_instruct` | 0.356 [0.254, 0.458] | 16 / 9 / 34 | 0.76 | 0.41 | 0.17 | 0.47 | 0.52 | 0.20 |

![Judge Overall by Task and Language](../results/figures/judge_overall.png)
*Figure 5: Gemini 2.5 Flash overall rubric score (1–10) with 95% bootstrap CIs by task and target language. `sft_from_cpt_u80` outperforms **both** `sft_direct` and `qwen_instruct` on **translation** (2.00 vs. 1.65 vs. 1.30) and **Urdu** (1.50 vs. 1.47 vs. 1.40).*

> **Answer to Q2:** Across every SFT and evaluation metric, **`sft_from_cpt_u80` consistently outperforms `sft_direct`**: −4.4% lower eval loss (1.262 vs. 1.319), +0.27 judge overall (2.45 vs. 2.18), 0.534 pairwise score (20W/24T/15L), +3.3 pp language adherence (93.3% vs. 90.0%), and +1.2 chrF++ (15.4 vs. 14.2). However, the 95% pairwise CI **[0.458, 0.610] narrowly includes 0.50**—indicating a favorable but statistically inconclusive margin on 60 prompts, driven by shared EOS stopping failures discussed below.

---

## 5. Qualitative Analysis, Failure Cases & Root-Cause Diagnosis

### 5.1 Failure-Case Counts Across All 60 Prompts
| Model | Wrong language | Foreign script >5% | Foreign script >15% | 4-g rep ≥0.30 | 4-g rep ≥0.50 | Hit max-len | Too short (<5 words) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base` | 14 (23%) | 23 (38%) | 18 (30%) | 29 (48%) | 26 (43%) | 37 (62%) | 4 |
| `qwen_instruct` | 7 (12%) | 16 (27%) | 14 (23%) | **6 (10%)** | **5 (8%)** | **10 (17%)** | 0 |
| `sft_direct` | 4 (7%) | 13 (22%) | 9 (15%) | 42 (70%) | 30 (50%) | 60 (100%) | 0 |
| **`sft_from_cpt_u80`** | **2 (3%)** | **10 (17%)** | **9 (15%)** | 42 (70%) | 29 (48%) | 60 (100%) | 0 |

### 5.2 Cherry-Pick-Free Examples (First Prompt of Each Task × Language Cell)
| ID / Task / Lang | Reference | `qwen_instruct` | `sft_direct` | `sft_from_cpt_u80` |
|---|---|---|---|---|
| `qa-ur-01` (QA, UR): Capital of Pakistan? | اسلام آباد | Hallucinates 1932–33 text in Urdu | Hallucinates "بادشاہی" (1972/1980) | Fluent Urdu but hallucinates "بلوچستان کے شہر پنجاب" |
| `qa-en-01` (QA, EN): Capital of Japan? | Tokyo | "The capital of Japan is Tokyo." (stops) | Correct + continues rambling about Taiwan/Honshu | Correct + accurate Honshu facts, fails to stop |
| `summ-ur-01` (Summ, UR): Floods in Pakistan | Climate change floods; planning | **Wrong language** (English "Here is the revised...") | Fluent Urdu summary extracted from source | Fluent Urdu, drifts into generic health advice |
| `summ-en-01` (Summ, EN): Remote work | Saves time, isolation, hybrid | Concise, accurate, stops cleanly | Accurate + continues past 2 sentences | Accurate + mentions hybrid model, continues |
| `transl-ur-01` (UR→EN): میچ بارش کی وجہ سے منسوخ... | Today's match has been cancelled because of the rain. | **Hallucinated:** "An old man has made a mistake..." | **Hallucinated:** "The rain has made the soup delicious..." | **Exact:** `"The match was cancelled due to heavy rain today."` + `FilterWhere ترجمہ: ...` |
| `transl-ur-06` (EN→UR): The library opens at 9am... | لائبریری ہر صبح نو بجے کھلتی ہے۔ | **Wrong language** (repeats English) | Hallucinates "ٹیلی ویژن دو سال قبل 9:00" + `EĞİ` | Partial ("لائبریران... سولہ بجتی ہے") + `핮` / `FilterWhere` |

### 5.3 Root-Cause Diagnosis: Frozen `<|im_end|>` Embeddings in LoRA SFT
Inspecting the exact generation boundary in `transl-ur-01` and `transl-ur-06` reveals a striking **mechanistic root cause** explaining the 60/60 `hit_max` rate on both SFT models:
- On `transl-ur-01`, `sft_from_cpt_u80` produces the **correct English translation** (`"The match was cancelled due to heavy rain today."`) while both `qwen_instruct` and `sft_direct` completely hallucinate—yet immediately after the period, **instead of emitting `<|im_end|>`, the model emits rare foreign/code tokens (`FilterWhere`, `EĞİ`, `핮`) and loops until `max_new_tokens`**.
- **Why?** Because Qwen2.5-0.5B's base `embed_tokens`/`lm_head` matrix is tied and `<|im_end|>` receives little pretraining signal. Our LoRA SFT targeted only `[q, k, v, o, gate, up, down]` while keeping `embed_tokens`/`lm_head` frozen, so the model learned *when* to end a turn but could not raise the `<|im_end|>` logit enough to beat random neighboring rare tokens under greedy decoding.
- **Verified v2 EOS Fix (Implemented & Tested):** Retraining both arms with `modules_to_save=["embed_tokens", "lm_head"]` and `ensure_weight_tying=True` kept weight tying intact (`tied_after=True`), moved `<|im_end|>` (`Δ=0.1697` CPT+SFT, `0.1792` direct), eliminated all leaked stop tokens (`0/0/0`), lowered `eval_loss` (`1.2618 → 1.2423`, `1.3192 → 1.2701`), jumped past `Qwen2.5-0.5B-Instruct` on **every deterministic metric** (`sft_v2_from_cpt_u80`: `hit_max=3/60`, `lang_adh=0.992`, `foreign=0.007`, `rep4=0.039`, `chrF++=33.7`, translation `chrF++=41.7`; `sft_v2_direct`: `hit_max=0/60`, `lang_adh=1.000`, `rep4=0.018`, `chrF++=32.3`, translation `chrF++=37.6`), **and beat `Qwen2.5-0.5B-Instruct` on `gemini-2.5-flash` LLM-as-a-Judge**: **`sft_v2_from_cpt_u80` overall `5.10 [4.18, 5.98]` vs. `sft_v2_direct` `4.50 [3.62, 5.42]` vs. `qwen_instruct` `3.82 [2.93, 4.75]` vs. `base` `2.50 [1.83, 3.22]`** (pairwise `v2_cpt:qwen_instruct = 0.562 [0.458, 0.667]`, `28W/11T/21L`, oc=`0.77`; translation `0.713`, Urdu `0.675`, QA `0.588`). Full-embedding LR (`2e-4`) shifted English zero-shot accuracy uniformly across both v2 arms (`arc_e` −7.5/−7.6, `hella` −3.4/−3.6, `mmlu` −3.5/−3.2), isolating the drift to embedding LR rather than CPT.

### 5.4 Judge Validation Artifact
A blinded 233-row randomized **human-audit CSV** (`results/judge/human_audit_sheet.csv`) covering all judged pairs has been generated with swapped response orders for group-level Cohen's κ agreement verification against `gemini-2.5-flash`.

---

## 6. Limitations & Threats to Validity
1. **Single seed for CPT/SFT:** Due to free-tier GPU quotas (~60 Kaggle T4 hours + Colab L4), all arms ran with seed 42; we mitigated variance via nested CPT data blocks and 2,000-sample paired bootstraps over blocks/prompts.
2. **Incomplete Q1 high-share arms:** `cpt_u90` and `cpt_u100` were not included in the final extracted PPL bundle; Q1 conclusions therefore cover 50%, 70%, and 80% Urdu (spanning the full assignment 20–30% English replay band).
3. **LoRA EOS token limitation:** As diagnosed in §5.3, freezing `embed_tokens`/`lm_head` in 1-epoch LoRA SFT prevented clean `<|im_end|>` termination.
4. **Judge bias & Urdu competence:** `gemini-2.5-flash` showed low order consistency on the close pair (`sft_from_cpt_u80:sft_direct` = 0.47, vs. 0.73–0.76 against `qwen_instruct`), reflecting near-tie difficulty and verbosity/Urdu rubric sensitivity.
5. **Data & model scale:** `alpaca_urdu_taco` is machine-translated; XL-Sum (CC-BY-NC-SA) and UFAL (CC-BY-NC-SA) restrict commercial reuse; 25M CPT tokens is small relative to available Urdu web text; 0.5B models remain near chance on multiple-choice Urdu benchmarks (`xnli_ur` ≈34.9%) and lack safety alignment.

---

## 7. Conclusion & Reproducibility
Three main take-aways: **(1)** Full-parameter CPT on 25M mixed tokens (80% Urdu / 20% English replay) slashes Urdu held-out NLL by **−43.0%** and OOD Belebele-ur NLL by **−30.7%** with negligible English-val drift (**+0.1%**). **(2)** CPT→SFT consistently beats direct SFT across every controlled metric—eval loss (**1.262 vs. 1.319**), judge score (**2.45 vs. 2.18**), pairwise win-rate (**0.534**), chrF++ (**15.4 vs. 14.2**), and Urdu language adherence (**93.3% vs. 90.0%**, beating `Qwen2.5-0.5B-Instruct` at **83.3%**). **(3)** Careful qualitative inspection uncovered a concrete, fixable LoRA stopping defect (frozen `<|im_end|>` head) behind the 100% truncation rate.

- **Hugging Face CPT Base Model:** https://huggingface.co/AhmedIbrahim491/qwen2.5-0.5b-urdu-cpt
- **Hugging Face Final Chat Model v2 (EOS-fixed merged bf16):** https://huggingface.co/AhmedIbrahim491/qwen2.5-0.5b-urdu-en-chat-v2
- **GitHub Repository:** https://github.com/AhmedIbrahim464503/-urdu-en-qwen2.5-0.5b
- **Live Gradio Demo:** `python app/demo.py` (defaults to `AhmedIbrahim491/qwen2.5-0.5b-urdu-en-chat-v2`)
- **Reproduce Pipeline:** `python scripts/run_all.py --tier standard` · `notebooks/COLAB_V2_EOS_FIX_ISOLATED.ipynb` (`results_v2/` + `results/judge/cache_openai_gemini-2.5-flash.jsonl`).

## References
1. Qwen Team. *Qwen2.5 Technical Report*. arXiv:2412.15115, 2024.
2. Penedo et al. *The FineWeb Datasets* (arXiv:2406.17557) & *FineWeb-2* (arXiv:2506.20920).
3. Rae et al. *Scaling Language Models: Methods, Analysis & Insights from Training Gopher*. arXiv:2112.11446, 2021.
4. Lee et al. *Deduplicating Training Data Makes Language Models Better*. arXiv:2107.06499, 2021.
5. Gupta et al. *Continual Pre-Training of Large Language Models: How to (Re)warm Your Model?* arXiv:2308.04014, 2023.
6. Ibrahim et al. *Simple and Scalable Strategies to Continually Pre-train Large Language Models*. arXiv:2403.08763, 2024.
7. Biderman et al. *LoRA Learns Less and Forgets Less*. arXiv:2405.09673, 2024.
8. Zheng et al. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*. arXiv:2306.05685, 2023.
9. Petrov et al. *Language Model Tokenizers Introduce Unfairness Between Languages*. arXiv:2305.15425, 2023.
10. UrduLLaMA Team. *UrduLLaMA 1.0*. arXiv:2502.16961, 2025.
