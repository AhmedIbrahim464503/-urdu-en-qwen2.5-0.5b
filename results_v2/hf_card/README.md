---
language:
- ur
- en
license: apache-2.0
base_model: AhmedIbrahim491/qwen2.5-0.5b-urdu-cpt
library_name: transformers
pipeline_tag: text-generation
tags:
- urdu
- bilingual
- continual-pretraining
- sft
- qwen2.5
- chatml
- eos-fix
datasets:
- HuggingFaceFW/fineweb-2
- HuggingFaceFW/fineweb-edu
- wikimedia/wikipedia
- large-traversaal/urdu-instruct
- CohereLabs/aya_dataset
- yahma/alpaca-cleaned
---

# AhmedIbrahim491/qwen2.5-0.5b-urdu-en-chat-v2

Final **EOS-fixed** bilingual Urdu–English compact chat model (**0.5B parameters**, merged `bf16` safetensors).
Built from `Qwen/Qwen2.5-0.5B` via two-stage adaptation: **Continual Pre-Training (`cpt_u80`, 80% UR / 20% EN, 25.0M tokens, full FT)** followed by **ChatML LoRA SFT (`r=64, alpha=128`, `modules_to_save=["embed_tokens", "lm_head"]`, `ensure_weight_tying=True`)**.

- **Course:** LLM · **Instructor:** Naima Altaf
- **Team:** Ahmed Ibrahim (`464503`) · Abdul Rafay (`466979`) · Zain Amjad (`480507`)
- **Code & Reproducibility:** https://github.com/AhmedIbrahim464503/-urdu-en-qwen2.5-0.5b
- **Related Checkpoints:**
  - CPT Base (`cpt_u80`): https://huggingface.co/AhmedIbrahim491/qwen2.5-0.5b-urdu-cpt
  - v1 Chat Model (frozen-EOS LoRA ablation): https://huggingface.co/AhmedIbrahim491/qwen2.5-0.5b-urdu-en-chat

---

## Why v2 Exists (EOS Root-Cause Fix)

`Qwen/Qwen2.5-0.5B` ties `embed_tokens` and `lm_head` (`tie_word_embeddings=True`, `151,936 × 896 = 136.1M` shared params).
In v1, standard LoRA targeted only `[q, k, v, o, gate, up, down]`, freezing row `151645` (`<|im_end|>`) — causing rare neighbor tokens (`FilterWhere`, `EĞİ`, `핮`) to beat `<|im_end|>` at argmax (`60/60` max-length truncation, `rep4=0.440`).

In **v2**, unlocking tied embeddings (`modules_to_save=["embed_tokens", "lm_head"], ensure_weight_tying=True`):
- Preserved weight tying (`tied_before=True → tied_after=True`)
- Actually moved `<|im_end|>` (`im_end_delta_norm=0.1697` on CPT+SFT, `0.1792` on Direct-SFT)
- Eliminated **100%** of leaked stop tokens (`0/0/0` across all 60 prompts on both v2 models)
- Lowered SFT `eval_loss` from `1.2618 → 1.2423` (`token_acc` `68.55% → 68.75%`)

---

## Verified Evaluation Summary

### LLM-as-a-Judge Scores (`openai/gemini-2.5-flash`, 60 Bilingual Prompts, Mean [95% CI])

| Model | Overall (1–10) ↑ | Correctness | Fluency | Instr. Fol. | Lang. Cons. | QA | Summ. | Trans. | Urdu | English |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen2.5-0.5B` (base) | `2.50 [1.83, 3.22]` | `2.03` | `2.25` | `1.70` | `3.28` | `2.80` | `3.70` | `1.00` | `1.20` | `3.80` |
| `Qwen/Qwen2.5-0.5B-Instruct` | `3.82 [2.93, 4.75]` | `2.35` | `3.55` | `2.43` | `3.95` | `4.80` | **`5.35`** | `1.30` | `1.40` | `6.23` |
| v2 `sft_v2_direct` *(no CPT)* | `4.50 [3.62, 5.42]` | `2.67` | `4.05` | `3.27` | **`5.00`** | **`6.15`** | `3.85` | `3.50` | `2.33` | `6.67` |
| **v2 `sft_v2_from_cpt_u80` *(this repo)*** | **`5.10 [4.18, 5.98]`** | **`2.87`** | **`4.23`** | **`3.45`** | `4.93` | **`6.15`** | `4.15` | **`5.00`** | **`2.97`** | **`7.23`** |

**Pairwise preference (both orders averaged, `0.50` = tie):**
- `sft_v2_from_cpt_u80 : qwen_instruct` = **`0.562 [0.458, 0.667]`** (`28W / 11T / 21L`, order-consistency `0.77`; **translation `0.713`, Urdu `0.675`, QA `0.588`**, summ `0.388`, EN `0.450`)
- `sft_v2_direct : qwen_instruct` = **`0.579 [0.475, 0.679]`** (`27W / 16T / 17L`, order-consistency `0.85`; translation `0.713`, Urdu `0.708`, QA `0.650`)
- `sft_v2_from_cpt_u80 : sft_v2_direct` = `0.492 [0.412, 0.575]` (`16W / 27T / 17L`, order-consistency `0.75`; **translation `0.588`, Urdu `0.542`**, summ `0.487`, QA `0.400`)

### Generation Metrics (60 Bilingual Prompts, Greedy + `rep_pen=1.1`)

| Model | `hit_max` ↓ | Avg Tok | `lang_adh` ↑ | `foreign` ↓ | `rep4` ↓ | **`chrF++` ↑** | Trans. `chrF++` ↑ | Leaks *(F/E/K)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen2.5-0.5B` (base) | `37/60` | `306.2` | `0.700` | `0.240` | `0.383` | `13.6` | — | `0/0/0` |
| `Qwen/Qwen2.5-0.5B-Instruct` | `10/60` | `129.3` | `0.833` | `0.169` | `0.086` | `21.9` | `13.6` | `0/0/0` |
| v1 `sft_direct` *(frozen EOS)* | `60/60` | `400.0` | `0.900` | `0.092` | `0.471` | `14.2` | `10.8` | `18/6/1` |
| v1 `sft_from_cpt_u80` *(frozen EOS)* | `60/60` | `400.0` | `0.933` | `0.082` | `0.440` | `15.4` | `11.3` | `15/2/3` |
| v2 `sft_v2_direct` *(no CPT)* | **`0/60`** | **`62.3`** | **`1.000`** | **`0.006`** | **`0.018`** | `32.3` | `37.6` | **`0/0/0`** |
| **v2 `sft_v2_from_cpt_u80` *(this repo)*** | **`3/60`** | `68.7` | **`0.992`** | **`0.007`** | `0.039` | **`33.7`** | **`41.7`** | **`0/0/0`** |

### Zero-Shot Downstream Benchmarks (`lm-evaluation-harness`, %, higher = better)

| Model | `bel_ur` | `xnli_ur` | `piqa_ur` | `incl_ur` | `bel_en` | `piqa_en` | `hella` | `arc_e` | `arc_c` | `mmlu` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | `23.4` | `33.5` | `24.3` | `33.5` | `45.4` | `33.0` | `52.2` | `64.6` | `32.1` | `47.3` |
| `cpt_u80` | `24.6` | `33.5` | `21.4` | `31.5` | `38.0` | `30.1` | `50.5` | `65.7` | `33.2` | `45.7` |
| `qwen_instruct` | `28.2` | `33.3` | `26.2` | `34.4` | `50.1` | `35.9` | `52.5` | `66.0` | `33.4` | `45.9` |
| v1 `sft_direct` | `34.2` | `34.8` | `20.4` | `29.3` | `50.4` | `30.1` | `51.3` | `67.1` | `33.4` | `44.7` |
| v1 `sft_from_cpt_u80` | `29.7` | `34.9` | `22.3` | `28.4` | `47.9` | `31.1` | `50.4` | `67.3` | `32.9` | `44.3` |
| v2 `sft_v2_direct` | `32.0` | `33.8` | `20.4` | `30.4` | `47.7` | `26.2` | `47.7` | `59.5` | `32.3` | `41.5` |
| **v2 `sft_v2_from_cpt_u80`** | `29.7` | **`35.0`** | `22.3` | `29.8` | `45.2` | `32.0` | `47.0` | `59.8` | `32.3` | `40.8` |

---

## Usage

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "AhmedIbrahim491/qwen2.5-0.5b-urdu-en-chat-v2"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="auto").eval()

system = (
    "You are a helpful bilingual assistant fluent in Urdu and English. "
    "Always reply in the same language as the user's request, unless the user asks for a translation."
)
msgs = [
    {"role": "system", "content": system},
    {"role": "user", "content": "اس جملے کا انگریزی میں ترجمہ کریں: بارش کی وجہ سے آج کا میچ منسوخ کر دیا گیا ہے۔"},
]
enc = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt").to(model.device)
eos_ids = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
out = model.generate(**enc, max_new_tokens=180, do_sample=False, repetition_penalty=1.1, eos_token_id=eos_ids, pad_token_id=eos_ids[1])
print(tok.decode(out[0, enc.input_ids.shape[1]:], skip_special_tokens=True))
```

## Limitations & Scientific Trade-Offs

- **Compact 0.5B capacity:** Factual hallucinations occur (especially in Urdu QA); not safety-tuned.
- **Tokenizer parity tax:** Qwen2.5's tokenizer uses **3.14 tokens/word** for Urdu vs **1.26** for English (`3.15×` ratio of means on 488 parallel Belebele passages), reducing effective Urdu context.
- **Embedding-LR drift trade-off:** Training the full `136.1M` tied `embed_tokens`/`lm_head` matrix at `lr=2e-4` produced a dramatic generation/EOS win (`chrF++` `15.4 → 33.7`, `hit_max` `60/60 → 3/60`) while identically lowering English zero-shot log-likelihood scores across **both** v2 arms (`arc_e` `−7.5`/`−7.6`, `hella` `−3.4`/`−3.6`, `mmlu` `−3.5`/`−3.2`). Future work: differential LR (`1e-5` on embeddings) or gradient-masked row-`151645`-only training.
- **Data licences:** Academic/research use only (`XL-Sum` CC-BY-NC-SA, `alpaca_urdu_taco` research use, Assignment-1 corpus kept private).
