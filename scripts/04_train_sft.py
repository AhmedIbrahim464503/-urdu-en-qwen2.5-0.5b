#!/usr/bin/env python
"""Stage 3: SFT with the ChatML template; loss only on the assistant completion (TRL SFTTrainer).

  python scripts/04_train_sft.py --set name=sft_from_cpt_u75 init_model=runs/cpt/cpt_u75/final
  python scripts/04_train_sft.py --set name=sft_direct       init_model=Qwen/Qwen2.5-0.5B      # ablation (Q2)
The hyper-parameters, data, seed and number of optimiser steps are identical for both so the comparison is controlled.
"""
from __future__ import annotations

import argparse
import glob
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from urdu_llm.common import IM_END, EOS, ROOT, auto_batch_size, count_params, load_config, n_gpus, seed_everything, write_json


def precision_flags(mode: str) -> dict:
    if mode == "auto":
        if torch.cuda.is_available():
            return {"bf16": True} if torch.cuda.is_bf16_supported() else {"fp16": True}
        return {}
    return {"bf16": mode == "bf16", "fp16": mode == "fp16"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "sft.yaml"))
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--max_steps", type=int, default=-1, help="debug: stop early")
    ap.add_argument("--limit", type=int, default=None, help="debug: use only N training examples")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    seed_everything(cfg["seed"])
    init = cfg["init_model"]
    init = str(ROOT / init) if (ROOT / init).exists() else init
    out_dir = ROOT / cfg["out_dir"] / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = ROOT / cfg["data_dir"]

    # The tokenizer of the base model already ships the Qwen ChatML template; always load it from the
    # *original* model so every run (CPT or not) uses byte-identical special tokens + template.
    tok = AutoTokenizer.from_pretrained(init)
    tok.padding_side = "right"
    tok.pad_token = EOS  # <|endoftext|>; distinct from the turn terminator <|im_end|>
    assert "<|im_start|>" in (tok.chat_template or ""), "tokenizer has no ChatML template"

    keep = ["prompt", "completion"]
    train = load_dataset("json", data_files=str(data_dir / "train.jsonl"), split="train")
    val = load_dataset("json", data_files=str(data_dir / "val.jsonl"), split="train")
    train = train.remove_columns([c for c in train.column_names if c not in keep])
    val = val.remove_columns([c for c in val.column_names if c not in keep])
    if args.limit:
        train, val = train.select(range(min(args.limit, len(train)))), val.select(range(min(args.limit // 10 + 8, len(val))))
    print("train", len(train), "val", len(val))

    model = AutoModelForCausalLM.from_pretrained(init, dtype=torch.float32, attn_implementation="sdpa")
    model.config.use_cache = False
    peft_config = None
    if cfg["method"] == "lora":
        from peft import LoraConfig

        lc = cfg["lora"]
        peft_config = LoraConfig(
            r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"], task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
    bs = auto_batch_size(cfg["per_device_batch_size"])
    accum = max(1, cfg["effective_batch_size"] // (bs * n_gpus()))
    steps_per_epoch = len(train) // (bs * accum * n_gpus())
    total_steps = steps_per_epoch * cfg["epochs"]
    warmup = max(1, int(round(cfg["warmup_ratio"] * total_steps)))
    print(f"effective batch {bs*accum*n_gpus()}, {steps_per_epoch} steps/epoch, {total_steps} total, warmup {warmup}")

    sft_args = SFTConfig(
        output_dir=str(out_dir / "checkpoints"),
        per_device_train_batch_size=bs,
        per_device_eval_batch_size=bs,
        gradient_accumulation_steps=accum,
        learning_rate=float(cfg["lr"]),
        lr_scheduler_type=cfg["lr_scheduler"],
        warmup_steps=warmup,
        weight_decay=cfg["weight_decay"],
        num_train_epochs=cfg["epochs"],
        max_steps=args.max_steps,
        max_length=cfg["max_length"],
        packing=False,
        eos_token=IM_END,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=cfg["eval_every_steps"],
        eval_on_start=False,
        save_strategy="steps",
        save_steps=cfg["save_every_steps"],
        save_total_limit=cfg["save_total_limit"],
        gradient_checkpointing=cfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to=cfg["report_to"],
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        dataloader_num_workers=0,
        dataset_num_proc=1,
        optim=cfg.get("optim") or ("adamw_torch_fused" if torch.cuda.is_available() else "adamw_torch"),
        use_cpu=not torch.cuda.is_available(),
        **precision_flags(cfg["precision"]),
    )
    trainer = SFTTrainer(
        model=model, args=sft_args, train_dataset=train, eval_dataset=val, processing_class=tok, peft_config=peft_config
    )
    total, trainable = count_params(trainer.model)
    print(f"params total={total/1e6:.1f}M trainable={trainable/1e6:.1f}M")

    # sanity: show exactly which tokens receive loss for one example
    ex = trainer.train_dataset[0]
    lab = ex["labels"] if "labels" in ex else None
    if lab is not None:
        ids = ex["input_ids"]
        tgt = [i for i, l in zip(ids, lab) if l != -100]
        print("LOSS-MASK CHECK -> trained-on text:", repr(tok.decode(tgt)[:200]))
    else:
        print("train example keys:", list(ex.keys()))

    ckpts = sorted(glob.glob(str(out_dir / "checkpoints" / "checkpoint-*")), key=lambda p: int(p.split("-")[-1]))
    t0 = time.time()
    trainer.train(resume_from_checkpoint=ckpts[-1] if ckpts else None)
    wall = time.time() - t0
    metrics = trainer.evaluate()

    model = trainer.model
    if cfg["method"] == "lora":
        model.save_pretrained(out_dir / "adapter")
        model = model.merge_and_unload()
    final = out_dir / "final"
    model.config.use_cache = True
    # generation must stop at <|im_end|> (chat) and <|endoftext|> (document end)
    model.generation_config.eos_token_id = [tok.convert_tokens_to_ids(IM_END), tok.convert_tokens_to_ids(EOS)]
    model.generation_config.pad_token_id = tok.convert_tokens_to_ids(EOS)
    model.generation_config.do_sample = False
    for k in ("temperature", "top_p", "top_k"):
        setattr(model.generation_config, k, None)
    model.to(torch.bfloat16 if cfg.get("save_dtype", "bfloat16") == "bfloat16" else torch.float32)
    model.save_pretrained(final, safe_serialization=True)
    tok.save_pretrained(final)
    write_json(out_dir / "train_info.json", {"cfg": cfg, "wall_seconds": round(wall, 1), "final_eval": metrics,
                                              "params_total": total, "params_trainable": trainable, "n_train": len(train)})
    write_json(out_dir / "log_history.json", trainer.state.log_history)
    if cfg.get("cleanup_checkpoints", True):
        import shutil

        shutil.rmtree(out_dir / "checkpoints", ignore_errors=True)
    print("saved ->", final)


if __name__ == "__main__":
    main()
