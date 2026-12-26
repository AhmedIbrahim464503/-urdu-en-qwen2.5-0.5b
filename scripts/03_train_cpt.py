#!/usr/bin/env python
"""Stage 2: Continual pre-training of Qwen2.5-0.5B on the Urdu + English-replay mixture.

Examples
--------
  python scripts/03_train_cpt.py --set name=cpt_u75 urdu_share=0.75
  python scripts/03_train_cpt.py --set name=cpt_u50 urdu_share=0.50          # ablation arm
  python scripts/03_train_cpt.py --set name=cpt_u75_lora method=lora lr=2e-4  # LoRA variant
Resume after a Kaggle/Colab disconnect by re-running the same command (the latest checkpoint is picked up).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, default_data_collator

from urdu_llm.blocks import build_arm, open_stream, single_stream_dataset
from urdu_llm.common import ROOT, auto_batch_size, count_params, load_config, n_gpus, seed_everything, write_json


def precision_flags(mode: str) -> dict:
    if mode == "auto":
        if torch.cuda.is_available():
            return {"bf16": True} if torch.cuda.is_bf16_supported() else {"fp16": True}
        return {}
    return {"bf16": mode == "bf16", "fp16": mode == "fp16"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "cpt.yaml"))
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--max_steps", type=int, default=None, help="debug: stop early")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    seed_everything(cfg["seed"])

    data_dir = ROOT / cfg["data_dir"]
    out_dir = ROOT / cfg["out_dir"] / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    L = cfg["seq_len"]

    if (ROOT / cfg["model"]).exists():  # local checkpoint (e.g. the vocabulary-extended model) given relative to the repo
        cfg["model"] = str(ROOT / cfg["model"])
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    ur, en = open_stream(data_dir / "ur_train.bin"), open_stream(data_dir / "en_train.bin")
    train_ds, arm_info = build_arm(ur, en, L, int(cfg["total_tokens"]), float(cfg["urdu_share"]), cfg["seed"])
    print("arm:", arm_info)

    evals = {}
    for f in sorted(glob.glob(str(data_dir / "val" / "*.bin"))):
        evals[Path(f).stem] = single_stream_dataset(open_stream(f), L, cfg["eval_max_blocks"])
    print("eval sets:", {k: len(v) for k, v in evals.items()})

    # ---- model ---------------------------------------------------------------------------------
    # fp32 master weights + autocast: pure-bf16 AdamW silently drops small updates (lr ~3e-5).
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=torch.float32, attn_implementation="sdpa")
    model.config.use_cache = False
    if cfg["method"] == "lora":
        from peft import LoraConfig, get_peft_model

        lc = cfg["lora"]
        peft_cfg = LoraConfig(
            r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"], task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, peft_cfg)
        if lc.get("train_embeddings", False):
            # Qwen2.5-0.5B ties embed_tokens and lm_head, so one tensor covers both. Urdu needs new input/output
            # representations; adapters on the linear layers alone cannot reshape them.
            model.get_input_embeddings().weight.requires_grad_(True)
        if cfg["gradient_checkpointing"]:
            model.enable_input_require_grads()
    total, trainable = count_params(model)
    print(f"params total={total/1e6:.1f}M trainable={trainable/1e6:.1f}M ({100*trainable/total:.2f} %)")

    # ---- schedule bookkeeping ----------------------------------------------------------------------
    bs = auto_batch_size(cfg["per_device_batch_size"])
    accum = max(1, cfg["tokens_per_step"] // (bs * L * n_gpus()))
    steps = len(train_ds) // (bs * accum * n_gpus())
    warmup = max(1, int(round(cfg["warmup_ratio"] * steps)))
    print(f"batch={bs} x accum={accum} x gpus={n_gpus()} -> {bs*accum*n_gpus()*L} tokens/step, {steps} optimiser steps, warmup {warmup}")

    targs = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        per_device_train_batch_size=bs,
        per_device_eval_batch_size=max(1, bs),
        gradient_accumulation_steps=accum,
        learning_rate=float(cfg["lr"]),
        lr_scheduler_type="cosine_with_min_lr",
        lr_scheduler_kwargs={"min_lr_rate": cfg["min_lr_ratio"]},
        warmup_steps=warmup,
        weight_decay=cfg["weight_decay"],
        adam_beta1=cfg["adam_beta1"],
        adam_beta2=cfg["adam_beta2"],
        max_grad_norm=cfg["max_grad_norm"],
        num_train_epochs=1,
        max_steps=args.max_steps if args.max_steps else steps,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=cfg["eval_every_steps"],
        eval_on_start=True,
        save_strategy="steps",
        save_steps=cfg["save_every_steps"],
        save_total_limit=cfg["save_total_limit"],
        gradient_checkpointing=cfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to=cfg["report_to"],
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        dataloader_num_workers=0,
        remove_unused_columns=False,
        optim=cfg.get("optim") or ("adamw_torch_fused" if torch.cuda.is_available() else "adamw_torch"),
        use_cpu=not torch.cuda.is_available(),
        **precision_flags(cfg["precision"]),
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=evals,
        data_collator=default_data_collator,
        processing_class=tok,
    )
    ckpts = sorted(glob.glob(str(out_dir / "checkpoints" / "checkpoint-*")), key=lambda p: int(p.split("-")[-1]))
    t0 = time.time()
    trainer.train(resume_from_checkpoint=ckpts[-1] if ckpts else None)
    wall = time.time() - t0

    # ---- final eval, save ---------------------------------------------------------------------
    final_metrics = trainer.evaluate()
    if cfg["method"] == "lora":
        model.save_pretrained(out_dir / "adapter")
        model = model.merge_and_unload()
    final_dir = out_dir / "final"
    model.config.use_cache = True
    # Qwen is distributed in bf16; storing the CPT checkpoint in bf16 halves disk (Kaggle gives ~20 GB) and Hub size.
    model.to(torch.bfloat16 if cfg.get("save_dtype", "bfloat16") == "bfloat16" else torch.float32)
    model.save_pretrained(final_dir, safe_serialization=True)
    tok.save_pretrained(final_dir)
    seen = arm_info["total_blocks"] * L
    info = {
        "cfg": cfg, "arm": arm_info, "params_total": total, "params_trainable": trainable,
        "optimizer_steps": trainer.state.global_step, "train_tokens": seen, "wall_seconds": round(wall, 1),
        "tokens_per_second": round(seen / max(wall, 1), 1),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
        "final_eval": final_metrics,
    }
    write_json(out_dir / "train_info.json", info)
    write_json(out_dir / "log_history.json", trainer.state.log_history)
    if cfg.get("cleanup_checkpoints", True):  # optimizer-state checkpoints are ~6 GB each; keep only the final weights
        import shutil

        shutil.rmtree(out_dir / "checkpoints", ignore_errors=True)
    print("saved ->", final_dir)


if __name__ == "__main__":
    main()
