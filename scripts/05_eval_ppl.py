#!/usr/bin/env python
"""Held-out perplexity evaluation (Urdu in-domain / OOD, English).

For every validation stream in <data_dir>/val/*.bin we report
  * token-level perplexity   exp(mean NLL per token)
  * bits-per-byte (BPB)      total NLL / ln2 / UTF-8 bytes of the scored text   <- tokenizer independent
  * per-block NLLs (npz) so that differences between models can be bootstrapped (paired).
Aggregates: ur_val (all val_ur_* sets), en_val (all val_en_* sets), ur_ood, en_ood - token-weighted.

  python scripts/05_eval_ppl.py --model Qwen/Qwen2.5-0.5B --name base
  python scripts/05_eval_ppl.py --model runs/cpt/cpt_u75/final --name cpt_u75
"""
from __future__ import annotations

import argparse
import glob
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from urdu_llm.blocks import open_stream, single_stream_dataset
from urdu_llm.common import ROOT, read_json, torch_device_and_dtype, write_json


@torch.no_grad()
def block_nlls(model, ds, device, bs: int) -> np.ndarray:
    """Sum of NLL (nats) over the L-1 predicted tokens of each block."""
    out = []
    for i in range(0, len(ds), bs):
        ids = torch.stack([torch.from_numpy(ds[j]["input_ids"]) for j in range(i, min(i + bs, len(ds)))]).to(device)
        logits = model(input_ids=ids).logits[:, :-1].float()
        nll = torch.nn.functional.cross_entropy(logits.transpose(1, 2), ids[:, 1:], reduction="none")
        out.append(nll.sum(1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data_dir", default=str(ROOT / "data" / "cpt"))
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"], help="fp32 by default: exact scoring, no fp16 overflow")
    ap.add_argument("--max_blocks", type=int, default=None, help="debug: cap blocks per set")
    ap.add_argument("--out_dir", default=str(ROOT / "results" / "ppl"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = getattr(torch, args.dtype)
    model_path = str(ROOT / args.model) if (ROOT / args.model).exists() else args.model
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).to(device).eval()
    meta = read_json(Path(args.data_dir) / "val" / "meta.json")

    res, per_block = {}, {}
    t0 = time.time()
    for f in sorted(glob.glob(str(Path(args.data_dir) / "val" / "*.bin"))):
        name = Path(f).stem
        ds = single_stream_dataset(open_stream(f), args.seq_len, args.max_blocks)
        nll = block_nlls(model, ds, device, args.batch_size)
        n_tok = len(ds) * (args.seq_len - 1)
        # bytes were measured over all blocks; rescale when only a prefix is scored
        n_bytes = meta[name]["scored_bytes"] * len(ds) / meta[name]["blocks"]
        res[name] = {
            "blocks": len(ds), "tokens": n_tok, "nll_per_token": float(nll.sum() / n_tok),
            "ppl": float(math.exp(nll.sum() / n_tok)), "bpb": float(nll.sum() / math.log(2) / n_bytes),
            "bytes_per_token": n_bytes / n_tok,
        }
        per_block[name] = nll
        print(f"{args.name:>22} {name:<22} ppl={res[name]['ppl']:9.2f}  bpb={res[name]['bpb']:.4f}")

    def agg(prefix):
        names = [n for n in res if n.startswith(prefix)]
        if not names:
            return None
        tok = sum(res[n]["tokens"] for n in names)
        nll = sum(per_block[n].sum() for n in names)
        byt = sum(res[n]["tokens"] * res[n]["bytes_per_token"] for n in names)
        return {"tokens": tok, "ppl": float(math.exp(nll / tok)), "bpb": float(nll / math.log(2) / byt), "nll_per_token": float(nll / tok)}

    for key, pre in (("ur_val", "val_ur"), ("en_val", "val_en"), ("ur_ood", "ood_ur"), ("en_ood", "ood_en")):
        a = agg(pre)
        if a:
            res[f"AGG_{key}"] = a
    out = Path(args.out_dir)
    write_json(out / f"{args.name}.json", {"model": args.model, "seconds": round(time.time() - t0, 1), "sets": res})
    np.savez_compressed(out / f"{args.name}.npz", **per_block)
    print("saved", out / f"{args.name}.json")


if __name__ == "__main__":
    main()
