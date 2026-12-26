"""Shared helpers: paths, seeding, IO, config, chat format."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL = "Qwen/Qwen2.5-0.5B"
INSTRUCT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
EOS = "<|endoftext|>"
IM_START, IM_END = "<|im_start|>", "<|im_end|>"

# One fixed system prompt for every SFT example *and* every evaluation of our own models, so that
# language-consistency is learnt from the prompt/user turn and not from a hidden language tag.
SYSTEM_PROMPT = (
    "You are a helpful bilingual assistant fluent in Urdu and English. "
    "Always reply in the same language as the user's request, unless the user asks for a translation."
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:  # pragma: no cover
        pass


def load_config(path: str | os.PathLike, overrides: list[str] | None = None) -> dict:
    """Load YAML and apply ``key.sub=value`` overrides (values parsed as YAML scalars)."""
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    for ov in overrides or []:
        k, _, v = ov.partition("=")
        cur = cfg
        parts = k.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = yaml.safe_load(v)
    return cfg


def read_jsonl(path: str | os.PathLike) -> Iterator[dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | os.PathLike, rows: Iterable[dict]) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def write_json(path: str | os.PathLike, obj: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def read_json(path: str | os.PathLike) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def chat_messages(user: str, system: str | None = SYSTEM_PROMPT) -> list[dict]:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    return msgs


def torch_device_and_dtype():
    """Pick device + dtype: bf16 on Ampere+, fp16 on older CUDA, fp32 on CPU."""
    import torch

    if torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return "cuda", torch.bfloat16
        return "cuda", torch.float16
    return "cpu", torch.float32


def count_params(model) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def n_gpus() -> int:
    import torch

    return max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 1


def auto_batch_size(requested) -> int:
    """Per-device micro-batch. 'auto' picks from GPU memory because the fp32 logits tensor (bs x 1024 x 151,936 x 4 B,
    plus its gradient) dominates memory on Qwen's 152k vocabulary: bs=8 needs ~10 GB for logits alone."""
    if requested != "auto":
        return int(requested)
    import torch

    if not torch.cuda.is_available():
        return 2
    gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    return 2 if gb < 20 else 4 if gb < 30 else 8 if gb < 45 else 16
