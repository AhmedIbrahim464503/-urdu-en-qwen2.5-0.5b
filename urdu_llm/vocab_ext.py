"""Vocabulary extension: graft the Assignment-1 Urdu byte-level BPE merges onto Qwen2.5's tokenizer.

Why this works
--------------
Both tokenizers are byte-level BPE. Assignment-1 stores merges as pairs of integer ids (0-255 = raw bytes, 257+i = i-th
merge); Qwen stores merges as "A B" strings over the GPT-2 byte->unicode alphabet. We translate every Assignment-1 merge
into Qwen's alphabet and **append the merges after Qwen's own merge list** (same relative order as Assignment 1, i.e.
frequency order). Qwen's merges therefore fire first (so every Urdu word Qwen already tokenises well is untouched) and the
Assignment-1 merges then fuse the remaining fragments into whole-word tokens. Measured on Belebele passages
(parallel FLORES text): Qwen 3.15 -> 1.20 tokens/word with all merges (Assignment-1's own tokenizer: 1.16).
Inserting the merges at the *front* instead was tested and is worse (1.90 at 8k merges, non-monotonic: rare rules steal
pairs from better Qwen merges), so it is not used. ASCII/Latin text never matches an Urdu merge, so English tokenisation is
unchanged (verified by tests / `verify_extension`).

Safety rules
------------
* a merge is kept only if its result contains a non-ASCII byte (never touch English/code/digits),
* both components must already exist in the vocabulary (base byte tokens, Qwen tokens or tokens added earlier),
* tokens that already exist in Qwen's vocabulary keep their id (we only add the merge pair); genuinely new tokens get fresh ids
  starting at 151,665 (right after Qwen's special tokens), so every existing id - including <|im_start|>/<|im_end|> - is stable.
"""
from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte -> printable unicode char map (the alphabet used by Qwen's BPE vocabulary)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def bytes_to_str(b: bytes) -> str:
    m = bytes_to_unicode()
    return "".join(m[x] for x in b)


def load_a1_tokenizer(path: str | Path) -> tuple[list[tuple[int, int]], dict[int, bytes]]:
    """Return (merges, id->bytes) of the Assignment-1 tokenizer.json (ids: 0..255 bytes, 256 <|endoftext|>, 257+i merges)."""
    t = json.loads(Path(path).read_text(encoding="utf-8"))
    merges = [tuple(m) for m in t["merges"]]
    tok_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    for i, (a, b) in enumerate(merges):
        tok_bytes[257 + i] = tok_bytes[a] + tok_bytes[b]
    return merges, tok_bytes


def extend_tokenizer_json(qwen_tok_json: dict, a1_path: str | Path, num_merges: int, first_new_id: int | None = None, position: str = "back") -> tuple[dict, dict]:
    """Return (new tokenizer.json dict, report). `num_merges` = how many of the first Assignment-1 merges to consider."""
    merges, tok_bytes = load_a1_tokenizer(a1_path)
    new = copy.deepcopy(qwen_tok_json)
    vocab: dict[str, int] = new["model"]["vocab"]
    n_added_special = max((a["id"] for a in new.get("added_tokens", [])), default=-1)
    next_id = first_new_id or max(max(vocab.values()), n_added_special) + 1
    # The `tokenizers` library re-numbers added (special) tokens to `len(vocab) + k` unless their strings are already in the
    # BPE vocab - which would move <|im_start|> & co. away from the ids the model was trained with. Registering them in the
    # vocab under their original ids pins them (they are still matched as added tokens before BPE, never produced by merges).
    for a in new.get("added_tokens", []):
        vocab.setdefault(a["content"], a["id"])
    front: list[str] = []
    added: list[tuple[str, int]] = []
    skipped = {"ascii_only": 0, "missing_component": 0}
    existing = 0
    b2u = bytes_to_str
    for i, (a, b) in enumerate(merges[:num_merges]):
        res = tok_bytes[257 + i]
        if all(x < 0x80 for x in res):
            skipped["ascii_only"] += 1
            continue
        sa, sb, sr = b2u(tok_bytes[a]), b2u(tok_bytes[b]), b2u(res)
        if sa not in vocab or sb not in vocab:
            skipped["missing_component"] += 1
            continue
        front.append(f"{sa} {sb}")
        if sr in vocab:
            existing += 1
        else:
            vocab[sr] = next_id
            added.append((sr, next_id))
            next_id += 1
    old_merges = new["model"]["merges"]
    fmt_pairs = isinstance(old_merges[0], list)
    new_merges = [m.split(" ", 1) if fmt_pairs else m for m in front]
    assert position in ("back", "front")
    new["model"]["merges"] = (old_merges + new_merges) if position == "back" else (new_merges + old_merges)
    report = {
        "considered_merges": min(num_merges, len(merges)),
        "merge_rules_added": len(front),
        "position": position,
        "new_tokens": len(added),
        "merge_results_already_in_qwen_vocab": existing,
        "skipped": skipped,
        "first_new_id": added[0][1] if added else None,
        "last_new_id": added[-1][1] if added else None,
    }
    return new, {"report": report, "added": added}


def load_hf_tokenizer_from_json(tok_json: dict, template_dir: str | Path, out_dir: str | Path):
    """Write `tok_json` + the original tokenizer config/chat-template files to out_dir and load it with AutoTokenizer."""
    import shutil

    from transformers import AutoTokenizer

    out_dir, template_dir = Path(out_dir), Path(template_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in template_dir.iterdir():
        if f.name != "tokenizer.json" and f.suffix in (".json", ".jinja", ".txt") and f.name not in ("model.safetensors.index.json",):
            if f.name in ("config.json", "generation_config.json"):
                continue
            shutil.copy(f, out_dir / f.name)
    (out_dir / "tokenizer.json").write_text(json.dumps(tok_json, ensure_ascii=False), encoding="utf-8")
    return AutoTokenizer.from_pretrained(out_dir)


def init_new_embeddings(model, orig_tok, new_tokens: list[tuple[str, int]], noise_std: float = 0.0) -> None:
    """Initialise rows of new tokens as the mean embedding of the original-Qwen sub-tokens that spelled them
    (Chinese-LLaMA / 'mean of sub-token embeddings' initialisation). `new_tokens` = [(byte-level-unicode string, new id)].
    With tied embeddings (Qwen2.5-0.5B) the single matrix serves as input embedding and LM head."""
    import torch

    emb = model.get_input_embeddings().weight
    head = model.get_output_embeddings().weight if model.get_output_embeddings() is not None else None
    bpe = orig_tok.backend_tokenizer.model
    with torch.no_grad():
        for s, nid in new_tokens:
            pieces = [t.id for t in bpe.tokenize(s)]
            if not pieces:
                continue
            vec = emb[pieces].float().mean(0)
            if noise_std:
                vec = vec + noise_std * torch.randn_like(vec)
            emb[nid] = vec.to(emb.dtype)
            if head is not None and head.data_ptr() != emb.data_ptr():
                head[nid] = head[pieces].float().mean(0).to(head.dtype)


def fertility(tok, texts: list[str]) -> dict:
    n_tok = sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts)
    n_words = sum(len(t.split()) for t in texts)
    n_chars = sum(len(t) for t in texts)
    n_bytes = sum(len(t.encode("utf-8")) for t in texts)
    return {"tokens": n_tok, "tokens_per_word": n_tok / max(n_words, 1), "chars_per_token": n_chars / max(n_tok, 1), "bytes_per_token": n_bytes / max(n_tok, 1)}


def verify_extension(orig_tok, ext_tok, urdu_texts: list[str], other_texts: list[str]) -> dict:
    """Round-trip + invariance checks. other_texts = English/code/numbers/CJK/emoji (must tokenise IDENTICALLY)."""
    rt_bad = [t[:40] for t in urdu_texts + other_texts if ext_tok.decode(ext_tok(t, add_special_tokens=False)["input_ids"]) != t]
    changed = [t[:40] for t in other_texts if ext_tok(t, add_special_tokens=False)["input_ids"] != orig_tok(t, add_special_tokens=False)["input_ids"]]
    special_same = all(ext_tok.convert_tokens_to_ids(s) == orig_tok.convert_tokens_to_ids(s) for s in ("<|endoftext|>", "<|im_start|>", "<|im_end|>"))
    return {"roundtrip_failures": rt_bad, "non_urdu_texts_changed": changed, "special_token_ids_unchanged": special_same,
            "n_urdu": len(urdu_texts), "n_other": len(other_texts)}
