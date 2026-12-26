#!/usr/bin/env python
"""Live demo: bilingual (Urdu / English) chat with the fine-tuned Qwen2.5-0.5B.

  python app/demo.py --model runs/sft/sft_from_cpt_u75/final              # local checkpoint
  python app/demo.py --model <your-hf-username>/qwen2.5-0.5b-urdu-en-chat   # Hub model
  python app/demo.py --model Qwen/Qwen2.5-0.5B-Instruct --smoke           # one-shot self-test, no UI

The same file works as a Hugging Face Space (`app.py`): set the MODEL_ID environment variable. Runs on CPU (0.5B).
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from urdu_llm.common import EOS, IM_END, SYSTEM_PROMPT, chat_messages
from urdu_llm.text_clean import detect_lang

EXAMPLES = [
    ["پاکستان کے چار صوبوں کے نام بتائیں اور ہر ایک کی ایک خاصیت لکھیں۔"],
    ["صحت مند رہنے کے لیے پانچ مفید مشورے دیں۔"],
    ["Translate to Urdu: The library opens at nine o'clock every morning."],
    ["اس جملے کا انگریزی میں ترجمہ کریں: میں کل لاہور جا رہا ہوں۔"],
    ["Explain in three sentences why the sky is blue."],
    ["Summarize: Honeybees pollinate a large share of the fruits and vegetables people eat, but their numbers are falling because of pesticides and habitat loss."],
]


def load(model_id: str):
    local = Path(model_id)
    if not local.exists():
        local = Path(__file__).resolve().parents[1] / model_id
    path = str(local) if local.exists() else model_id
    tok = AutoTokenizer.from_pretrained(path)
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else (torch.float16 if torch.cuda.is_available() else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype)
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    return tok, model


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # gradio multimodal parts
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)


def build_respond(tok, model):
    eos_ids = [tok.convert_tokens_to_ids(IM_END), tok.convert_tokens_to_ids(EOS)]

    def respond(message, history, system_prompt, max_new_tokens, temperature, repetition_penalty):
        msgs = [{"role": "system", "content": system_prompt or SYSTEM_PROMPT}]
        for h in history or []:
            msgs.append({"role": h["role"], "content": _text(h["content"])})
        msgs.append({"role": "user", "content": _text(message)})
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tok(text, return_tensors="pt").to(model.device)
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        kw = dict(**enc, streamer=streamer, max_new_tokens=int(max_new_tokens), repetition_penalty=float(repetition_penalty),
                  eos_token_id=eos_ids, pad_token_id=eos_ids[1], do_sample=temperature > 0)
        if temperature > 0:
            kw.update(temperature=float(temperature), top_p=0.9)
        threading.Thread(target=model.generate, kwargs=kw, daemon=True).start()
        out = ""
        for piece in streamer:
            out += piece
            yield out

    return respond


def build_demo(respond):
    import gradio as gr

    with gr.Blocks(title="Urdu–English Qwen2.5-0.5B") as demo:
        gr.Markdown("# اردو – English Chat  \nQwen2.5-0.5B → continual pre-training on Urdu → bilingual instruction tuning. "
                    "Ask in Urdu and it answers in Urdu; ask in English and it answers in English. "
                    "*A 0.5B model: expect mistakes and occasional hallucinations.*")
        gr.ChatInterface(
            fn=respond,
            additional_inputs=[
                gr.Textbox(SYSTEM_PROMPT, label="System prompt"),
                gr.Slider(32, 512, 256, step=16, label="Max new tokens"),
                gr.Slider(0.0, 1.2, 0.0, step=0.05, label="Temperature (0 = greedy)"),
                gr.Slider(1.0, 1.3, 1.1, step=0.01, label="Repetition penalty"),
            ],
            examples=[[e[0], SYSTEM_PROMPT, 256, 0.0, 1.1] for e in EXAMPLES],
        )
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL_ID", "AhmedIbrahim491/qwen2.5-0.5b-urdu-en-chat"))
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="generate one reply and exit")
    ap.add_argument("--build_only", action="store_true", help="construct the Gradio UI and exit (CI check)")
    args = ap.parse_args()
    tok, model = load(args.model)
    respond = build_respond(tok, model)
    if args.smoke:
        last = ""
        for last in respond("What is the capital of Japan?", [], SYSTEM_PROMPT, 40, 0.0, 1.1):
            pass
        print("SMOKE OK ->", repr(last), "| lang:", detect_lang(last))
        return

    demo = build_demo(respond)
    if args.build_only:
        print('UI BUILD OK')
        return
    demo.queue().launch(share=args.share)


if __name__ == "__main__":
    main()
