#!/usr/bin/env python
"""Minimalist, classic bilingual (Urdu / English) chat interface for Qwen2.5-0.5B CPT + SFT.

  python app/demo.py                                                       # loads AhmedIbrahim491/qwen2.5-0.5b-urdu-en-chat
  python app/demo.py --model runs/sft/sft_from_cpt_u80/final               # local checkpoint
  python app/demo.py --model Qwen/Qwen2.5-0.5B-Instruct --smoke            # one-shot self-test, no UI

Compatible with Gradio 6.x (and Hugging Face Spaces via the MODEL_ID env var). Runs on CPU or GPU.
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from urdu_llm.common import EOS, IM_END, SYSTEM_PROMPT
from urdu_llm.text_clean import detect_lang

DEFAULT_MODEL = "AhmedIbrahim491/qwen2.5-0.5b-urdu-en-chat"

SUGGESTIONS = [
    ("Urdu QA · پاکستان کے چار صوبے", "پاکستان کے چار صوبوں کے نام بتائیں اور ہر ایک کی ایک خاصیت لکھیں۔"),
    ("English QA · Why is the sky blue?", "Explain in three concise sentences why the sky is blue."),
    ("Translate EN → UR · Library", "Translate to Urdu: The library opens at nine o'clock every morning."),
    ("Translate UR → EN · Match", "اس جملے کا انگریزی میں ترجمہ کریں: بارش کی وجہ سے آج کا میچ منسوخ کر دیا گیا ہے۔"),
    ("Urdu Tips · صحت مند زندگی", "صحت مند رہنے کے لیے پانچ مفید مشورے دیں۔"),
    ("Summarize · Honeybees", "Summarize: Honeybees pollinate a large share of crops, yet their numbers are declining due to pesticides and habitat loss."),
]

CLASSIC_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;1,6..72,400&family=Inter:wght@400;500&family=Noto+Nastaliq+Urdu:wght@400;500&display=swap');

:root, .dark, html, body {
  color-scheme: light !important;
  --paper: #faf9f6;
  --surface: #ffffff;
  --sand: #f1efe9;
  --border: #e4e1d9;
  --border-strong: #cbc6ba;
  --ink: #1b1a17;
  --muted: #6e6a61;
  --accent: #1b1a17;
  --accent-hover: #35332d;
  --background-fill-primary: #faf9f6 !important;
  --background-fill-secondary: #ffffff !important;
  --block-background-fill: #ffffff !important;
  --block-border-color: #e4e1d9 !important;
  --body-background-fill: #faf9f6 !important;
  --body-text-color: #1b1a17 !important;
  --body-text-color-subdued: #6e6a61 !important;
  --panel-background-fill: #faf9f6 !important;
  --border-color-primary: #e4e1d9 !important;
  --input-background-fill: #ffffff !important;
  --input-border-color: #cbc6ba !important;
}

html, body, gradio-app, .gradio-container, .main, .wrap, .contain {
  background: var(--paper) !important;
  color: var(--ink) !important;
  font-family: "Inter", "Segoe UI", Tahoma, sans-serif !important;
}

.gradio-container {
  max-width: 780px !important;
  margin: 0 auto !important;
  padding: 18px 20px 20px 20px !important;
}

footer { display: none !important; }

/* Masthead */
.masthead {
  text-align: center;
  padding: 2px 0 12px 0;
  border-bottom: 1px solid var(--border);
  margin-bottom: 10px;
}
.masthead h1 {
  font-family: "Newsreader", Georgia, "Times New Roman", serif !important;
  font-weight: 500 !important;
  font-size: 26px !important;
  letter-spacing: -0.015em;
  color: var(--ink) !important;
  margin: 0 0 4px 0 !important;
  line-height: 1.2 !important;
}
.masthead p {
  font-size: 12px !important;
  color: var(--muted) !important;
  margin: 0 !important;
  letter-spacing: 0.01em;
}
.masthead code {
  background: var(--sand) !important;
  color: #3a3730 !important;
  padding: 1px 6px !important;
  border-radius: 4px !important;
  font-size: 11px !important;
  border: 1px solid var(--border) !important;
}
.masthead .ur-mark {
  font-family: "Noto Nastaliq Urdu", Tahoma, serif;
  font-size: 16px;
  font-weight: 400;
  margin-left: 8px;
  color: var(--muted);
}

/* Chat Window */
#chat-window {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
}
#chat-window > .wrapper, #chat-window .bubble-wrap {
  background: transparent !important;
  padding: 4px 2px !important;
}
#chat-window .message-row {
  margin-bottom: 10px !important;
}
#chat-window .message {
  font-size: 14.5px !important;
  line-height: 1.72 !important;
  border-radius: 12px !important;
  box-shadow: none !important;
  unicode-bidi: plaintext !important;
  font-family: "Inter", "Noto Nastaliq Urdu", "Segoe UI", Tahoma, sans-serif !important;
}
#chat-window .message p {
  unicode-bidi: plaintext !important;
  text-align: start !important;
  margin: 0 0 6px 0 !important;
  color: var(--ink) !important;
}
#chat-window .message p:last-child {
  margin-bottom: 0 !important;
}
#chat-window .user {
  background: var(--sand) !important;
  border: 1px solid var(--border) !important;
  color: var(--ink) !important;
  padding: 10px 14px !important;
}
#chat-window .bot {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  color: var(--ink) !important;
  padding: 11px 15px !important;
}

/* Starter Suggestion Area (transparent, zero dark box) */
#suggest-group, #suggest-group .styler, #suggest-group .form, #suggest-group > div {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
  gap: 6px !important;
}
.suggest-label {
  font-size: 10.5px !important;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  color: var(--muted) !important;
  margin: 2px 0 4px 2px !important;
}
button.suggest-btn, .suggest-btn {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 8px !important;
  color: var(--ink) !important;
  font-family: "Inter", "Noto Nastaliq Urdu", Tahoma, sans-serif !important;
  font-size: 12.2px !important;
  font-weight: 400 !important;
  text-align: left !important;
  padding: 7px 12px !important;
  line-height: 1.45 !important;
  transition: background 140ms ease, border-color 140ms ease !important;
  box-shadow: none !important;
  justify-content: flex-start !important;
  white-space: nowrap !important;
  overflow: hidden !important;
  text-overflow: ellipsis !important;
}
button.suggest-btn:hover, .suggest-btn:hover {
  background: var(--sand) !important;
  border-color: var(--border-strong) !important;
}

/* Composer Card */
#composer {
  background: var(--surface) !important;
  border: 1px solid var(--border-strong) !important;
  border-radius: 12px !important;
  padding: 7px 9px 7px 13px !important;
  margin-top: 10px !important;
  gap: 8px !important;
  align-items: center !important;
  box-shadow: 0 1px 3px rgba(27,26,23,0.04) !important;
}
#composer textarea {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  color: var(--ink) !important;
  font-size: 14px !important;
  line-height: 1.55 !important;
  padding: 4px 2px !important;
  unicode-bidi: plaintext !important;
  font-family: "Inter", "Noto Nastaliq Urdu", "Segoe UI", Tahoma, sans-serif !important;
  resize: none !important;
}
#composer textarea::placeholder {
  color: #8f8a80 !important;
}
#composer textarea:focus {
  outline: none !important;
  box-shadow: none !important;
}
#composer .block, #composer .form, #composer label {
  border: none !important;
  background: transparent !important;
  box-shadow: none !important;
  padding: 0 !important;
}

#send-btn {
  background: var(--accent) !important;
  color: #ffffff !important;
  border: 1px solid var(--accent) !important;
  border-radius: 8px !important;
  font-size: 13px !important;
  font-weight: 500 !important;
  padding: 0 18px !important;
  min-width: 74px !important;
  height: 36px !important;
  box-shadow: none !important;
}
#send-btn:hover { background: var(--accent-hover) !important; }

#clear-btn {
  background: transparent !important;
  color: var(--muted) !important;
  border: 1px solid var(--border) !important;
  border-radius: 8px !important;
  font-size: 12.5px !important;
  font-weight: 400 !important;
  padding: 0 12px !important;
  height: 36px !important;
  box-shadow: none !important;
}
#clear-btn:hover {
  color: var(--ink) !important;
  border-color: var(--border-strong) !important;
  background: var(--sand) !important;
}

/* Collapsed Parameters Accordion */
#params-box {
  background: transparent !important;
  border: 1px solid var(--border) !important;
  border-radius: 8px !important;
  margin-top: 8px !important;
  box-shadow: none !important;
}
#params-box > button, #params-box .label-wrap {
  background: transparent !important;
  font-size: 12px !important;
  color: var(--muted) !important;
  font-weight: 500 !important;
}

/* Subtle Footer */
.colophon {
  text-align: center;
  font-size: 11px !important;
  color: var(--muted) !important;
  margin-top: 12px !important;
  padding-top: 9px !important;
  border-top: 1px solid var(--border);
  letter-spacing: 0.01em;
}
.colophon a {
  color: var(--ink) !important;
  text-decoration: underline;
  text-decoration-color: var(--border-strong);
  text-underline-offset: 2px;
}
"""


def load(model_id: str):
    local = Path(model_id)
    if not local.exists():
        local = Path(__file__).resolve().parents[1] / model_id
    path = str(local) if local.exists() else model_id
    tok = AutoTokenizer.from_pretrained(path)
    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else (torch.float16 if torch.cuda.is_available() else torch.float32)
    )
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype)
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    return tok, model


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)


def build_respond(tok, model):
    eos_ids = [tok.convert_tokens_to_ids(IM_END), tok.convert_tokens_to_ids(EOS)]

    def respond(message, history, system_prompt, max_new_tokens, temperature, repetition_penalty, pace_ms=22):
        msgs = [{"role": "system", "content": system_prompt or SYSTEM_PROMPT}]
        for h in history or []:
            msgs.append({"role": h["role"], "content": _text(h["content"])})
        msgs.append({"role": "user", "content": _text(message)})
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tok(text, return_tensors="pt").to(model.device)
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        kw = dict(
            **enc,
            streamer=streamer,
            max_new_tokens=int(max_new_tokens),
            repetition_penalty=float(repetition_penalty),
            eos_token_id=eos_ids,
            pad_token_id=eos_ids[1],
            do_sample=float(temperature) > 0,
        )
        if float(temperature) > 0:
            kw.update(temperature=float(temperature), top_p=0.9)
        threading.Thread(target=model.generate, kwargs=kw, daemon=True).start()
        out = ""
        delay = max(0.0, float(pace_ms) / 1000.0)
        for piece in streamer:
            out += piece
            yield out
            if delay:
                time.sleep(delay)

    return respond


def build_demo(respond, model_label: str = DEFAULT_MODEL):
    import gradio as gr

    short_model = model_label.split("/")[-1] if "/" in model_label else model_label

    with gr.Blocks(title="Urdu–English Assistant") as demo:
        gr.HTML(
            f"""
            <div class="masthead">
              <h1>Bilingual Assistant <span class="ur-mark">اردو · English</span></h1>
              <p>Compact Qwen2.5-0.5B &nbsp;·&nbsp; Continual Pre-Training &amp; ChatML SFT &nbsp;·&nbsp; <code>{short_model}</code></p>
            </div>
            """
        )

        chatbot = gr.Chatbot(
            value=[],
            elem_id="chat-window",
            show_label=False,
            height=330,
            autoscroll=True,
            layout="bubble",
            buttons=["copy"],
            placeholder=(
                "<div style='text-align:center; padding: 28px 12px;'>"
                "<p style='font-family:Newsreader,Georgia,serif;font-size:19px;color:#1b1a17;margin-bottom:6px;'>Ask in Urdu or English</p>"
                "<p style='font-size:13px;color:#6e6a61;'>Replies naturally match your language unless you ask for a translation.</p>"
                "</div>"
            ),
        )

        with gr.Column(visible=True, elem_id="suggest-group") as suggest_group:
            gr.HTML('<div class="suggest-label">Suggested prompts</div>')
            suggest_btns = []
            for i in range(0, len(SUGGESTIONS), 2):
                with gr.Row():
                    for label_text, prompt in SUGGESTIONS[i : i + 2]:
                        b = gr.Button(label_text, elem_classes=["suggest-btn"], scale=1)
                        suggest_btns.append((b, prompt))

        with gr.Row(elem_id="composer"):
            msg = gr.Textbox(
                placeholder="Write a message in Urdu or English…  (Shift+Enter for new line)",
                show_label=False,
                lines=1,
                max_lines=5,
                scale=8,
                container=False,
            )
            clear_btn = gr.Button("New", elem_id="clear-btn", scale=0, min_width=60)
            send_btn = gr.Button("Send", elem_id="send-btn", scale=0, min_width=78)

        with gr.Accordion("Model parameters", open=False, elem_id="params-box"):
            sys_box = gr.Textbox(SYSTEM_PROMPT, label="System prompt", lines=2)
            with gr.Row():
                max_tok = gr.Slider(32, 512, 224, step=16, label="Max new tokens")
                temp = gr.Slider(0.0, 1.0, 0.0, step=0.05, label="Temperature (0 = greedy)")
                rep_pen = gr.Slider(1.0, 1.3, 1.12, step=0.01, label="Repetition penalty")
                pace = gr.Slider(0, 80, 22, step=2, label="Reading pace (ms / token)")

        gr.HTML(
            """
            <div class="colophon">
              Research prototype · 0.5B parameters (may produce factual errors or repetition on long prompts) ·
              <a href="https://huggingface.co/AhmedIbrahim491/qwen2.5-0.5b-urdu-en-chat" target="_blank">Model Card</a> ·
              <a href="https://github.com/AhmedIbrahim464503/-urdu-en-qwen2.5-0.5b" target="_blank">Repository</a>
            </div>
            """
        )

        def on_user(user_text, history):
            text = (user_text or "").strip()
            if not text:
                return "", history or [], gr.update()
            hist = list(history or []) + [{"role": "user", "content": text}]
            return "", hist, gr.update(visible=False)

        def on_bot(history, system_prompt, max_new_tokens, temperature, repetition_penalty, pace_ms):
            if not history or history[-1].get("role") != "user":
                yield history
                return
            user_text = _text(history[-1]["content"])
            prior = history[:-1]
            out_hist = prior + [{"role": "user", "content": user_text}, {"role": "assistant", "content": ""}]
            yield out_hist
            for partial in respond(user_text, prior, system_prompt, max_new_tokens, temperature, repetition_penalty, pace_ms):
                out_hist = prior + [{"role": "user", "content": user_text}, {"role": "assistant", "content": partial}]
                yield out_hist

        def on_reset():
            return "", [], gr.update(visible=True)

        msg.submit(on_user, [msg, chatbot], [msg, chatbot, suggest_group], queue=False).then(
            on_bot, [chatbot, sys_box, max_tok, temp, rep_pen, pace], chatbot
        )
        send_btn.click(on_user, [msg, chatbot], [msg, chatbot, suggest_group], queue=False).then(
            on_bot, [chatbot, sys_box, max_tok, temp, rep_pen, pace], chatbot
        )
        clear_btn.click(on_reset, [], [msg, chatbot, suggest_group], queue=False)

        for btn, prompt_text in suggest_btns:
            btn.click(
                lambda h, p=prompt_text: on_user(p, h),
                [chatbot],
                [msg, chatbot, suggest_group],
                queue=False,
            ).then(
                on_bot, [chatbot, sys_box, max_tok, temp, rep_pen, pace], chatbot
            )

    return demo


def build_theme():
    import gradio as gr

    return gr.themes.Base(
        font=[gr.themes.GoogleFont("Inter"), "Segoe UI", "Tahoma", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "Consolas", "monospace"],
    ).set(
        body_background_fill="#faf9f6",
        body_text_color="#1b1a17",
        block_background_fill="#ffffff",
        block_border_color="#e4e1d9",
        block_shadow="none",
        button_primary_background_fill="#1b1a17",
        button_primary_background_fill_hover="#35332d",
        button_primary_text_color="#ffffff",
        input_background_fill="#ffffff",
        input_border_color="#cbc6ba",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL_ID", DEFAULT_MODEL))
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="generate one reply and exit")
    ap.add_argument("--build_only", action="store_true", help="construct the Gradio UI and exit (CI check)")
    args = ap.parse_args()

    tok, model = load(args.model)
    respond = build_respond(tok, model)
    if args.smoke:
        last = ""
        for last in respond("What is the capital of Japan?", [], SYSTEM_PROMPT, 40, 0.0, 1.1, pace_ms=0):
            pass
        print("SMOKE OK ->", repr(last), "| lang:", detect_lang(last))
        return

    demo = build_demo(respond, model_label=args.model)
    if args.build_only:
        print("UI BUILD OK")
        return
    demo.queue().launch(
        share=args.share,
        css=CLASSIC_CSS,
        theme=build_theme(),
        js="() => { document.documentElement.classList.remove('dark'); document.body.classList.remove('dark'); }",
    )


if __name__ == "__main__":
    main()
