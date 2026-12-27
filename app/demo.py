#!/usr/bin/env python
"""Classic two-pane bilingual (Urdu / English) chat interface for Qwen2.5-0.5B CPT + SFT.

  python app/demo.py                                                       # loads AhmedIbrahim491/qwen2.5-0.5b-urdu-en-chat-v2
  python app/demo.py --share                                               # also creates a temporary gradio.live link
  python app/demo.py --model runs/sft/sft_from_cpt_u80/final               # local checkpoint
  python app/demo.py --model Qwen/Qwen2.5-0.5B-Instruct --smoke            # one-shot self-test, no UI

Compatible with Gradio 6.x and Hugging Face Spaces (MODEL_ID env var). Runs on CPU or GPU.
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
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

from urdu_llm.common import EOS, IM_END, SYSTEM_PROMPT
from urdu_llm.text_clean import detect_lang

DEFAULT_MODEL = "AhmedIbrahim491/qwen2.5-0.5b-urdu-en-chat-v2"
# Rare non-EOS tokens observed immediately at the turn boundary due to frozen <|im_end|> embeddings in LoRA SFT (§5.2)
LEAKED_STOP_MARKERS = ("FilterWhere", "EĞİ", "핮")

SUGGESTIONS = [
    ("Urdu QA", "پاکستان کے چار صوبے", "پاکستان کے چار صوبوں کے نام بتائیں اور ہر ایک کی ایک خاصیت لکھیں۔"),
    ("English QA", "Why is the sky blue?", "Explain in three concise sentences why the sky is blue."),
    ("EN → UR", "The library opens at nine…", "Translate to Urdu: The library opens at nine o'clock every morning."),
    ("UR → EN", "بارش کی وجہ سے آج کا میچ…", "اس جملے کا انگریزی میں ترجمہ کریں: بارش کی وجہ سے آج کا میچ منسوخ کر دیا گیا ہے۔"),
    ("Urdu Tips", "صحت مند رہنے کے مشورے", "صحت مند رہنے کے لیے پانچ مفید مشورے دیں۔"),
    ("Summarize", "Honeybees & pollination", "Summarize: Honeybees pollinate a large share of crops, yet their numbers are declining due to pesticides and habitat loss."),
]

# Always-available prompt library in the sidebar (helpful on English-only keyboards)
PROMPT_LIBRARY = [
    ("UR QA · پاکستان کا دارالحکومت", "پاکستان کا دارالحکومت کون سا شہر ہے؟ مختصر جواب دیں۔"),
    ("UR QA · پاکستان کے چار صوبے", "پاکستان کے چار صوبوں کے نام بتائیں اور ہر ایک کی ایک خاصیت لکھیں۔"),
    ("UR QA · علامہ محمد اقبال", "علامہ محمد اقبال کون تھے اور وہ کس لیے مشہور ہیں؟"),
    ("UR QA · پانی کا کیمیائی فارمولا", "پانی کا کیمیائی فارمولا کیا ہے اور یہ کن عناصر سے مل کر بنتا ہے؟"),
    ("UR QA · موسمِ گرما میں احتیاط", "گرمی کے موسم میں لو سے بچنے کے چار آسان طریقے بتائیں۔"),
    ("UR Tips · صحت مند رہنے کے مشورے", "صحت مند رہنے کے لیے پانچ مفید مشورے دیں۔"),
    ("UR Tips · وقت کی پابندی", "طلبہ کے لیے وقت کی پابندی کی اہمیت پر ایک مختصر پیراگراف لکھیں۔"),
    ("UR → EN · بارش اور میچ", "اس جملے کا انگریزی میں ترجمہ کریں: بارش کی وجہ سے آج کا میچ منسوخ کر دیا گیا ہے۔"),
    ("UR → EN · تعلیم کی اہمیت", "اس جملے کا انگریزی میں ترجمہ کریں: تعلیم ہر انسان کا بنیادی حق ہے اور یہ قوم کی ترقی کی ضمانت ہے۔"),
    ("UR → EN · صبح کی سیر", "اس جملے کا انگریزی میں ترجمہ کریں: صبح کی سیر صحت کے لیے بہت فائدہ مند ہوتی ہے۔"),
    ("UR → EN · مہمان نوازی", "اس جملے کا انگریزی میں ترجمہ کریں: پاکستانی ثقافت اپنی مہمان نوازی کے لیے دنیا بھر میں مشہور ہے۔"),
    ("EN → UR · Library opens at nine", "Translate to Urdu: The library opens at nine o'clock every morning."),
    ("EN → UR · Hard work & patience", "Translate to Urdu: Success comes from patience, honesty, and consistent hard work."),
    ("EN → UR · Climate & trees", "Translate to Urdu: Planting more trees helps keep our cities cooler and cleaner."),
    ("EN → UR · Translate last reply", "Translate your previous answer into Urdu."),
    ("UR → EN · پچھلا جواب ترجمہ کریں", "اپنے پچھلے جواب کا انگریزی میں ترجمہ کریں۔"),
    ("UR Summary · انٹرنیٹ کے فوائد", "اس عبارت کا خلاصہ ایک جملے میں لکھیں: انٹرنیٹ نے تعلیم، کاروبار اور رابطے کے طریقوں کو بدل دیا ہے، لیکن اس کا بے جا استعمال وقت کے ضیاع کا سبب بھی بنتا ہے۔"),
    ("UR Summary · کراچی ٹریفک کا مسئلہ", "اس عبارت کا مختصر خلاصہ بیان کریں:\n\nکراچی میں ٹریفک کا مسئلہ دن بدن سنگین ہوتا جا رہا ہے۔ شہر کی آبادی بہت تیزی سے بڑھی ہے مگر سڑکوں اور پبلک ٹرانسپورٹ کا نظام اس رفتار سے بہتر نہیں ہو سکا۔ نتیجتاً لوگ گھنٹوں ٹریفک میں پھنسے رہتے ہیں جس سے وقت اور ایندھن ضائع ہوتا ہے اور فضائی آلودگی بھی بڑھتی ہے۔ ماہرین کا خیال ہے کہ جدید بس سروس اور سرکلر ریلوے جیسے منصوبے اس مسئلے کو کم کر سکتے ہیں۔"),
    ("UR Summary · متوازن غذا اور صحت", "درج ذیل متن کا دو جملوں میں خلاصہ لکھیں:\n\nصحت مند رہنے کے لیے متوازن غذا بہت ضروری ہے۔ ہمیں روزانہ پھل، سبزیاں، دالیں اور اناج کھانے چاہییں اور تلی ہوئی اور میٹھی چیزوں کا استعمال کم کرنا چاہیے۔ ڈاکٹروں کے مطابق روزانہ کم از کم آٹھ گلاس پانی پینا اور تیس منٹ ورزش کرنا بھی صحت کے لیے مفید ہے۔ غیر متوازن غذا سے موٹاپا، ذیابیطس اور دل کی بیماریاں لاحق ہو سکتی ہیں۔"),
    ("EN Summary · Honeybees & pollination", "Summarize the following passage in two sentences:\n\nHoneybees pollinate a large share of the fruits, vegetables and nuts that people eat. In recent years beekeepers have reported sharp declines in bee colonies, blamed on pesticides, loss of habitat, parasites and disease. Without bees, crop yields would fall and food prices would rise. Planting flowers and limiting pesticide use can help protect these insects."),
    ("EN Summary · Gutenberg printing press", "Summarize the following passage in two sentences:\n\nAround 1440, Johannes Gutenberg introduced a movable-type printing press in Europe. Books, once copied slowly by hand, could now be produced quickly and cheaply. Literacy spread, ideas travelled faster, and the press played a major role in the Renaissance and the Reformation. Historians often call it one of the most important inventions of the second millennium."),
    ("EN Summary · Coral reefs & climate", "Write a short summary of this text:\n\nCoral reefs cover less than one percent of the ocean floor but support about a quarter of all marine species. Rising sea temperatures cause corals to expel the algae that give them colour and food, a process called bleaching. Pollution and overfishing add further stress. Scientists warn that without cuts in greenhouse gas emissions, most reefs could be lost within decades."),
    ("EN Summary · Electric cars", "Summarize the following passage in two sentences:\n\nElectric cars are growing in popularity because they produce no tailpipe emissions and are cheaper to run than petrol vehicles. Battery prices have fallen, and more charging stations are being built. Still, buyers worry about the high upfront cost, limited range on long trips and the time it takes to charge. Manufacturers are working on faster charging and cheaper batteries to address these concerns."),
    ("EN Summary · Remote & hybrid work", "Summarize the following passage in two sentences:\n\nRemote work has become common since the pandemic. Employees save commuting time and often report better work-life balance, while companies can hire talent from anywhere. However, some workers feel isolated and find it harder to separate work from home life. Many firms now use a hybrid model in which staff spend a few days in the office and the rest at home."),
    ("EN Summary · Marathon training", "Summarize the following passage in two sentences:\n\nTraining for a marathon usually takes about four months. Runners build up their weekly distance gradually, adding one long run each week, and include rest days so the body can recover. Good shoes, enough sleep and a balanced diet matter as much as the miles. Beginners are advised to avoid increasing their distance by more than ten percent per week to prevent injuries."),
    ("EN QA · Why is the sky blue?", "Explain in three concise sentences why the sky is blue."),
]

CLASSIC_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;1,6..72,400&family=Inter:wght@400;500;600&family=Noto+Nastaliq+Urdu:wght@400;500&display=swap');

:root, .dark, html, body {
  color-scheme: light !important;
  --bg: #faf9f6;
  --sidebar: #f3f1eb;
  --surface: #ffffff;
  --sand: #efece4;
  --border: #e1ded5;
  --border-strong: #c8c3b6;
  --ink: #1a1916;
  --muted: #68645b;
  --background-fill-primary: #faf9f6 !important;
  --background-fill-secondary: #ffffff !important;
  --block-background-fill: #ffffff !important;
  --block-border-color: #e1ded5 !important;
  --body-background-fill: #faf9f6 !important;
  --body-text-color: #1a1916 !important;
  --body-text-color-subdued: #68645b !important;
  --panel-background-fill: #f3f1eb !important;
  --border-color-primary: #e1ded5 !important;
  --input-background-fill: #ffffff !important;
  --input-border-color: #c8c3b6 !important;
  --slider-color: #1a1916 !important;
  --color-accent: #1a1916 !important;
}

html, body, gradio-app, .gradio-container, .main, .wrap, .contain {
  background: var(--bg) !important;
  color: var(--ink) !important;
  font-family: "Inter", "Segoe UI", Tahoma, sans-serif !important;
}

.gradio-container {
  max-width: 100% !important;
  width: 100% !important;
  margin: 0 !important;
  padding: 0 !important;
  min-height: 100vh !important;
}

footer { display: none !important; }

/* Root two-pane layout — pinned strictly to viewport height (no page scrolling!) */
#app-shell {
  gap: 0 !important;
  height: 100vh !important;
  max-height: 100vh !important;
  overflow: hidden !important;
  align-items: stretch !important;
}

/* Left Sidebar (independently scrollable if needed) */
#sidebar {
  background: var(--sidebar) !important;
  border-right: 1px solid var(--border) !important;
  padding: 14px 16px !important;
  min-width: 262px !important;
  max-width: 282px !important;
  height: 100vh !important;
  overflow-y: auto !important;
  gap: 8px !important;
}
#sidebar .block, #sidebar .form {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
}
.brand {
  padding-bottom: 12px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 2px;
}
.brand h1 {
  font-family: "Newsreader", Georgia, "Times New Roman", serif !important;
  font-size: 21px !important;
  font-weight: 500 !important;
  color: var(--ink) !important;
  margin: 0 0 2px 0 !important;
  line-height: 1.2 !important;
}
.brand .ur-sub {
  font-family: "Noto Nastaliq Urdu", Tahoma, serif;
  font-size: 14px;
  color: var(--muted);
  display: block;
  margin-bottom: 4px;
}
.brand p {
  font-size: 11.5px !important;
  color: var(--muted) !important;
  margin: 0 !important;
  line-height: 1.4 !important;
}

#new-chat-btn {
  background: var(--surface) !important;
  color: var(--ink) !important;
  border: 1px solid var(--border-strong) !important;
  border-radius: 8px !important;
  font-size: 13px !important;
  font-weight: 500 !important;
  height: 38px !important;
  box-shadow: none !important;
  margin: 4px 0 !important;
}
#new-chat-btn:hover {
  background: var(--sand) !important;
}

.side-section-label {
  font-size: 10px !important;
  font-weight: 600 !important;
  letter-spacing: 0.1em !important;
  text-transform: uppercase !important;
  color: var(--muted) !important;
  margin: 10px 0 2px 0 !important;
  padding-top: 10px !important;
  border-top: 1px solid var(--border) !important;
}

/* Clean vertical sliders inside sidebar (zero scrollbars!) */
#sidebar input[type="range"] {
  accent-color: #1a1916 !important;
}
#sidebar input[type="number"] {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  color: var(--ink) !important;
  border-radius: 5px !important;
  font-size: 12px !important;
}
#sidebar .wrap, #sidebar .slider-wrap, #sidebar .form, #sidebar .block {
  overflow: visible !important;
}
#sidebar label span {
  font-size: 12px !important;
  font-weight: 500 !important;
  color: var(--ink) !important;
}
#sidebar textarea,
#sidebar input[type="text"],
#sidebar .wrap-inner,
#sidebar .secondary-wrap {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 7px !important;
  font-size: 12px !important;
  line-height: 1.5 !important;
  color: var(--ink) !important;
}
#sidebar textarea {
  padding: 7px 9px !important;
}
#prompt-picker {
  margin-top: 2px !important;
}
#prompt-picker input {
  font-family: "Inter", "Noto Nastaliq Urdu", Tahoma, sans-serif !important;
  font-size: 12px !important;
  color: var(--ink) !important;
  border: none !important;
  background: transparent !important;
  padding: 6px 8px !important;
}
#prompt-picker ul.options, ul.options {
  background: var(--surface) !important;
  border: 1px solid var(--border-strong) !important;
  border-radius: 8px !important;
  box-shadow: 0 6px 18px rgba(26,25,22,0.08) !important;
}
#prompt-picker li.item, ul.options li.item {
  font-family: "Inter", "Noto Nastaliq Urdu", Tahoma, sans-serif !important;
  font-size: 12px !important;
  color: var(--ink) !important;
  padding: 7px 10px !important;
}
#prompt-picker li.item:hover, #prompt-picker li.item.selected {
  background: var(--sand) !important;
}
.side-meta {
  font-size: 11px !important;
  line-height: 1.55 !important;
  color: var(--muted) !important;
  margin-top: 8px !important;
  padding-top: 10px !important;
  border-top: 1px solid var(--border) !important;
}
.side-meta a {
  color: var(--ink) !important;
  text-decoration: underline;
  text-decoration-color: var(--border-strong);
  text-underline-offset: 2px;
}

/* Right Main Chat Column (pinned to 100vh — composer stays at bottom always!) */
#main-pane {
  background: var(--bg) !important;
  padding: 0 24px 10px 24px !important;
  display: flex !important;
  flex-direction: column !important;
  height: 100vh !important;
  max-height: 100vh !important;
  overflow: hidden !important;
  gap: 6px !important;
}
#main-inner {
  max-width: 760px !important;
  width: 100% !important;
  margin: 0 auto !important;
  display: flex !important;
  flex-direction: column !important;
  flex: 1 1 auto !important;
  height: 100% !important;
  min-height: 0 !important;
  overflow: hidden !important;
  gap: 6px !important;
}
.topbar {
  flex: 0 0 auto !important;
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 10px 2px 8px 2px;
  border-bottom: 1px solid var(--border);
}
.topbar-title {
  font-size: 12.5px;
  color: var(--muted);
}
.topbar-title code {
  background: var(--sand);
  color: var(--ink);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 2px 7px;
  font-size: 11px;
}
.topbar-note {
  font-size: 11px;
  color: var(--muted);
}

/* Chat viewport (scrolls internally inside remaining height — NO pushing composer off-screen!) */
#chat-window {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  height: auto !important;
  max-height: none !important;
  flex: 1 1 0 !important;
  min-height: 140px !important;
  overflow-y: auto !important;
}
#chat-window > .wrapper, #chat-window .bubble-wrap {
  background: transparent !important;
  padding: 8px 4px !important;
}
#chat-window .message-row {
  margin-bottom: 16px !important;
}
#chat-window .message {
  font-size: 14.5px !important;
  line-height: 1.72 !important;
  box-shadow: none !important;
  unicode-bidi: plaintext !important;
  font-family: "Inter", "Noto Nastaliq Urdu", "Segoe UI", Tahoma, sans-serif !important;
  max-width: 92% !important;
}
#chat-window .message p {
  unicode-bidi: plaintext !important;
  text-align: start !important;
  margin: 0 0 8px 0 !important;
  color: var(--ink) !important;
}
#chat-window .message p:last-child { margin-bottom: 0 !important; }
#chat-window .user {
  background: var(--sand) !important;
  border: 1px solid var(--border) !important;
  border-radius: 14px 14px 4px 14px !important;
  color: var(--ink) !important;
  padding: 10px 15px !important;
}
#chat-window .bot {
  background: transparent !important;
  border: none !important;
  border-radius: 0 !important;
  color: var(--ink) !important;
  padding: 2px 4px !important;
  max-width: 100% !important;
}
#chat-window .pending, #chat-window .generating {
  border: none !important;
  box-shadow: none !important;
  opacity: 1 !important;
}

/* Starter Suggestion Grid (compact & pinned above composer) */
#suggest-group {
  flex: 0 0 auto !important;
}
#suggest-group, #suggest-group > div, #suggest-group .form, #suggest-group .styler {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
  gap: 5px !important;
}
button.suggest-btn, .suggest-btn {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 8px !important;
  color: var(--ink) !important;
  font-family: "Inter", "Noto Nastaliq Urdu", Tahoma, sans-serif !important;
  font-size: 11.5px !important;
  font-weight: 400 !important;
  text-align: left !important;
  padding: 4px 10px !important;
  line-height: 1.3 !important;
  min-height: 30px !important;
  box-shadow: none !important;
  justify-content: flex-start !important;
  transition: background 140ms ease, border-color 140ms ease !important;
}
button.suggest-btn:hover, .suggest-btn:hover {
  background: var(--sand) !important;
  border-color: var(--border-strong) !important;
}

/* Bottom Composer (always pinned visible at bottom!) */
#composer {
  flex: 0 0 auto !important;
  background: var(--surface) !important;
  border: 1px solid var(--border-strong) !important;
  border-radius: 14px !important;
  padding: 6px 8px 6px 12px !important;
  gap: 8px !important;
  align-items: flex-end !important;
  box-shadow: 0 2px 8px rgba(26,25,22,0.04) !important;
  margin-top: 2px !important;
}
#composer .block, #composer .form, #composer label {
  border: none !important;
  background: transparent !important;
  box-shadow: none !important;
  padding: 0 !important;
}
#composer textarea {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  color: var(--ink) !important;
  font-size: 14.5px !important;
  line-height: 1.55 !important;
  padding: 5px 2px !important;
  unicode-bidi: plaintext !important;
  font-family: "Inter", "Noto Nastaliq Urdu", "Segoe UI", Tahoma, sans-serif !important;
  resize: none !important;
}
#composer textarea::placeholder { color: #8c877c !important; }
#composer textarea:focus { outline: none !important; box-shadow: none !important; }

#send-btn {
  background: #1a1916 !important;
  color: #ffffff !important;
  border: 1px solid #1a1916 !important;
  border-radius: 9px !important;
  font-size: 13px !important;
  font-weight: 500 !important;
  height: 38px !important;
  min-width: 76px !important;
  box-shadow: none !important;
}
#send-btn:hover { background: #33312c !important; }

#stop-btn {
  background: var(--surface) !important;
  color: var(--ink) !important;
  border: 1px solid var(--border-strong) !important;
  border-radius: 9px !important;
  font-size: 12.5px !important;
  font-weight: 500 !important;
  height: 38px !important;
  min-width: 64px !important;
  box-shadow: none !important;
}
#stop-btn:hover { background: var(--sand) !important; }

.composer-hint {
  flex: 0 0 auto !important;
  text-align: center;
  font-size: 10.5px !important;
  color: var(--muted) !important;
  margin-top: 0 !important;
  line-height: 1.2 !important;
}

/* Mobile fallback */
@media (max-width: 820px) {
  #sidebar { max-width: 100% !important; border-right: none !important; border-bottom: 1px solid var(--border) !important; }
  #main-pane { padding: 0 12px 14px 12px !important; }
}
"""


class _CancelCriteria(StoppingCriteria):
    def __init__(self, flag: threading.Event):
        self.flag = flag

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        return self.flag.is_set()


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

    def respond(message, history, system_prompt, max_new_tokens, temperature, repetition_penalty, stop_leaked_eos=True, cancel_event=None):
        msgs = [{"role": "system", "content": system_prompt or SYSTEM_PROMPT}]
        for h in history or []:
            msgs.append({"role": h["role"], "content": _text(h["content"])})
        msgs.append({"role": "user", "content": _text(message)})
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tok(text, return_tensors="pt").to(model.device)
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True, timeout=180.0)
        criteria = StoppingCriteriaList([_CancelCriteria(cancel_event)]) if cancel_event is not None else None
        kw = dict(
            **enc,
            streamer=streamer,
            max_new_tokens=int(max_new_tokens),
            repetition_penalty=float(repetition_penalty),
            eos_token_id=eos_ids,
            pad_token_id=eos_ids[1],
            do_sample=float(temperature) > 0,
            stopping_criteria=criteria,
        )
        if float(temperature) > 0:
            kw.update(temperature=float(temperature), top_p=0.9)

        err_box: list[BaseException] = []

        def _run():
            try:
                model.generate(**kw)
            except BaseException as exc:  # pragma: no cover
                err_box.append(exc)

        t = threading.Thread(target=_run, daemon=True)
        t.start()

        t_start = time.perf_counter()
        ttft: float | None = None
        out = ""
        for piece in streamer:
            if cancel_event is not None and cancel_event.is_set():
                break
            if piece:
                now = time.perf_counter()
                if ttft is None:
                    ttft = now - t_start
                out += piece
                hit_leaked = False
                if stop_leaked_eos:
                    for marker in LEAKED_STOP_MARKERS:
                        idx = out.find(marker)
                        if idx != -1:
                            out = out[:idx].rstrip()
                            cancel_event.set() if cancel_event is not None else None
                            hit_leaked = True
                            break
                elapsed = max(now - t_start, 1e-6)
                n_tok = len(tok.encode(out, add_special_tokens=False)) if out else 0
                tps = n_tok / elapsed
                stats = {
                    "ttft": ttft,
                    "n_tok": n_tok,
                    "elapsed": elapsed,
                    "tps": tps,
                    "done": hit_leaked,
                }
                yield out, stats
                if hit_leaked:
                    break
        t.join(timeout=2.0)
        if err_box and not out:
            yield f"[Generation error: {err_box[0]}]", {"ttft": None, "n_tok": 0, "elapsed": 0.0, "tps": 0.0, "done": True}
            return
        if out and ttft is not None:
            total = max(time.perf_counter() - t_start, 1e-6)
            n_tok = len(tok.encode(out, add_special_tokens=False))
            gen_tps = (n_tok - 1) / max(total - ttft, 1e-6) if n_tok > 1 else n_tok / total
            avg_tps = n_tok / total
            print(
                f"[metrics] TTFT={ttft:.2f}s | tokens={n_tok} | total={total:.2f}s | "
                f"decode={gen_tps:.2f} tok/s | overall={avg_tps:.2f} tok/s",
                flush=True,
            )
            yield out, {"ttft": ttft, "n_tok": n_tok, "elapsed": total, "tps": gen_tps, "done": True}

    return respond


def build_demo(respond, model_label: str = DEFAULT_MODEL):
    import gradio as gr

    short_model = model_label.split("/")[-1] if "/" in model_label else model_label
    cancel_state = {"event": threading.Event()}

    with gr.Blocks(title="Urdu–English Assistant") as demo:
        with gr.Row(elem_id="app-shell"):
            # -------- Left Sidebar --------
            with gr.Column(scale=1, elem_id="sidebar"):
                gr.HTML(
                    """
                    <div class="brand">
                      <h1>Bilingual Assistant</h1>
                      <span class="ur-sub">اردو · English</span>
                      <p>Compact Qwen2.5-0.5B adapted via Continual Pre-Training &amp; ChatML SFT.</p>
                    </div>
                    """
                )
                clear_btn = gr.Button("+  New conversation", elem_id="new-chat-btn")

                gr.HTML('<div class="side-section-label">Prompt library (Urdu / EN)</div>')
                prompt_picker = gr.Dropdown(
                    choices=PROMPT_LIBRARY,
                    value=None,
                    label="Insert a sentence at any time",
                    info="Copies into the message box — press Send or edit first.",
                    filterable=True,
                    allow_custom_value=False,
                    elem_id="prompt-picker",
                )

                gr.HTML('<div class="side-section-label">Generation</div>')
                max_tok = gr.Slider(32, 512, 180, step=16, label="Max tokens")
                temp = gr.Slider(0.0, 1.0, 0.0, step=0.05, label="Temperature")
                rep_pen = gr.Slider(1.0, 1.3, 1.12, step=0.01, label="Repetition penalty")
                stop_leaked = gr.Checkbox(
                    value=False,
                    label="Stop on leaked EOS (§5.2, v1 only)",
                    info="Legacy v1 workaround (FilterWhere / EĞİ / 핮). Off by default — v2 stops cleanly at <|im_end|>.",
                )

                gr.HTML('<div class="side-section-label">System prompt</div>')
                sys_box = gr.Textbox(SYSTEM_PROMPT, show_label=False, lines=4)

                gr.HTML(
                    """
                    <div class="side-meta">
                      <b>Model:</b> 0.5B merged safetensors (v2 EOS-fix)<br>
                      <b>Language adherence:</b> 99.2% · <b>chrF++:</b> 33.7<br>
                      <b>Links:</b>
                      <a href="https://huggingface.co/AhmedIbrahim491/qwen2.5-0.5b-urdu-en-chat-v2" target="_blank">HF v2</a> ·
                      <a href="https://huggingface.co/AhmedIbrahim491/qwen2.5-0.5b-urdu-en-chat" target="_blank">HF v1</a> ·
                      <a href="https://github.com/AhmedIbrahim464503/-urdu-en-qwen2.5-0.5b" target="_blank">GitHub</a>
                    </div>
                    """
                )

            # -------- Right Chat Area --------
            with gr.Column(scale=4, elem_id="main-pane"):
                with gr.Column(elem_id="main-inner"):
                    topbar_metrics = gr.HTML(
                        f"""
                        <div class="topbar">
                          <div class="topbar-title">Model &nbsp;<code>{short_model}</code></div>
                          <div class="topbar-note">Ready · Live streaming</div>
                        </div>
                        """
                    )

                    chatbot = gr.Chatbot(
                        value=[],
                        elem_id="chat-window",
                        show_label=False,
                        height=300,
                        autoscroll=True,
                        layout="bubble",
                        buttons=["copy"],
                        placeholder=(
                            "<div style='text-align:center; padding: 36px 16px;'>"
                            "<p style='font-family:Newsreader,Georgia,serif;font-size:23px;color:#1a1916;margin-bottom:6px;'>How can I help today?</p>"
                            "<p style='font-size:13px;color:#68645b;'>Write in Urdu or English — replies match your language automatically.</p>"
                            "</div>"
                        ),
                    )

                    with gr.Column(visible=True, elem_id="suggest-group") as suggest_group:
                        suggest_btns = []
                        for i in range(0, len(SUGGESTIONS), 2):
                            with gr.Row():
                                for tag, sub, prompt in SUGGESTIONS[i : i + 2]:
                                    b = gr.Button(f"{tag}  ·  {sub}", elem_classes=["suggest-btn"], scale=1)
                                    suggest_btns.append((b, prompt))

                    with gr.Row(elem_id="composer"):
                        msg = gr.Textbox(
                            placeholder="Message Urdu–English Assistant…  (Shift+Enter for new line)",
                            show_label=False,
                            lines=1,
                            max_lines=6,
                            scale=8,
                            container=False,
                        )
                        stop_btn = gr.Button("Stop", elem_id="stop-btn", scale=0, min_width=64, visible=False)
                        send_btn = gr.Button("Send", elem_id="send-btn", scale=0, min_width=76)

                    gr.HTML('<div class="composer-hint">Compact 0.5B research model — may make factual mistakes or repeat on long outputs.</div>')

        def _topbar(note: str) -> str:
            return (
                f'<div class="topbar">'
                f'<div class="topbar-title">Model &nbsp;<code>{short_model}</code></div>'
                f'<div class="topbar-note" style="font-variant-numeric:tabular-nums;">{note}</div>'
                f'</div>'
            )

        def on_user(user_text, history):
            text = (user_text or "").strip()
            if not text:
                return "", history or [], gr.update(), gr.update(), gr.update(), gr.update()
            cancel_state["event"] = threading.Event()
            hist = list(history or []) + [
                {"role": "user", "content": text},
                {"role": "assistant", "content": "Thinking…"},
            ]
            return "", hist, gr.update(visible=True), gr.update(visible=True), gr.update(visible=False), _topbar("Generating first token…")

        def on_bot(history, system_prompt, max_new_tokens, temperature, repetition_penalty, stop_leaked_eos):
            if not history or len(history) < 2:
                yield history, gr.update(visible=False), gr.update(visible=True), _topbar("Ready · Live streaming")
                return
            user_text = _text(history[-2]["content"])
            prior = history[:-2]
            ev = cancel_state["event"]
            got_any = False
            for partial, st in respond(
                user_text, prior, system_prompt, max_new_tokens, temperature, repetition_penalty,
                stop_leaked_eos=bool(stop_leaked_eos), cancel_event=ev,
            ):
                got_any = True
                if st.get("ttft") is not None:
                    note = f"TTFT {st['ttft']:.2f}s · {st['tps']:.2f} tok/s · {st['n_tok']} tok"
                else:
                    note = "Generating…"
                yield (
                    prior + [{"role": "user", "content": user_text}, {"role": "assistant", "content": partial}],
                    gr.update(visible=not st.get("done")),
                    gr.update(visible=bool(st.get("done"))),
                    _topbar(note),
                )
            if not got_any:
                yield (
                    prior + [{"role": "user", "content": user_text}, {"role": "assistant", "content": "(Stopped before output.)"}],
                    gr.update(visible=False),
                    gr.update(visible=True),
                    _topbar("Stopped"),
                )

        def on_stop():
            cancel_state["event"].set()
            return gr.update(visible=False), gr.update(visible=True), _topbar("Stopped")

        def on_reset():
            cancel_state["event"].set()
            return "", [], gr.update(visible=True), gr.update(visible=False), gr.update(visible=True), _topbar("Ready · Live streaming")

        gen_evt_1 = msg.submit(
            on_user, [msg, chatbot], [msg, chatbot, suggest_group, stop_btn, send_btn, topbar_metrics], queue=False
        ).then(
            on_bot, [chatbot, sys_box, max_tok, temp, rep_pen, stop_leaked], [chatbot, stop_btn, send_btn, topbar_metrics], show_progress="hidden"
        )
        gen_evt_2 = send_btn.click(
            on_user, [msg, chatbot], [msg, chatbot, suggest_group, stop_btn, send_btn, topbar_metrics], queue=False
        ).then(
            on_bot, [chatbot, sys_box, max_tok, temp, rep_pen, stop_leaked], [chatbot, stop_btn, send_btn, topbar_metrics], show_progress="hidden"
        )

        click_evts = [gen_evt_1, gen_evt_2]
        for btn, prompt_text in suggest_btns:
            e = btn.click(
                lambda h, p=prompt_text: on_user(p, h),
                [chatbot],
                [msg, chatbot, suggest_group, stop_btn, send_btn, topbar_metrics],
                queue=False,
            ).then(
                on_bot, [chatbot, sys_box, max_tok, temp, rep_pen, stop_leaked], [chatbot, stop_btn, send_btn, topbar_metrics], show_progress="hidden"
            )
            click_evts.append(e)

        def on_pick_prompt(selected_prompt):
            if not selected_prompt:
                return gr.update()
            return selected_prompt

        prompt_picker.input(on_pick_prompt, [prompt_picker], [msg], queue=False)

        stop_btn.click(on_stop, [], [stop_btn, send_btn, topbar_metrics], cancels=click_evts, queue=False)
        clear_btn.click(on_reset, [], [msg, chatbot, suggest_group, stop_btn, send_btn, topbar_metrics], cancels=click_evts, queue=False)

    return demo


def build_theme():
    import gradio as gr

    return gr.themes.Base(
        font=[gr.themes.GoogleFont("Inter"), "Segoe UI", "Tahoma", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "Consolas", "monospace"],
    ).set(
        body_background_fill="#faf9f6",
        body_text_color="#1a1916",
        block_background_fill="#ffffff",
        block_border_color="#e1ded5",
        block_shadow="none",
        button_primary_background_fill="#1a1916",
        button_primary_background_fill_hover="#33312c",
        button_primary_text_color="#ffffff",
        input_background_fill="#ffffff",
        input_border_color="#c8c3b6",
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
        for last, st in respond("What is the capital of Japan?", [], SYSTEM_PROMPT, 40, 0.0, 1.1):
            pass
        print("SMOKE OK ->", repr(last), "| lang:", detect_lang(last), "| stats:", st)
        return

    demo = build_demo(respond, model_label=args.model)
    if args.build_only:
        print("UI BUILD OK")
        return
    demo.queue(default_concurrency_limit=1).launch(
        share=args.share,
        css=CLASSIC_CSS,
        theme=build_theme(),
        js="() => { document.documentElement.classList.remove('dark'); document.body.classList.remove('dark'); }",
    )


if __name__ == "__main__":
    main()
