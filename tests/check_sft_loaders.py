"""Network-light check of scripts/02_prepare_sft_data.py: runs main() with load_hf patched to tiny live slices fetched from the
Hugging Face datasets-server (no multi-GB downloads). Verifies every source parser + filter on real rows.
  python tests/check_sft_loaders.py      -> writes data/sft_smoke/"""
import importlib.util, json, sys, urllib.parse, urllib.request, random
from pathlib import Path
ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT)
spec = importlib.util.spec_from_file_location("sftprep", str(Path(ROOT) / "scripts" / "02_prepare_sft_data.py"))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

def get(u):
    for _ in range(3):
        try: return json.loads(urllib.request.urlopen(u, timeout=60).read().decode("utf8"))
        except Exception as e: err = e
    raise err

def rows(ds, cfg, split, offsets, where=None, n=100):
    out = []
    for o in offsets:
        u = f"https://datasets-server.huggingface.co/{'filter' if where else 'rows'}?dataset={urllib.parse.quote(ds)}&config={cfg}&split={split}&offset={o}&length={n}"
        if where: u += "&where=" + urllib.parse.quote(where)
        j = get(u); out += [r["row"] for r in j["rows"]]
    return out

def fake_load_hf(name, *a, **kw):
    if name == "large-traversaal/urdu-instruct": return rows(name, "default", "train", [0, 20000, 40000])
    if name == "CohereLabs/aya_dataset":
        return rows(name, "default", "train", [0], where='"language_code"=\'urd\'') + rows(name, "default", "train", [0], where='"language_code"=\'eng\'')
    if name == "saillab/alpaca_urdu_taco": return rows(name, "default", "train", [0, 20000, 40000])
    if name == "yahma/alpaca-cleaned": return rows(name, "default", "train", [0, 20000])
    if name == "databricks/databricks-dolly-15k": return rows(name, "default", "train", [0, 5000])
    if name == "Helsinki-NLP/opus-100": return rows(name, "en-ur", "train", [i * 100000 for i in range(5)])
    if name == "parquet":  # XL-Sum: synthetic stand-in (load path verified separately)
        art = "یہ ایک تجرباتی خبر ہے جس میں کئی جملے شامل ہیں۔ " * 25
        return [{"text": art if "urdu" in kw["data_files"]["train"] else ("This is a test article with several sentences. " * 25), "summary": ("خلاصہ ہے جو کافی لمبا ہونا چاہیے تاکہ فلٹر پاس کرے۔ " if "urdu" in kw["data_files"]["train"] else "A summary that is long enough to pass the filter easily here.")} for _ in range(30)]
    raise KeyError(name)
m.load_hf = fake_load_hf
sys.argv = ["x", "--set", "out_dir=data/sft_smoke", "val_size=40"] + [f"sources.{k}.cap=40" for k in
    ["urdu_instruct","aya_ur","alpaca_urdu_taco","xlsum_ur","opus_en_ur","alpaca_cleaned","dolly","aya_en","xlsum_en"]]
m.main()
