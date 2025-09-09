# rebuild_intent_model.py
import os, json, sys
from pathlib import Path

import torch
from transformers import (
    AutoTokenizer, AutoConfig, AutoModelForSequenceClassification, pipeline
)
import joblib

try:
    import pandas as pd
except Exception:
    pd = None

# ------------ paths ------------
PROJECT = Path("/Users/alahadu/Developer/Projects/Virtual-Mouse")
MODEL_DIR = PROJECT / "intent_model_distilbert_tamil"
WEIGHTS = MODEL_DIR / "pytorch_model.bin"

if not WEIGHTS.exists():
    print(f"❌ Could not find weights at: {WEIGHTS}")
    sys.exit(1)

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ------------ load state dict ------------
print("🔎 Loading state dict...")
state = torch.load(str(WEIGHTS), map_location="cpu")

# ------------ detect backbone ------------
def detect_backbone(state_keys):
    # Look at top-level prefix
    joined = " ".join(list(state_keys)[:200])
    if "distilbert." in joined:
        return "distilbert-base-multilingual-cased"
    if "xlm_roberta." in joined or "roberta." in joined:
        return "xlm-roberta-base"
    if "bert." in joined:
        return "bert-base-multilingual-cased"
    # default safest multilingual
    return "distilbert-base-multilingual-cased"

backbone = detect_backbone(state.keys())
print(f"🧬 Detected backbone: {backbone}")

# ------------ infer num_labels ------------
def infer_num_labels(sd):
    # common classifier heads
    candidates_bias = [
        "classifier.bias",
        "classifier.out_proj.bias",
        "score.bias",
    ]
    for k in candidates_bias:
        if k in sd:
            return sd[k].numel()

    # try to guess from any 2D weight shaped [num_labels, hidden]
    for k, v in sd.items():
        if k.endswith("weight") and v.ndim == 2:
            out, hid = v.shape
            if out <= 1024 and hid in (256, 384, 512, 768, 1024):
                return out

    raise RuntimeError("Could not infer num_labels from state dict.")

num_labels = infer_num_labels(state)
print(f"🔢 Inferred num_labels: {num_labels}")

# ------------ build label mapping ------------
id2label = None

# 1) If someone already left an id2label.json, reuse it
id2label_json = MODEL_DIR / "id2label.json"
if id2label_json.exists():
    try:
        tmp = json.load(open(id2label_json))
        # normalize to int keys
        id2label = {int(k): str(v) for k, v in tmp.items()}
        print(f"📄 Using existing id2label.json with {len(id2label)} labels.")
    except Exception:
        id2label = None

# 2) label_encoder.joblib in project root
if id2label is None:
    le_path = PROJECT / "label_encoder.joblib"
    if le_path.exists():
        try:
            le = joblib.load(le_path)
            classes = [str(x) for x in getattr(le, "classes_", [])]
            if len(classes) == num_labels:
                id2label = {i: classes[i] for i in range(num_labels)}
                print(f"🧠 Loaded labels from label_encoder.joblib ({num_labels}).")
        except Exception:
            pass

# 3) commands.csv (⚠ order may not match training)
if id2label is None and pd is not None:
    csv_path = PROJECT / "commands.csv"
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path)
            uniq = sorted(df["intent"].dropna().astype(str).unique().tolist())
            if len(uniq) == num_labels:
                id2label = {i: uniq[i] for i in range(num_labels)}
                print("🗂️ Labels derived from commands.csv "
                      "(order assumed; may differ from training).")
        except Exception:
            pass

# 4) fallback dummy labels
if id2label is None:
    id2label = {i: f"label_{i}" for i in range(num_labels)}
    print("⚠️ Using fallback label names label_0..N-1 "
          "(predictions will work, names may be wrong).")

label2id = {v: k for k, v in id2label.items()}

# Save id2label.json for future
with open(id2label_json, "w", encoding="utf-8") as f:
    json.dump({str(k): v for k, v in id2label.items()}, f, ensure_ascii=False, indent=2)

# ------------ build config, tokenizer, model ------------
print("⚙️ Building config/tokenizer/model...")
config = AutoConfig.from_pretrained(
    backbone,
    num_labels=num_labels,
    id2label=id2label,
    label2id=label2id,
)

tokenizer = AutoTokenizer.from_pretrained(backbone)

model = AutoModelForSequenceClassification.from_pretrained(
    backbone,
    config=config,
)

# load your fine-tuned weights
missing = model.load_state_dict(state, strict=False)
print(f"🧷 load_state_dict: missing={missing.missing_keys}, unexpected={missing.unexpected_keys}")

# ------------ save everything ------------
print("💾 Saving tokenizer + model package to MODEL_DIR...")
tokenizer.save_pretrained(str(MODEL_DIR))
model.save_pretrained(str(MODEL_DIR))

# also keep a small manifest
with open(MODEL_DIR / "rebuild_manifest.json", "w") as f:
    json.dump({
        "backbone": backbone,
        "num_labels": num_labels,
        "id2label": id2label,
    }, f, ensure_ascii=False, indent=2)

# ------------ quick verification ------------
print("✅ Verifying with transformers.pipeline...")
clf = pipeline("text-classification", model=str(MODEL_DIR), tokenizer=str(MODEL_DIR))
print(clf("open the camera"))
print(clf("க்ரோமில் தமிழ் பாடல்கள் தேடு"))
print("🎉 Done.")
