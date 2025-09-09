# train_intent_model.py
import os
import json
import argparse
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
import evaluate
import torch
import joblib

# -------- CONFIG --------
MODEL_NAME = "distilbert-base-multilingual-cased"   # small, multilingual
OUTPUT_DIR = "intent_model_distilbert_tamil"        # output folder (will contain pytorch_model.bin etc.)
CSV_PATH = "commands.csv"                           # your dataset
TEXT_COLS = ["command", "text", "sentence"]         # try these names to find your command column
INTENT_COLS = ["intent", "label"]                   # try these names to find intent column

# Training params (tweak if you have GPU)
EPOCHS = 6
BATCH_SIZE = 8
LR = 3e-5

# -------- load CSV and locate columns --------
df = pd.read_csv(CSV_PATH)
# find text col
text_col = None
for c in TEXT_COLS:
    if c in df.columns:
        text_col = c
        break
if text_col is None:
    raise SystemExit(f"Could not find text column in {CSV_PATH}. Columns: {df.columns.tolist()}")

intent_col = None
for c in INTENT_COLS:
    if c in df.columns:
        intent_col = c
        break
if intent_col is None:
    raise SystemExit(f"Could not find intent column in {CSV_PATH}. Columns: {df.columns.tolist()}")

df = df[[text_col, intent_col]].dropna()
df.columns = ["text", "intent"]

print(f"Loaded {len(df)} rows. Using text_col='{text_col}', intent_col='{intent_col}'")

# -------- encode labels --------
le = LabelEncoder()
df["label"] = le.fit_transform(df["intent"])
label2id = {label: int(i) for i, label in enumerate(le.classes_)}
id2label = {int(i): label for i, label in enumerate(le.classes_)}

print(f"Found {len(le.classes_)} unique intents")

# save label encoder & id2label
joblib.dump(le, "label_encoder.joblib")
with open(os.path.join(OUTPUT_DIR, "id2label.json"), "w", encoding="utf-8") as f:
    json.dump({str(k): v for k, v in id2label.items()}, f, ensure_ascii=False, indent=2)

# -------- make datasets.Dataset --------
dataset = Dataset.from_pandas(df[["text", "label"]])
dataset = dataset.train_test_split(test_size=0.12, seed=42)
train_ds = dataset["train"]
eval_ds  = dataset["test"]

# -------- tokenizer + tokenization --------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def preprocess(batch):
    return tokenizer(batch["text"], truncation=True, padding=False, max_length=128)

train_ds = train_ds.map(preprocess, batched=True)
eval_ds  = eval_ds.map(preprocess, batched=True)

# set format
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# -------- model config + model --------
config = AutoConfig.from_pretrained(MODEL_NAME, num_labels=len(le.classes_), id2label=id2label, label2id=label2id)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, config=config)

# -------- metrics --------
accuracy = evaluate.load("accuracy")
f1 = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)
    acc = accuracy.compute(predictions=preds, references=labels)
    f1_score = f1.compute(predictions=preds, references=labels, average="weighted")
    return {"accuracy": acc["accuracy"], "f1": f1_score["f1"]}

# -------- training args --------
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    num_train_epochs=EPOCHS,
    learning_rate=LR,
    weight_decay=0.01,
    logging_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    save_total_limit=2,
    fp16=False,            # CPU safe
    push_to_hub=False
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics
)

# -------- train --------
print("🚀 Starting training...")
trainer.train()
print("✅ Training finished. Saving model and tokenizer...")

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

# save id2label again in final dir
with open(os.path.join(OUTPUT_DIR, "id2label.json"), "w", encoding="utf-8") as f:
    json.dump({str(k): v for k, v in id2label.items()}, f, ensure_ascii=False, indent=2)

print(f"📂 Model and tokenizer saved to {OUTPUT_DIR}")
