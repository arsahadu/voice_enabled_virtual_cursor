import os
import torch
import whisper
import sounddevice as sd
import numpy as np
import soundfile as sf
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

# 1️⃣ Embedding model for intent
from sentence_transformers import SentenceTransformer
embedder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

# 2️⃣ LogisticRegression + LabelEncoder (trained in Virtual Cursor project)
import joblib
clf = joblib.load("intent_clf.joblib")
le = joblib.load("label_encoder.joblib")

# 3️⃣ Whisper model for speech-to-text
import whisper
whisper_model = whisper.load_model("small")

# -----------------------------
# Step 1: Load Whisper model
# -----------------------------
print("🔄 Loading Whisper...")
asr_model = whisper.load_model("small")

# -----------------------------
# Step 2: Load Intent Classifier (LOCAL DistilBERT)
# -----------------------------
MODEL_DIR = os.path.abspath("intent_model_distilbert_tamil")
print(f"📂 Loading intent model from: {MODEL_DIR}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, local_files_only=True)

# 👇 Pass objects directly (not path)
intent_classifier = pipeline(
    "text-classification",
    model=model,
    tokenizer=tokenizer
)

# -----------------------------
# Step 3: Define Action Executor
# -----------------------------
def execute_action(intent, text):
    if intent == "OPEN_BROWSER":
        print("🌐 Action: Opening browser...")
    elif intent == "PLAY_SONG":
        print("🎵 Action: Playing song...")
    elif intent == "MOVE_MOUSE":
        print("🖱️ Action: Moving mouse...")
    else:
        print(f"⚡ No action mapped for intent: {intent}")

# -----------------------------
# Step 4: Audio Recording
# -----------------------------
def record_audio(duration=5, fs=16000):
    print("🎙️ Ready! Speak now...")
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype=np.float32)
    sd.wait()
    return np.squeeze(audio)

# -----------------------------
# Step 5: Main Loop
# -----------------------------
while True:
    print("🔊 Listening...")
    audio = record_audio(duration=5)

    # Save audio to temp file
    audio_fp = "temp.wav"
    sf.write(audio_fp, audio, 16000)

    # Transcribe with Whisper
    result = asr_model.transcribe(audio_fp, language="ta")  # Tamil auto-detect
    text = result["text"].strip()

    if not text:
        continue

    print(f"🎤 Input: {text}")

    # Intent Classification
    prediction = intent_classifier(text)[0]
    intent = prediction["label"]
    conf = prediction["score"]

    print(f"→ Predicted Intent: {intent} | Confidence: {conf:.2f}")

    # Execute mapped action
    execute_action(intent, text)
