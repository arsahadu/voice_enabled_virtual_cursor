# voice_intent.py
import joblib
import numpy as np
import whisper
import sounddevice as sd
import queue
import tempfile
import os
import wavio
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

# -------------------------
# Config
# -------------------------
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
CLASSIFIER_PATH = "intent_clf.joblib"
LABEL_ENCODER_PATH = "label_encoder.joblib"
WHISPER_MODEL = "small"   # can be "tiny", "base", "small", "medium", "large"

# -------------------------
# Load models
# -------------------------
print("🔄 Loading models...")
embedder = SentenceTransformer(MODEL_NAME)
clf: LogisticRegression = joblib.load(CLASSIFIER_PATH)
le = joblib.load(LABEL_ENCODER_PATH)
whisper_model = whisper.load_model(WHISPER_MODEL)
print("✅ Models loaded.")

# -------------------------
# Helper: predict intent
# -------------------------
def predict_intent(command: str):
    emb = embedder.encode([command], convert_to_numpy=True)
    probs = clf.predict_proba(emb)[0]
    pred_idx = np.argmax(probs)
    pred_label = le.inverse_transform([pred_idx])[0]
    confidence = probs[pred_idx]
    return pred_label, confidence

# -------------------------
# Record + Transcribe
# -------------------------
def record_and_transcribe(lang="en"):
    """Record 5s audio and transcribe with Whisper"""
    q = queue.Queue()

    def callback(indata, frames, time, status):
        if status:
            print(status)
        q.put(indata.copy())

    duration = 5  # seconds
    samplerate = 16000
    channels = 1

    print("🎤 Recording... Speak now!")
    with sd.InputStream(samplerate=samplerate, channels=channels, callback=callback):
        audio = []
        for _ in range(int(duration * samplerate / 1024)):
            audio.append(q.get())
        audio = np.concatenate(audio, axis=0)

    # Save temp wav
    tmp_wav = tempfile.mktemp(suffix=".wav")
    wavio.write(tmp_wav, audio, samplerate, sampwidth=2)

    # Transcribe
    print("📝 Transcribing...")
    result = whisper_model.transcribe(tmp_wav, language=lang)
    os.remove(tmp_wav)
    return result["text"].strip()

# -------------------------
# Main loop
# -------------------------
print("\n🎙️ Voice Command Intent Simulator")
print("Options: (1) English | (2) Tamil | (q) Quit\n")

while True:
    choice = input("👉 Choose language (1=en, 2=ta, q=quit): ").strip().lower()
    if choice in ["q", "quit", "exit"]:
        print("👋 Exiting simulation...")
        break

    lang = "en" if choice == "1" else "ta"
    spoken_text = record_and_transcribe(lang=lang)

    print(f"🗣️ You said ({lang}): {spoken_text}")
    if not spoken_text:
        print("⚠️ No speech detected, try again...\n")
        continue

    intent, conf = predict_intent(spoken_text)
    print(f" → Predicted Intent: {intent} | Confidence: {conf:.4f}")
    print("-" * 50)
