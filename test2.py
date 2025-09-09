# voice_intent.py
import joblib
import numpy as np
import whisper
import webbrowser
import sounddevice as sd
import queue
import tempfile
import os
import wavio
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
import pyautogui
import pyperclip
import time
from executer import execute_action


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
    intent = le.inverse_transform([pred_idx])[0]
    confidence = probs[pred_idx]
    return intent, confidence

def record_and_transcribe(lang="en"):
    duration = 5
    samplerate = 16000
    channels = 1

    print("🎤 Recording...")
    recording = sd.rec(int(duration * samplerate), samplerate=samplerate,
                       channels=channels, dtype="int16")
    sd.wait()

    tmp_wav = tempfile.mktemp(suffix=".wav")
    wavio.write(tmp_wav, recording, samplerate, sampwidth=2)

    print("📝 Transcribing...")
    result = whisper_model.transcribe(tmp_wav, language=lang, fp16=False)
    os.remove(tmp_wav)
    return result["text"].strip()


pyautogui.FAILSAFE = False

def execute_action(intent, spoken_text=""):
    if intent == "open_notepad":
        os.system("notepad")
    elif intent == "type_text":
        time.sleep(1)
        pyperclip.copy(spoken_text)
        pyautogui.hotkey("ctrl", "v")
    elif intent == "open_chrome_search":
        query = spoken_text.replace("search", "").strip()
        webbrowser.open(f"https://www.google.com/search?q={query}")
    elif intent == "move":
        pyautogui.moveRel(100, 0, duration=0.2)
    elif intent == "click_left":
        pyautogui.click()
    elif intent == "scroll_down":
        pyautogui.scroll(-500)
    elif intent == "scroll_up":
        pyautogui.scroll(+500)
    else:
        print(f"(No handler mapped for intent: {intent})")

# -------------------------
# Record + Transcribe
# -------------------------
def record_and_transcribe(lang="en"):
    """Record 5 seconds of audio and transcribe with Whisper"""
    duration = 5  # seconds
    samplerate = 16000
    channels = 1

    print("🎤 Recording... Speak now!")
    recording = sd.rec(int(duration * samplerate), samplerate=samplerate,
                       channels=channels, dtype="int16")
    sd.wait()  # wait until recording is finished

    # Save to temporary wav file
    tmp_wav = tempfile.mktemp(suffix=".wav")
    wavio.write(tmp_wav, recording, samplerate, sampwidth=2)

    # Transcribe
    print("📝 Transcribing...")
    result = whisper_model.transcribe(tmp_wav, language=lang, fp16=False)
    os.remove(tmp_wav)

    return result["text"].strip()


# -------------------------
# Main loop
# -------------------------
print("\n🎙️ Voice-Controlled OS Assistant")
print("Options: (1) English | (2) Tamil | (q) Quit\n")

while True:
    choice = input("👉 Choose language (1=en, 2=ta, q=quit): ").strip().lower()
    if choice in ["q", "quit", "exit"]:
        print("👋 Exiting assistant...")
        break

    lang = "en" if choice == "1" else "ta"
    spoken_text = record_and_transcribe(lang=lang)

    if not spoken_text:
        print("⚠️ No speech detected, try again.\n")
        continue

    print(f"🗣️ You said ({lang}): {spoken_text}")

    intent, conf = predict_intent(spoken_text)
    print(f"→ Predicted Intent: {intent} | Confidence: {conf:.2f}")

    if conf > 0.6:
        execute_action(intent, spoken_text)
    else:
        print("⚠️ Low confidence, ignoring command.")

    print("-" * 50)

