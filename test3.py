# mac_voice_assistant.py
import os
import time
import joblib
import numpy as np
import whisper
import sounddevice as sd
import tempfile
import wavio
import pyautogui
import pyperclip
import webbrowser
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

pyautogui.FAILSAFE = False  # move mouse to corner to abort

# -------------------------
# Config
# -------------------------
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
CLASSIFIER_PATH = "intent_clf.joblib"
LABEL_ENCODER_PATH = "label_encoder.joblib"
WHISPER_MODEL = "small"   # tiny, base, small, medium, large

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
# Helper: Predict intent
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
    duration = 5
    samplerate = 16000
    channels = 1

    print("🎤 Recording... Speak now!")
    recording = sd.rec(int(duration * samplerate), samplerate=samplerate,
                       channels=channels, dtype="int16")
    sd.wait()

    tmp_wav = tempfile.mktemp(suffix=".wav")
    wavio.write(tmp_wav, recording, samplerate, sampwidth=2)

    print("📝 Transcribing...")
    result = whisper_model.transcribe(tmp_wav, language=lang, fp16=False)
    os.remove(tmp_wav)

    return result["text"].strip()

# -------------------------
# Execute macOS actions
# -------------------------
def execute_action(intent, spoken_text=""):
    if intent == "open_app":
        os.system("open -a TextEdit")
        print("📝 Opened TextEdit")

    elif intent == "type_text":
        time.sleep(1)
        pyperclip.copy(spoken_text)
        pyautogui.hotkey("command", "v")
        print(f"⌨ Typed: {spoken_text}")

    elif intent == "open_chrome_search":
        query = spoken_text.replace("search", "").strip()
        webbrowser.open(f"https://www.google.com/search?q={query}")
        print(f"🌐 Searching Google for: {query}")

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
# Main loop
# -------------------------
print("\n🎙️ Voice Command Intent Simulator (macOS)")
print("Options: (1) English | (2) Tamil | (q) Quit\n")

while True:
    choice = input("👉 Choose language (1=en, 2=ta, q=quit): ").strip().lower()
    if choice in ["q", "quit", "exit"]:
        print("👋 Exiting assistant...")
        break

    lang = "en" if choice == "1" else "ta"
    spoken_text = record_and_transcribe(lang=lang)

    print(f"🗣️ You said ({lang}): {spoken_text}")
    if not spoken_text:
        print("⚠️ No speech detected, try again...\n")
        continue

    intent, conf = predict_intent(spoken_text)
    print(f" → Predicted Intent: {intent} | Confidence: {conf:.4f}")

    if conf > 0.6:
        execute_action(intent, spoken_text)
    else:
        print("⚠️ Low confidence, ignoring command.")

    print("-" * 50)
