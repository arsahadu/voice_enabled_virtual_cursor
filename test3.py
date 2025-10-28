import os
import pyautogui
import sounddevice as sd
import numpy as np
import whisper
from transformers import pipeline
import datetime

# -------------------------------
# Load Whisper + Intent Model
# -------------------------------
print("🔄 Loading models...")
whisper_model = whisper.load_model("base")

# Load the same intent classifier for both EN + TA
en_classifier = pipeline(
    "text-classification",
    model="intent_model_distilbert_tamil",
    tokenizer="intent_model_distilbert_tamil"
)
ta_classifier = pipeline(
    "text-classification",
    model="intent_model_distilbert_tamil",
    tokenizer="intent_model_distilbert_tamil"
)

print("✅ Models loaded.\n")

# -------------------------------
# Intent Handlers (macOS ready)
# -------------------------------
def take_screenshot():
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"screenshot_{ts}.png"
    screenshot = pyautogui.screenshot()
    screenshot.save(filename)
    print(f"📸 Screenshot saved as {filename}")

def open_app(app_name="Google Chrome"):
    os.system(f"open -a '{app_name}'")
    print(f"🚀 Opened {app_name}")

def move_mouse():
    pyautogui.moveTo(500, 500, duration=1)
    print("🖱️ Mouse moved to (500, 500)")

def type_text(text="Hello from Virtual Mouse!"):
    # Click somewhere to focus before typing
    pyautogui.click(500, 500)
    pyautogui.typewrite(text, interval=0.1)
    print("⌨️ Typed text on screen")

# -------------------------------
# Intent Mapping
# -------------------------------
intent_handlers = {
    "take_screenshot": take_screenshot,
    "open_browser": lambda: open_app("Google Chrome"),
    "move_mouse": move_mouse,
    "type_text": lambda: type_text("Hello from Virtual Mouse!"),
}

label_to_intent = {
    "LABEL_0": "take_screenshot",
    "LABEL_1": "open_browser",
    "LABEL_2": "move_mouse",
    "LABEL_3": "type_text",
}

# -------------------------------
# Audio Recording & Transcription
# -------------------------------
def record_audio(seconds=5, fs=16000):
    print("🎤 Recording... Speak now!")
    audio = sd.rec(int(seconds * fs), samplerate=fs, channels=1, dtype="float32")
    sd.wait()
    return np.squeeze(audio)

def transcribe(audio, lang):
    print("📝 Transcribing...")
    result = whisper_model.transcribe(audio, language="ta" if lang == "ta" else "en")
    return result["text"].strip()

# -------------------------------
# Main Loop
# -------------------------------
print("🎙️ Voice Command Intent Simulator (macOS)")
print("Options: (1) English | (2) Tamil | (q) Quit\n")

while True:
    lang = input("👉 Choose language (1=en, 2=ta, q=quit): ").strip().lower()
    if lang == "q":
        break
    if lang not in ["1", "2"]:
        continue

    lang = "en" if lang == "1" else "ta"

    # Record & transcribe
    audio = record_audio()
    text = transcribe(audio, lang)
    print(f"🗣️ You said ({lang}): {text}")

    # Intent classification
    classifier = en_classifier if lang == "en" else ta_classifier
    result = classifier(text, truncation=True)[0]
    raw_label = result["label"]
    confidence = result["score"]

    # Map raw label → intent
    intent = label_to_intent.get(raw_label, raw_label)
    print(f" → Predicted Intent: {intent} | Confidence: {confidence:.4f}")

    # Execute if high confidence
    if intent in intent_handlers and confidence > 0.5:
        intent_handlers[intent]()
    else:
        print(f"(⚠️ No handler mapped or low confidence for intent: {intent})")

    print("-" * 50)
