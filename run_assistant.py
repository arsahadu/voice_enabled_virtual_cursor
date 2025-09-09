import torch
import whisper
import soundfile as sf
import sounddevice as sd
import numpy as np
import queue
import pyautogui
import webbrowser
import os
import subprocess
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# -----------------------------
# Load ASR (speech to text)
# -----------------------------
asr_model = whisper.load_model("base")  

# -----------------------------
# Load Intent Classifier
# -----------------------------
model_path = "intent_model_xlmroberta"
tokenizer = AutoTokenizer.from_pretrained(model_path)
intent_model = AutoModelForSequenceClassification.from_pretrained(model_path)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
intent_model.to(device)
intent_model.eval()  # set evaluation mode

# -----------------------------
# Audio recording setup
# -----------------------------
q = queue.Queue()
def callback(indata, frames, time, status):
    q.put(indata.copy())

def record_and_transcribe(seconds=3, samplerate=16000):
    print("🎤 Speak now...")
    with sd.InputStream(callback=callback, channels=1, samplerate=samplerate, blocksize=1024):
        audio_data = []
        for _ in range(int(seconds * samplerate / 1024)):
            audio_chunk = q.get()
            audio_data.append(audio_chunk)

    audio = np.concatenate(audio_data, axis=0).flatten()
    sf.write("temp.wav", audio, samplerate)
    result = asr_model.transcribe("temp.wav")
    text = result["text"].strip()
    print("📝 Transcribed:", text)
    return text

# -----------------------------
# Predict intent
# -----------------------------
def predict_intent(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(device)
    with torch.no_grad():
        logits = intent_model(**inputs).logits
        pred_id = torch.argmax(logits, dim=-1).item()
    # Convert numeric ID to readable label
    return intent_model.config.id2label.get(pred_id, "Unknown")

# -----------------------------
# Action Execution Dispatcher
# -----------------------------
import os, subprocess

def execute_action(intent, text):
    text_lower = text.lower()

    if intent == "open_app":
        if "chrome" in text_lower:
            chrome_path = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
            if os.path.exists(chrome_path):
                subprocess.Popen([chrome_path])
            else:
                print("⚠️ Chrome not found at default path. Please update the path.")
        elif "notepad" in text_lower:
            subprocess.Popen("notepad.exe")
        elif "calculator" in text_lower:
            subprocess.Popen("calc.exe")
        else:
            print(f"⚠️ App not mapped: {text}")

    elif intent == "close_app":
        os.system("taskkill /f /im notepad.exe")  # just an example, expand later

    elif intent == "minimize_window":
        import pygetwindow as gw, pyautogui
        win = gw.getActiveWindow()
        if win: win.minimize()

    elif intent == "maximize_window":
        import pygetwindow as gw
        win = gw.getActiveWindow()
        if win: win.maximize()

    elif intent == "copy":
        import pyautogui
        pyautogui.hotkey("ctrl", "c")

    elif intent == "paste":
        import pyautogui
        pyautogui.hotkey("ctrl", "v")

    elif intent == "cut":
        import pyautogui
        pyautogui.hotkey("ctrl", "x")

    elif intent == "type_text":
        import pyautogui
        words = text_lower.replace("type", "").strip()
        pyautogui.write(words)

    else:
        print(f"⚠️ No handler for intent: {intent}")


# -----------------------------
# Main loop
# -----------------------------
if __name__ == "__main__":
    while True:
        spoken_text = record_and_transcribe(3)
        if spoken_text.lower() in ["exit","quit","stop"]:
            print("👋 Exiting...")
            break

        intent = predict_intent(spoken_text)
        print("🎯 Predicted Intent:", intent)
        execute_action(intent, spoken_text)