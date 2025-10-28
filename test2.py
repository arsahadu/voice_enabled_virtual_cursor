#!/usr/bin/env python3
"""
voice_intent_mac_fixed.py

macOS-ready voice assistant (Whisper STT + SentenceTransformer + saved classifier).
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import re
import time
import tempfile
import webbrowser
import subprocess
import datetime
import urllib.parse

import numpy as np
import joblib
import pyautogui
import pyperclip
import sounddevice as sd
import wavio
import whisper
from sentence_transformers import SentenceTransformer

# -------------------------
# CONFIG - adjust paths & models
# -------------------------
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
CLASSIFIER_PATH = "intent_clf.joblib"        # your trained classifier path
LABEL_ENCODER_PATH = "label_encoder.joblib"  # your label encoder (le) path
WHISPER_MODEL = "small"                      # "tiny","base","small","medium","large"

CONF_THRESHOLD = 0.30
DESKTOP = os.path.expanduser("~/Desktop")

# -------------------------
# Load models
# -------------------------
print("🔄 Loading models and classifier...")
embedder = SentenceTransformer(MODEL_NAME)
clf = joblib.load(CLASSIFIER_PATH)
le = joblib.load(LABEL_ENCODER_PATH)
whisper_model = whisper.load_model(WHISPER_MODEL)
print("✅ Models loaded.")

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0.05

# -------------------------
# Utilities
# -------------------------
def safe_print(msg):
    print(msg, flush=True)

def now_ts():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

def quote(s):
    return urllib.parse.quote_plus(s)

def apple_script(cmd):
    result = subprocess.run(["osascript", "-e", cmd], capture_output=True, text=True)
    return result.stdout.strip()

def get_volume():
    out = apple_script('output volume of (get volume settings)')
    try:
        return int(out)
    except:
        return None

def set_volume(v):
    v = max(0, min(100, int(v)))
    apple_script(f"set volume output volume {v}")

def get_muted():
    out = apple_script('output muted of (get volume settings)')
    return out.lower() in ("true", "yes")

def set_muted(state: bool):
    apple_script(f"set volume output muted {'true' if state else 'false'}")

# App name map (expand as needed)
APP_NAME_MAP = {
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "safari": "Safari",
    "notes": "Notes",
    "textedit": "TextEdit",
    "text edit": "TextEdit",
    "text editor": "TextEdit",   # added mapping
    "editor": "TextEdit",
    "terminal": "Terminal",
    "finder": "Finder",
    "vscode": "Visual Studio Code",
    "visual studio code": "Visual Studio Code",
    "system settings": "System Settings",
    "system preferences": "System Settings",
    "spotify": "Spotify",
    "music": "Music",
    "mail": "Mail",
    "calendar": "Calendar",
}

def normalize_app_name(name: str) -> str:
    if not name:
        return ""
    # remove punctuation and trailing words
    s = re.sub(r"[^\w\s]", "", name).strip().lower()
    s = re.sub(r"\s+(app|application)$", "", s).strip()
    return APP_NAME_MAP.get(s, " ".join([w.capitalize() for w in s.split()]))

# -------------------------
# Intent prediction
# -------------------------
def predict_intent(command: str):
    emb = embedder.encode([command], convert_to_numpy=True)
    probs = clf.predict_proba(emb)[0]
    pred_idx = int(np.argmax(probs))
    intent = le.inverse_transform([pred_idx])[0]
    confidence = float(probs[pred_idx])
    return intent, confidence

# -------------------------
# Audio recording & transcription (Whisper)
# -------------------------
def record_audio(seconds=5, fs=16000):
    safe_print("🎤 Recording... Speak now!")
    recording = sd.rec(int(seconds * fs), samplerate=fs, channels=1, dtype="int16")
    sd.wait()
    return recording

def transcribe_from_recording(recording, lang="en"):
    tmp_wav = tempfile.mktemp(suffix=".wav")
    # wavio.write signature: (filename, data, rate, sampwidth=)
    wavio.write(tmp_wav, recording, 16000, sampwidth=2)
    safe_print("📝 Transcribing (Whisper)...")
    res = whisper_model.transcribe(tmp_wav, language=lang, fp16=False)
    os.remove(tmp_wav)
    return res["text"].strip()

def record_and_transcribe(lang="en", duration=5):
    recording = record_audio(seconds=duration)
    return transcribe_from_recording(recording, lang=lang)

# -------------------------
# Action handlers
# -------------------------
def open_app(app_name="Google Chrome"):
    mac_name = normalize_app_name(app_name)
    if not mac_name:
        safe_print("⚠️ No app name provided")
        return
    safe_print(f"🚀 Opening app: {mac_name}")
    os.system(f"open -a '{mac_name}' &>/dev/null &")

def open_url(url):
    safe_print(f"🌐 Opening URL: {url}")
    if not re.match(r"https?://", url):
        url = "https://" + url
    webbrowser.open(url)

def search_web(query):
    q = quote(query)
    url = f"https://www.google.com/search?q={q}"
    open_url(url)

def open_file(path):
    safe_print(f"📂 Opening file: {path}")
    os.system(f"open '{path}'")

def screenshot(desktop=True):
    filename = f"screenshot_{now_ts()}.png"
    path = os.path.join(DESKTOP if desktop else ".", filename)
    img = pyautogui.screenshot()
    img.save(path)
    safe_print(f"📸 Saved screenshot: {path}")

def type_text_paste(text):
    safe_print("⌨️ Typing (via clipboard paste)...")
    pyperclip.copy(text)
    pyautogui.click(pyautogui.size()[0]//2, pyautogui.size()[1]//2)
    time.sleep(0.12)
    pyautogui.hotkey("command", "v")

def type_text_write(text, interval=0.05):
    safe_print("⌨️ Typing (character-by-character)...")
    pyautogui.click(pyautogui.size()[0]//2, pyautogui.size()[1]//2)
    pyautogui.write(text, interval=interval)

def paste_clipboard():
    safe_print("📋 Pasting clipboard")
    pyautogui.hotkey("command", "v")

def copy_selected():
    safe_print("📋 Copying selection")
    pyautogui.hotkey("command", "c")

def move_mouse_to(x, y, duration=0.2):
    safe_print(f"🖱️ Moving mouse to ({x},{y})")
    pyautogui.moveTo(int(x), int(y), duration=duration)

def move_mouse_rel(dx, dy, duration=0.2):
    safe_print(f"🖱️ Moving mouse by ({dx},{dy})")
    pyautogui.moveRel(int(dx), int(dy), duration=duration)

def click_left(x=None, y=None):
    if x is not None and y is not None:
        move_mouse_to(x, y)
    pyautogui.click()
    safe_print("🖱️ Clicked left")

def double_click(x=None, y=None):
    if x is not None and y is not None:
        move_mouse_to(x, y)
    pyautogui.doubleClick()
    safe_print("🖱️ Double clicked")

def right_click(x=None, y=None):
    if x is not None and y is not None:
        move_mouse_to(x, y)
    pyautogui.click(button="right")
    safe_print("🖱️ Right clicked")

def drag_to(x, y, duration=0.5):
    safe_print(f"🖱️ Dragging to ({x},{y})")
    pyautogui.dragTo(int(x), int(y), duration=duration)

def scroll_up(amount=500):
    pyautogui.moveTo(pyautogui.size()[0]//2, pyautogui.size()[1]//2)
    pyautogui.scroll(int(amount))
    safe_print("⬆️ Scrolled up")

def scroll_down(amount=500):
    pyautogui.moveTo(pyautogui.size()[0]//2, pyautogui.size()[1]//2)
    pyautogui.scroll(-int(amount))
    safe_print("⬇️ Scrolled down")

def press_hotkey(*keys):
    safe_print(f"🔑 Pressing hotkey: {' + '.join(keys)}")
    pyautogui.hotkey(*keys)

def increase_volume(step=10):
    curr = get_volume()
    if curr is None:
        safe_print("⚠️ Could not read volume")
        return
    new = min(100, curr + int(step))
    set_volume(new)
    safe_print(f"🔊 Volume set to {new}%")

def decrease_volume(step=10):
    curr = get_volume()
    if curr is None:
        safe_print("⚠️ Could not read volume")
        return
    new = max(0, curr - int(step))
    set_volume(new)
    safe_print(f"🔉 Volume set to {new}%")

def toggle_mute():
    m = get_muted()
    set_muted(not m)
    safe_print(f"🔇 Muted: {not m}")

# -------------------------
# Simple parsers
# -------------------------
def extract_app_from_text(text):
    m = re.search(r"(?:open|launch|start)\s+(?:the\s+)?(.+)", text, re.IGNORECASE)
    if m:
        candidate = m.group(1).strip()
        candidate = re.sub(r"\s+(app|application)$", "", candidate, flags=re.I)
        candidate = re.sub(r"[^\w\s]", "", candidate).strip()
        return candidate
    return None

def extract_search_query(text):
    m = re.search(r"(?:search|google|find)\s+(?:for\s+)?(.+)", text, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return None

def extract_coords(text):
    m = re.search(r"(-?\d+)[ ,]+(-?\d+)", text)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None

# -------------------------
# Executor
# -------------------------
def execute_action(intent_label, spoken_text=""):
    il = str(intent_label).lower()
    st = spoken_text or ""

    try:
        if il in ("open_textedit", "open_notepad", "open_text_edit"):
            open_app("TextEdit")

        elif il in ("open_chrome", "open_safari", "open_app", "launch_app"):
            appname = extract_app_from_text(st) or il.replace("open_", "").replace("open","").strip()
            if appname:
                open_app(appname)
            else:
                open_app("Safari")

        elif il in ("open_url", "open_website"):
            if re.match(r"https?://", st):
                open_url(st)
            else:
                open_url(st)

        elif il in ("search", "open_chrome_search", "web_search", "google_search"):
            q = extract_search_query(st) or st
            if q:
                search_web(q)
            else:
                safe_print("⚠️ No search query found in spoken text.")

        elif il in ("screenshot", "take_screenshot", "screen_shot"):
            screenshot()

        elif il in ("type_text", "dictate", "paste_text"):
            type_text_paste(st)

        elif il in ("write_text", "type_write"):
            type_text_write(st)

        elif il in ("paste", "paste_clipboard"):
            paste_clipboard()

        elif il in ("copy", "copy_selected"):
            copy_selected()

        elif il in ("move_mouse", "move"):
            coords = extract_coords(st)
            if coords:
                move_mouse_to(*coords)
            else:
                move_mouse_rel(100, 0)

        elif il in ("click", "click_left", "left_click"):
            coords = extract_coords(st)
            if coords:
                click_left(*coords)
            else:
                click_left()

        elif il in ("double_click", "doubleclick"):
            coords = extract_coords(st)
            double_click(*coords) if coords else double_click()

        elif il in ("right_click", "context_click"):
            coords = extract_coords(st)
            right_click(*coords) if coords else right_click()

        elif il in ("drag", "drag_to"):
            coords = extract_coords(st)
            if coords:
                drag_to(*coords)
            else:
                safe_print("⚠️ No coords for drag provided.")

        elif il in ("scroll_up", "up"):
            scroll_up()

        elif il in ("scroll_down", "down"):
            scroll_down()

        elif il in ("hotkey", "press_hotkey", "shortcut"):
            keys = re.findall(r"(command|cmd|control|ctrl|option|alt|shift|tab|enter|escape|esc|space|up|down|left|right|w|q|t|v)", st, flags=re.I)
            keys = [k.lower().replace("cmd", "command").replace("ctrl", "control").replace("alt", "option") for k in keys]
            if keys:
                press_hotkey(*keys)
            else:
                safe_print("⚠️ No recognized hotkey keys in spoken text.")

        elif il in ("volume_up", "vol_up", "increase_volume"):
            increase_volume(step=60)

        elif il in ("volume_down", "vol_down", "decrease_volume"):
            decrease_volume(step=10)

        elif il in ("mute", "unmute", "toggle_mute"):
            toggle_mute()
                # --- Spotify / Music player ---
        elif il in ("open_spotify", "launch_spotify", "play_spotify"):
            open_app("Spotify")

        elif il in ("spotify_play", "play_music", "music_play", "resume_music","play_media"):
            safe_print("🎵 Playing music on Spotify")
            os.system('osascript -e \'tell application "Spotify" to play\'')

        elif il in ("spotify_pause", "pause_music", "music_pause"):
            safe_print("⏸️ Pausing Spotify")
            os.system('osascript -e \'tell application "Spotify" to pause\'')

        elif il in ("spotify_toggle", "toggle_music", "music_toggle", "playpause_music"):
            safe_print("🎶 Toggling Play/Pause on Spotify")
            os.system('osascript -e \'tell application "Spotify" to playpause\'')

        elif il in ("spotify_next", "next_track", "next_song"):
            safe_print("⏭️ Skipping to next track on Spotify")
            os.system('osascript -e \'tell application "Spotify" to next track\'')

        elif il in ("spotify_previous", "prev_track", "previous_song"):
            safe_print("⏮️ Going back to previous track on Spotify")
            os.system('osascript -e \'tell application "Spotify" to previous track\'')

        else:
            app_candidate = extract_app_from_text(st)
            if app_candidate:
                open_app(app_candidate)
                return

            q = extract_search_query(st)
            if q:
                search_web(q)
                return

            if re.search(r"\b(screenshot|screen shot|capture screen)\b", st, re.I):
                screenshot()
                return

            safe_print(f"(No handler mapped for intent label '{intent_label}'). You said: {spoken_text}")
            
    except Exception as e:
        safe_print(f"❗ Error executing action for '{intent_label}': {e}")

# -------------------------
# Main Loop
# -------------------------
def main():
    safe_print("\n🎙️ Voice-Controlled macOS Assistant")
    safe_print("Options: (1) English | (2) Tamil | (q) Quit\n")

    while True:
        choice = input("👉 Choose language (1=en, 2=ta, q=quit): ").strip().lower()
        if choice in ("q", "quit", "exit"):
            safe_print("👋 Exiting assistant...")
            break

        lang = "en" if choice == "1" else "ta"
        text = record_and_transcribe(lang=lang, duration=5)

        if not text:
            safe_print("⚠️ No speech detected, try again.\n")
            continue

        safe_print(f"🗣️ You said ({lang}): {text}")

        intent_label, conf = predict_intent(text)
        safe_print(f"→ Predicted Intent: {intent_label} | Confidence: {conf:.2f}")

        if conf >= CONF_THRESHOLD:
            execute_action(intent_label, text)
        else:
            safe_print("⚠️ Low confidence — trying keyword fallback.")
            execute_action("fallback", text)

        safe_print("-" * 60)

if __name__ == "__main__":
    safe_print("⚠️ Make sure Terminal/Python has Accessibility and Screen Recording permissions in System Settings → Privacy & Security.")
    main()
