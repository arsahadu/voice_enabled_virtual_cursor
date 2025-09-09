import random
import re
import csv
from collections import defaultdict
import pandas as pd

random.seed(42)

# ----------------------------
# Controls
# ----------------------------
TARGET_MIN_ROWS = 2500      # final rows target (usually exceeds this)
MAX_PER_INTENT = 120        # cap to keep balance (increase to grow more)
SHUFFLE = True

# ----------------------------
# Slots & Vocab
# ----------------------------
directions_en = ["left", "right", "up", "down"]
directions_tg = ["idathu", "valathu", "mela", "keela"]
directions_ta = ["இடது", "வலது", "மேலே", "கீழே"]

speeds_en = ["slowly", "fast", "very fast", "a bit", "slightly"]
speeds_tg = ["slow ah", "fast ah", "romba fast ah", "konjam", "sirichu"]  # colloquial
speeds_ta = ["மெதுவாக", "வேகமாக", "ரொம்ப வேகமாக", "கொஞ்சம்", "சிறிது"]

amount_px = [5, 10, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200, 250, 300, 400, 500]
perc = [10, 20, 25, 33, 50, 66, 75, 90, 100]
lines = [1, 2, 3, 5, 10]
pages = [1, 2, 3]

xy_coords = [(x, y) for x in [100, 200, 300, 400, 500, 800, 1000, 1200] for y in [100, 200, 300, 600, 800]]
corners_en = ["top left", "top right", "bottom left", "bottom right", "center", "middle"]
corners_tg = ["top left", "top right", "bottom left", "bottom right", "center", "middle"]  # same words often used
corners_ta = ["மேல் இடது", "மேல் வலது", "கீழ் இடது", "கீழ் வலது", "நடுத்தர", "மத்திய"]

ui_targets = ["button", "link", "icon", "file", "folder", "tab", "checkbox", "radio", "menu", "textbox", "image"]
ui_targets_tg = ["button", "link", "icon", "file", "folder", "tab", "checkbox", "radio", "menu", "textbox", "image"]
ui_targets_ta = ["பட்டன்", "இணைப்பு", "ஐகான்", "கோப்பு", "கோப்புறை", "தாவல்", "செக்பாக்ஸ்", "ரேடியோ", "மெனு", "உரைப்பெட்டி", "படம்"]

apps_en = [
    "chrome", "edge", "firefox", "notepad", "word", "excel", "powerpoint", "vscode",
    "visual studio", "terminal", "cmd", "powershell", "explorer", "calculator",
    "paint", "outlook", "teams", "zoom", "slack", "spotify", "vlc", "settings"
]
apps_tg = [f"{a} ah" for a in apps_en]  # e.g., "chrome ah open pannu"
apps_ta = [
    "க்ரோம்", "எட்ஜ்", "பயர்பாக்ஸ்", "நோட்பேட்", "வேர்ட்", "எக்செல்", "பவர் பொயிண்ட்", "விஎஸ் கோடு",
    "விசுவல் ஸ்டுடியோ", "டெர்மினல்", "கமாண்ட் ப்ராம்ப்ட்", "பவர்ஷெல்", "ஃபைல் எக்ஸ்ப்ளோரர்",
    "கணக்குப்பொறி", "பெயிண்ட்", "அவுட்லுக்", "டீம்ஸ்", "ஜூம்", "ஸ்லாக்", "ஸ்பாட்டிஃபை", "வி.எல்.சி", "அமைப்புகள்"
]

sites_en = ["google.com", "youtube.com", "github.com", "stackoverflow.com", "wikipedia.org", "news.ycombinator.com", "reddit.com", "openai.com"]
queries_en = [
    "cats", "python tutorials", "weather today", "news", "IPL score", "Tamil songs",
    "machine learning basics", "best laptops 2025", "pizza near me", "health tips"
]
queries_tg = [
    "tamil songs", "nalla restaurants", "cricket score", "weather in chennai",
    "python basics", "super hit songs", "pasanga cartoon"
]
queries_ta = [
    "இன்றைய வானிலை", "செய்திகள்", "தமிழ் பாடல்கள்", "கிரிக்கெட் புள்ளிகள்",
    "சிறந்த லேப்டாப்கள்", "சுகாதார குறிப்புகள்", "சென்னை வானிலை"
]

texts_en = ["hello world", "my name is John", "email is test@example.com", "address line one", "thank you", "good morning", "meeting at 5 pm"]
texts_tg = ["hello world nu", "en peru John", "en email test@example.com", "vandhuten", "nandri", "kalai vanakkam"]
texts_ta = ["ஹலோ வேர்ல்ட்", "என் பெயர் ஜான்", "என் மின்னஞ்சல் test@example.com", "முகவரி வரி ஒன்று", "நன்றி", "காலை வணக்கம்", "சந்திப்பு மாலை 5 மணிக்கு"]

keys_en = [
    "enter", "escape", "backspace", "tab", "space", "delete", "home", "end",
    "page up", "page down", "ctrl c", "ctrl v", "ctrl x", "ctrl z", "ctrl y",
    "alt tab", "win d", "ctrl s", "ctrl o", "ctrl f", "ctrl shift n", "ctrl t", "ctrl w"
]
keys_tg = [
    "enter key", "escape key", "backspace key", "tab key", "space key", "delete key",
    "alt tab", "control c", "control v", "control x", "control z", "control y", "win d"
]
keys_ta = [
    "என்டர்", "எஸ்கேப்", "பேக்ஸ்பேஸ்", "டாப்", "ஸ்பேஸ்", "டெலீட்",
    "பேஜ் அப்", "பேஜ் டவுன்", "கன்ட்ரோல் சி", "கன்ட்ரோல் வி", "கன்ட்ரோல் எக்ஸ்",
    "கன்ட்ரோல் Z", "ஆல்ட் டாப்", "வின் D", "கன்ட்ரோல் S", "கன்ட்ரோல் O", "கன்ட்ரோல் F"
]

files_en = ["report.docx", "notes.txt", "budget.xlsx", "slides.pptx", "image.png", "song.mp3", "video.mp4"]
folders_en = ["Documents", "Downloads", "Desktop", "Pictures", "Music", "Videos", "Projects"]

# ----------------------------
# Intents (60+)
# ----------------------------
INTENTS = [
    "move", "click_left", "click_right", "double_click",
    "drag_start", "drag_end", "drag_and_drop",
    "scroll_up", "scroll_down", "scroll_left", "scroll_right",
    "scroll_to_top", "scroll_to_bottom",
    "type_text", "press_key",
    "open_app", "close_app", "switch_window", "minimize_window", "maximize_window", "restore_window",
    "new_tab", "close_tab", "next_tab", "previous_tab", "reopen_tab",
    "open_url", "search_web", "go_back", "go_forward", "refresh",
    "copy", "paste", "cut", "undo", "redo", "select_all",
    "save_file", "open_file", "new_file", "find", "replace",
    "zoom_in", "zoom_out", "zoom_reset",
    "volume_up", "volume_down", "mute",
    "brightness_up", "brightness_down",
    "lock", "logout", "shutdown", "restart", "sleep",
    "take_screenshot", "record_screen", "stop_recording",
    "play_media", "pause_media", "next_track", "previous_track"
]

# ----------------------------
# Utils
# ----------------------------
def add(rows_set, row):
    # row is (command, intent)
    # normalize whitespace; keep case & Unicode
    cmd = re.sub(r"\s+", " ", row[0]).strip()
    intent = row[1]
    rows_set.add((cmd, intent))

def sentence_variants_en(base):
    """Add polite and variant adverbs."""
    variants = {
        base,
        f"please {base}",
        f"{base} now",
        f"{base} quickly",
        f"can you {base}",
        f"{base}, please",
    }
    return variants

def sentence_variants_tg(base):
    return {
        base,
        f"{base} please",
        f"{base} ippove",
        f"{base} seekiram",
        f"please {base}",
    }

def sentence_variants_ta(base):
    return {
        base,
        f"{base} தயவு செய்து",
        f"இப்போ {base}",
        f"சீக்கிரம் {base}",
    }

# ----------------------------
# Generators per intent
# ----------------------------
def gen_move(rows):
    # English
    for d in directions_en:
        for amt in amount_px:
            for phr in [
                f"move mouse {d} {amt} pixels",
                f"nudge cursor {d} by {amt}",
                f"slide pointer {d} {amt}px",
            ]:
                for v in sentence_variants_en(phr):
                    add(rows, (v, "move"))
    # Corners/coords
    for c in corners_en:
        for phr in [
            f"move cursor to {c} corner",
            f"place pointer at {c}",
            f"move mouse to the {c}",
        ]:
            for v in sentence_variants_en(phr):
                add(rows, (v, "move"))
    for x, y in xy_coords:
        for phr in [
            f"move mouse to {x},{y}",
            f"place cursor at {x} {y}",
            f"go to position {x} {y}",
        ]:
            add(rows, (phr, "move"))

    # Tanglish
    for d in directions_tg:
        for amt in amount_px:
            for phr in [
                f"mouse {d} {amt} pixels move pannu",
                f"cursor {d} {amt} px pannu",
                f"pointer {d} {amt} pova",
            ]:
                for v in sentence_variants_tg(phr):
                    add(rows, (v, "move"))
    for c in corners_tg:
        for phr in [
            f"cursor {c} corner ku pova",
            f"pointer {c} la vai",
            f"mouse {c} side ku move pannu",
        ]:
            add(rows, (phr, "move"))

    # Tamil
    for i, d in enumerate(directions_ta):
        for amt in amount_px:
            for phr in [
                f"மவுஸ் {d} {amt} பிக்சல்கள் நகர்த்து",
                f"கர்சர் {d} {amt} பிக்சல் நகர்த்து",
                f"பாயிண்டர் {d} {amt} நகர்த்து",
            ]:
                for v in sentence_variants_ta(phr):
                    add(rows, (v, "move"))
    for c in corners_ta:
        for phr in [
            f"கர்சரை {c} மூலையில் போட்டிடு",
            f"மவுஸை {c} கொண்டு போ",
            f"{c} பக்கம் நகர்த்து",
        ]:
            add(rows, (phr, "move"))

def gen_clicks(rows):
    # Left click
    for tgt in ui_targets:
        for phr in [
            f"click the {tgt}",
            f"left click on the {tgt}",
            f"press the {tgt}",
            f"tap the {tgt}",
        ]:
            for v in sentence_variants_en(phr):
                add(rows, (v, "click_left"))
    for tgt in ui_targets_tg:
        for phr in [
            f"adha {tgt} la click pannu",
            f"{tgt} mela left click pannu",
            f"{tgt} ah press pannu",
        ]:
            add(rows, (phr, "click_left"))
    for tgt in ui_targets_ta:
        for phr in [
            f"{tgt} மேல் கிளிக் பண்ணு",
            f"{tgt} மீது இடது கிளிக்",
            f"{tgt} ஐ அழுத்து",
        ]:
            add(rows, (phr, "click_left"))

    # Right click
    for tgt in ui_targets:
        for phr in [
            f"right click the {tgt}",
            f"open context menu on the {tgt}",
        ]:
            add(rows, (phr, "click_right"))
    for tgt in ui_targets_tg:
        add(rows, (f"{tgt} la right click pannu", "click_right"))
        add(rows, (f"{tgt} mela context menu pannu", "click_right"))
    for tgt in ui_targets_ta:
        add(rows, (f"{tgt} மேல் வலது கிளிக்", "click_right"))
        add(rows, (f"{tgt} க்கான கான்டெக்ஸ்ட் மெனு திற", "click_right"))

    # Double click
    for tgt in ui_targets:
        for phr in [
            f"double click the {tgt}",
            f"open by double clicking the {tgt}",
        ]:
            add(rows, (phr, "double_click"))
    for tgt in ui_targets_tg:
        add(rows, (f"{tgt} la double click pannu", "double_click"))
        add(rows, (f"{tgt} ah rendu thadavai click pannu", "double_click"))
    for tgt in ui_targets_ta:
        add(rows, (f"{tgt} மேல் டபுள் கிளிக் பண்ணு", "double_click"))
        add(rows, (f"{tgt} ஐ இரண்டு முறை கிளிக் செய்", "double_click"))

def gen_drag(rows):
    # Drag start / end / drag and drop
    for tgt in ui_targets:
        add(rows, (f"start dragging the {tgt}", "drag_start"))
        add(rows, (f"begin drag on the {tgt}", "drag_start"))
        add(rows, (f"stop dragging the {tgt}", "drag_end"))
        add(rows, (f"release drag on the {tgt}", "drag_end"))
    for a in ui_targets:
        for b in ui_targets:
            if a != b:
                add(rows, (f"drag the {a} and drop on the {b}", "drag_and_drop"))
                add(rows, (f"drag {a} to {b}", "drag_and_drop"))
    # TG
    for tgt in ui_targets_tg:
        add(rows, (f"{tgt} ah drag start pannu", "drag_start"))
        add(rows, (f"{tgt} la drag stop pannu", "drag_end"))
    for a in ui_targets_tg:
        for b in ui_targets_tg:
            if a != b:
                add(rows, (f"{a} ah {b} mela drag drop pannu", "drag_and_drop"))
    # TA
    for tgt in ui_targets_ta:
        add(rows, (f"{tgt} ஐ இழுத்து தொடங்கு", "drag_start"))
        add(rows, (f"{tgt} ஐ இழுத்ததை நிறுத்து", "drag_end"))
    for a in ui_targets_ta:
        for b in ui_targets_ta:
            if a != b:
                add(rows, (f"{a} ஐ {b} மீது இழுத்து விடு", "drag_and_drop"))

def gen_scroll(rows):
    # Directions & amounts
    for amt in lines:
        add(rows, (f"scroll up {amt} lines", "scroll_up"))
        add(rows, (f"scroll down {amt} lines", "scroll_down"))
    for amt in pages:
        add(rows, (f"scroll up {amt} pages", "scroll_up"))
        add(rows, (f"scroll down {amt} pages", "scroll_down"))
    for p in perc:
        add(rows, (f"scroll down {p} percent", "scroll_down"))
        add(rows, (f"scroll up {p} percent", "scroll_up"))

    # Left/right/edge
    for p in perc:
        add(rows, (f"scroll left {p} percent", "scroll_left"))
        add(rows, (f"scroll right {p} percent", "scroll_right"))
    add(rows, ("scroll to top", "scroll_to_top"))
    add(rows, ("scroll to bottom", "scroll_to_bottom"))
    add(rows, ("go to top of page", "scroll_to_top"))
    add(rows, ("go to end of page", "scroll_to_bottom"))

    # TG
    add(rows, ("scroll mela", "scroll_up"))
    add(rows, ("scroll keela", "scroll_down"))
    add(rows, ("page fulla keela scroll pannu", "scroll_down"))
    add(rows, ("page oda top ku pova", "scroll_to_top"))
    add(rows, ("kizha varaikum scroll pannu", "scroll_to_bottom"))

    # TA
    add(rows, ("மேலே ஸ்க்ரோல் பண்ணு", "scroll_up"))
    add(rows, ("கீழே ஸ்க்ரோல் பண்ணு", "scroll_down"))
    add(rows, ("பக்கத்தின் மேலே செல்", "scroll_to_top"))
    add(rows, ("பக்கத்தின் கீழே செல்", "scroll_to_bottom"))
    for p in perc:
        add(rows, (f"{p}% இடதுபக்கம் ஸ்க்ரோல் பண்ணு", "scroll_left"))
        add(rows, (f"{p}% வலதுபக்கம் ஸ்க்ரோல் பண்ணு", "scroll_right"))

def gen_type_press(rows):
    # Type text
    for t in texts_en:
        for phr in [
            f"type {t}",
            f"enter {t}",
            f"write {t}",
            f"input {t}",
        ]:
            for v in sentence_variants_en(phr):
                add(rows, (v, "type_text"))
    for t in texts_tg:
        add(rows, (f"{t} type pannu", "type_text"))
        add(rows, (f"{t} ezhuthu", "type_text"))
    for t in texts_ta:
        add(rows, (f"{t} டைப் பண்ணு", "type_text"))
        add(rows, (f"{t} எழுதவும்", "type_text"))

    # Press key / key combos
    for k in keys_en:
        for phr in [
            f"press {k}",
            f"hit {k}",
            f"tap {k}",
            f"send {k}",
        ]:
            add(rows, (phr, "press_key"))
    for k in keys_tg:
        add(rows, (f"{k} ah press pannu", "press_key"))
        add(rows, (f"{k} ah hit pannu", "press_key"))
    for k in keys_ta:
        add(rows, (f"{k} ஐ அழுத்து", "press_key"))

def gen_apps_web(rows):
    # Open/close app
    for app in apps_en:
        for phr in [
            f"open {app}",
            f"launch {app}",
            f"start {app}",
        ]:
            add(rows, (phr, "open_app"))
        for phr in [
            f"close {app}",
            f"quit {app}",
            f"exit {app}",
        ]:
            add(rows, (phr, "close_app"))
    for base, app_tg in zip(apps_en, apps_tg):
        add(rows, (f"{app_tg} open pannu", "open_app"))
        add(rows, (f"{app_tg} close pannu", "close_app"))
    for app_ta in apps_ta:
        add(rows, (f"{app_ta} திற", "open_app"))
        add(rows, (f"{app_ta} மூடு", "close_app"))

    # Open URL
    for site in sites_en:
        add(rows, (f"open {site}", "open_url"))
        add(rows, (f"go to {site}", "open_url"))
        add(rows, (f"visit {site}", "open_url"))
        add(rows, (f"{site} open pannu", "open_url"))
        add(rows, (f"{site} திற", "open_url"))

    # Search web
    for q in queries_en:
        add(rows, (f"search for {q}", "search_web"))
        add(rows, (f"google {q}", "search_web"))
        add(rows, (f"search {q} in chrome", "search_web"))
    for q in queries_tg:
        add(rows, (f"google la {q} search pannu", "search_web"))
        add(rows, (f"chrome la {q} thedu", "search_web"))
    for q in queries_ta:
        add(rows, (f"கூகிளில் {q} தேடு", "search_web"))
        add(rows, (f"க்ரோமில் {q} தேடு", "search_web"))

def gen_windows_tabs_nav(rows):
    # Window management
    for phr, intent in [
        ("switch window", "switch_window"),
        ("change window", "switch_window"),
        ("minimize window", "minimize_window"),
        ("maximize window", "maximize_window"),
        ("restore window", "restore_window"),
        ("close window", "close_app"),
    ]:
        for v in sentence_variants_en(phr):
            add(rows, (v, intent))
    # TG
    add(rows, ("window ah switch pannu", "switch_window"))
    add(rows, ("window minimize pannu", "minimize_window"))
    add(rows, ("window maximize pannu", "maximize_window"))
    add(rows, ("window restore pannu", "restore_window"))
    # TA
    add(rows, ("விண்டோவை மாற்று", "switch_window"))
    add(rows, ("விண்டோவை சிறிதாக்கு", "minimize_window"))
    add(rows, ("விண்டோவை பெரிதாக்கு", "maximize_window"))
    add(rows, ("விண்டோவை மீட்டெடு", "restore_window"))

    # Tabs
    for phr, intent in [
        ("new tab", "new_tab"),
        ("open new tab", "new_tab"),
        ("close tab", "close_tab"),
        ("next tab", "next_tab"),
        ("previous tab", "previous_tab"),
        ("reopen closed tab", "reopen_tab"),
    ]:
        add(rows, (phr, intent))
    add(rows, ("pudhu tab open pannu", "new_tab"))
    add(rows, ("tab ah close pannu", "close_tab"))
    add(rows, ("next tab ku po", "next_tab"))
    add(rows, ("munadi tab ku po", "previous_tab"))
    add(rows, ("moodu pocha tab ai reopen pannu", "reopen_tab"))
    add(rows, ("புதிய தாவலைத் திற", "new_tab"))
    add(rows, ("தாவலை மூடு", "close_tab"))
    add(rows, ("அடுத்த தாவல்", "next_tab"))
    add(rows, ("முந்தைய தாவல்", "previous_tab"))
    add(rows, ("மூடிய தாவலை மீண்டும் திற", "reopen_tab"))

    # Nav
    for phr, intent in [
        ("go back", "go_back"),
        ("go forward", "go_forward"),
        ("refresh", "refresh"),
        ("reload", "refresh"),
    ]:
        add(rows, (phr, intent))
    add(rows, ("back po", "go_back"))
    add(rows, ("munadi po", "go_forward"))
    add(rows, ("refresh pannu", "refresh"))
    add(rows, ("பின்னோக்கி செல்", "go_back"))
    add(rows, ("முன்னோக்கி செல்", "go_forward"))
    add(rows, ("புதுப்பி", "refresh"))

def gen_clipboard_file(rows):
    # Clipboard
    for phr, intent in [
        ("copy", "copy"),
        ("copy text", "copy"),
        ("paste", "paste"),
        ("paste here", "paste"),
        ("cut", "cut"),
        ("cut selection", "cut"),
        ("undo", "undo"),
        ("redo", "redo"),
        ("select all", "select_all"),
    ]:
        add(rows, (phr, intent))
    add(rows, ("copy pannu", "copy"))
    add(rows, ("paste pannu", "paste"))
    add(rows, ("cut pannu", "cut"))
    add(rows, ("mattru undo pannu", "undo"))
    add(rows, ("redo pannu", "redo"))
    add(rows, ("ella select pannu", "select_all"))
    add(rows, ("நகலெடு", "copy"))
    add(rows, ("ஒட்டு", "paste"))
    add(rows, ("வெட்டு", "cut"))
    add(rows, ("மீளமை", "undo"))
    add(rows, ("மறுபடி செய்", "redo"))
    add(rows, ("அனைத்தையும் தேர்வு செய்", "select_all"))

    # Files
    for f in files_en:
        add(rows, (f"open file {f}", "open_file"))
        add(rows, (f"save file {f}", "save_file"))
        add(rows, (f"create new file {f}", "new_file"))
        add(rows, (f"find {f}", "find"))
    for folder in folders_en:
        add(rows, (f"create new folder in {folder}", "new_file"))
        add(rows, (f"open {folder} folder", "open_file"))
    add(rows, ("save file", "save_file"))
    add(rows, ("open file", "open_file"))
    add(rows, ("new file", "new_file"))
    add(rows, ("find text hello", "find"))
    add(rows, ("replace hello with world", "replace"))
    # TG
    add(rows, ("file save pannu", "save_file"))
    add(rows, ("file open pannu", "open_file"))
    add(rows, ("pudhu file create pannu", "new_file"))
    add(rows, ("text ah find pannu", "find"))
    add(rows, ("find ah replace pannu", "replace"))
    # TA
    add(rows, ("கோப்பை சேமி", "save_file"))
    add(rows, ("கோப்பை திற", "open_file"))
    add(rows, ("புதிய கோப்பு", "new_file"))
    add(rows, ("உரை தேடு", "find"))
    add(rows, ("மாற்றீடு செய்", "replace"))

def gen_zoom_media_system(rows):
    # Zoom
    for phr, intent in [
        ("zoom in", "zoom_in"),
        ("zoom out", "zoom_out"),
        ("reset zoom", "zoom_reset"),
        ("actual size", "zoom_reset"),
    ]:
        add(rows, (phr, intent))
    add(rows, ("zoom konjam aatru", "zoom_out"))
    add(rows, ("zoom konjam podu", "zoom_in"))
    add(rows, ("சூம் இன்", "zoom_in"))
    add(rows, ("சூம் அவுட்", "zoom_out"))
    add(rows, ("சூம் ரிசெட்", "zoom_reset"))

    # Media
    for phr, intent in [
        ("play", "play_media"),
        ("pause", "pause_media"),
        ("next track", "next_track"),
        ("previous track", "previous_track"),
    ]:
        add(rows, (phr, intent))
    add(rows, ("paattu play pannu", "play_media"))
    add(rows, ("pause pannu", "pause_media"))
    add(rows, ("next song podu", "next_track"))
    add(rows, ("previous song podu", "previous_track"))
    add(rows, ("பாடல் இயக்கு", "play_media"))
    add(rows, ("இடைநிறுத்து", "pause_media"))
    add(rows, ("அடுத்த பாடல்", "next_track"))
    add(rows, ("முந்தைய பாடல்", "previous_track"))

    # Volume / Brightness
    for phr, intent in [
        ("volume up", "volume_up"),
        ("volume down", "volume_down"),
        ("mute", "mute"),
        ("increase brightness", "brightness_up"),
        ("decrease brightness", "brightness_down"),
    ]:
        add(rows, (phr, intent))
    add(rows, ("volume a ethu", "volume_up"))
    add(rows, ("volume a kura", "volume_down"))
    add(rows, ("mute pannu", "mute"))
    add(rows, ("brightness a ethu", "brightness_up"))
    add(rows, ("brightness a kura", "brightness_down"))
    add(rows, ("ஒலி அளவு உயர்த்து", "volume_up"))
    add(rows, ("ஒலி அளவு குறை", "volume_down"))
    add(rows, ("ம்யூட் செய்", "mute"))
    add(rows, ("ஒளிர்வை உயர்த்து", "brightness_up"))
    add(rows, ("ஒளிர்வை குறை", "brightness_down"))

    # System
    for phr, intent in [
        ("lock computer", "lock"),
        ("log out", "logout"),
        ("shutdown", "shutdown"),
        ("restart", "restart"),
        ("sleep", "sleep"),
    ]:
        add(rows, (phr, intent))
    add(rows, ("system lock pannu", "lock"))
    add(rows, ("logout pannu", "logout"))
    add(rows, ("pc shutdown pannu", "shutdown"))
    add(rows, ("pc restart pannu", "restart"))
    add(rows, ("sleep mode pottu vidu", "sleep"))
    add(rows, ("கணினியை பூட்டு", "lock"))
    add(rows, ("வெளியேறு", "logout"))
    add(rows, ("ஆப் பண்ணு", "shutdown"))
    add(rows, ("மறுதொடக்கம் செய்", "restart"))
    add(rows, ("தூக்கம்", "sleep"))

def gen_screenshot_record(rows):
    for phr, intent in [
        ("take screenshot", "take_screenshot"),
        ("capture screen", "take_screenshot"),
        ("full screen screenshot", "take_screenshot"),
        ("start screen recording", "record_screen"),
        ("stop recording", "stop_recording"),
    ]:
        add(rows, (phr, intent))
    add(rows, ("screenshot eduthu", "take_screenshot"))
    add(rows, ("screen capture pannu", "take_screenshot"))
    add(rows, ("recording start pannu", "record_screen"))
    add(rows, ("recording stop pannu", "stop_recording"))
    add(rows, ("ஸ்கிரீன் ஷாட் எடு", "take_screenshot"))
    add(rows, ("திரையை பதிவு செய்", "record_screen"))
    add(rows, ("பதிவை நிறுத்து", "stop_recording"))

# ----------------------------
# MAIN BUILD
# ----------------------------
def build_dataset():
    rows = set()

    # Core generators
    gen_move(rows)
    gen_clicks(rows)
    gen_drag(rows)
    gen_scroll(rows)
    gen_type_press(rows)
    gen_apps_web(rows)
    gen_windows_tabs_nav(rows)
    gen_clipboard_file(rows)
    gen_zoom_media_system(rows)
    gen_screenshot_record(rows)

    # Parameterized extras to increase coverage
    # Move with speed
    for d in directions_en:
        for s in speeds_en:
            add(rows, (f"move mouse {d} {s}", "move"))
    for d in directions_tg:
        for s in speeds_tg:
            add(rows, (f"mouse {d} {s} move pannu", "move"))
    for d in directions_ta:
        for s in speeds_ta:
            add(rows, (f"மவுஸ் {d} {s} நகர்த்து", "move"))

    # Click at positions
    for (x, y) in xy_coords:
        add(rows, (f"click at {x},{y}", "click_left"))
        add(rows, (f"right click at {x},{y}", "click_right"))
        add(rows, (f"double click at {x},{y}", "double_click"))
        add(rows, (f"{x},{y} la click pannu", "click_left"))
        add(rows, (f"{x},{y} இல் கிளிக் பண்ணு", "click_left"))

    # Scroll to percentages
    for p in perc:
        add(rows, (f"scroll to {p} percent", "scroll_down" if p > 50 else "scroll_up"))
        add(rows, (f"scroll {p}% of page", "scroll_down" if p > 50 else "scroll_up"))

    # Key combos emphasis
    for k in ["ctrl c", "ctrl v", "ctrl x", "ctrl z", "ctrl y", "alt tab", "win d", "ctrl s", "ctrl o", "ctrl f", "ctrl t", "ctrl w"]:
        add(rows, (f"press {k} now", "press_key"))
        add(rows, (f"{k} press pannu", "press_key"))
        add(rows, (f"{k} ஐ அழுத்து", "press_key"))

    # File ops with folders
    for f in files_en:
        for folder in folders_en:
            add(rows, (f"move file {f} to {folder}", "drag_and_drop"))
            add(rows, (f"open {f} from {folder}", "open_file"))

    # Browser navigation extras
    for site in sites_en:
        add(rows, (f"open new tab and go to {site}", "open_url"))
        add(rows, (f"search {site} for docs", "search_web"))

    # Finalize
    rows_list = list(rows)

    # Balance by capping per intent if needed
    by_intent = defaultdict(list)
    for cmd, intent in rows_list:
        by_intent[intent].append((cmd, intent))

    balanced = []
    for intent, samples in by_intent.items():
        if len(samples) > MAX_PER_INTENT:
            balanced.extend(random.sample(samples, MAX_PER_INTENT))
        else:
            balanced.extend(samples)

    if len(balanced) < TARGET_MIN_ROWS:
        # If balance capped too hard, relax cap for big intents to reach target
        need = TARGET_MIN_ROWS - len(balanced)
        extras = []
        for intent, samples in by_intent.items():
            if len(samples) > MAX_PER_INTENT:
                extras.extend([s for s in samples if s not in balanced])
        if extras:
            extra_take = min(len(extras), need)
            balanced.extend(random.sample(extras, extra_take))

    if SHUFFLE:
        random.shuffle(balanced)

    return balanced

def save_csv(rows, path="commands.csv"):
    df = pd.DataFrame(rows, columns=["command", "intent"])
    # Drop exact duplicates (shouldn't be many)
    df = df.drop_duplicates()
    df.to_csv(path, index=False, encoding="utf-8")
    return df

if __name__ == "__main__":
    rows = build_dataset()
    df = save_csv(rows, "commands.csv")
    counts = df["intent"].value_counts().sort_index()
    print(f"✅ Generated {len(df)} commands into commands.csv")
    print("📊 Per-intent counts:")
    for intent, cnt in counts.items():
        print(f"  {intent:20s}  {cnt}")
