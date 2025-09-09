# param_extract.py
import re

TAMIL = {
    "up": ["மேலே", "மேல"],
    "down": ["கீழே", "கீழ"],
    "left": ["இடது"],
    "right": ["வலது"],
    "scroll": ["ஸ்க்ரோல்", "ஸ்க்ரோல் பண்ணு", "ஸ்க்ரோல் செய்ய", "திருப்பு"],
    "search": ["தேடு", "சேர்ச்", "அழை"],
    "open": ["திற", "திறக்க", "திறக்கவும்"],
    "double_click": ["டபுள் கிளிக்", "இருமுறை கிளிக்"],
    "click": ["கிளிக்", "கிலிக்"],
    "drag": ["இழுத்து", "டிராக்"],
    "drop": ["விடு", "ட்ராப்"],
    "cursor": ["கர்சர்", "பாயிண்டர்", "மவுஸ்"],
    "percent": ["சதவீதம்"],
    "pixel": ["பிக்சல்", "பிக்ஸல்"],
}

def _has_any(text, words):
    return any(w in text for w in words)

def extract_parameters(intent: str, text: str):
    t = text.lower().strip()
    params = {}

    # Numbers
    num = re.search(r"(\d+)", t)
    if num:
        params["number"] = int(num.group(1))

    # Coordinates like "200,100" or "200 100"
    xy = re.search(r"\b(\d+)[ ,]+(\d+)\b", t)
    if xy:
        params["x"], params["y"] = int(xy.group(1)), int(xy.group(2))

    # Percent like "10%" or "10 percent"
    pct = re.search(r"(\d+)\s*%|\b(\d+)\s*percent\b", t)
    if pct:
        params["percent"] = int(pct.group(1) or pct.group(2))

    # Direction guess (EN + TA)
    if any(w in t for w in ["up", "top"]) or _has_any(t, TAMIL["up"]):
        params["direction"] = "up"
    elif any(w in t for w in ["down", "bottom"]) or _has_any(t, TAMIL["down"]):
        params["direction"] = "down"
    elif "left" in t or _has_any(t, TAMIL["left"]):
        params["direction"] = "left"
    elif "right" in t or _has_any(t, TAMIL["right"]):
        params["direction"] = "right"

    # open_file: “open budget.xlsx from Documents”
    if intent == "open_file":
        m = re.search(r"open\s+([^\s\"']+)", t)
        if m:
            params["file"] = m.group(1)
        m2 = re.search(r"from\s+([A-Za-z0-9_\-\/ ]+)", t)
        if m2:
            params["path"] = m2.group(1).strip()

    # search_web
    if intent == "search_web":
        m = re.search(r"(?:search|தேடு)\s+(.*)", t)
        if m:
            params["query"] = m.group(1).strip()

    # press_key (basic)
    if intent == "press_key":
        keys = []
        if any(k in t for k in ["control", "ctrl"]): keys.append("ctrl")
        if "alt" in t: keys.append("alt")
        if "cmd" in t or "command" in t: keys.append("command")
        # include single letters or words like 'tab', 'z'
        if "tab" in t: keys.append("tab")
        if re.search(r"\b([a-z])\b", t):
            keys.append(re.search(r"\b([a-z])\b", t).group(1))
        params["keys"] = keys

    # type_text: everything after type/write/enter
    if intent == "type_text":
        m = re.search(r"(?:type|write|enter)\s+(.+)", t)
        if m:
            params["text"] = m.group(1).strip().strip('"')

    # scroll_up/down accept percent or pixels
    if intent.startswith("scroll") and "percent" in t:
        if "percent" not in params and num:
            params["percent"] = int(num.group(1))

    # drag_and_drop: coordinates "drag 100,200 to 300,400"
    if intent == "drag_and_drop":
        m = re.search(r"\b(\d+)[ ,]+(\d+)\b.*\bto\b.*\b(\d+)[ ,]+(\d+)\b", t)
        if m:
            params["src"] = (int(m.group(1)), int(m.group(2)))
            params["dst"] = (int(m.group(3)), int(m.group(4)))

    return params
