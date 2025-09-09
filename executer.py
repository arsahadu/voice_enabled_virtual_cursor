# executor.py
import os
import time
import webbrowser
import pyautogui

pyautogui.FAILSAFE = False  # optional; move mouse to corner to abort if True
SCREEN_W, SCREEN_H = pyautogui.size()

def _scroll_amount_from_percent(percent: int) -> int:
    # pyautogui.scroll: positive=up, negative=down. Units ≈ lines, not pixels.
    # Heuristic: 100% ≈ 2000 units
    return int((percent / 100.0) * 2000)

def execute_action(intent: str, params: dict):
    intent = intent or ""
    print(f"→ Executing {intent} with {params}")

    if intent == "move":
        x, y = params.get("x"), params.get("y")
        if x is not None and y is not None:
            pyautogui.moveTo(x, y, duration=0.15)
            return

        direction = params.get("direction")
        pixels = params.get("number", 0) or params.get("pixels", 0)
        if not pixels:
            pixels = 5  # default nudge

        dx = dy = 0
        if direction == "up": dy = -pixels
        elif direction == "down": dy = pixels
        elif direction == "left": dx = -pixels
        elif direction == "right": dx = pixels

        pyautogui.moveRel(dx, dy, duration=0.10)

    elif intent == "click_left":
        x, y = params.get("x"), params.get("y")
        if x is not None and y is not None:
            pyautogui.click(x, y)
        else:
            pyautogui.click()

    elif intent == "double_click":
        x, y = params.get("x"), params.get("y")
        if x is not None and y is not None:
            pyautogui.doubleClick(x, y)
        else:
            pyautogui.doubleClick()

    elif intent == "scroll_up":
        amt = _scroll_amount_from_percent(params.get("percent", 0)) or 500
        pyautogui.scroll(+amt)

    elif intent == "scroll_down":
        amt = _scroll_amount_from_percent(params.get("percent", 0)) or 500
        pyautogui.scroll(-amt)

    elif intent == "press_key":
        keys = params.get("keys", [])
        # macOS mapping: treat 'ctrl' from language as 'command' if you want
        # For now: press exactly what we parsed.
        if len(keys) >= 2:
            pyautogui.hotkey(*keys)
        elif len(keys) == 1:
            pyautogui.press(keys[0])

    elif intent == "type_text":
        text = params.get("text", "")
        if text:
            pyautogui.write(text, interval=0.02)

    elif intent == "open_file":
        file = params.get("file")
        path = params.get("path", "")
        if file:
            target = os.path.expanduser(os.path.join("~", path, file)) if path else file
            os.system(f'open "{target}"')

    elif intent == "search_web":
        q = params.get("query", "").strip()
        if q:
            webbrowser.open(f"https://www.google.com/search?q={q}")

    elif intent == "take_screenshot":
        ts = int(time.time())
        fname = f"screenshot_{ts}.png"
        pyautogui.screenshot(fname)
        print(f"Saved {fname}")

    elif intent == "drag_and_drop":
        if "src" in params and "dst" in params:
            sx, sy = params["src"]
            dx, dy = params["dst"]
            pyautogui.moveTo(sx, sy, duration=0.15)
            pyautogui.mouseDown()
            pyautogui.moveTo(dx, dy, duration=0.25)
            pyautogui.mouseUp()
        else:
            print("Need coordinates: e.g., 'drag 100,200 to 800,600'")

    else:
        print(f"(no handler yet) {intent}")
