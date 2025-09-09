import os
import webbrowser
import pyautogui
import pyperclip
import time

pyautogui.FAILSAFE = False

def execute_action(intent, spoken_text=""):
    if intent == "open_app":
        # macOS: Open TextEdit instead of Notepad
        os.system("open -a TextEdit")
        print("📝 Opened TextEdit")

    elif intent == "type_text":
        time.sleep(1)  # give time for app to open/focus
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
