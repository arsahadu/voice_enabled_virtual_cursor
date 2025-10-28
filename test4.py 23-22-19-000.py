def execute_action(intent, spoken_text=""):
    if intent == "open_notepad":
        os.system("open -a TextEdit")  # macOS version of notepad
    elif intent == "type_text":
        time.sleep(1)
        pyperclip.copy(spoken_text)
        pyautogui.hotkey("command", "v")  # macOS uses cmd
    elif intent == "open_chrome_search":
        query = spoken_text.replace("search", "").strip()
        webbrowser.open(f"https://www.google.com/search?q={query}")
    elif intent == "take_screenshot":
        screenshot = pyautogui.screenshot()
        screenshot.save("screenshot.png")
        print("📸 Screenshot saved as screenshot.png")
    elif intent == "scroll_down":
        pyautogui.scroll(-500)
    elif intent == "scroll_up":
        pyautogui.scroll(+500)
    elif intent == "click_left":
        pyautogui.click()
    elif intent == "click_right":
        pyautogui.click(button="right")
    else:
        print(f"(No handler mapped for intent: {intent})")
