#!/usr/bin/env python3
"""
simulate_tamil_commands.py

Simulate Tamil voice commands on macOS assistant without recording.
Uses existing SentenceTransformer + classifier + action executor.
"""

import os
import joblib
import numpy as np
from sentence_transformers import SentenceTransformer
from voice_intent_mac_fixed import execute_action, CONF_THRESHOLD, embedder, clf, le, safe_print

# -------------------------
# Tamil test commands
# -------------------------
tamil_test_commands = [
    "குரோம் திற",                 # Open Chrome
    "ஸ்பாட்டிபை திற",             # Open Spotify
    "பாடல் பிளே செய்",           # Play music
    "பாடல் நிறுத்து",              # Pause music
    "அடுத்த பாடல்",              # Next track
    "முந்தைய பாடல்",             # Previous track
    "ஒலி அதிகரிக்க",             # Volume up
    "ஒலி குறை",                  # Volume down
    "மியூட் செய்",                # Toggle mute
    "கோப்பை திற",                 # Open file
    "ஸ்கிரீன் ஷாட் எடு",         # Screenshot
    "நேட்டிவ் நோட்ட்ஸ் திற",        # Open Notes
    "வலை தேடு குரூ",             # Web search
    "மின்னஞ்சல் திற",             # Open Mail
    "கேலண்டர் திற",              # Open Calendar
    "விச் கீ அழுத்து command c",   # Press hotkey
    "எடிட்டர் திற",               # Open TextEdit
    "வலை தேடு google.com",       # Open URL
    "வலை தேடு python",           # Search web
    "டென்மின் திற",               # Open Terminal
]

# -------------------------
# Simulate prediction + execution
# -------------------------
for tamil_text in tamil_test_commands:
    safe_print(f"\n🗣️ Simulated Tamil input: {tamil_text}")

    # Encode and predict intent
    emb = embedder.encode([tamil_text], convert_to_numpy=True)
    probs = clf.predict_proba(emb)[0]
    pred_idx = int(np.argmax(probs))
    intent_label = le.inverse_transform([pred_idx])[0]
    confidence = float(probs[pred_idx])
    
    safe_print(f"→ Predicted Intent: {intent_label} | Confidence: {confidence:.2f}")

    # Execute action if confident
    if confidence >= CONF_THRESHOLD:
        execute_action(intent_label, tamil_text)
    else:
        safe_print("⚠️ Low confidence — trying fallback")
        execute_action("fallback", tamil_text)

    safe_print("-" * 50)
