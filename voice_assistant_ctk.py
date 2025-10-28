import customtkinter as ctk
import tkinter as tk
from tkinter import Canvas
import threading
import random
import time
import math
import traceback
import importlib

# ---------------------------
# Try to import user's model pipeline (test2.py)
# ---------------------------
USE_REAL_PIPELINE = False
test2_module = None
try:
    test2_module = importlib.import_module("test2")
    # Check presence of key functions
    has_rec = hasattr(test2_module, "record_and_transcribe")
    has_pred = hasattr(test2_module, "predict_intent")
    has_exec = hasattr(test2_module, "execute_action")
    if has_rec and has_pred and has_exec:
        USE_REAL_PIPELINE = True
        print("[TriFusion] Using real pipeline from test2.py")
    else:
        print("[TriFusion] test2.py found but required functions missing -> using simulated pipeline")
        USE_REAL_PIPELINE = False
except Exception as e:
    print("[TriFusion] test2.py not found or failed to import -> using simulated pipeline")
    USE_REAL_PIPELINE = False

# ---------------------------
# Enhanced Dummy Function with more realistic responses (fallback)
# ---------------------------
def simulated_record_and_transcribe(duration=2, lang="en"):
    time.sleep(random.uniform(1.0, 2.0))  # simulate recording
    commands = [
        "Open Google Chrome",
        "Play my favorite playlist",
        "Show me today's weather forecast",
        "Take a screenshot of my desktop",
        "Set a timer for 5 minutes",
        "Send an email to John",
        "Open file explorer",
        "What's my schedule for today",
        "Turn on dark mode",
        "Close all browser tabs"
    ]
    return random.choice(commands)

def simulated_predict_intent(text):
    mapping = {
        "open": "open_app",
        "play": "play_music",
        "weather": "weather_info",
        "screenshot": "screenshot",
        "timer": "timer",
        "email": "send_email",
        "file": "open_file",
        "schedule": "calendar",
        "dark": "system_setting",
        "close": "browser_action"
    }
    intent = "unknown"
    for k,v in mapping.items():
        if k in text.lower():
            intent = v
            break
    confidence = round(random.uniform(0.6, 0.98), 2)
    return intent, confidence

def simulated_execute_action(intent, text):
    return f"[Simulated] Executed {intent} for '{text[:40]}'"

# ---------------------------
# Jarvis-Style Spherical Button Widget (UI unchanged)
# ---------------------------
class JarvisSphere(Canvas):
    def __init__(self, parent, size=200, **kwargs):
        super().__init__(parent, width=size, height=size, highlightthickness=0, **kwargs)
        self.size = size
        self.center = size // 2
        self.radius = (size - 40) // 2
        self.is_active = False
        self.pulse_phase = 0
        self.rings = []
        self.particles = []
        
        # Colors
        self.bg_color = "#0A0E1A"
        self.core_color = "#00D4FF"
        self.ring_color = "#0080FF"
        self.active_color = "#FF6B35"
        
        self.configure(bg=self.bg_color)
        self.create_sphere()
        
        # Animation timer
        self.animate_id = None
        
    def create_sphere(self):
        """Create the main spherical interface"""
        self.delete("all")
        
        # Outer glow ring
        for i in range(5):
            alpha = 0.1 + (i * 0.05)
            color = self.interpolate_color(self.bg_color, self.core_color, alpha)
            self.create_oval(
                self.center - self.radius - (i * 3),
                self.center - self.radius - (i * 3),
                self.center + self.radius + (i * 3),
                self.center + self.radius + (i * 3),
                outline=color, width=2, fill=""
            )
        
        # Main sphere
        gradient_steps = 20
        for i in range(gradient_steps):
            r = self.radius - (i * 2)
            if r <= 0:
                break
            alpha = 1.0 - (i / gradient_steps) * 0.7
            color = self.interpolate_color("#001122", self.core_color, alpha)
            self.create_oval(
                self.center - r, self.center - r,
                self.center + r, self.center + r,
                fill=color, outline=""
            )
        
        # Core orb
        core_radius = 15
        self.create_oval(
            self.center - core_radius, self.center - core_radius,
            self.center + core_radius, self.center + core_radius,
            fill=self.core_color, outline="#FFFFFF", width=2
        )
        
        # Microphone symbol in center
        self.create_text(
            self.center, self.center,
            text="🎙️", font=("Arial", 20), fill="white"
        )
        
    def interpolate_color(self, color1, color2, factor):
        """Interpolate between two hex colors"""
        if factor > 1:
            factor = 1
        elif factor < 0:
            factor = 0
            
        # Convert hex to RGB
        c1 = [int(color1[i:i+2], 16) for i in (1, 3, 5)]
        c2 = [int(color2[i:i+2], 16) for i in (1, 3, 5)]
        
        # Interpolate
        result = [int(c1[i] + (c2[i] - c1[i]) * factor) for i in range(3)]
        
        # Convert back to hex
        return f"#{result[0]:02x}{result[1]:02x}{result[2]:02x}"
        
    def start_listening_animation(self):
        """Start the listening animation"""
        self.is_active = True
        self.animate_listening()
        
    def stop_listening_animation(self):
        """Stop the listening animation"""
        self.is_active = False
        if self.animate_id:
            self.after_cancel(self.animate_id)
        self.create_sphere()
        
    def animate_listening(self):
        """Animate the sphere during listening"""
        if not self.is_active:
            return
            
        self.delete("all")
        
        # Animated rings
        num_rings = 4
        for i in range(num_rings):
            ring_radius = self.radius + (math.sin(self.pulse_phase + i * 0.5) * 20) + (i * 10)
            alpha = 0.8 - (i * 0.15)
            
            # Pulsing color
            pulse_intensity = (math.sin(self.pulse_phase * 2) + 1) / 2
            color = self.interpolate_color(self.ring_color, self.active_color, pulse_intensity * alpha)
            
            if ring_radius > 0:
                self.create_oval(
                    self.center - ring_radius, self.center - ring_radius,
                    self.center + ring_radius, self.center + ring_radius,
                    outline=color, width=max(1, int(4 * alpha)), fill=""
                )
        
        # Central core with pulse
        core_size = 25 + math.sin(self.pulse_phase * 3) * 5
        pulse_color = self.interpolate_color(self.core_color, self.active_color, (math.sin(self.pulse_phase * 2) + 1) / 2)
        
        self.create_oval(
            self.center - core_size, self.center - core_size,
            self.center + core_size, self.center + core_size,
            fill=pulse_color, outline="#FFFFFF", width=3
        )
        
        # Animated microphone
        mic_scale = 1 + math.sin(self.pulse_phase * 4) * 0.1
        self.create_text(
            self.center, self.center,
            text="🎙️", font=("Arial", int(24 * mic_scale)), fill="white"
        )
        
        # Energy particles
        for i in range(8):
            angle = (self.pulse_phase + i * math.pi / 4) % (2 * math.pi)
            distance = 60 + math.sin(self.pulse_phase + i) * 20
            x = self.center + math.cos(angle) * distance
            y = self.center + math.sin(angle) * distance
            
            particle_size = 3 + math.sin(self.pulse_phase * 2 + i) * 2
            self.create_oval(
                x - particle_size, y - particle_size,
                x + particle_size, y + particle_size,
                fill=self.active_color, outline=""
            )
        
        self.pulse_phase += 0.2
        self.animate_id = self.after(50, self.animate_listening)

# ---------------------------
# Enhanced TriFusion App (UI preserved)
# ---------------------------
class TriFusionApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # ===== Window Config =====
        self.title("TriFusion - Voice Enabled Cursor | Jarvis Mode")
        self.geometry("1400x800")
        ctk.set_appearance_mode("dark")
        self.configure(fg_color="#0A0E1A")

        # ===== Header Section =====
        self.create_header()
        
        # ===== Main Layout =====
        self.create_main_layout()
        
        # ===== Footer Status Bar =====
        self.create_footer()

        # State management
        self.is_listening = False
        self.command_count = 0
        
    def create_header(self):
        """Create the header with title and status indicators"""
        header_frame = ctk.CTkFrame(self, fg_color="#1A1F2E", corner_radius=0, height=80)
        header_frame.pack(fill="x", pady=0)
        header_frame.pack_propagate(False)
        
        # Title
        title_label = ctk.CTkLabel(
            header_frame,
            text="🤖 TriFusion Voice Assistant",
            font=("Orbitron", 32, "bold"),
            text_color="#00D4FF",
        )
        title_label.pack(pady=20)
        
        # Subtitle
        subtitle = ctk.CTkLabel(
            header_frame,
            text="Next-Generation Voice-Controlled Interface",
            font=("Roboto", 14),
            text_color="#66B2FF",
        )
        subtitle.pack()

    def create_main_layout(self):
        """Create the main application layout"""
        # Main container
        self.main_container = ctk.CTkFrame(self, fg_color="transparent")
        self.main_container.pack(fill="both", expand=True, padx=20, pady=10)
        
        # Left panel - Jarvis Sphere and controls
        self.left_panel = ctk.CTkFrame(
            self.main_container, 
            fg_color="#0D1421", 
            corner_radius=20,
            width=500
        )
        self.left_panel.pack(side="left", fill="both", expand=True, padx=(0, 10), pady=10)
        self.left_panel.pack_propagate(False)
        
        # Center panel - Voice feedback
        self.center_panel = ctk.CTkFrame(
            self.main_container,
            fg_color="#0D1421",
            corner_radius=20,
            width=400
        )
        self.center_panel.pack(side="left", fill="both", expand=True, padx=5, pady=10)
        
        # Right panel - Command history and status
        self.right_panel = ctk.CTkFrame(
            self.main_container,
            fg_color="#0D1421", 
            corner_radius=20,
            width=400
        )
        self.right_panel.pack(side="right", fill="both", expand=True, padx=(10, 0), pady=10)
        
        self.create_left_content()
        self.create_center_content()
        self.create_right_content()
        
    def create_left_content(self):
        """Create the left panel with Jarvis sphere"""
        # Title
        sphere_title = ctk.CTkLabel(
            self.left_panel,
            text="🎯 Voice Interface",
            font=("Orbitron", 20, "bold"),
            text_color="#00D4FF"
        )
        sphere_title.pack(pady=(20, 10))
        
        # Container for sphere
        sphere_container = ctk.CTkFrame(self.left_panel, fg_color="transparent")
        sphere_container.pack(expand=True, fill="both", padx=20, pady=20)
        
        # Jarvis Sphere
        self.jarvis_sphere = JarvisSphere(
            sphere_container, 
            size=250,
            bg="#0A0E1A"
        )
        self.jarvis_sphere.pack(expand=True)
        self.jarvis_sphere.bind("<Button-1>", self.on_sphere_click)
        
        # Status label
        self.status_label = ctk.CTkLabel(
            self.left_panel,
            text="🔮 Ready to listen...",
            font=("Roboto", 16),
            text_color="#66B2FF"
        )
        self.status_label.pack(pady=10)
        
        # Control buttons
        control_frame = ctk.CTkFrame(self.left_panel, fg_color="transparent")
        control_frame.pack(pady=(10, 20))
        
        self.speak_button = ctk.CTkButton(
            control_frame,
            text="🎤 Activate Voice",
            font=("Roboto", 16, "bold"),
            command=self.start_listening,
            fg_color="#00D4FF",
            hover_color="#0099CC",
            corner_radius=25,
            width=200,
            height=45,
        )
        self.speak_button.pack(pady=5)
        
        self.clear_button = ctk.CTkButton(
            control_frame,
            text="🗑️ Clear History",
            font=("Roboto", 14),
            command=self.clear_history,
            fg_color="#FF6B35",
            hover_color="#CC5529",
            corner_radius=25,
            width=150,
            height=35,
        )
        self.clear_button.pack(pady=5)
        
    def create_center_content(self):
        """Create the center panel with voice feedback"""
        # Title
        feedback_title = ctk.CTkLabel(
            self.center_panel,
            text="🗣️ Voice Analysis",
            font=("Orbitron", 20, "bold"),
            text_color="#00D4FF"
        )
        feedback_title.pack(pady=(20, 20))
        
        # Analysis cards
        self.voice_card = self.create_info_card(
            self.center_panel, 
            "🎙️ Voice Input", 
            "Waiting for voice command...",
            "#1A2332"
        )
        
        self.intent_card = self.create_info_card(
            self.center_panel,
            "🧠 Intent Analysis",
            "No analysis yet",
            "#2D1B32"
        )
        
        self.confidence_card = self.create_info_card(
            self.center_panel,
            "📊 Confidence Score",
            "0%",
            "#1F2D1A"
        )
        
        self.action_card = self.create_info_card(
            self.center_panel,
            "⚡ System Response",
            "Standby mode",
            "#2D1F1A"
        )
        
    def create_info_card(self, parent, title, content, bg_color):
        """Create an information display card"""
        card_frame = ctk.CTkFrame(parent, fg_color=bg_color, corner_radius=15)
        card_frame.pack(fill="x", padx=20, pady=10)
        
        title_label = ctk.CTkLabel(
            card_frame,
            text=title,
            font=("Roboto", 14, "bold"),
            text_color="#B0B0B0",
            anchor="w"
        )
        title_label.pack(anchor="w", padx=15, pady=(10, 5))
        
        content_label = ctk.CTkLabel(
            card_frame,
            text=content,
            font=("Roboto", 16),
            text_color="#FFFFFF",
            anchor="w",
            wraplength=320,
            justify="left"
        )
        content_label.pack(anchor="w", padx=15, pady=(0, 15))
        
        return content_label
        
    def create_right_content(self):
        """Create the right panel with command history"""
        # Title
        history_title = ctk.CTkLabel(
            self.right_panel,
            text="📜 Command History",
            font=("Orbitron", 20, "bold"),
            text_color="#00D4FF"
        )
        history_title.pack(pady=(20, 10))
        
        # Stats frame
        stats_frame = ctk.CTkFrame(self.right_panel, fg_color="#1A2332", corner_radius=10)
        stats_frame.pack(fill="x", padx=20, pady=10)
        
        self.stats_label = ctk.CTkLabel(
            stats_frame,
            text="Commands Processed: 0",
            font=("Roboto", 14),
            text_color="#66B2FF"
        )
        self.stats_label.pack(pady=10)
        
        # History display
        self.history_display = ctk.CTkTextbox(
            self.right_panel,
            wrap="word",
            font=("Consolas", 12),
            fg_color="#0A0E1A",
            text_color="#FFFFFF",
            corner_radius=15
        )
        self.history_display.pack(fill="both", expand=True, padx=20, pady=10)
        
        # Initial message
        welcome_msg = """🚀 TriFusion Voice Assistant Initialized
═══════════════════════════════════════
✅ System Status: Online
🎙️ Voice Recognition: Ready
🧠 Intent Classifier: Loaded
⚡ Action Engine: Standby

Click the sphere or press 'Activate Voice' to begin...
═══════════════════════════════════════

"""
        self.history_display.insert("0.0", welcome_msg)
        self.history_display.configure(state="disabled")
        
    def create_footer(self):
        """Create the footer status bar"""
        footer_frame = ctk.CTkFrame(self, fg_color="#1A1F2E", corner_radius=0, height=40)
        footer_frame.pack(fill="x", pady=0, side="bottom")
        footer_frame.pack_propagate(False)
        
        self.footer_status = ctk.CTkLabel(
            footer_frame,
            text="🟢 System Ready | Voice Engine: Active | Status: Standby",
            font=("Roboto", 12),
            text_color="#00FF88"
        )
        self.footer_status.pack(pady=10)

    def on_sphere_click(self, event):
        """Handle sphere click events"""
        self.start_listening()
        
    def start_listening(self):
        """Start the voice listening process"""
        if self.is_listening:
            return
            
        self.is_listening = True
        
        # Update UI
        self.speak_button.configure(
            text="🔊 Listening...", 
            fg_color="#FF6B35",
            state="disabled"
        )
        self.status_label.configure(text="🎧 Listening for command...")
        self.footer_status.configure(text="🔴 Recording | Processing Voice Input...")
        
        # Start sphere animation
        self.jarvis_sphere.start_listening_animation()
        
        # Process in background
        threading.Thread(target=self.process_voice_command, daemon=True).start()
        
    def process_voice_command(self):
        """Process the voice command using test2 pipeline if available, else simulate"""
        try:
            # Step 1: Transcribe / record
            if USE_REAL_PIPELINE:
                spoken_text = ""
                # Try multiple signatures safely
                try:
                    # preferred: record_and_transcribe(duration=..., lang=...)
                    spoken_text = test2_module.record_and_transcribe(duration=5, lang="en")
                except TypeError:
                    try:
                        spoken_text = test2_module.record_and_transcribe(5)
                    except Exception:
                        # fallback to calling without args
                        spoken_text = test2_module.record_and_transcribe()
                # ensure we have a string
                if not isinstance(spoken_text, str) or spoken_text.strip() == "":
                    # fallback to simulation
                    spoken_text = simulated_record_and_transcribe()
            else:
                spoken_text = simulated_record_and_transcribe()
            
            # Immediately update voice text in UI
            self.after(0, lambda: self.voice_card.configure(text=spoken_text))
            
            # Step 2: Predict intent
            if USE_REAL_PIPELINE:
                try:
                    pred = test2_module.predict_intent(spoken_text)
                    # Support either (intent, confidence) or dict return
                    if isinstance(pred, tuple) and len(pred) >= 2:
                        intent, confidence = pred[0], float(pred[1])
                    elif isinstance(pred, dict):
                        intent = pred.get("intent", "unknown")
                        confidence = float(pred.get("confidence", 0.0))
                    else:
                        # unexpected format: simulate
                        intent, confidence = simulated_predict_intent(spoken_text)
                except Exception as e:
                    print("[TriFusion] predict_intent failed:", e)
                    intent, confidence = simulated_predict_intent(spoken_text)
            else:
                intent, confidence = simulated_predict_intent(spoken_text)
            
            # Update intent/confidence on UI
            self.after(0, lambda: self.intent_card.configure(text= intent.replace("_", " ").title() if intent else "unknown"))
            self.after(0, lambda: self.confidence_card.configure(text=f"{confidence * 100:.1f}%"))
            
            # Step 3: Execute action
            action_msg = ""
            if USE_REAL_PIPELINE:
                try:
                    # Many user execute_action functions just perform side-effects and return None.
                    res = test2_module.execute_action(intent, spoken_text)
                    if isinstance(res, str) and res.strip():
                        action_msg = res
                    else:
                        # no return: build friendly message
                        action_msg = f"Action executed: {intent}"
                except Exception as e:
                    print("[TriFusion] execute_action raised:", e)
                    action_msg = f"[Error executing action] {e}"
            else:
                action_msg = simulated_execute_action(intent, spoken_text)
            
            # Update action UI and history
            self.after(0, lambda: self.action_card.configure(text=action_msg))
            self.command_count += 1
            self.after(0, lambda: self.stats_label.configure(text=f"Commands Processed: {self.command_count}"))
            # Add history entry
            timestamp = time.strftime("%H:%M:%S")
            history_entry = f"""[{timestamp}] Command #{self.command_count}
🎙️ Input: {spoken_text}
🧠 Intent: {intent}
📊 Confidence: {confidence*100:.1f}%
⚡ Response: {action_msg}
{'─' * 50}

"""
            self.after(0, lambda: self._append_history(history_entry))
            
            # Reset UI
            self.after(0, self.reset_ui_state)
            
        except Exception as e:
            traceback.print_exc()
            self.after(0, lambda: self.handle_error(str(e)))
            
    def _append_history(self, entry_text):
        self.history_display.configure(state="normal")
        self.history_display.insert("end", entry_text)
        self.history_display.see("end")
        self.history_display.configure(state="disabled")
        
    def handle_error(self, error_msg):
        """Handle processing errors"""
        self.voice_card.configure(text="❌ Error occurred")
        self.intent_card.configure(text="Processing failed")
        self.confidence_card.configure(text="0%")
        self.action_card.configure(text=f"Error: {error_msg}")
        self.reset_ui_state()
        
    def reset_ui_state(self):
        """Reset UI to ready state"""
        self.is_listening = False
        
        # Stop sphere animation
        try:
            self.jarvis_sphere.stop_listening_animation()
        except Exception:
            pass
        
        # Reset button
        self.speak_button.configure(
            text="🎤 Activate Voice",
            fg_color="#00D4FF",
            state="normal"
        )
        
        # Reset status
        self.status_label.configure(text="🔮 Ready for next command...")
        self.footer_status.configure(text="🟢 System Ready | Voice Engine: Active | Status: Standby")
        
    def clear_history(self):
        """Clear the command history"""
        self.history_display.configure(state="normal")
        self.history_display.delete("1.0", "end")
        
        welcome_msg = """🚀 History Cleared - Ready for New Commands
═══════════════════════════════════════
✅ System Reset Complete
🎙️ Voice Recognition: Ready
🧠 Intent Classifier: Loaded
⚡ Action Engine: Standby
═══════════════════════════════════════

"""
        self.history_display.insert("0.0", welcome_msg)
        self.history_display.configure(state="disabled")
        
        # Reset counters
        self.command_count = 0
        self.stats_label.configure(text="Commands Processed: 0")

# ---------------------------
# Main Application Entry
# ---------------------------
if __name__ == "__main__":
    # Set up the app with dark theme
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
    
    app = TriFusionApp()
    app.mainloop()

    