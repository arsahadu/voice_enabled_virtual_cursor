import whisper
import sounddevice as sd
import numpy as np
import queue
import soundfile as sf

# Load Whisper multilingual model
model = whisper.load_model("base")  # use "small" or "medium" for better accuracy
q = queue.Queue()

def callback(indata, frames, time, status):
    q.put(indata.copy())

def record_and_transcribe(seconds=5, samplerate=16000, lang=None):
    print("🎤 Speak now...")
    with sd.InputStream(callback=callback, channels=1, samplerate=samplerate):
        audio_data = []
        for _ in range(int(seconds * samplerate / 1024)):
            audio_chunk = q.get()
            audio_data.append(audio_chunk)

    audio = np.concatenate(audio_data, axis=0).flatten()
    sf.write("temp.wav", audio, samplerate)

    if lang:
        result = model.transcribe("temp.wav", language=lang)
    else:
        result = model.transcribe("temp.wav")  # autodetect language

    print("📝 Transcribed:", result["text"])
    return result["text"]

if __name__ == "__main__":
    record_and_transcribe(5)
