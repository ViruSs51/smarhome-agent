import numpy as np
from dotenv import load_dotenv
from os import getenv
import openai
from openai import OpenAI
import wave
import sounddevice as sd

load_dotenv()
openai.api_key = getenv('OPENAI_API_KEY')
client = OpenAI()


def record_on_voice(output_file="output.wav", samplerate=16000, frame_duration=0.2, silence_thresh=550, silence_duration=1.5):
    """
    Înregistrează audio doar când detectează voce și oprește la pauză.
    - frame_duration: durata fiecărui chunk în secunde
    - silence_thresh: prag volum sub care considerăm liniște
    - silence_duration: pauză în secunde după care se oprește
    """
    frame_size = int(samplerate * frame_duration)
    recording = []
    speaking = False
    silence_counter = 0

    print("🎤 Aștept să începi să vorbești...")

    with sd.InputStream(samplerate=samplerate, channels=1, dtype='int16') as stream:
        while True:
            chunk, _ = stream.read(frame_size)
            volume = np.abs(np.frombuffer(chunk, dtype=np.int16)).mean()

            print(volume)

            if volume > silence_thresh:
                if not speaking:
                    print("✅ Am detectat voce – încep înregistrarea...")
                speaking = True
                silence_counter = 0
                recording.append(chunk)
            elif speaking:
                silence_counter += frame_duration
                recording.append(chunk)
                if silence_counter >= silence_duration:
                    print("🛑 Pauză detectată – opresc înregistrarea.")
                    break

    # Salvare WAV
    with wave.open(output_file, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(samplerate)
        wf.writeframes(b''.join(recording))

    print(f"💾 Fișier salvat: {output_file}")
    return output_file
def speech_to_text(audio_file):
    with open(audio_file, "rb") as f:
        result = client.audio.transcriptions.create(
            model="whisper-3",
            file=f,
            language="ro"
        )
    return result.text

file = record_on_voice()
print(file)
print(speech_to_text(file))