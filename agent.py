# smarthome_record_and_run.py
"""
SmartHome voice pipeline:
- Wait for user to start speaking (VAD by amplitude threshold)
- Record while speaking, stop after silence
- STT (Whisper) -> extract actions (GPT-5) -> extract params (GPT-5)
- Simulate execution -> generate user confirmation (GPT-5)
"""

import ast
import json
import wave
import collections
from dataclasses import dataclass
from typing import Optional, Dict, List, Any

import numpy as np
import sounddevice as sd

from dotenv import load_dotenv
from os import getenv
from openai import OpenAI
from langgraph.graph import StateGraph, START, END
import pyttsx3
from gtts import gTTS
from playsound import playsound
import threading
import tempfile
import time


# ------------- Config -------------
load_dotenv()
API_KEY = getenv("OPENAI_API_KEY")
if not API_KEY:
    raise RuntimeError("Set OPENAI_API_KEY in environment or .env file")

client = OpenAI(api_key=API_KEY)

# ------------- State -------------
@dataclass
class SmartHomeState:
    audio_file: str
    text_transcribed: Optional[str] = None
    actions: Optional[List[str]] = None
    action_params: Optional[Dict[str, Dict[str, Any]]] = None
    executed: Optional[Dict[str, str]] = None
    user_response: Optional[str] = None

# ------------- Recording (wait until speech, then record until silence) -------------
def record_wait_for_speech(output_file="output.wav",
                           samplerate=16000,
                           frame_duration=0.2,   # seconds per chunk
                           pre_speech=0.6,       # keep 0.6s buffer before speech start
                           silence_thresh=550,   # user requested threshold
                           silence_duration=1.2  # seconds of silence to stop
                           ) -> str:
    """
    Wait until voice amplitude > silence_thresh, start recording (including prebuffer),
    stop when silence lasts silence_duration seconds, save to output_file.
    Returns path to saved wav.
    """
    frame_size = int(samplerate * frame_duration)
    prebuf_len = max(1, int(pre_speech / frame_duration))
    prebuffer = collections.deque(maxlen=prebuf_len)
    recording = []
    speaking = False
    silent_time = 0.0

    print(f"🔊 Aștept să începi să vorbești (prag={silence_thresh})...")

    # Use RawInputStream to get bytes
    with sd.RawInputStream(samplerate=samplerate, blocksize=frame_size, dtype='int16', channels=1) as stream:
        try:
            while True:
                chunk, _ = stream.read(frame_size)
                # compute volume (mean absolute)
                arr = np.frombuffer(chunk, dtype=np.int16)
                volume = np.abs(arr).mean()

                if not speaking:
                    prebuffer.append(chunk)
                    if volume > silence_thresh:
                        # start recording; dump prebuffer into recording
                        print("✅ Voce detectată — încep înregistrarea.")
                        speaking = True
                        recording.extend(prebuffer)
                        prebuffer.clear()
                        recording.append(chunk)
                        silent_time = 0.0
                else:
                    recording.append(chunk)
                    if volume <= silence_thresh:
                        silent_time += frame_duration
                        # print(f"[debug] silent_time={silent_time:.2f}")
                        if silent_time >= silence_duration:
                            print("⏹ Pauză detectată — opresc înregistrarea.")
                            break
                    else:
                        silent_time = 0.0
        except KeyboardInterrupt:
            print("Înregistrare întreruptă manual.")
        except Exception as e:
            print("Eroare la înregistrare:", e)

    # write WAV
    audio = b"".join(recording)
    with wave.open(output_file, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(samplerate)
        wf.writeframes(audio)

    print(f"💾 Înregistrare salvată: {output_file}")
    return output_file

# ------------- Helpers for OpenAI responses -------------
def _get_response_content(resp) -> str:
    """Robustly extract text from different response object shapes."""
    try:
        return resp.choices[0].message.content.strip()
    except Exception:
        try:
            return resp.choices[0].message["content"].strip()
        except Exception:
            return str(resp)

def _safe_parse_list(content: str) -> List[str]:
    try:
        parsed = ast.literal_eval(content)
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
    except Exception:
        pass
    try:
        parsed = json.loads(content)
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
    except Exception:
        pass
    return []

def _safe_parse_dict(content: str) -> Dict[str, Any]:
    try:
        parsed = json.loads(content)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    try:
        parsed = ast.literal_eval(content)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    return {"raw": content}

# ------------- Tools / pipeline functions -------------

def speak_text_ro(text: str, prefer_offline: bool = True, rate: int = 150, volume: float = 1.0):
    """
    Redă `text` în limba română.
    - Preferăm pyttsx3 (offline) dacă există voce română instalată.
    - Altfel folosim gTTS (online) + playsound pentru redare mp3.
    - Blochează până redarea se termină.
    """
    if not text:
        return

    # 1) Try pyttsx3 offline voice with Romanian if available
    if pyttsx3 is not None and prefer_offline:
        try:
            engine = pyttsx3.init()
            voices = engine.getProperty('voices')
            ro_voice_id = None

            # Heuristics: check voice.languages, voice.name, voice.id for 'ro' / 'romanian'
            for v in voices:
                try:
                    # v.languages may be a list like [b'\x05en-us'] or ['en_US']
                    langs = []
                    if hasattr(v, 'languages') and v.languages:
                        # cast to str and lower
                        langs = [str(x).lower() for x in v.languages]
                    name_id = (str(v.name) + ' ' + str(v.id)).lower()
                    if any('ro' in l or 'romanian' in l for l in langs) or 'romanian' in name_id or 'romana' in name_id or 'română' in name_id:
                        ro_voice_id = v.id
                        break
                except Exception:
                    continue

            if ro_voice_id:
                try:
                    engine.setProperty('voice', ro_voice_id)
                except Exception:
                    pass
                # set rate & volume
                try:
                    engine.setProperty('rate', rate)
                except Exception:
                    pass
                try:
                    engine.setProperty('volume', volume)
                except Exception:
                    pass

                engine.say(text)
                engine.runAndWait()
                engine.stop()
                return
            else:
                # no Romanian voice found locally
                try:
                    engine.stop()
                except Exception:
                    pass
        except Exception:
            # engine init failed, fallthrough to online TTS
            pass

    # 2) Fallback: use gTTS (online)
    if gTTS is None or playsound is None:
        # If libs missing, raise helpful error
        raise RuntimeError("gTTS and playsound are required for online TTS fallback. Install: pip install gTTS playsound")

    try:
        # Create temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
            tmp_path = tmp.name
        # generate TTS (lang='ro' for Romanian)
        tts = gTTS(text, lang='ro')
        tts.save(tmp_path)

        # play (blocking)
        playsound(tmp_path)

        # cleanup
        try:
            os.remove(tmp_path)
        except Exception:
            pass
        return
    except Exception as e:
        # Last resort: print the text so user can read it
        print("TTS error:", e)
        print("Text to speak (RO):", text)
        return

def stt_tool(audio_file_path: str) -> str:
    """Speech-to-text (Whisper)"""
    print("[tool] STT -> calling Whisper...")
    with open(audio_file_path, "rb") as f:
        resp = client.audio.transcriptions.create(model="whisper-1", file=f, language="ro")
    try:
        return resp.text
    except Exception:
        return str(resp)

def extract_actions_tool(text: str, intents: List[str]) -> List[str]:
    """Use GPT-5 to pick actions from intents list; return list of actions (subset)"""
    print("[tool] Extract actions -> calling GPT-5...")
    system = (
        "You are an assistant that must map a user's command to one or more actions "
        "from the provided list. Return ONLY a valid Python list (e.g. ['aprinde_lumina']).\n"
        f"Available actions: {json.dumps(intents, ensure_ascii=False)}\n"
        "If none match, return []. Do not add explanations."
    )
    resp = client.chat.completions.create(
        model="gpt-5",
        messages=[{"role": "system", "content": system}, {"role": "user", "content": text}],
    )
    content = _get_response_content(resp)
    actions = _safe_parse_list(content)
    # filter to known intents (normalize)
    filtered = []
    for a in actions:
        a_clean = a.strip()
        for intent in intents:
            if a_clean.lower() == intent.lower() or intent.lower() in a_clean.lower() or a_clean.lower() in intent.lower():
                filtered.append(intent)
                break
    return list(dict.fromkeys(filtered))

def extract_params_tool(text: str, actions: List[str]) -> Dict[str, Dict]:
    """Use GPT-5 to extract params for each action; returns dict command1..N."""
    print("[tool] Extract params -> calling GPT-5...")
    system = (
        "You are an assistant that extracts parameters for each action.\n"
        "Actions: " + json.dumps(actions, ensure_ascii=False) + "\n"
        "Return ONLY a valid JSON object where keys are 'command1','command2',... in order of actions.\n"
        "Each value must be an object with relevant parameters (room, intensity, color, duration, temperature, status).\n"
        "If no params found for an action, set value to {}."
    )
    resp = client.chat.completions.create(
        model="gpt-5",
        messages=[{"role": "system", "content": system}, {"role": "user", "content": text}],
    )
    content = _get_response_content(resp)
    parsed = _safe_parse_dict(content)
    if "raw" in parsed and actions:
        # fallback create empty entries
        out = {}
        for i, _ in enumerate(actions, start=1):
            out[f"command{i}"] = {}
        return out
    return parsed

def execute_smart_home_tool(params: Dict[str, Dict]) -> Dict[str, str]:
    """Simulate execution of commands; returns human-readable results"""
    print("[tool] Execute smart home -> simulating...")
    if not params or not isinstance(params, dict):
        return {"message": "No actions to process."}
    executed = {}
    for cmd, details in params.items():
        if isinstance(details, str):
            try:
                details = json.loads(details)
            except Exception:
                details = {}
        room = details.get("room", "necunoscut") if isinstance(details, dict) else "necunoscut"
        if isinstance(details, dict) and "intensity" in details:
            status = f"luminozitate {details.get('intensity')}"
        elif isinstance(details, dict) and "temperature" in details:
            status = f"{details.get('temperature')}°C"
        elif isinstance(details, dict) and "duration" in details:
            status = f"durată {details.get('duration')}"
        else:
            status = details.get("status", "executat") if isinstance(details, dict) else "executat"
        executed[cmd] = f"{cmd} în {room} -> {status}"
    return executed

def generate_user_response_tool(transcript: str, executed: Dict[str, str]) -> str:
    """Create a short Romanian confirmation using GPT-5"""
    print("[tool] Generate user response -> calling GPT-5...")
    executed_lines = "\n".join(f"- {k}: {v}" for k, v in executed.items())
    system = "You are a friendly smart-home assistant. Provide 1-2 concise sentences in Romanian confirming the actions."
    user = f"Transcript: \"{transcript}\"\nExecuted:\n{executed_lines}\nWrite 1-2 short sentences in Romanian confirming the actions."
    resp = client.chat.completions.create(model="gpt-5", messages=[{"role":"system","content":system},{"role":"user","content":user}])
    return _get_response_content(resp)

# ------------- Nodes (functions used by StateGraph) -------------
def stt_node(state: SmartHomeState) -> dict:
    text = stt_tool(state.audio_file)
    print("[node] stt ->", text)
    return {"text_transcribed": text}

def actions_node(state: SmartHomeState) -> dict:
    intents = [
        "aprinde_lumina",
        "stinge_lumina",
        "aprinde_condiționerul",
        "stinge_condiționerul",
        "setează_condiționerul",
        "inchide_computer",
        "aprinde_computer",
        "uda_florile",
        "buhneste_cemera",
        "trimite_robotii_in_atac",
        "porneste_muzica",
        "fa_sa_danseze"
    ]
    if not state.text_transcribed:
        print("[node] no transcript -> actions=[]")
        return {"actions": []}
    acts = extract_actions_tool(state.text_transcribed, intents)
    print("[node] actions ->", acts)
    return {"actions": acts}

def params_node(state: SmartHomeState) -> dict:
    if not state.actions:
        print("[node] no actions -> action_params={}")
        return {"action_params": {}}
    params = extract_params_tool(state.text_transcribed or "", state.actions)
    print("[node] params ->", params)
    return {"action_params": params}

def execute_node(state: SmartHomeState) -> dict:
    params = state.action_params or {}
    executed = execute_smart_home_tool(params)
    summary = generate_user_response_tool(state.text_transcribed or "", executed)
    print("[node] executed ->", executed)
    print("[node] user_response ->", summary)

    try:
        speak_text_ro(summary)
    except Exception as e:
        print("Eroare TTS:", e)

    return {"executed": executed, "user_response": summary}

# ------------- Build graph -------------
def build_workflow():
    graph = StateGraph(SmartHomeState)
    graph.add_node("stt", stt_node)
    graph.add_node("extract_actions", actions_node)
    graph.add_node("extract_params", params_node)
    graph.add_node("execute", execute_node)

    graph.add_edge(START, "stt")
    graph.add_edge("stt", "extract_actions")
    graph.add_edge("extract_actions", "extract_params")
    graph.add_edge("extract_params", "execute")
    graph.add_edge("execute", END)
    return graph.compile()

# ------------- Main -------------
if __name__ == "__main__":
    # 1) record waiting for speech (this will block until user speaks)
    wav_path = record_wait_for_speech(output_file="output.wav",
                                      samplerate=16000,
                                      frame_duration=0.2,
                                      pre_speech=0.6,
                                      silence_thresh=550,    # adjust if needed
                                      silence_duration=1.2)

    workflow = build_workflow()
    state = SmartHomeState(audio_file=wav_path)

    result = workflow.invoke(state)

    transcript = result.get("text_transcribed")
    actions = result.get("actions", [])
    action_params = result.get("action_params") or result.get("action_params", {})  # совместимость с разными ключами
    executed = result.get("executed", {})
    user_response = result.get("user_response") or result.get("user_response", "")

    print("\n=== FINAL RESULTS (dict) ===")
    print("Transcript:\n", transcript)
    print("Detected actions:\n", actions)
    print("Action params:\n", json.dumps(action_params, ensure_ascii=False, indent=2))
    print("Executed:\n", json.dumps(executed, ensure_ascii=False, indent=2))
    print("User response:\n", user_response)