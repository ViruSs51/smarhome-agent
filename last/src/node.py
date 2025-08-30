from openai import OpenAI
from os import getenv
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_core.runnables import RunnableConfig
from langsmith import traceable

from dataclasses import dataclass
from typing import List, Dict, Optional


@dataclass
class SmartHomeState:
    audio_file: str
    text_transcribed: Optional[str] = None
    actions: Optional[list[str]] = None
    action_params: Optional[Dict[str, Dict]] = None
    state: Dict[str, Dict] = {}


load_dotenv()
api_key = getenv('OPENAI_API_KEY')
client = OpenAI(api_key=api_key)

@traceable(run_type='llm', name='Speech-to-Text', project_name='smarthome-voice')
def stt_node(state: SmartHomeState, config: RunnableConfig) -> dict:
    with open(state.audio_file, 'rb') as audio_file:
        transcript = client.audio.transcriptions.create(
            'whisper-3',
            file=audio_file,
            language="ro"
        )

    return {'text_transcribed': transcript.text}