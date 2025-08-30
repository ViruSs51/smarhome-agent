from langchain_openai import ChatOpenAI

from dataclasses import dataclass
from typing import List, Dict, Optional
from os import getenv
from dotenv import load_dotenv


load_dotenv()
api_key = getenv('OPENAI_API_KEY')
llm = ChatOpenAI(temperature=0, api_key=api_key, model='gpt-4o')

@dataclass
class SmartHomeState:
    audio_file: str
    text_transcribed: Optional[str] = None
    actions: Optional[list[str]] = None
    action_params: Optional[Dict[str, Dict]] = None
    state: Optional[Dict[str, str]] = None