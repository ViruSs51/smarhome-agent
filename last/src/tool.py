from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
import ast
import json

from src.config import SmartHomeState, client


@tool
def stt_tool(audio_file_path) -> dict:
    with open(audio_file_path, 'rb') as audio_file:
        transcript = client.audio.transcriptions.create(
            'whisper-3',
            file=audio_file,
            language="ro"
        )

    return transcript.text

def extract_actions_tool(text: str, intents) -> list:
    prompt = {
        'system': '''
            - You are a smart home assistant.

            - This is the list of possible actions you can perform: {intents}.

            - Your role is to extract from the text the requested actions.

            - In the end, you must return a list of all actions identified from the previously provided list.
        '''.format(intents=intents),
        'user': text
    }

    response = client.chat.completions.create(
        model='gpt-4',
        messages=[
            {'role': 'system', 'content': prompt['system']},
            {'role': 'user', 'content': prompt['user']}
        ],
        temperature=0
    )

    return ast.literal_eval(response.choices[0].message.content.strip())


def extract_params_tool(text: str, actions: list) -> dict:
    prompt = {
        'system': '''
            - You are a smart home assistant.

            - These are the actions identified in the prompt that you need to perform: {actions}
        '''.format(actions=actions)
        + '''

            - Your role is to extract all parameters required for each action.

            - For each action, generate a JSON object with its parameters.

            - The output must always be in JSON format.

            Example:

            1. ['aprinde_lumina'] → {'command1': {'room': 'bathroom', 'intensity': 50, 'status': 'on'}}

            2. ['aprinde_lumina', 'stinge_condiționerul'] → {'command1': {'room': 'bathroom', 'intensity': 50, 'status': 'on'}, 'command2': {'room': 'kitchen', 'temperature': 0, 'status': 'off'}}
        ''',
        'user': text
    }

    response = client.chat.completions.create(
        model='gpt-4',
        messages=[
            {'role': 'system', 'content': prompt['system']},
            {'role': 'user', 'content': prompt['user']}
        ],
        temperature=0
    )

    try:
        return json.loads(response.choices[0].message.content.strip())
    except:
        return {"raw": response.choices[0].message.content.strip()}