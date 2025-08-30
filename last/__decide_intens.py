from os import getenv
from dotenv import load_dotenv
import openai
from openai import OpenAI
import ast
import json


load_dotenv()
openai.api_key = getenv('OPENAI_API_KEY')
client = OpenAI(api_key=openai.api_key)

def call_llm(prompt: dict, model='gpt-5-nano', temperature=0):
    response = client.chat.completions.create(
        model=model,
        messages=[
            {'role': 'system', 'content': prompt['system']},
            {'role': 'user', 'content': prompt['user']}
        ],
        temperature=temperature
    )

    return response.choices[0].message.content.strip()

def decide_intens(text, intens: list):
    prompt = {
        'system': '''
            - You are a smart home assistant.

            - This is the list of possible actions you can perform: {intens}.

            - Your role is to extract from the text the requested actions.

            - In the end, you must return a list of all actions identified from the previously provided list.
        '''.format(intens=intens),
        'user': text
    }

    return ast.literal_eval(call_llm(prompt=prompt))

def get_param(text, intens: list):
    prompt = {
        'system': '''
            - You are a smart home assistant.

            - These are the actions identified in the prompt that you need to perform:''' 
        + json.dumps(intens)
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

    response = call_llm(prompt=prompt)

    try:
        return json.loads(response)
    except json.JSONDecodeError:
        return {"raw": response}



intens = ["aprinde_lumina", "stinge_lumina", "aprinde_condiționerul", "stinge_condiționerul", "setează_condiționerul"]

message = "Salut! Te rog aprinde lumina in bucatarie cu luminozitatea 40 procente si culoarea rosie. Dupa care aprinde conditionerul in viceu pe 15 minute pe 15 grade."

actual_intens = decide_intens(message, intens)

print(actual_intens)
commands_param = get_param(message, intens=actual_intens)

print(commands_param, type(commands_param))
