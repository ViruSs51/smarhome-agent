import src
import src.config
import src.tool
from langgraph.prebuilt import create_react_agent
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command
from langgraph.graph import MessagesState
from typing import Literal

if __name__ == '__main__':
    state = src.config.SmartHomeState(
        audio_file='output.wav'
    )

    intens = ["aprinde_lumina", "stinge_lumina", "aprinde_condiționerul", "stinge_condiționerul", "setează_condiționerul"]

    #message = "Salut! Te rog aprinde lumina in bucatarie cu luminozitatea 40 procente si culoarea rosie. Dupa care aprinde conditionerul in viceu pe 15 minute pe 15 grade."

    stt_agent = create_react_agent(
        src.config.llm,
        tools=[src.tool.stt_tool],
        prompt='You have this file: output.wav; You must extract the text from it using the provided tool.'
    )

    def stt_node(state: MessagesState) -> Command[Literal["chart_generator", END]]:


    workflow = StateGraph(state)
    workflow.add_node('speech_to_text': stt_agent)