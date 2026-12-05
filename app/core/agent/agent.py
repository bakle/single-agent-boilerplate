from langchain.agents import create_agent
from core.llm.llm import get_local_llm

def get_agent(tools: list, system_prompt: str):
    return create_agent(
        model=get_local_llm(),
        tools=tools,
        system_prompt=system_prompt
    )