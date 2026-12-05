from langchain_ollama import ChatOllama
from core.config.config import get_config

def get_local_llm() -> ChatOllama:
    return ChatOllama(
        model=get_config("llm_model"),
        base_url=get_config("llm_model_base_url"),
        temperature=0.5,
        num_predict=get_config("llm_max_tokens")
    )