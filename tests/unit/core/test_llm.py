import pytest
from langchain_ollama import ChatOllama
from core.llm.llm import get_local_llm


@pytest.fixture
def mock_config(monkeypatch):
    values = {
        "llm_model": "qwen3.5:9b",
        "llm_model_base_url": "http://localhost:11434",
        "llm_max_tokens": 1000,
    }
    monkeypatch.setattr("core.llm.llm.get_config", lambda key: values[key])

def test_returns_chat_ollama(mock_config):
    llm = get_local_llm()
    assert isinstance(llm, ChatOllama)

def test_it_uses_config_values(mock_config):
    llm = get_local_llm()
    
    assert llm.model == "qwen3.5:9b"
    assert llm.base_url == "http://localhost:11434"
    assert llm.num_predict == 1000