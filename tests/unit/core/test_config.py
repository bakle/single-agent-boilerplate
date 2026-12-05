import pytest
from pydantic import ValidationError
from core.config.config import _init, get_config

ENV_NAMES = ("LLM_MODEL", "LL_MODEL_BASE_URL", "LLM_MAX_TOKENS", "LLM_TIMEOUT")

@pytest.fixture(autouse=True)
def clean_cache(monkeypatch):
    _init.cache_clear()

    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)

    yield
    _init.cache_clear()

@pytest.fixture
def required_env(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "qwen3.5:9b")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434")


def test_reads_values_from_environment(required_env):
    config = _init()
    assert config.llm_model == "qwen3.5:9b"
    assert config.llm_base_url == "http://localhost:11434"
    assert config.llm_max_tokens == 10000
    assert config.llm_timeout == 120

def test_converts_types(required_env, monkeypatch):
    monkeypatch.setenv("LLM_MAX_TOKENS", "500")
    assert _init().llm_max_tokens == 500

def test_missing_required_value_raises_an_error():
    with pytest.raises(ValidationError):
        _init()

def test_config_is_cached(required_env):
    assert _init() == _init()

def test_get_config_returns_a_value(required_env):
    assert get_config("llm_model") == "qwen3.5:9b"

def test_get_config_unknown_name_raises_an_error(required_env):
    with pytest.raises(AttributeError):
        get_config("foo")