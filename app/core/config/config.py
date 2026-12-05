from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache

class Config(BaseSettings):
    llm_model: str
    llm_base_url: str
    llm_max_tokens: int = 10000
    llm_timeout: int = 120

    model_config = SettingsConfigDict(extra="ignore")


@lru_cache
def _init() -> Config:
    return Config()

def get_config(setting: str):
    return getattr(_init(), setting)