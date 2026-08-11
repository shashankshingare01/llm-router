"""
Centralised configuration.

Everything that can vary between environments (API keys, model names,
thresholds) is read from environment variables so the same code can run
locally, in CI, or on a free-tier host like Render/Railway without any
code changes -- only the environment differs.
"""
from functools import lru_cache
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Provider credentials -------------------------------------------------
    groq_api_key: Optional[str] = None
    gemini_api_key: Optional[str] = None
    huggingface_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None  # optional 4th provider, off by default

    # --- Provider model selection ----------------------------------------------
    groq_model: str = "llama-3.3-70b-versatile"
    groq_fast_model: str = "llama-3.1-8b-instant"  # used for the cheap routing fallback
    gemini_model: str = "gemini-2.0-flash"
    huggingface_translation_model: str = "Helsinki-NLP/opus-mt-{src}-{tgt}"
    openai_model: str = "gpt-4o-mini"

    # --- Routing behaviour -------------------------------------------------
    # If the rule-based classifier's top score is below this, we fall back to
    # an LLM-based classification call instead of guessing.
    classification_confidence_threshold: float = 0.35
    # Turns the LLM fallback classifier on/off. Off = fully free/no-cost routing.
    enable_llm_fallback_classifier: bool = True

    # --- App -------------------------------------------------------------------
    request_timeout_seconds: float = 30.0
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
