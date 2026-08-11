"""
Central provider registry. `routing_config.py` refers to providers by name
(string), and this file is the only place that maps that name to an actual
class. Adding a provider = add one line here.
"""
from app.providers.base import LLMProvider
from app.providers.gemini_provider import GeminiProvider
from app.providers.groq_provider import GroqProvider
from app.providers.huggingface_provider import HuggingFaceProvider
from app.providers.openai_provider import OpenAIProvider

PROVIDER_REGISTRY: dict[str, type[LLMProvider]] = {
    "groq": GroqProvider,
    "gemini": GeminiProvider,
    "huggingface": HuggingFaceProvider,
    "openai": OpenAIProvider,
}


def get_provider(name: str, **kwargs) -> LLMProvider:
    if name not in PROVIDER_REGISTRY:
        raise ValueError(f"Unknown provider '{name}'. Registered providers: {list(PROVIDER_REGISTRY)}")
    return PROVIDER_REGISTRY[name](**kwargs)
