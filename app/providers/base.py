"""
Every provider implements this one interface. To add a new LLM provider you:

  1. Subclass LLMProvider and implement `generate()`.
  2. Register it in `providers/registry.py`.
  3. Point a task category at it in `router/routing_config.py`.

No other file needs to change -- that's the whole extensibility story.
"""
from abc import ABC, abstractmethod


class ProviderError(RuntimeError):
    """Raised when a provider call fails (bad key, timeout, non-2xx, etc.)."""


class LLMProvider(ABC):
    name: str = "base"
    model: str = "unknown"

    @abstractmethod
    async def generate(self, prompt: str, **kwargs) -> str:
        """Send `prompt` to the underlying LLM and return the text response."""
        raise NotImplementedError
