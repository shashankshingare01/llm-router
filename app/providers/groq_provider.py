import httpx

from app.config import get_settings
from app.providers.base import LLMProvider, ProviderError

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqProvider(LLMProvider):
    """
    Groq hosts open models (Llama 3.x, etc.) on custom inference chips.
    Free tier + very low latency, which is why it's used for the two
    categories that benefit most from fast, cheap iteration: coding and
    general reasoning.
    """

    name = "groq"

    def __init__(self, model: str | None = None):
        settings = get_settings()
        self.api_key = settings.groq_api_key
        self.model = model or settings.groq_model
        self.timeout = settings.request_timeout_seconds

    async def generate(self, prompt: str, **kwargs) -> str:
        if not self.api_key:
            raise ProviderError("GROQ_API_KEY is not set.")

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": kwargs.get("temperature", 0.3),
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(GROQ_URL, json=payload, headers=headers)

        if resp.status_code != 200:
            raise ProviderError(f"Groq API error {resp.status_code}: {resp.text}")

        data = resp.json()
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise ProviderError(f"Unexpected Groq response shape: {data}") from exc
