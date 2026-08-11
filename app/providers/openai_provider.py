import httpx

from app.config import get_settings
from app.providers.base import LLMProvider, ProviderError

OPENAI_URL = "https://api.openai.com/v1/chat/completions"


class OpenAIProvider(LLMProvider):
    """
    Not wired into the default routing table (it's paid, not free-tier),
    but included and registered to demonstrate that adding a 4th provider
    is a ~30 line file plus one line in registry.py / routing_config.py --
    no changes anywhere else.
    """

    name = "openai"

    def __init__(self, model: str | None = None):
        settings = get_settings()
        self.api_key = settings.openai_api_key
        self.model = model or settings.openai_model
        self.timeout = settings.request_timeout_seconds

    async def generate(self, prompt: str, **kwargs) -> str:
        if not self.api_key:
            raise ProviderError("OPENAI_API_KEY is not set.")

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": kwargs.get("temperature", 0.3),
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(OPENAI_URL, json=payload, headers=headers)

        if resp.status_code != 200:
            raise ProviderError(f"OpenAI API error {resp.status_code}: {resp.text}")

        data = resp.json()
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise ProviderError(f"Unexpected OpenAI response shape: {data}") from exc
